"""
语义置信度 c2 采集（交底书 6.1 节：提示词诱导自评分）。

不修改现有 QwenAuditor.describe_defect()（那条链路输入是 bbox 裁剪图、语义不同）。
本采集器走 QwenAuditor.generate_text() 通用入口，用扩展提示词要求模型输出：
  - confidence_0_100：对该条事实性描述的自评置信度（交底书的 c2）
  - filling_type：充填类型（供 R4 张开度-充填逻辑校验）
  - connectivity_claim：单条裂隙沿走向的贯通程度 0-100（供 R5 复核）
  - connectivity_scope：该数值的口径，single_crack=单条裂隙沿走向贯通程度；
    segment_group=多条裂隙段之间的连通率（仅当图中确有多段相互连通时选）
  - is_through：是否贯通（供 R1/R3 与代价分级 L3 判定）

这样 c2、R1/R4/R5 的语义侧输入全部来自模型真实输出，不伪造。
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, asdict
from statistics import pstdev
from typing import Any, Dict, List, Optional

from src.audit.qwen_auditor import strip_code_fence


SYSTEM_PROMPT = (
    "你是一名严谨的岩体裂隙图像分析专家。你的任务是如实观察图像并给出可核查的判断，"
    "不确定时必须如实降低自评分，不得夸大。"
)

C2_PROMPT_TEMPLATE = """请仔细观察这张裂隙局部图像，并严格按以下 JSON 格式输出你的判断。

【重要】只输出一个合法 JSON 对象，不要输出任何解释性文字。字段含义：
- description: 你亲眼观察到的裂隙形态与位置（不超过80字）
- severity: 严重程度，取值只能是 轻微/中等/严重/危急 之一
- crack_type: 裂隙类型，取值只能是 构造裂隙/风化裂隙/卸荷裂隙/温度裂隙/其他 之一
- filling_type: 充填类型，取值如 无充填/闭合/方解石/石英/泥质/其他，若看不清填"不确定"
- connectivity_claim: 这条裂隙【沿自身走向】的贯通程度，0到100的整数（0=完全不连通，100=完全贯通）。
  注意：这是单条裂隙的贯通程度，不是多条裂隙之间的连通率。
- connectivity_scope: 上述数值的口径，只能取 single_crack 或 segment_group。
  single_crack=单条裂隙沿走向的贯通程度（绝大多数情况）；
  segment_group=多条裂隙段之间的连通率，只有在图中明确看到多条裂隙段相互连通时才选。
- is_through: 是否为贯通性裂隙，true 或 false
- confidence_0_100: 你对上述所有事实性判断的整体自评置信度，0到100的整数。
  若图像模糊、被遮挡或你不确定，必须给较低分数（如30-60）；清晰明确才给80以上。

输出格式：
{{"description":"...","severity":"...","crack_type":"...","filling_type":"...","connectivity_claim":0,"connectivity_scope":"single_crack","is_through":false,"confidence_0_100":0}}"""


IMAGE_CONNECTIVITY_PROMPT = """请观察这张岩体裂隙图像的整体情况，估计图中所有裂隙段的整体连通率，
并严格按以下 JSON 输出，不要输出任何解释性文字：
- connectivity_percent: 整体连通率，0到100的整数（0=裂隙彼此孤立，100=全部连通）
- confidence_0_100: 你对该估计的自评置信度，0到100的整数；看不清时必须给低分
- rationale: 不超过50字的判断依据

输出格式：
{"connectivity_percent":0,"confidence_0_100":0,"rationale":"..."}"""


@dataclass
class SemanticClaim:
    """带 c2 与机理校验所需字段的语义陈述。"""

    defect_id: str
    description: str
    severity: str
    crack_type: str
    filling_type: Optional[str]
    connectivity_claim: Optional[float]
    connectivity_scope: str                  # "single_crack" / "segment_group"
    is_through: Optional[bool]
    semantic_confidence: Optional[float]  # c2, 0-1
    raw_response: str
    parse_ok: bool
    c2_samples: int = 1
    c2_agreement: Optional[float] = None     # 多次采样一致性（0-1）

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SemanticC2Collector:
    """
    用 QwenAuditor.generate_text 真采 c2 与语义侧事实。

    auditor 必须是已加载模型的 QwenAuditor 实例。
    samples>1 时启用交底书 3.2.2 的第二种 c2 获取方式：
    多次采样后以一致性与均值置信度的乘积作为 c2。
    """

    def __init__(
        self,
        auditor: Any,
        samples: int = 1,
        sample_temperature: float = 0.7,
        sample_seed: Optional[int] = None,
    ):
        self.auditor = auditor
        self.samples = max(1, int(samples))
        self.sample_temperature = float(sample_temperature)
        self.sample_seed = sample_seed

    def _seed_sample(self, offset: int) -> None:
        if self.sample_seed is None:
            return
        seed = int(self.sample_seed) + int(offset)
        random.seed(seed)
        try:
            import numpy as np
            np.random.seed(seed % (2**32))
        except Exception:
            pass
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            pass

    @staticmethod
    def parse(text: str) -> Dict[str, Any]:
        """解析模型 JSON 输出，容错：去代码围栏、截取首个 { 到末个 }。"""
        text = strip_code_fence(text or "")
        s, e = text.find("{"), text.rfind("}")
        if s < 0 or e <= s:
            return {}
        try:
            return json.loads(text[s:e + 1])
        except Exception:
            # 尾随逗号容错
            cleaned = re.sub(r",\s*}", "}", text[s:e + 1])
            try:
                return json.loads(cleaned)
            except Exception:
                return {}

    def collect_one(
        self,
        pil_crop,
        defect_id: str,
        max_new_tokens: int = 256,
        samples: Optional[int] = None,
    ) -> SemanticClaim:
        """对单个 bbox 裁剪图采一条语义陈述。

        samples=1 走贪心解码（可复现）；samples>1 走温度采样并用一致性聚合 c2。
        """
        n = self.samples if samples is None else max(1, int(samples))
        if n <= 1:
            raw = self.auditor.generate_text(
                pil_crop, C2_PROMPT_TEMPLATE,
                system_prompt=SYSTEM_PROMPT,
                max_new_tokens=max_new_tokens,
                temperature=0.0,   # greedy，保证可复现
            )
            return self._claim_from_dict(self.parse(raw), raw, defect_id, c2_samples=1)

        passages = []
        for sample_index in range(n):
            self._seed_sample(sample_index)
            raw = self.auditor.generate_text(
                pil_crop, C2_PROMPT_TEMPLATE,
                system_prompt=SYSTEM_PROMPT,
                max_new_tokens=max_new_tokens,
                temperature=self.sample_temperature,
            )
            passages.append((raw, self.parse(raw)))
        claims = [self._claim_from_dict(d, raw, defect_id, c2_samples=n) for raw, d in passages]
        return self._aggregate(claims)

    @staticmethod
    def _aggregate(claims: List[SemanticClaim]) -> SemanticClaim:
        """多次采样一致性聚合：c2 = 均值置信度 × 一致性。"""
        valid = [c for c in claims if c.parse_ok and c.semantic_confidence is not None]
        if not valid:
            return claims[0]
        confs = [c.semantic_confidence for c in valid]
        mean_c2 = sum(confs) / len(confs)
        # 以 0.5 为满分标准差（置信度 0-1），一致性 = 1 - 归一化标准差
        std = pstdev(confs) if len(confs) > 1 else 0.0
        agreement = max(0.0, min(1.0, 1.0 - std / 0.5))
        rep = valid[0]

        def _majority(values: List[Any], default: Any) -> Any:
            vals = [v for v in values if v not in (None, "")]
            if not vals:
                return default
            return max(set(vals), key=vals.count)

        conns = [c.connectivity_claim for c in valid if c.connectivity_claim is not None]
        return SemanticClaim(
            defect_id=rep.defect_id,
            description=rep.description,
            severity=_majority([c.severity for c in valid], rep.severity),
            crack_type=_majority([c.crack_type for c in valid], rep.crack_type),
            filling_type=_majority([c.filling_type for c in valid], rep.filling_type),
            connectivity_claim=sum(conns) / len(conns) if conns else None,
            connectivity_scope=_majority([c.connectivity_scope for c in valid], rep.connectivity_scope),
            is_through=_majority([c.is_through for c in valid], rep.is_through),
            semantic_confidence=max(0.0, min(1.0, mean_c2 * agreement)),
            raw_response="\n---\n".join(c.raw_response for c in claims),
            parse_ok=True,
            c2_samples=len(claims),
            c2_agreement=round(agreement, 4),
        )

    def _claim_from_dict(self, d: Dict[str, Any], raw: str, defect_id: str,
                         c2_samples: int = 1) -> SemanticClaim:
        if not d:
            return SemanticClaim(
                defect_id=defect_id, description="", severity="", crack_type="",
                filling_type=None, connectivity_claim=None, connectivity_scope="single_crack",
                is_through=None, semantic_confidence=None, raw_response=raw, parse_ok=False,
                c2_samples=c2_samples,
            )

        c2raw = d.get("confidence_0_100")
        c2 = None
        if isinstance(c2raw, (int, float)):
            c2 = float(c2raw) / 100.0
        elif isinstance(c2raw, str):
            m = re.search(r"\d+", c2raw)
            if m:
                c2 = float(m.group()) / 100.0

        conn = d.get("connectivity_claim")
        conn_v = None
        if isinstance(conn, (int, float)):
            conn_v = float(conn)
        elif isinstance(conn, str):
            m = re.search(r"\d+", conn)
            if m:
                conn_v = float(m.group())

        through = d.get("is_through")
        if isinstance(through, str):
            through = through.strip().lower() in ("true", "1", "yes", "是")

        scope = str(d.get("connectivity_scope") or "single_crack").strip().lower()
        if scope not in ("single_crack", "segment_group"):
            scope = "single_crack"

        return SemanticClaim(
            defect_id=defect_id,
            description=str(d.get("description", "") or ""),
            severity=str(d.get("severity", "") or ""),
            crack_type=str(d.get("crack_type", "") or ""),
            filling_type=str(d.get("filling_type")) if d.get("filling_type") else None,
            connectivity_claim=conn_v,
            connectivity_scope=scope,
            is_through=bool(through) if through is not None else None,
            semantic_confidence=max(0.0, min(1.0, c2)) if c2 is not None else None,
            raw_response=raw,
            parse_ok=True,
            c2_samples=c2_samples,
        )

    def collect_image_connectivity(self, pil_image, samples: Optional[int] = None) -> Dict[str, Any]:
        """整图连通率语义值（segment_group 口径），供批量汇总校验使用。

        这是真实的整图 VLM 输出，不是由几何值反推；解析失败时返回
        connectivity_claim=None，调用方据此判为不适用。
        """
        n = self.samples if samples is None else max(1, int(samples))
        vals: List[float] = []
        confs: List[float] = []
        raws: List[str] = []
        for sample_index in range(max(1, n)):
            self._seed_sample(10000 + sample_index)
            raw = self.auditor.generate_text(
                pil_image, IMAGE_CONNECTIVITY_PROMPT,
                system_prompt=SYSTEM_PROMPT,
                max_new_tokens=160,
                temperature=0.0 if n == 1 else self.sample_temperature,
            )
            raws.append(raw)
            d = self.parse(raw)
            v = d.get("connectivity_percent")
            if isinstance(v, str):
                m = re.search(r"\d+", v)
                v = float(m.group()) if m else None
            if isinstance(v, (int, float)):
                vals.append(float(v))
            c = d.get("confidence_0_100")
            if isinstance(c, (int, float)):
                confs.append(float(c) / 100.0)
        if not vals:
            return {
                "defect_id": "batch", "connectivity_claim": None,
                "connectivity_scope": "segment_group", "semantic_confidence": None,
                "raw_response": "\n---\n".join(raws), "parse_ok": False,
            }
        return {
            "defect_id": "batch",
            "connectivity_claim": round(sum(vals) / len(vals), 2),
            "connectivity_scope": "segment_group",
            "semantic_confidence": (round(sum(confs) / len(confs), 4) if confs else None),
            "raw_response": "\n---\n".join(raws),
            "parse_ok": True,
        }

    def collect_batch(
        self, detections: List[Dict[str, Any]], image, samples: Optional[int] = None
    ) -> List[SemanticClaim]:
        """对每个 detection 的 bbox 裁剪图采一条语义陈述。

        image: PIL.Image 或 np.ndarray（BGR）；samples>1 启用多次采样一致性。
        """
        from PIL import Image
        import numpy as np

        pil_full = image if isinstance(image, Image.Image) else Image.fromarray(
            __import__("cv2").cvtColor(image, __import__("cv2").COLOR_BGR2RGB)
        )
        w, h = pil_full.size
        claims: List[SemanticClaim] = []
        for det in detections or []:
            x1, y1, x2, y2 = [float(det.get(k, 0.0) or 0.0) for k in ("x1", "y1", "x2", "y2")]
            pad = 20
            box = (max(0, int(x1 - pad)), max(0, int(y1 - pad)),
                   min(w, int(x2 + pad)), min(h, int(y2 + pad)))
            if box[2] <= box[0] or box[3] <= box[1]:
                claims.append(SemanticClaim(
                    defect_id=str(det.get("id")), description="", severity="", crack_type="",
                    filling_type=None, connectivity_claim=None, connectivity_scope="single_crack",
                    is_through=None, semantic_confidence=None, raw_response="", parse_ok=False,
                ))
                continue
            crop = pil_full.crop(box)
            claims.append(self.collect_one(crop, str(det.get("id")), samples=samples))
        return claims
