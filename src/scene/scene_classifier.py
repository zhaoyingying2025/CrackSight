"""
场景识别（Scene Recognition）
============================

目标：在识别裂隙的同时判断拍摄场景（岩体 / 桥梁 / 建筑 / 隧道 / 路面 …），
用于报告语义、分级阈值调制与量测标定的先验校验。

设计原则
--------
1. **与裂隙检测正交**：不依赖也不修改 YOLO 分割链路，失败时静默降级，绝不影响主流程。
2. **后端可插拔**：`SceneClassifier` 只依赖一个 `infer_fn(pil_image, prompt) -> str` 回调。
   当前实现走已有的 Qwen3-VL-2B 本地模型（零下载、零训练、当天可用）；
   CLIP 后端见文件末尾 `ClipSceneBackend`，属加速方案，需一次性联网下载权重。
3. **类别清单外置**：全部读 `configs/scene_taxonomy.yaml`，增删场景不用改代码。
4. **只吃全图**：注意 `QwenAuditor.describe_defect()` 喂给 VLM 的是 bbox 裁剪图，
   裁剪图里没有场景信息，因此场景识别必须单独送一次整图（本模块负责缩放）。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_TAXONOMY_PATH = os.path.join(_BASE, "configs", "scene_taxonomy.yaml")

# 送进模型的最长边。2B 模型在 768 上已足够判断场景，再大只是白烧显存和时间。
DEFAULT_MAX_SIDE = 768
# 低于该置信度时给出「结果不可靠」提示（不做回退，回退逻辑留给后续 CLIP 阶段）
DEFAULT_MIN_CONFIDENCE = 0.45

_UNKNOWN_KEYS = {"", "unknown", "未知", "none", "其他"}


def load_taxonomy(path: Optional[str] = None) -> Dict[str, Any]:
    """读取场景类别清单。返回 {'version': int, 'scenes': [...]}"""
    import yaml

    path = path or DEFAULT_TAXONOMY_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"场景类别清单不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    scenes = data.get("scenes") or []
    if not scenes:
        raise ValueError(f"场景类别清单为空: {path}")
    for s in scenes:
        if not s.get("key") or not s.get("label"):
            raise ValueError(f"场景条目缺少 key/label: {s}")
    return data


@dataclass
class SceneResult:
    """一次场景识别的结构化结果。"""

    key: str
    label: str
    sub_scene: str = ""
    material: str = ""
    confidence: float = 0.0
    evidence: str = ""
    backend: str = ""
    reliable: bool = True
    scale_prior: List[float] = field(default_factory=list)
    scale_mm_per_px: Optional[float] = None
    scale_ok: Optional[bool] = None
    scale_note: str = ""
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def one_line(self) -> str:
        """给报告/日志用的一行摘要。"""
        parts = [self.label]
        if self.sub_scene:
            parts.append(self.sub_scene)
        if self.material:
            parts.append(self.material)
        line = " / ".join(parts)
        line += f"（置信度 {self.confidence:.2f}）"
        if not self.reliable:
            line += " ⚠结果存疑"
        return line


def _extract_json(text: str) -> Dict[str, Any]:
    """从模型输出里稳健地抠出 JSON 对象。"""
    if not text:
        return {}
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return {}
    raw = text[start : end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # 常见脏数据：尾随逗号
        import re

        cleaned = re.sub(r",\s*([}\]])", r"\1", raw)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return {}


def _to_pil(image: Any, max_side: int = DEFAULT_MAX_SIDE) -> Image.Image:
    """接受 ndarray(BGR) 或 PIL，统一成缩放后的 RGB PIL。"""
    if isinstance(image, Image.Image):
        pil = image.convert("RGB")
    else:
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(arr)

    w, h = pil.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    return pil


class SceneClassifier:
    """零样本场景分类器。

    参数
    ----
    taxonomy      : `load_taxonomy()` 的返回值；None 则按默认路径加载
    infer_fn      : `(pil_image, prompt) -> str`。为 None 时分类器不可用（classify 返回 None）
    max_side      : 送模型的图像最长边
    min_confidence: 低于该值标记 `reliable=False`
    """

    def __init__(
        self,
        taxonomy: Optional[Dict[str, Any]] = None,
        infer_fn: Optional[Callable[..., str]] = None,
        max_side: int = DEFAULT_MAX_SIDE,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        backend_name: str = "vlm",
    ):
        self.taxonomy = taxonomy or load_taxonomy()
        self.scenes: List[Dict[str, Any]] = self.taxonomy.get("scenes", [])
        self.infer_fn = infer_fn
        self.max_side = max_side
        self.min_confidence = min_confidence
        self.backend_name = backend_name
        self._by_key = {s["key"]: s for s in self.scenes}
        self._label_to_key = {s["label"]: s["key"] for s in self.scenes}

    # ---------- 对外接口 ----------

    @property
    def available(self) -> bool:
        return self.infer_fn is not None

    @property
    def labels(self) -> List[str]:
        return [s["label"] for s in self.scenes]

    def classify(
        self,
        image: Any,
        scale_mm_per_px: Optional[float] = None,
    ) -> Optional[SceneResult]:
        """识别整图场景。任何异常都返回带 error 的结果，不抛出。"""
        if not self.available:
            return None
        try:
            pil = _to_pil(image, self.max_side)
            prompt = self._build_prompt()
            raw = self.infer_fn(pil, prompt, max_new_tokens=256)
            result = self._parse(raw, scale_mm_per_px)
            return result
        except Exception as e:  # 场景识别失败绝不能影响检测主流程
            print(f"Scene classification failed: {e}")
            return SceneResult(
                key="other", label="其他", backend=self.backend_name,
                reliable=False, error=str(e),
            )

    # ---------- 内部实现 ----------

    def _build_prompt(self) -> str:
        lines = [
            "你是一名基础设施与岩土工程巡检专家。请判断这张照片拍摄的是什么**工程场景**，不要分析裂隙。",
            "",
            "## 可选场景（必须从下列 label 中选一个，不要自创）",
        ]
        for s in self.scenes:
            lines.append(f"- {s['label']}：{s.get('desc', '')}")
        lines.append("")
        lines.append("## 判断要求")
        lines.append("1. 优先看整体结构与背景（构件形状、材料、周边环境），不要被局部裂纹带偏。")
        lines.append("2. 若画面属于某场景的典型构件，请同时给出 `sub_scene`。")
        lines.append("3. 无法判断时选「其他」，并把 confidence 降到 0.3 以下。")
        lines.append("4. `confidence` 是你对该判断的真实把握，0~1 之间，不要一律给高分。")
        lines.append("")
        lines.append("## 输出格式（严格 JSON，不要输出任何多余文字）")
        lines.append("{")
        lines.append('  "scene": "上面列表中的一个 label",')
        lines.append('  "sub_scene": "细分构件，无则填空字符串",')
        lines.append('  "material": "混凝土/岩体/砖砌/沥青/钢结构/木材/未知 之一",')
        lines.append('  "confidence": 0.0,')
        lines.append('  "evidence": "一句话说明判断依据，40 字以内"')
        lines.append("}")
        return "\n".join(lines)

    def _parse(self, raw_text: str, scale_mm_per_px: Optional[float]) -> SceneResult:
        data = _extract_json(raw_text)

        raw_label = str(data.get("scene", "")).strip()
        key = self._label_to_key.get(raw_label, "")
        if not key:
            # 模型可能返回了 key 本身，或带空格的近似 label
            for lbl, k in self._label_to_key.items():
                if raw_label and (raw_label == k or raw_label in lbl or lbl in raw_label):
                    key = k
                    break
        if not key and raw_label.lower() in _UNKNOWN_KEYS:
            key = "other"
        if not key:
            key = "other"

        entry = self._by_key.get(key, {})
        label = entry.get("label", raw_label or "其他")

        try:
            conf = float(data.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))

        sub = str(data.get("sub_scene", "") or "").strip()
        allowed_sub = entry.get("sub_scenes") or []
        if sub and allowed_sub and sub not in allowed_sub:
            # 模型自创了子类：只在能对应上时保留，否则清空，避免污染统计
            matched = next((a for a in allowed_sub if a in sub or sub in a), "")
            sub = matched

        result = SceneResult(
            key=key,
            label=label,
            sub_scene=sub,
            material=str(data.get("material", "") or entry.get("material", "")).strip(),
            confidence=round(conf, 3),
            evidence=str(data.get("evidence", "") or "").strip()[:120],
            backend=self.backend_name,
            reliable=conf >= self.min_confidence and key != "other",
        )
        self._apply_scale_prior(result, entry, scale_mm_per_px)
        return result

    def _apply_scale_prior(
        self,
        result: SceneResult,
        entry: Dict[str, Any],
        scale_mm_per_px: Optional[float],
    ) -> None:
        """把当前标定值与该场景的常见区间做对照，只做提示，绝不修改任何测量数值。"""
        prior = entry.get("scale_prior") or []
        if not prior or len(prior) != 2:
            return
        lo, hi = float(prior[0]), float(prior[1])
        result.scale_prior = [lo, hi]
        if scale_mm_per_px is None:
            return
        result.scale_mm_per_px = float(scale_mm_per_px)
        result.scale_ok = lo <= float(scale_mm_per_px) <= hi
        if result.scale_ok:
            result.scale_note = (
                f"当前标定 {scale_mm_per_px} mm/px 落在「{result.label}」常见区间 {lo}~{hi} mm/px 内"
            )
        else:
            result.scale_note = (
                f"注意：当前标定 {scale_mm_per_px} mm/px 超出「{result.label}」常见区间 "
                f"{lo}~{hi} mm/px，绝对尺寸可能偏离，建议在画面中放置标尺后重新标定"
            )


class ClipSceneBackend:
    """CLIP 零样本后端（第 1 阶段，当前未启用）。

    为什么现在不用它
    ----------------
    本机只装了 `transformers` / `accelerate`，**没有任何 CLIP 权重**，
    也没有 `open_clip` / `clip` / `timm`。启用前需要一次性联网下载权重
    （`openai/clip-vit-base-patch32` 约 600MB，`SigLIP` 或中文 CLIP 约 1.0~1.7GB）。

    为什么值得做
    ------------
    VLM 单次判别在本机约需数秒，只能支撑图片检测；
    视频抽帧与摄像头逐帧必须用 CLIP（GPU 上单帧约 10~40ms），
    否则每帧调 VLM 会直接把实时性打没。

    接入方式
    --------
    >>> backend = ClipSceneBackend(taxonomy, device="cuda")
    >>> classifier = SceneClassifier(taxonomy, infer_fn=backend,
    ...                              backend_name="clip")
    本类为**预留扩展点**（当前版本默认使用 Qwen3-VL-2B 零样本后端）。
    实现思路：用 taxonomy 里的 `prompt` 字段做文本侧 embedding（建议按
    "a photo of {prompt}" / "a close-up of {prompt}" 做 prompt ensemble），
    对图像侧算余弦相似度，取 top-1 及其分布作为 confidence。
    """

    def __init__(self, taxonomy: Dict[str, Any], model_name: str = "openai/clip-vit-base-patch32",
                 device: str = "cuda"):
        self.taxonomy = taxonomy
        self.model_name = model_name
        self.device = device
        self.model = None

    def __call__(self, pil_image, prompt, **kwargs):  # pragma: no cover - 预留扩展点
        raise NotImplementedError(
            "CLIP 后端为预留扩展点，当前版本默认使用 Qwen3-VL-2B 零样本后端；"
            "如需启用，请先准备 CLIP 权重（见 ClipSceneBackend 文档字符串）。"
        )
