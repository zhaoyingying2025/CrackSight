"""
S2 机理校验模块（交底书 6.2 节）。

不使用任何神经网络，仅执行确定性计算，校验两条 AI 通道输出之间以及
输出与岩体力学先验之间的一致性。规则库 R1-R5：

  R1 语义-几何一致性：语义陈述的数量/张开度/位置/贯通性与检测几何冲突数 n1
  R2 产状统计一致性：倾角落入优势产状组容差外的比例 n2
  R3 迹长分布合理性：迹长对数正态/负指数拟合 KS 残差超限标记 n3
  R4 张开度-充填逻辑：张开度量级与充填陈述的常识冲突数 n4
  R5 连通率复核：几何连通率与语义陈述连通率之差的绝对值 Delta

输出偏差向量 d = (n1, n2, n3, n4, Delta)。

设计说明（如实）：
- R2 的"地质先验"默认为空，此时退化为单图自洽模式（以本图优势产状组为参照）；
  真实工区应由地质人员注入 prior_angles，代码不会编造先验。
- R3/R5 依赖足够样本与语义侧数值；样本不足或语义未给出时返回 applicable=False，
  绝不伪造数值。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import MechanismConfig, DEFAULT_CONFIG


# ---------------------------------------------------------------------------
# 结果数据结构
# ---------------------------------------------------------------------------

@dataclass
class R1Result:
    conflict_count: int
    details: List[str] = field(default_factory=list)

    @property
    def value(self) -> int:
        return self.conflict_count


@dataclass
class R2Result:
    outlier_ratio: float
    applicable: bool
    reference_source: str = ""   # "geology_prior" / "single_image" / "insufficient"
    details: List[str] = field(default_factory=list)

    @property
    def value(self) -> float:
        # 超限才计偏差，未超限为 0
        return self.outlier_ratio


@dataclass
class R3Result:
    ks_statistic: float
    exceeded: bool
    applicable: bool
    best_fit: str = ""
    details: List[str] = field(default_factory=list)

    @property
    def value(self) -> float:
        return 1.0 if self.exceeded else 0.0


@dataclass
class R4Result:
    conflict_count: int
    details: List[str] = field(default_factory=list)

    @property
    def value(self) -> int:
        return self.conflict_count


@dataclass
class R5Result:
    delta: float
    applicable: bool
    geometric_connectivity: Optional[float] = None
    semantic_connectivity: Optional[float] = None
    details: List[str] = field(default_factory=list)

    @property
    def value(self) -> float:
        return self.delta


@dataclass
class DeviationVector:
    """偏差向量 d = (n1, n2, n3, n4, Delta)。"""

    n1: int = 0
    n2: float = 0.0
    n3: float = 0.0
    n4: int = 0
    delta: float = 0.0
    rule_details: Dict[str, Any] = field(default_factory=dict)

    def as_tuple(self) -> Tuple[float, float, float, float, float]:
        return (float(self.n1), float(self.n2), float(self.n3), float(self.n4), float(self.delta))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["vector"] = list(self.as_tuple())
        return d

    @property
    def total_conflicts(self) -> int:
        return self.n1 + self.n4 + int(self.n3 > 0)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mm|毫米|cm|厘米|像素|px)?", re.IGNORECASE)


def _extract_numbers(text: str) -> List[Tuple[float, str]]:
    """从中文陈述中抽取（数值, 单位）。"""
    if not text:
        return []
    out: List[Tuple[float, str]] = []
    for m in _NUM_RE.finditer(str(text)):
        val = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit in ("cm", "厘米"):
            val *= 10.0
            unit = "mm"
        out.append((val, unit or "mm"))
    return out


def _angle_to_180(a: float) -> float:
    """把角度归一到 [0,180)，裂隙走向/倾角是 180° 等价的。"""
    a = float(a) % 180.0
    return a


def _angle_diff(a: float, b: float) -> float:
    """倍角圆上的最小角差（0-90），处理 180° 对称。"""
    diff = abs(_angle_to_180(a) - _angle_to_180(b)) % 180.0
    return min(diff, 180.0 - diff)


def _circular_mean_180(angles: Sequence[float]) -> Tuple[float, float]:
    """倍角圆均值，返回 (均值角, 一致性 r in [0,1])。"""
    if not angles:
        return 0.0, 0.0
    rad = np.deg2rad(np.asarray(angles, dtype=float) * 2.0)
    c, s = float(np.cos(rad).mean()), float(np.sin(rad).mean())
    r = math.sqrt(c * c + s * s)
    mean = (math.degrees(math.atan2(s, c)) / 2.0) % 180.0
    return mean, r


def _ks_statistic(sample: np.ndarray, dist: str) -> float:
    """
    KS 拟合优度 D 统计量（不依赖 scipy 也能算）。
    dist: 'lognorm' 或 'expon'。参数由样本估计（极大似然）。
    """
    x = np.asarray(sample, dtype=float)
    x = x[x > 0]
    if x.size < 2:
        return 1.0
    x_sorted = np.sort(x)
    n = x_sorted.size
    if dist == "lognorm":
        logx = np.log(x)
        mu, sigma = float(logx.mean()), float(logx.std(ddof=0))
        if sigma <= 0:
            return 1.0
        from math import erf, sqrt
        cdf = np.array([0.5 * (1.0 + erf((math.log(v) - mu) / (sigma * sqrt(2.0)))) for v in x_sorted])
    elif dist == "expon":
        lam = 1.0 / max(float(x.mean()), 1e-9)
        cdf = 1.0 - np.exp(-lam * x_sorted)
    else:
        return 1.0
    ecdf = np.arange(1, n + 1) / n
    d_plus = np.max(ecdf - cdf)
    d_minus = np.max(cdf - (np.arange(0, n) / n))
    return float(max(d_plus, d_minus))


# ---------------------------------------------------------------------------
# 从检测结果中抽取"几何侧"事实
# ---------------------------------------------------------------------------

def collect_geometry_facts(detections: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    从 DetectionEngine 的 detections 中抽取确定性几何事实。
    全部字段来自项目现有输出，不新增假设。
    """
    cracks: List[Dict[str, Any]] = []
    for det in detections or []:
        for c in (det.get("separation") or {}).get("cracks", []):
            cracks.append({
                "detection_id": det.get("id"),
                "crack_id": c.get("id"),
                "length_mm": float(c.get("length_mm", 0.0) or 0.0),
                "width_mm": float(c.get("width_mm", 0.0) or 0.0),
                "dip_angle_deg": float(c.get("dip_angle_deg", 0.0) or 0.0),
                "method": c.get("method", ""),
                "bbox": [float(det.get(k, 0.0) or 0.0) for k in ("x1", "y1", "x2", "y2")],
            })
    return {
        "num_detections": len(detections or []),
        "detection_ids": [str(d.get("id")) for d in (detections or []) if d.get("id") is not None],
        "num_cracks": len(cracks),
        "cracks": cracks,
        "max_width_mm": max((c["width_mm"] for c in cracks), default=0.0),
        "angles": [c["dip_angle_deg"] for c in cracks],
        "lengths": [c["length_mm"] for c in cracks if c["length_mm"] > 0],
    }


def collect_semantic_claims(semantic_reports: Optional[List[Any]]) -> Dict[str, Any]:
    """
    从 VLM 语义报告（VLMDefectReport 或其 dict）中抽取"语义侧"事实陈述。
    仅抽取真实输出，缺失字段记为 None，绝不填充默认值。
    """
    claims: List[Dict[str, Any]] = []
    for rep in semantic_reports or []:
        d = rep if isinstance(rep, dict) else getattr(rep, "__dict__", {})
        text_fields = ["description", "technical_basis", "risk_assessment", "handling_suggestion"]
        text = " ".join(str(d.get(f, "") or "") for f in text_fields)
        # 语义自评置信度（由 semantic_c2 采集器写入）；注意与 VLMDefectReport.confidence（调用成败）区分
        c2 = d.get("semantic_confidence")
        connectivity = d.get("connectivity_claim")
        scope = str(d.get("connectivity_scope") or "single_crack").strip().lower()
        filling = d.get("filling_type")
        through = d.get("is_through")
        claims.append({
            "defect_id": d.get("defect_id"),
            "text": text,
            "severity": d.get("severity"),
            "crack_type": d.get("crack_type"),
            "semantic_confidence": float(c2) if isinstance(c2, (int, float)) else None,
            "connectivity_claim": float(connectivity) if isinstance(connectivity, (int, float)) else None,
            "connectivity_scope": scope if scope in ("single_crack", "segment_group") else "single_crack",
            "filling_type": str(filling) if filling else None,
            "is_through": bool(through) if through is not None else None,
            "raw_numbers": _extract_numbers(text),
        })
    return {"num_claims": len(claims), "claims": claims}


# ---------------------------------------------------------------------------
# R1-R5
# ---------------------------------------------------------------------------

def check_r1(geo: Dict[str, Any], sem: Dict[str, Any], cfg: MechanismConfig) -> R1Result:
    """语义-几何一致性：数量、张开度、语义归属（交底书 V3 简化口径）。

    贯通性不做数值判定：单段裂隙也可能贯通，统一由 R5 按连通率口径复核。
    """
    details: List[str] = []
    conflicts = 0

    # (a) 语义归属：每条陈述必须指向一个真实存在的检测框
    if cfg.r1_require_valid_defect_id:
        valid_ids = set(geo.get("detection_ids", []))
        for claim in sem["claims"]:
            did = claim.get("defect_id")
            if did is not None and valid_ids and str(did) not in valid_ids:
                conflicts += 1
                details.append(f"R1a 归属冲突：语义陈述指向检测框 {did}，但该框不存在")

    # (b) 数量一致性：语义里"N 条/N 处"与检测段数
    n_claims = 0
    for claim in sem["claims"]:
        for val, unit in claim["raw_numbers"]:
            txt = claim["text"]
            idx = txt.find(f"{int(val) if val.is_integer() else val}")
            context = txt[max(0, idx - 6): idx + 8] if idx >= 0 else ""
            if any(k in context for k in ("条", "处", "段")):
                n_claims = max(n_claims, int(round(val)))
    n_geo = geo["num_cracks"]
    if n_claims and abs(n_claims - n_geo) > cfg.r1_count_tolerance:
        conflicts += 1
        details.append(f"R1b 数量冲突：语义称{n_claims}条，几何{n_geo}段（容差{cfg.r1_count_tolerance}）")

    # (c) 张开度一致性：语义陈述的 mm 值与最大几何宽度
    max_w = geo["max_width_mm"]
    for claim in sem["claims"]:
        for val, unit in claim["raw_numbers"]:
            if unit != "mm":
                continue
            txt = claim["text"]
            idx = txt.find(f"{int(val) if val.is_integer() else val}")
            context = txt[max(0, idx - 8): idx + 10] if idx >= 0 else ""
            if any(k in context for k in ("张开", "宽", "缝宽", "隙宽")):
                tol = max(cfg.r1_width_abs_tol_mm, max_w * cfg.r1_width_rel_tol)
                if abs(val - max_w) > tol:
                    conflicts += 1
                    details.append(f"R1c 张开度冲突：语义称{val}mm，几何最大{max_w:.2f}mm（容差{tol:.2f}）")
                break

    return R1Result(conflicts, details)


def check_r2(geo: Dict[str, Any], cfg: MechanismConfig) -> R2Result:
    """
    产状统计一致性：孤立异常产状段的比例。

    设计要点（避免对网状裂隙误判）：
    - 岩体结构面常有 1-3 个优势产状组；网状/路面裂缝可能有多个产状组。
      因此"落入某组容差内"即视为一致，只统计无法归入任何组的孤立段。
    - 若注入了地质先验（r2_geology_prior_angles），以其为唯一参照组；
      否则从本图数据自适应提取产状组（单图自洽模式）。
    - 产状组提取：对角度做聚类，簇中心间距 > 容差才算不同组。
    """
    angles = [_angle_to_180(a) for a in geo["angles"]]
    n = len(angles)
    if n < cfg.r2_min_cracks:
        return R2Result(0.0, False, "insufficient", [f"仅{n}段，少于{cfg.r2_min_cracks}段不做产状统计"])

    prior = list(cfg.r2_geology_prior_angles)
    if prior:
        reference = [_angle_to_180(a) for a in prior]
        source = "geology_prior"
    else:
        # 单图自洽：自适应提取产状组（允许多个），只判孤立段
        reference = _extract_orientation_groups(angles, cfg.r2_cluster_tolerance_deg)
        source = "single_image_multigroup"

    outside = sum(
        1 for a in angles
        if min((_angle_diff(a, r) for r in reference), default=180.0) > cfg.r2_cluster_tolerance_deg
    )
    ratio = outside / n
    det = [f"参照来源={source}，产状组中心={[round(r,1) for r in reference]}，"
           f"{outside}/{n}段为孤立异常产状（容差{cfg.r2_cluster_tolerance_deg}°）"]
    return R2Result(ratio, True, source, det)


def _extract_orientation_groups(angles: Sequence[float], tol_deg: float) -> List[float]:
    """从角度集合自适应提取产状组中心（单图自洽模式）。

    方法：角度直方图找密度峰，把落入峰±容差的段标记为已覆盖，
    在剩余段上重复。组间中心至少相隔 tol_deg。网状裂隙的多组产状均被覆盖，
    只有远离所有峰的孤立段才计入异常。
    """
    bins = np.linspace(0, 180, 37)          # 5° 分箱
    hist, edges = np.histogram(angles, bins=bins)
    remaining = [float(a) for a in angles]
    centers: List[float] = []
    while remaining and len(centers) < 18:
        hist, edges = np.histogram(remaining, bins=bins)
        peak = int(np.argmax(hist))
        if hist[peak] == 0:
            break
        center = float((edges[peak] + edges[peak + 1]) / 2.0)
        centers.append(center)
        remaining = [a for a in remaining if _angle_diff(a, center) > tol_deg]
    return centers


def check_r3(geo: Dict[str, Any], cfg: MechanismConfig) -> R3Result:
    """迹长分布合理性：对数正态/负指数 KS 拟合残差。"""
    lengths = np.asarray(geo["lengths"], dtype=float)
    if lengths.size < cfg.r3_min_samples:
        return R3Result(0.0, False, False, "", [f"仅{lengths.size}个迹长样本，少于{cfg.r3_min_samples}不做拟合"])
    d_ln = _ks_statistic(lengths, "lognorm")
    d_ex = _ks_statistic(lengths, "expon")
    best = "lognorm" if d_ln <= d_ex else "expon"
    best_d = min(d_ln, d_ex)
    exceeded = best_d > cfg.r3_ks_stat_threshold
    det = [f"KS D(lognorm)={d_ln:.3f}, D(expon)={d_ex:.3f}, 最佳={best}, "
           f"阈值={cfg.r3_ks_stat_threshold}, {'超限' if exceeded else '通过'}"]
    return R3Result(best_d, exceeded, True, best, det)


def check_r4(geo: Dict[str, Any], sem: Dict[str, Any], cfg: MechanismConfig) -> R4Result:
    """张开度-充填逻辑：闭合裂隙不应陈述为宽张矿物充填。"""
    details: List[str] = []
    conflicts = 0
    max_w = geo["max_width_mm"]
    for claim in sem["claims"]:
        text = claim["text"] + " " + (claim.get("filling_type") or "")
        has_fill = any(k in text for k in cfg.r4_filling_keywords)
        if not has_fill:
            continue
        # 张开度量级以【几何侧实测】为准（交底书6.2：张开度量级与充填类型的常识约束）。
        # 语义声称的宽度属于待校验陈述，不能反过来覆盖几何真值，否则闭合裂隙误称"张开5mm"
        # 会被当成真值而漏检。几何宽度缺失时才退回语义值。
        effective_w = max_w if max_w > 0 else None
        if effective_w is None:
            for val, unit in claim["raw_numbers"]:
                if unit == "mm" and any(k in claim["text"] for k in ("张开", "宽", "缝宽")):
                    effective_w = val
                    break
        if effective_w is not None and effective_w < cfg.r4_closed_width_mm and not any(
            k in text for k in ("未充填", "无充填", "闭合", "紧闭")
        ):
            conflicts += 1
            details.append(f"R4 逻辑冲突：几何实测张开{effective_w:.3f}mm（<{cfg.r4_closed_width_mm}mm闭合阈值）"
                           f"却陈述充填/宽张，充填描述={claim.get('filling_type') or claim['text'][:30]}")
    return R4Result(conflicts, details)


def check_r5(geo: Dict[str, Any], sem: Dict[str, Any], cfg: MechanismConfig) -> R5Result:
    """连通率复核：几何连通率 vs 语义陈述（仅同口径时比较）。

    口径对齐（2026-11-19 由 6 张真实样本的诊断结论修正）：
    - 语义侧 connectivity_claim 的提示词定义是"单条裂隙沿自身走向的贯通程度"；
    - 几何侧 (n-n_det)/(n-1) 计算的是"多条裂隙段之间的聚合程度"。
    两者是不同的物理量，直接相减会产生系统性伪偏差（实测干净样本 Δ=0.3~0.7），
    导致所有正常样本被误路由人工复核。因此只有语义明确标注
    connectivity_scope="segment_group" 时才做数值比较；否则 R5 返回"不适用、Δ=0"，
    并在 details 中如实说明原因，绝不伪造数值。
    """
    n = geo["num_cracks"]
    scopes = {c.get("connectivity_scope", "single_crack") for c in sem["claims"]}
    if "segment_group" not in scopes:
        return R5Result(
            0.0, False, None, None,
            ["语义连通率为 single_crack 口径（单条裂隙沿走向贯通程度），"
             "与几何侧 segment_group 口径（多段间连通率）不可直接比较，R5 不适用；"
             "如需复核须由语义侧明确标注 segment_group"],
        )
    # 几何连通率：以分离段数相对于检测框数的聚合程度近似。
    # 定义：单框多段 => 该框内裂隙相互连通；连通率 = (段数-框数)/max(段数-1,1)
    # 说明：这是基于现有 separation 输出的确定性近似，不引入新模型。
    n_det = max(geo["num_detections"], 0)
    if n >= 2 and n_det >= 1:
        geometric = min(1.0, max(0.0, (n - n_det) / max(n - 1, 1)))
    elif n == 1:
        geometric = 0.0
    else:
        return R5Result(0.0, False, None, None, ["无裂隙段，无法计算连通率"])

    # 语义侧：优先用结构化 connectivity_claim，其次从文本抽百分比
    semantic_val: Optional[float] = None
    for claim in sem["claims"]:
        cv = claim.get("connectivity_claim")
        if isinstance(cv, (int, float)):
            semantic_val = float(cv)
            if semantic_val > 1.0:
                semantic_val /= 100.0
            break
        m = re.search(r"连通率[^0-9]{0,6}(\d+(?:\.\d+)?)\s*%", claim["text"])
        if m:
            semantic_val = float(m.group(1)) / 100.0
            break
    if semantic_val is None:
        return R5Result(0.0, False, geometric, None,
                        [f"几何连通率={geometric:.2f}，但语义未给出连通率陈述，跳过复核"])

    delta = abs(geometric - semantic_val)
    det = [f"几何连通率={geometric:.2f}，语义陈述={semantic_val:.2f}，Δ={delta:.2f}，"
           f"容差={cfg.r5_connectivity_tol}"]
    return R5Result(delta, True, geometric, semantic_val, det)


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------

class MechanismValidator:
    """机理校验器：R1-R5 全确定性计算。"""

    def __init__(self, config: MechanismConfig = None):
        self.cfg = config or DEFAULT_CONFIG.mechanism

    def validate(
        self,
        detections: List[Dict[str, Any]],
        semantic_reports: Optional[List[Any]] = None,
        scene: Optional[Dict[str, Any]] = None,
        scale_mm_per_px: Optional[float] = None,
    ) -> DeviationVector:
        geo = collect_geometry_facts(detections)
        sem = collect_semantic_claims(semantic_reports)

        r1 = check_r1(geo, sem, self.cfg)
        r2 = check_r2(geo, self.cfg)
        r3 = check_r3(geo, self.cfg)
        r4 = check_r4(geo, sem, self.cfg)
        r5 = check_r5(geo, sem, self.cfg)

        # R2 只有超出阈值的部分才计入偏差
        n2 = r2.outlier_ratio if (r2.applicable and r2.outlier_ratio > self.cfg.r2_max_outlier_ratio) else 0.0

        # R2 尺度校验：标定系数是否落在场景先验区间内（交底书表3 R2）
        scale_check = self._check_scale(scene, scale_mm_per_px)
        if scale_check["out_of_range"]:
            n2 += self.cfg.r2_scale_penalty

        return DeviationVector(
            n1=r1.conflict_count,
            n2=round(n2, 4),
            n3=r3.value,
            n4=r4.conflict_count,
            delta=round(r5.delta, 4),
            rule_details={
                "R1": asdict(r1), "R2": asdict(r2), "R3": asdict(r3),
                "R4": asdict(r4), "R5": asdict(r5),
                "R2_scale": scale_check,
                "geometry_facts": {
                    "num_detections": geo["num_detections"],
                    "num_cracks": geo["num_cracks"],
                    "max_width_mm": round(geo["max_width_mm"], 3),
                    "num_length_samples": len(geo["lengths"]),
                },
                "semantic_facts": {
                    "num_claims": sem["num_claims"],
                    "c2_available": any(c["semantic_confidence"] is not None for c in sem["claims"]),
                },
            },
        )

    def _check_scale(
        self,
        scene: Optional[Dict[str, Any]],
        scale_mm_per_px: Optional[float],
    ) -> Dict[str, Any]:
        """把标定系数与场景先验区间比对；只做判定，不修改任何测量值。"""
        result: Dict[str, Any] = {
            "applicable": False, "out_of_range": False,
            "scale_mm_per_px": scale_mm_per_px,
            "scale_prior": None, "note": "场景先验或标定系数缺失，尺度校验不适用",
        }
        if not self.cfg.r2_scale_enabled:
            result["note"] = "尺度校验已关闭"
            return result
        prior = (scene or {}).get("scale_prior") or []
        if len(prior) != 2 or scale_mm_per_px is None:
            return result
        lo, hi = float(prior[0]), float(prior[1])
        result.update({
            "applicable": True,
            "scale_prior": [lo, hi],
            "out_of_range": not (lo <= float(scale_mm_per_px) <= hi),
        })
        if result["out_of_range"]:
            result["note"] = (
                f"标定 {scale_mm_per_px} mm/px 超出场景先验区间 {lo}~{hi} mm/px，"
                f"n2 计入惩罚 {self.cfg.r2_scale_penalty}"
            )
        else:
            result["note"] = f"标定 {scale_mm_per_px} mm/px 落在场景先验区间 {lo}~{hi} mm/px 内"
        return result


def validate_mechanism(
    detections: List[Dict[str, Any]],
    semantic_reports: Optional[List[Any]] = None,
    scene: Optional[Dict[str, Any]] = None,
    scale_mm_per_px: Optional[float] = None,
    config: MechanismConfig = None,
) -> DeviationVector:
    return MechanismValidator(config).validate(
        detections, semantic_reports, scene, scale_mm_per_px
    )
