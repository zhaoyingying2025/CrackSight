"""
批量统计结论的汇总校验分支（交底书 3.3(4)）。

对多幅图像汇总得到的连通率结论单独校验：几何侧汇总值与语义侧汇总值
之差超过容差时，判定本批次统计结论失败，交给 S4 直接触发冻结回滚，
不进入单幅图像的四态路由。

设计约束：
- 只使用两通道已有的确定性输出，不新增模型、不伪造数值；
- 语义侧没有 segment_group 口径的连通率时返回 applicable=False；
- 结果带逐图明细，便于证据链审计。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence


@dataclass
class BatchAggregateResult:
    applicable: bool
    failed: bool
    geo_connectivity: Optional[float]
    sem_connectivity: Optional[float]
    delta: Optional[float]
    tolerance: float
    prior_range: Optional[List[float]]
    geometry_scope: str
    semantic_scope: str
    tolerance_source: str
    prior_source: str
    num_images: int
    num_geo_samples: int
    num_sem_samples: int
    details: List[str] = field(default_factory=list)
    per_image: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _geometry_connectivity(detections: Sequence[Dict[str, Any]]) -> Optional[float]:
    """单图的几何连通率近似（与 R5 同口径）：(段数-框数)/max(段数-1,1)。"""
    cracks = 0
    for det in detections or []:
        cracks += len((det.get("separation") or {}).get("cracks", []))
    n_det = len(detections or [])
    if cracks < 2 or n_det < 1:
        return 0.0 if cracks == 1 else None
    return min(1.0, max(0.0, (cracks - n_det) / max(cracks - 1, 1)))


def _semantic_connectivity(semantic_reports: Optional[Iterable[Any]]) -> Optional[float]:
    """取语义侧明确标注 segment_group 口径的连通率（0-1）。"""
    for rep in semantic_reports or []:
        d = rep if isinstance(rep, dict) else getattr(rep, "__dict__", {})
        scope = str(d.get("connectivity_scope") or "").strip().lower()
        val = d.get("connectivity_claim")
        if scope == "segment_group" and isinstance(val, (int, float)):
            v = float(val)
            return v / 100.0 if v > 1.0 else v
    return None


def check_batch_connectivity(
    records: Sequence[Dict[str, Any]],
    tolerance: float = 0.25,
    prior_range: Optional[Sequence[float]] = None,
    tolerance_source: str = "configured_value",
) -> BatchAggregateResult:
    """
    汇总校验。

    Args:
        records: 每幅图一条，形如 {"detections": [...], "semantic_reports": [...]}
        tolerance: 几何汇总值与语义汇总值的允许偏差（0-1）
        prior_range: 该区段连通率的地质先验区间，超出区间同样判失败
    """
    geo_vals: List[float] = []
    sem_vals: List[float] = []
    per_image: List[Dict[str, Any]] = []
    details: List[str] = []

    for i, rec in enumerate(records or []):
        detections = rec.get("detections", [])
        semantic = rec.get("semantic_reports", [])
        g = _geometry_connectivity(detections)
        s = _semantic_connectivity(semantic)
        if g is not None:
            geo_vals.append(g)
        if s is not None:
            sem_vals.append(s)
        per_image.append({"index": i, "geo": g, "semantic": s})

    if not geo_vals:
        return BatchAggregateResult(
            applicable=False, failed=False,
            geo_connectivity=None, sem_connectivity=None, delta=None,
            tolerance=tolerance, prior_range=list(prior_range) if prior_range else None,
            geometry_scope="segment_group_approximation",
            semantic_scope="segment_group",
            tolerance_source=tolerance_source,
            prior_source="provided" if prior_range else "not_supplied",
            num_images=len(records or []), num_geo_samples=0, num_sem_samples=len(sem_vals),
            details=["几何侧无有效连通率样本，汇总校验不适用"], per_image=per_image,
        )
    if not sem_vals:
        return BatchAggregateResult(
            applicable=False, failed=False,
            geo_connectivity=sum(geo_vals) / len(geo_vals), sem_connectivity=None, delta=None,
            tolerance=tolerance, prior_range=list(prior_range) if prior_range else None,
            geometry_scope="segment_group_approximation",
            semantic_scope="segment_group",
            tolerance_source=tolerance_source,
            prior_source="provided" if prior_range else "not_supplied",
            num_images=len(records or []), num_geo_samples=len(geo_vals), num_sem_samples=0,
            details=["语义侧未给出 segment_group 口径的连通率，汇总校验不适用"],
            per_image=per_image,
        )

    g_mean = sum(geo_vals) / len(geo_vals)
    s_mean = sum(sem_vals) / len(sem_vals)
    delta = abs(g_mean - s_mean)
    failed = delta > tolerance
    details.append(
        f"几何汇总连通率={g_mean:.3f}（{len(geo_vals)}幅），"
        f"语义汇总连通率={s_mean:.3f}（{len(sem_vals)}幅），差={delta:.3f}，容差={tolerance}"
    )
    if prior_range and len(prior_range) == 2:
        lo, hi = float(prior_range[0]), float(prior_range[1])
        if not (lo <= g_mean <= hi):
            failed = True
            details.append(f"几何汇总值 {g_mean:.3f} 超出地质先验区间 {lo}~{hi}")
    if failed:
        details.append("判定本批次统计结论校验失败，应冻结并回滚")

    return BatchAggregateResult(
        applicable=True, failed=failed,
        geo_connectivity=round(g_mean, 4), sem_connectivity=round(s_mean, 4),
        delta=round(delta, 4), tolerance=tolerance,
        prior_range=list(prior_range) if prior_range else None,
        geometry_scope="segment_group_approximation",
        semantic_scope="segment_group",
        tolerance_source=tolerance_source,
        prior_source="provided" if prior_range else "not_supplied",
        num_images=len(records or []), num_geo_samples=len(geo_vals), num_sem_samples=len(sem_vals),
        details=details, per_image=per_image,
    )
