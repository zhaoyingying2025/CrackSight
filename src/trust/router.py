"""
S4 代价分级路由模块（交底书 6.4 节）。

核心创新点一：错误代价分级 L1/L2/L3。
核心创新点二：四态处置路由（自动通过/降级输出/人工复核/冻结回滚）。

路由规则（严格按交底书 6.4）：
1. 自动通过：T >= T_high(L) 且 d == 0
2. 降级输出：T 介于中间阈值，结论保留但附加低置信标记
3. 人工复核：T < T_low(L) 或存在 L3 相关机理冲突
4. 冻结回滚：批量统计结论校验失败 -> 冻结本批次，回滚至最近可信版本

版本链：batch_id + version_no + parent_version + checksum（交底书 6.4）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from hashlib import sha256
import json
from typing import Any, Dict, List, Optional

from .config import RouterConfig, DEFAULT_CONFIG
from .fusion import TrustScore
from .mechanism_rules import DeviationVector


class CostLevel(str, Enum):
    L1 = "L1"   # 一般：描述性措辞偏差
    L2 = "L2"   # 重大：迹长/张开度显著偏差、充填类型误判
    L3 = "L3"   # 不可容忍：贯通性误判、断层漏检


class Disposition(str, Enum):
    AUTO_PASS = "自动通过"       # 511
    DEGRADED = "降级输出"        # 512
    HUMAN_REVIEW = "人工复核"    # 513
    FREEZE_ROLLBACK = "冻结回滚"  # 514


@dataclass
class RouteDecision:
    disposition: Disposition
    cost_level: CostLevel
    T: float
    reason: str
    triggers: List[str] = field(default_factory=list)
    evidence_required: bool = False
    batch_failed: bool = False
    rollback_to: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["disposition"] = self.disposition.value
        d["cost_level"] = self.cost_level.value
        return d


def infer_cost_level(
    *,
    severity_category: str = "",
    semantic_reports: Optional[List[Any]] = None,
    deviation: Optional[DeviationVector] = None,
) -> CostLevel:
    """
    依据交底书 6.4 的错误类型定义判定代价等级。
    L3：贯通性误判、断层漏检；L2：迹长/张开度显著偏差、充填类型误判；L1：其余。
    """
    # 贯通性相关：R1 冲突涉及贯通、或语义声明贯通且 R5 偏差大、或类别危急
    text = " ".join(
        str(getattr(r, "description", "") or "") + " " + str(getattr(r, "technical_basis", "") or "")
        for r in (semantic_reports or [])
    )
    through_words = ("贯通", "贯穿", "断层", "连通")
    if any(w in text for w in through_words):
        if deviation and (deviation.n1 > 0 or deviation.delta > 0.25 or deviation.n4 > 0):
            return CostLevel.L3
        if "断层" in text or "贯通" in text:
            return CostLevel.L3
    if severity_category in ("危急", "严重"):
        return CostLevel.L3 if severity_category == "危急" else CostLevel.L2
    # L2：迹长/张开度显著偏差或充填逻辑冲突
    if deviation and (deviation.n4 > 0 or deviation.n3 > 0 or deviation.n2 > 0):
        return CostLevel.L2
    return CostLevel.L1


class CostRouter:
    def __init__(self, config: RouterConfig = None):
        self.cfg = config or DEFAULT_CONFIG.router

    def route(
        self,
        T: TrustScore,
        deviation: DeviationVector,
        cost_level: CostLevel,
        semantic_reports: Optional[List[Any]] = None,
        batch_stat_failed: bool = False,
        evidence_complete: bool = True,
    ) -> RouteDecision:
        triggers: List[str] = []
        shift = self.cfg.no_c2_threshold_shift if not T.c2_available else 0.0
        t_high = self.cfg.t_high.get(cost_level.value, 0.9) + shift
        t_low = self.cfg.t_low.get(cost_level.value, 0.7) + shift
        d_is_zero = (deviation.n1 == 0 and deviation.n2 == 0 and deviation.n3 == 0
                     and deviation.n4 == 0 and deviation.delta == 0.0)
        if shift:
            triggers.append(f"语义通道缺失，阈值上调 {shift:.2f}")

        # 冻结回滚：批量统计结论校验失败（最高优先级）
        if batch_stat_failed and self.cfg.freeze_on_batch_stat_failure:
            triggers.append("批量统计结论校验失败，冻结本批次")
            return RouteDecision(
                disposition=Disposition.FREEZE_ROLLBACK, cost_level=cost_level,
                T=T.T, reason="批量统计结论校验失败", triggers=triggers,
                evidence_required=True, batch_failed=True,
            )

        # 人工复核：T < T_low(L)，或 L3 且 d≠0（交底书表5）
        review_triggers: List[str] = []
        if T.T < t_low:
            review_triggers.append(f"T={T.T:.3f} < T_low({cost_level.value})={t_low:.3f}")
        if cost_level == CostLevel.L3 and not d_is_zero:
            review_triggers.append("L3 结论存在非零机理偏差")
        if review_triggers:
            return RouteDecision(
                disposition=Disposition.HUMAN_REVIEW, cost_level=cost_level,
                T=T.T, reason="；".join(review_triggers),
                triggers=triggers + review_triggers, evidence_required=True,
            )

        # L3 要求证据链完整（即使 T 达阈值也不允许自动通过）
        if cost_level == CostLevel.L3 and self.cfg.l3_requires_complete_evidence and not evidence_complete:
            return RouteDecision(
                disposition=Disposition.HUMAN_REVIEW, cost_level=cost_level,
                T=T.T, reason="L3输出证据链不完整，不允许自动通过",
                triggers=["L3证据链不完整"], evidence_required=True,
            )

        # 自动通过：T >= T_high、d == 0 且 L != L3（交底书表5）
        if (T.T >= t_high and d_is_zero
                and (cost_level != CostLevel.L3 or self.cfg.l3_allow_auto_pass)):
            return RouteDecision(
                disposition=Disposition.AUTO_PASS, cost_level=cost_level,
                T=T.T, reason=f"T={T.T:.3f} ≥ T_high({cost_level.value})={t_high:.3f} 且 d=0",
                triggers=triggers + ["满足自动通过条件"],
            )

        # 降级输出：中间地带；L3 在 T/证据均达标时也只允许降级
        if cost_level == CostLevel.L3:
            triggers.append("L3 结论不允许自动通过，降级输出")
        return RouteDecision(
            disposition=Disposition.DEGRADED, cost_level=cost_level,
            T=T.T,
            reason=(f"T={T.T:.3f} 介于 T_low={t_low:.3f} 与 T_high={t_high:.3f} 之间"
                    + ("，或 L3 不允许自动通过" if cost_level == CostLevel.L3 else "")),
            triggers=triggers + ["结论保留但附加低置信标记"],
        )


# ---------------------------------------------------------------------------
# 版本链与回滚（交底书 6.4 末段）
# ---------------------------------------------------------------------------

@dataclass
class VersionRecord:
    batch_id: str
    version_no: int
    parent_version: Optional[str]
    checksum: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    disposition: str = ""
    note: str = ""


class VersionChain:
    """
    版本链：batch_id + version_no + parent_version + checksum。
    回滚触发时返回最近一个通过校验的版本。
    """

    def __init__(self) -> None:
        self.records: List[VersionRecord] = []

    @staticmethod
    def _checksum(payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return sha256(canonical.encode("utf-8")).hexdigest()

    def commit(
        self, payload: Dict[str, Any], batch_id: str,
        disposition: str = "", note: str = "",
    ) -> VersionRecord:
        parent = self.records[-1].checksum if self.records else None
        rec = VersionRecord(
            batch_id=batch_id,
            version_no=len(self.records) + 1,
            parent_version=parent,
            checksum=self._checksum(payload),
            disposition=disposition,
            note=note,
        )
        self.records.append(rec)
        return rec

    def last_trusted(self) -> Optional[VersionRecord]:
        for rec in reversed(self.records):
            if rec.disposition in (Disposition.AUTO_PASS.value, Disposition.DEGRADED.value):
                return rec
        return None

    def rollback_target(self) -> Optional[str]:
        rec = self.last_trusted()
        return rec.checksum if rec else None

    def verify_integrity(self) -> List[str]:
        """校验版本链的父版本指针与校验和连续性。"""
        problems: List[str] = []
        for i, rec in enumerate(self.records):
            if i > 0 and rec.parent_version != self.records[i - 1].checksum:
                problems.append(f"版本{rec.version_no}父指针不连续")
        return problems

    def to_dicts(self) -> List[Dict[str, Any]]:
        return [asdict(r) for r in self.records]


def route_detection(
    trust: TrustScore,
    deviation: DeviationVector,
    cost_level: CostLevel,
    **kwargs,
) -> RouteDecision:
    return CostRouter().route(trust, deviation, cost_level, **kwargs)
