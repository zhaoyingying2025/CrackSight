"""
可信性评估编排器（S1 输出 -> S2 -> S3 -> S4 -> S5）。

对一次已有检测结果做事后评估，不触发检测、不改 DetectionEngine 主流程。
输入可以来自 /api/detect 的响应 JSON，也可以来自 DetectionOutcome。
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

from .config import TrustConfig, DEFAULT_CONFIG
from .mechanism_rules import validate_mechanism, collect_geometry_facts
from .fusion import fuse_trust
from .router import CostRouter, infer_cost_level, VersionChain
from .evidence import build_evidence_chain


@dataclass
class TrustEvaluation:
    """一次可信性评估的完整结果。"""

    record_id: str
    image_md5: str
    c1: float
    c1_method: str
    deviation: Dict[str, Any]
    trust: Dict[str, Any]
    cost_level: str
    route: Dict[str, Any]
    evidence_chain: Dict[str, Any]
    config_digest: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TrustEvaluator:
    def __init__(self, config: TrustConfig = None):
        self.cfg = config or DEFAULT_CONFIG
        self.version_chain = VersionChain()

    @staticmethod
    def _aggregate_c1(detections: List[Dict[str, Any]]) -> tuple:
        """检测置信度 c1：取所有检测框置信度的均值（保守）。"""
        confs = [float(d.get("confidence", 0.0) or 0.0) for d in (detections or [])]
        if not confs:
            return 0.0, "无检测框，c1=0"
        return sum(confs) / len(confs), f"均值({len(confs)}个检测框)"

    def evaluate(
        self,
        *,
        detections: List[Dict[str, Any]],
        semantic_reports: Optional[List[Any]] = None,
        scene: Optional[Dict[str, Any]] = None,
        classification: Optional[Dict[str, Any]] = None,
        image_md5: str = "",
        image_path: str = "",
        record_id: str = "",
        batch_stat_failed: bool = False,
        evidence_complete: bool = True,
        save_version: bool = True,
        scale_mm_per_px: Optional[float] = None,
    ) -> TrustEvaluation:
        # S2 机理校验
        d = validate_mechanism(
            detections, semantic_reports, scene,
            scale_mm_per_px=scale_mm_per_px,
            config=self.cfg.mechanism,
        )

        # c1 / c2
        c1, c1_method = self._aggregate_c1(detections)
        c2 = None
        for rep in semantic_reports or []:
            rd = rep if isinstance(rep, dict) else getattr(rep, "__dict__", {})
            cv = rd.get("semantic_confidence")
            if isinstance(cv, (int, float)):
                c2 = float(cv)
                break

        # S3 融合评分
        trust = fuse_trust(c1, c2, d, semantic_reports, config=self.cfg.fusion)

        # S4 代价分级与四态路由
        cost = infer_cost_level(
            severity_category=(classification or {}).get("category", ""),
            semantic_reports=semantic_reports,
            deviation=d,
        )
        router = CostRouter(self.cfg.router)
        route = router.route(
            trust, d, cost, semantic_reports=semantic_reports,
            batch_stat_failed=batch_stat_failed,
            evidence_complete=evidence_complete,
        )

        # S5 证据链
        rid = record_id or uuid.uuid4().hex[:12]
        chain = build_evidence_chain(
            record_id=rid, image_md5=image_md5, image_path=image_path,
            detections=detections, semantic_reports=semantic_reports,
            trust=trust, deviation=d, route=route,
        )

        # 版本链（回滚用）
        if save_version:
            self.version_chain.commit(
                payload={"detections": detections, "trust": trust.to_dict(), "route": route.to_dict()},
                batch_id=rid, disposition=route.disposition.value,
            )
            if route.disposition.value == "冻结回滚":
                rollback = self.version_chain.rollback_target()
                if rollback:
                    route.rollback_to = rollback
                    route.reason += f"；回滚至版本 {rollback[:12]}"
                    chain.route = route.to_dict()
                    chain.finalize()

        import json
        cfg_digest = hashlib.sha256(
            json.dumps(asdict(self.cfg), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        ).hexdigest()[:16]

        return TrustEvaluation(
            record_id=rid,
            image_md5=image_md5,
            c1=round(c1, 4),
            c1_method=c1_method,
            deviation=d.to_dict(),
            trust=trust.to_dict(),
            cost_level=cost.value,
            route=route.to_dict(),
            evidence_chain=chain.to_dict(),
            config_digest=cfg_digest,
        )


def evaluate_detection(**kwargs) -> TrustEvaluation:
    return TrustEvaluator().evaluate(**kwargs)
