"""
S5 证据链绑定与审计存证模块（交底书 6.5 节）。

对最终输出的每一条事实性语句建立四元组证据链：
    （原图区域标识，检测框/掩膜 ID，c1/c2 置信度值，触发或通过校验的规则编号）

附加时间戳与内容哈希（SHA-256），形成防篡改存证；提供回放接口。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from hashlib import sha256
import json
from typing import Any, Dict, List, Optional

from .mechanism_rules import DeviationVector
from .fusion import TrustScore
from .router import RouteDecision

# 语句字段 -> 触发/通过的规则编号（交底书四元组第 4 分量）
_STATEMENT_RULE_MAP = {
    "description": ["R1", "R4"],
    "technical_basis": ["R1", "R2", "R3", "R4"],
    "risk_assessment": ["R1", "R3", "R5"],
    "handling_suggestion": ["R4", "R5"],
    "severity": ["R1", "R4"],
    "crack_type": ["R2", "R4"],
    "connectivity_claim": ["R5"],
}


@dataclass
class EvidenceTuple:
    """四元组证据链 + 时间戳 + 哈希。"""

    statement: str
    statement_field: str
    image_region_id: str                    # 原图区域标识：图像md5 + bbox
    detection_id: str                        # 检测框/掩膜 ID
    c1: float
    c2: Optional[float]
    rule_ids: List[str]
    timestamp: str
    content_hash: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceChain:
    """一次检测的证据链集合。"""

    record_id: str
    image_md5: str
    image_path: str
    tuples: List[EvidenceTuple] = field(default_factory=list)
    chain_hash: str = ""
    trust: Optional[Dict[str, Any]] = None
    route: Optional[Dict[str, Any]] = None
    deviation: Optional[Dict[str, Any]] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    reviews: List[Dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def _sha(payload: Any) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return sha256(canonical.encode("utf-8")).hexdigest()

    def _payload(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "image_md5": self.image_md5,
            "tuples": [t.content_hash for t in self.tuples],
            "trust": self.trust,
            "route": self.route,
            "reviews": self.reviews,
            "timestamp": self.timestamp,
        }

    def finalize(self) -> None:
        """计算每条语句哈希与整链哈希。"""
        for t in self.tuples:
            t.content_hash = self._sha({
                "statement": t.statement,
                "region": t.image_region_id,
                "det": t.detection_id,
                "c1": t.c1, "c2": t.c2,
                "rules": t.rule_ids,
                "timestamp": t.timestamp,
            })
        self.chain_hash = self._sha(self._payload())

    def add_review_action(
        self,
        statement_index: int,
        action: str,
        reviewer: str = "",
        new_statement: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        人工复核行为入链（交底书表5 / 3.2.6）。

        action: accept / modify / reject
        - accept: 接受原语句
        - modify: 用 new_statement 覆盖原语句，并保留修改前内容
        - reject: 拒绝原语句（语句保留但标记 rejected）
        行为记录与修改后的整链哈希一并写入，因此复核动作本身可审计。
        """
        if action not in ("accept", "modify", "reject"):
            raise ValueError(f"未知复核动作: {action}")
        if not (0 <= statement_index < len(self.tuples)):
            raise IndexError(f"语句索引越界: {statement_index}")
        t = self.tuples[statement_index]
        record: Dict[str, Any] = {
            "statement_index": statement_index,
            "action": action,
            "reviewer": reviewer,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "detection_id": t.detection_id,
            "before": t.statement,
            "before_hash": t.content_hash,
        }
        if action == "modify" and new_statement is not None:
            t.statement = str(new_statement)
            record["after"] = t.statement
        elif action == "modify":
            raise ValueError("modify 动作必须提供 new_statement")
        self.reviews.append(record)
        self.finalize()
        # 返回值附加校验信息，但不写入 reviews，保证落盘后整链哈希可复验
        result = dict(record)
        result["after_hash"] = t.content_hash
        result["chain_hash"] = self.chain_hash
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "image_md5": self.image_md5,
            "image_path": self.image_path,
            "chain_hash": self.chain_hash,
            "timestamp": self.timestamp,
            "trust": self.trust,
            "route": self.route,
            "deviation": self.deviation,
            "tuples": [t.to_dict() for t in self.tuples],
            "reviews": self.reviews,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceChain":
        chain = cls(
            record_id=data.get("record_id", ""),
            image_md5=data.get("image_md5", ""),
            image_path=data.get("image_path", ""),
            chain_hash=data.get("chain_hash", ""),
            trust=data.get("trust"),
            route=data.get("route"),
            deviation=data.get("deviation"),
            timestamp=data.get("timestamp", ""),
            reviews=list(data.get("reviews") or []),
        )
        for t in data.get("tuples", []):
            chain.tuples.append(EvidenceTuple(**t))
        return chain

    def replay(self, statement_index: int) -> Dict[str, Any]:
        """回放接口：按语句索引展开定位到图像证据（交底书 6.5）。"""
        if statement_index < 0 or statement_index >= len(self.tuples):
            raise IndexError(f"语句索引越界: {statement_index}")
        t = self.tuples[statement_index]
        return {
            "statement": t.statement,
            "image_region": t.image_region_id,
            "detection_id": t.detection_id,
            "confidence": {"c1": t.c1, "c2": t.c2},
            "rules": t.rule_ids,
            "hash": t.content_hash,
            "verified": self.verify_tuple(t),
            "image_path": t.extra.get("image_path", self.image_path),
            "bbox": t.extra.get("bbox"),
        }

    def verify_tuple(self, t: EvidenceTuple) -> bool:
        expected = self._sha({
            "statement": t.statement,
            "region": t.image_region_id,
            "det": t.detection_id,
            "c1": t.c1, "c2": t.c2,
            "rules": t.rule_ids,
            "timestamp": t.timestamp,
        })
        return expected == t.content_hash

    def verify_integrity(self) -> Dict[str, Any]:
        """整链完整性校验：防篡改。"""
        problems: List[str] = []
        for i, t in enumerate(self.tuples):
            if not self.verify_tuple(t):
                problems.append(f"语句{i}内容哈希不匹配")
        expected_chain = self._sha(self._payload())
        if expected_chain != self.chain_hash:
            problems.append("整链哈希不匹配")
        return {"ok": len(problems) == 0, "problems": problems, "num_tuples": len(self.tuples)}


def _region_id(image_md5: str, bbox: List[float]) -> str:
    coords = ",".join(f"{float(x):.1f}" for x in bbox)
    return f"{image_md5[:12]}@{coords}"


def build_evidence_chain(
    *,
    record_id: str,
    image_md5: str,
    image_path: str,
    detections: List[Dict[str, Any]],
    semantic_reports: Optional[List[Any]],
    trust: TrustScore,
    deviation: DeviationVector,
    route: RouteDecision,
) -> EvidenceChain:
    """从一次检测的结构化输出构造语句级证据链。"""
    chain = EvidenceChain(
        record_id=record_id, image_md5=image_md5, image_path=image_path,
        trust=trust.to_dict(), route=route.to_dict(), deviation=deviation.to_dict(),
    )

    # det id -> bbox / c1
    det_map: Dict[str, Dict[str, Any]] = {}
    for det in detections or []:
        det_map[str(det.get("id"))] = {
            "bbox": [det.get(k, 0.0) for k in ("x1", "y1", "x2", "y2")],
            "confidence": float(det.get("confidence", 0.0) or 0.0),
        }

    for rep in semantic_reports or []:
        d = rep if isinstance(rep, dict) else getattr(rep, "__dict__", {})
        det_id = d.get("defect_id")
        info = det_map.get(str(det_id), {})
        bbox = info.get("bbox", [0.0, 0.0, 0.0, 0.0])
        c1 = info.get("confidence", 0.0)
        c2 = d.get("semantic_confidence")
        c2 = float(c2) if isinstance(c2, (int, float)) else None
        region = _region_id(image_md5, bbox)

        for field_name in ("description", "technical_basis", "risk_assessment",
                           "handling_suggestion", "severity", "crack_type",
                           "connectivity_claim"):
            value = d.get(field_name)
            if isinstance(value, list):
                value = "；".join(str(x) for x in value)
            if not value:
                continue
            statement = str(value)
            rules = _STATEMENT_RULE_MAP.get(field_name, ["R1"])
            chain.tuples.append(EvidenceTuple(
                statement=statement,
                statement_field=field_name,
                image_region_id=region,
                detection_id=str(det_id),
                c1=round(float(c1), 4),
                c2=round(c2, 4) if c2 is not None else None,
                rule_ids=list(rules),
                timestamp=datetime.now().isoformat(timespec="seconds"),
                content_hash="",
                extra={"bbox": bbox, "image_path": image_path},
            ))

    chain.finalize()
    return chain


def verify_chain_integrity(chain: EvidenceChain) -> Dict[str, Any]:
    return chain.verify_integrity()
