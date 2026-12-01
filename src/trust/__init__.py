"""
可信性保障模块（专利技术交底书 S2-S5 的工程实现）。

- mechanism_rules: S2 机理校验规则库 R1-R5 -> 偏差向量 d
- fusion:          S3 可信性融合评分 T（加权映射 + 规则映射）
- router:          S4 错误代价分级 L1/L2/L3 + 四态处置路由 + 版本回滚
- evidence:        S5 语句级四元组证据链 + SHA-256 防篡改 + 回放 + 复核行为入链
- batch_aggregate: 批量统计结论汇总校验（失败触发冻结回滚）
- store:           可信性记录落盘与复核动作存证
- semantic_c2:     VLM 语义自评置信度 c2 采集（提示词诱导 / 多次采样一致性）
- evaluator:       编排上述模块，对一次检测结果做事后可信性评估
- failure_injection: 失效注入（遮挡/光照/噪声/伪裂隙纹理）

设计约束：本模块只读检测通道的结构化输出（detections / scene / classification），
不修改、不干扰现有 DetectionEngine 主流程；可独立单元测试。
"""

from .mechanism_rules import (
    DeviationVector, MechanismValidator, validate_mechanism,
    R1Result, R2Result, R3Result, R4Result, R5Result,
)
from .fusion import FusionConfig, TrustScore, fuse_trust, TrustFusion
from .router import (
    CostLevel, Disposition, RouteDecision, CostRouter, route_detection,
    VersionChain, VersionRecord,
)
from .evidence import (
    EvidenceTuple, EvidenceChain, build_evidence_chain, verify_chain_integrity,
)
from .evaluator import TrustEvaluator, TrustEvaluation, evaluate_detection
from .batch_aggregate import BatchAggregateResult, check_batch_connectivity
from .store import EvidenceStore

__all__ = [
    "DeviationVector", "MechanismValidator", "validate_mechanism",
    "R1Result", "R2Result", "R3Result", "R4Result", "R5Result",
    "FusionConfig", "TrustScore", "fuse_trust", "TrustFusion",
    "CostLevel", "Disposition", "RouteDecision", "CostRouter", "route_detection",
    "VersionChain", "VersionRecord",
    "EvidenceTuple", "EvidenceChain", "build_evidence_chain", "verify_chain_integrity",
    "TrustEvaluator", "TrustEvaluation", "evaluate_detection",
    "BatchAggregateResult", "check_batch_connectivity", "EvidenceStore",
]
