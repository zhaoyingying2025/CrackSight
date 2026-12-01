"""
S3 可信性融合评分模块（交底书 3.2.4 节，式(2)(3)）。

将 c1（检测置信度）、c2（语义自评置信度）与偏差向量 d 融合为可信性评分 T：

    T = w1*c1 + w2*c2 + w3*[1 - g(d)]
    g(d) = s / (1 + s)
    s = λ1*n1 + λ2*n2 + λ3*n3 + λ4*n4 + λΔ*|Δ|

c2 缺失（语义通道降级运行）时，把 w2 按比例并入 c1 与一致性项，
保证 T 仍在 [0,1]；路由器同时按配置上调阈值（见 router.py）。

规则映射 B（直接把 (c1, c2, d) 映射到处置等级）在 router.py 中实现。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

from .config import FusionConfig, DEFAULT_CONFIG
from .mechanism_rules import DeviationVector


@dataclass
class TrustScore:
    """可信性评分结果。"""

    T: float
    c1: float
    c2: Optional[float]
    g_d: float
    s: float
    method: str
    c2_available: bool
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TrustFusion:
    def __init__(self, config: FusionConfig = None):
        self.cfg = config or DEFAULT_CONFIG.fusion

    def compute(
        self,
        c1: float,
        c2: Optional[float],
        d: DeviationVector,
        semantic_reports: Optional[List[Any]] = None,
    ) -> TrustScore:
        cfg = self.cfg
        c1 = float(max(0.0, min(1.0, c1)))

        # 式(3)：加权冲突总量 s 与偏差函数 g(d)
        contributions = {
            "R1": cfg.lambda_r1 * float(d.n1),
            "R2": cfg.lambda_r2 * float(d.n2),
            "R3": cfg.lambda_r3 * float(d.n3),
            "R4": cfg.lambda_r4 * float(d.n4),
            "R5": cfg.lambda_delta * abs(float(d.delta)),
        }
        s = float(sum(contributions.values()))
        g_d = s / (1.0 + s) if s > 0 else 0.0

        c2_available = isinstance(c2, (int, float))
        if c2_available:
            c2v = float(max(0.0, min(1.0, c2)))
            T = (cfg.w1_detection * c1
                 + cfg.w2_semantic * c2v
                 + cfg.w3_consistency * (1.0 - g_d))
            formula = "T = w1*c1 + w2*c2 + w3*[1 - g(d)]"
        else:
            # 语义通道缺失：w2 按 w1:w3 的比例并入其余两项
            if cfg.degrade_without_c2:
                rest = cfg.w1_detection + cfg.w3_consistency
                k1 = cfg.w1_detection / rest
                k3 = cfg.w3_consistency / rest
                # k1 + k3 = 1，故等价于把 w2 按原比例摊回
                T = (cfg.w1_detection + cfg.w2_semantic * k1) * c1 \
                    + (cfg.w3_consistency + cfg.w2_semantic * k3) * (1.0 - g_d)
                formula = ("T = (w1 + w2*k1)*c1 + (w3 + w2*k3)*[1 - g(d)]"
                           "  [c2缺失退化，k1=w1/(w1+w3), k3=w3/(w1+w3)]")
            else:
                T = (cfg.w1_detection * c1
                     + cfg.w3_consistency * (1.0 - g_d))
                formula = "T = w1*c1 + w3*[1 - g(d)]  [c2缺失]"

        T = float(max(0.0, min(1.0, T)))
        return TrustScore(
            T=round(T, 4),
            c1=round(c1, 4),
            c2=round(c2v, 4) if c2_available else None,
            g_d=round(g_d, 4),
            s=round(s, 4),
            method="weighted_A",
            c2_available=c2_available,
            details={
                "deviation_vector": list(d.as_tuple()),
                "conflict_contributions": {k: round(v, 4) for k, v in contributions.items()},
                "weights": {
                    "w1_detection": cfg.w1_detection,
                    "w2_semantic": cfg.w2_semantic,
                    "w3_consistency": cfg.w3_consistency,
                },
                "lambdas": {
                    "lambda_r1": cfg.lambda_r1,
                    "lambda_r2": cfg.lambda_r2,
                    "lambda_r3": cfg.lambda_r3,
                    "lambda_r4": cfg.lambda_r4,
                    "lambda_delta": cfg.lambda_delta,
                },
                "formula": formula,
            },
        )


def fuse_trust(
    c1: float,
    c2: Optional[float],
    d: DeviationVector,
    semantic_reports: Optional[List[Any]] = None,
    config: FusionConfig = None,
) -> TrustScore:
    return TrustFusion(config).compute(c1, c2, d, semantic_reports)
