"""
S2-S5 阈值与规则配置。

所有阈值集中在此，便于：
1. 代理人核对交底书里的规则数值与代码一致；
2. 用验证集标定后替换（见交底书 6.3/6.4 的"阈值标定方法"）。

阈值来源说明：
- 几何/尺度类阈值来自项目现有代码（classify_detection / scene_taxonomy.yaml）；
- 语义类阈值（c2 自评分、充填逻辑）为本发明首次提出，取工程保守值，
  运行失效注入评测后可按数据统计再标定。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class MechanismConfig:
    """S2 机理校验 R1-R5 的阈值。"""

    # R1 语义-几何一致性（按交底书 V3 简化：数量 + 张开度 + 语义归属）
    r1_count_tolerance: int = 1          # 语义陈述条数与检测段数允许差
    r1_width_rel_tol: float = 0.5        # 张开度陈述相对误差容限（50%）
    r1_width_abs_tol_mm: float = 0.2     # 张开度陈述绝对误差容限（mm）
    # 语义陈述必须归属到一个真实存在的检测框；归属错误计 1 次冲突。
    # 贯通性不在 R1 做数值判定，统一交由 R5 按连通率口径复核。
    r1_require_valid_defect_id: bool = True
    r1_critical_keywords: Tuple[str, ...] = ("贯通", "贯穿", "连通", "张开", "充填", "条", "处")

    # R2 产状统计一致性（角度 0-180 等价，用倍角圆均值）
    r2_cluster_tolerance_deg: float = 15.0   # 优势产状组角度容差
    r2_max_outlier_ratio: float = 0.30       # 落入先验容差外比例超限阈值
    r2_min_cracks: int = 3                   # 少于该段数不做产状统计（返回"不适用"）
    # 地质先验（可选）。为空时退化为"单图自洽模式"：以本图优势产状组为参照。
    # 真实工区应由地质人员提供后注入，禁止编造。
    r2_geology_prior_angles: Tuple[float, ...] = ()
    # R2 尺度校验：标定系数落在场景先验区间外时，向 n2 计入惩罚项。
    # 场景先验来自 scene_taxonomy.yaml 的 scale_prior，由 SceneClassifier 输出。
    r2_scale_enabled: bool = True
    r2_scale_penalty: float = 1.0

    # R3 迹长分布合理性（KS 拟合优度）
    r3_min_samples: int = 5              # 少于该样本数不做分布拟合
    r3_ks_stat_threshold: float = 0.45   # KS D 统计量超限阈值（保守值）
    r3_alpha: float = 0.05               # KS 检验显著性水平

    # R4 张开度-充填逻辑（岩石力学常识：闭合裂隙不应陈述为宽张充填）
    r4_closed_width_mm: float = 0.1      # 闭合裂隙张开度上限
    r4_open_width_mm: float = 1.0        # 明显张开下限
    r4_filling_keywords: Tuple[str, ...] = ("方解石", "石英", "充填", "填充", "矿物充填")
    r4_closed_fill_words: Tuple[str, ...] = ("闭合", "紧闭", "闭合裂隙")

    # R5 连通率复核
    r5_connectivity_tol: float = 0.25    # 几何连通率与语义陈述差的容限（0-1）


@dataclass
class FusionConfig:
    """S3 可信性融合评分配置（与交底书式(2)(3) 一致）。

        T = w1*c1 + w2*c2 + w3*[1 - g(d)]
        g(d) = s / (1 + s)
        s = λ1*n1 + λ2*n2 + λ3*n3 + λ4*n4 + λΔ*|Δ|

    约束 w1+w2+w3=1，保证 T 落在 [0,1]。
    c2 缺失时把 w2 按比例并入其余两项（见 fusion.py），路由器同时上调阈值。
    """

    w1_detection: float = 0.35
    w2_semantic: float = 0.25
    w3_consistency: float = 0.40
    # 与式(3) 对应的惩罚系数
    lambda_r1: float = 0.60
    lambda_r2: float = 0.30
    lambda_r3: float = 0.20
    lambda_r4: float = 0.40
    lambda_delta: float = 0.50

    # c2 缺失时的退化开关
    degrade_without_c2: bool = True

    def __post_init__(self) -> None:
        total = self.w1_detection + self.w2_semantic + self.w3_consistency
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"S3 权重之和必须为 1，当前为 {total}")

    # 规则映射 B 的辅助阈值（保留给 router 的规则分支）
    rule_l3_conflict_keywords: Tuple[str, ...] = ("贯通", "贯穿", "断层", "贯通性")
    rule_min_trust_auto: float = 0.80     # 自动通过的 T 下限（L1 基准）
    rule_min_trust_degraded: float = 0.55 # 降级输出的 T 下限（L1 基准）


@dataclass
class RouterConfig:
    """S4 代价分级路由阈值。T_high(L)/T_low(L) 按 L3>L2>L1 从严到宽。"""

    # 【2026-11-19 扩样标定】在原 6 幅真实样本（24 条记录）基础上，追加 Crack500
    # 验证集中的检出样本，去重后共 98 条记录（干净 49 / 冲突 41）：
    #   L1 干净 26 条 vs 冲突 28 条，分布重叠；
    #   L2 干净 7 条 vs 冲突 8 条，几近可分；
    #   L3 干净 16 条 vs 冲突 13 条，分布重叠。
    # 重叠时 T_low 取干净组 10% 分位、T_high 取干净组 30% 分位，保留自动通过通道，
    # 再施加代价等级间的单调约束。由 scripts/calibrate_trust_thresholds.py 生成，
    # 报告见 patent_evidence/04_calibration/。样本量仍小，正式应用须扩样复核。
    t_high: Dict[str, float] = field(default_factory=lambda: {
        "L1": 0.6846, "L2": 0.8157, "L3": 0.8357,
    })
    t_low: Dict[str, float] = field(default_factory=lambda: {
        "L1": 0.67, "L2": 0.732, "L3": 0.752,
    })
    # 交底书表5：L3 级结论不允许自动通过
    l3_allow_auto_pass: bool = False
    # 交底书 3.3(1)：语义通道缺失时按预设幅度收紧（上调）阈值
    no_c2_threshold_shift: float = 0.04
    # L3 相关输出即使 T 高，也要求证据链完整才允许自动通过
    l3_requires_complete_evidence: bool = True
    # 冻结回滚：批量统计结论校验失败时触发
    freeze_on_batch_stat_failure: bool = True


@dataclass
class TrustConfig:
    """总配置。"""

    mechanism: MechanismConfig = field(default_factory=MechanismConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    # 证据链哈希算法（交底书 6.5：SHA-256）
    hash_algorithm: str = "sha256"


DEFAULT_CONFIG = TrustConfig()
