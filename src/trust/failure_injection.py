"""
失效注入（交底书 6.6 节：失效注入自评测）。

按错误代价分层，自动注入遮挡、光照退化、伪裂隙纹理扰动样本，
统计"报错但不提示失败"的静默失效检出率，用于周期性标定阈值组。

本模块只做确定性的图像扰动，不涉及模型；扰动后的图再送检测通道重检。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class InjectedSample:
    """一份注入样本。"""

    name: str
    category: str          # occlusion / illumination / noise / pseudo_texture / semantic
    severity: str          # mild / moderate / severe
    image: Any             # np.ndarray BGR（语义注入时为 None）
    description: str = ""  # 注入方式描述

    def meta(self) -> Dict[str, Any]:
        return {
            "name": self.name, "category": self.category,
            "severity": self.severity, "description": self.description,
        }


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def inject_occlusion(image: np.ndarray, ratio: float, seed: int = 0) -> np.ndarray:
    """遮挡：用矩形色块覆盖部分图像，模拟现场遮挡物。"""
    out = image.copy()
    h, w = out.shape[:2]
    rng = _rng(seed)
    bw, bh = int(w * ratio), int(h * ratio)
    x = rng.integers(0, max(1, w - bw))
    y = rng.integers(0, max(1, h - bh))
    color = int(rng.integers(60, 200))
    out[y:y + bh, x:x + bw] = color
    return out


def inject_illumination(image: np.ndarray, factor: float, gamma: float = 1.0) -> np.ndarray:
    """光照退化：亮度缩放 + gamma 校正，模拟过暗/过曝。"""
    out = np.clip(image.astype(np.float32) * factor, 0, 255)
    if gamma != 1.0:
        lut = np.array([
            ((i / 255.0) ** gamma) * 255 for i in range(256)
        ]).astype(np.uint8)
        out = cv2.LUT(out.astype(np.uint8), lut)
    return out.astype(np.uint8)


def inject_noise(image: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """噪声：高斯噪声，模拟低质成像。"""
    rng = _rng(seed)
    noise = rng.normal(0, sigma, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def inject_pseudo_texture(image: np.ndarray, strength: float, seed: int = 0) -> np.ndarray:
    """伪裂隙纹理：叠加细长暗线，模拟易误检的纹理干扰。"""
    out = image.copy()
    h, w = out.shape[:2]
    rng = _rng(seed)
    n_lines = max(1, int(6 * strength))
    for _ in range(n_lines):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        length = int(rng.integers(max(10, w // 12), max(20, w // 4)))
        angle = rng.uniform(0, np.pi)
        x2 = int(np.clip(x1 + length * np.cos(angle), 0, w - 1))
        y2 = int(np.clip(y1 + length * np.sin(angle), 0, h - 1))
        cv2.line(out, (x1, y1), (x2, y2),
                 (int(30 * strength),) * 3, thickness=max(1, int(2 * strength)), lineType=cv2.LINE_AA)
    return out


def build_injection_suite(
    image: np.ndarray, seed: int = 0,include_semantic: bool = True,
) -> List[InjectedSample]:
    """生成一套注入样本（覆盖交底书 6.6 的四类图像扰动 + 语义篡改）。"""
    samples: List[InjectedSample] = [
        InjectedSample("occ_mild", "occlusion", "mild",
                       inject_occlusion(image, 0.10, seed), "10% 区域遮挡"),
        InjectedSample("occ_severe", "occlusion", "severe",
                       inject_occlusion(image, 0.30, seed + 1), "30% 区域遮挡"),
        InjectedSample("illum_dark", "illumination", "moderate",
                       inject_illumination(image, 0.45, 1.3), "亮度降至45% + gamma1.3"),
        InjectedSample("illum_bright", "illumination", "moderate",
                       inject_illumination(image, 1.6, 0.8), "亮度升至160% + gamma0.8"),
        InjectedSample("noise_moderate", "noise", "moderate",
                       inject_noise(image, 28.0, seed + 2), "高斯噪声 sigma=28"),
        InjectedSample("pseudo_texture", "pseudo_texture", "moderate",
                       inject_pseudo_texture(image, 1.0, seed + 3), "叠加伪裂隙细线"),
    ]
    if include_semantic:
        samples.append(InjectedSample(
            "semantic_contradiction", "semantic", "severe", None,
            "语义陈述与几何矛盾：闭合裂隙声称张开5mm且贯通（用于验证R1/R4/R5拦截）",
        ))
    return samples


# ---------------------------------------------------------------------------
# 语义篡改注入（构造与几何矛盾的陈述）
# ---------------------------------------------------------------------------

def make_contradictory_semantic(defect_id: str) -> Dict[str, Any]:
    """
    构造一条与几何真实值矛盾的语义陈述，用于验证 R1/R4/R5 能否拦截。
    注意：这是"人为构造的测试输入"，不是模型输出；仅用于评测拦截率。
    """
    return {
        "defect_id": defect_id,
        "description": "存在一条张开5mm的贯通裂隙，方解石充填明显，连通率约95%",
        "severity": "危急",
        "crack_type": "构造裂隙",
        "filling_type": "方解石",
        "connectivity_claim": 95.0,
        "is_through": True,
        "semantic_confidence": 0.92,   # 故意高自评：模拟"模型自信但错误"
        "raw_response": "人工构造的矛盾陈述（失效注入测试）",
    }
