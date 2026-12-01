"""场景识别模块（与裂隙检测正交，互不依赖）。"""

from src.scene.scene_classifier import (
    SceneClassifier,
    SceneResult,
    ClipSceneBackend,
    load_taxonomy,
    DEFAULT_TAXONOMY_PATH,
)

__all__ = [
    "SceneClassifier",
    "SceneResult",
    "ClipSceneBackend",
    "load_taxonomy",
    "DEFAULT_TAXONOMY_PATH",
]
