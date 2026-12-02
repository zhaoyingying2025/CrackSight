"""
Serving pipeline for crack detection.

One place that turns an image into: YOLO detections -> per-crack masks ->
cross-crack separation -> geometric measurement -> severity classification ->
(optional) VLM scene recognition and report generation.

Both ``/api/detect`` and ``/api/redetect`` use this engine, so the two routes
cannot drift apart, and the CPU-heavy parts take the fast path:

* ``separator.separate(mask, compute_features=False)`` -- the geometric feature
  pass inside the separator is skipped because this engine measures cracks with
  the measurement engine right afterwards (it used to be computed twice).
* ``batch_measure_advanced`` -- only the advanced method is computed, which is
  the one the API reports.

The engine is Flask-agnostic and holds no request state, so it can be unit
tested and benchmarked directly (see benchmarks/bench_pipeline.py).
"""

from __future__ import annotations

import os
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import md5
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from src.audit.report_generator import build_markdown_report, build_summary_markdown_report, prepare_vlm_reports
from src.measurement.crack_measurement import batch_measure_advanced


_SEVERITY_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "severity_standards.yaml"

# 配置文件缺失时的兜底阈值，与本项目历史行为完全一致，保证检测链路不中断。
_BUILTIN_SEVERITY_PROFILE: Dict[str, Any] = {
    "name": "builtin",
    "label": "项目自定快速筛查阈值",
    "basis": "项目自定（非规范值）",
    "width_mm": {"mid": 1.0, "severe": 2.0, "critical": 5.0},
    "segments": {"mid": 3, "severe": 6, "critical": 10},
    "avg_length_mm": {"mid": 20.0, "severe": 50.0},
}


@lru_cache(maxsize=1)
def active_severity_profile() -> Dict[str, Any]:
    """
    读取 ``configs/severity_standards.yaml`` 中启用的分级阈值 profile。

    环境变量：
        CRACKSIGHT_SEVERITY_CONFIG   配置文件路径
        CRACKSIGHT_SEVERITY_PROFILE  要启用的 profile 名称

    每条阈值都在配置里标注了规范出处；没有规范依据的阈值会被明确标为
    "项目自定（非规范值）"，避免在报告里给出无法追溯的分级理由。
    """
    path = Path(os.environ.get("CRACKSIGHT_SEVERITY_CONFIG", str(_SEVERITY_CONFIG_PATH)))
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError):
        return dict(_BUILTIN_SEVERITY_PROFILE)

    name = os.environ.get("CRACKSIGHT_SEVERITY_PROFILE") or data.get("default_profile")
    profile = (data.get("profiles") or {}).get(name)
    if not isinstance(profile, dict):
        return dict(_BUILTIN_SEVERITY_PROFILE)
    return {**profile, "name": name}


def _threshold(profile: Dict[str, Any], section: str, key: str) -> float:
    """取阈值；null 表示该规则不启用，返回 +inf 使其永不触发。"""
    value = (profile.get(section) or {}).get(key)
    return float("inf") if value is None else float(value)


def classify_detection(
    detections: List[Dict[str, Any]],
    total_separated: int,
    profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Bucket a detection result into 无裂隙 / 轻微 / 中等 / 严重 / 危急.

    (Moved out of web/app.py so the engine, the CLI and the tests share one
    implementation instead of three copies of the same thresholds.)

    阈值来自 ``configs/severity_standards.yaml`` 的 profile，因此同一套代码
    可以在"项目自定初筛口径"和"规范口径"之间切换。返回值的 ``reason``
    末尾会带上分级依据，随报告一起输出。
    """
    prof = profile or active_severity_profile()
    basis = prof.get("basis") or "项目自定（非规范值）"
    profile_name = prof.get("name", "")

    if not detections:
        return {
            "category": "无裂隙",
            "severity_score": 0.0,
            "reason": f"未检测到裂隙区域；分级依据：{basis}",
            "basis": basis,
            "profile": profile_name,
        }

    max_width = max_length = 0.0
    total_width = total_length = 0.0
    count = 0
    for det in detections:
        cracks = (det.get("separation") or {}).get("cracks", [])
        for c in cracks:
            w = c.get("width_mm", 0)
            l = c.get("length_mm", 0)
            max_width = max(max_width, w)
            max_length = max(max_length, l)
            total_width += w
            total_length += l
            count += 1

    avg_w = total_width / count if count else 0
    avg_l = total_length / count if count else 0

    width_critical = _threshold(prof, "width_mm", "critical")
    width_severe = _threshold(prof, "width_mm", "severe")
    width_mid = _threshold(prof, "width_mm", "mid")
    segments_critical = _threshold(prof, "segments", "critical")
    segments_severe = _threshold(prof, "segments", "severe")
    segments_mid = _threshold(prof, "segments", "mid")
    length_severe = _threshold(prof, "avg_length_mm", "severe")
    length_mid = _threshold(prof, "avg_length_mm", "mid")

    cat = "轻微"
    parts: List[str] = []
    if max_width >= width_critical or total_separated >= segments_critical:
        cat = "危急"
        if max_width >= width_critical:
            parts.append(f"最大宽度 {max_width:.2f}mm ≥ {width_critical:g}mm")
        if total_separated >= segments_critical:
            parts.append(f"分离段数 {total_separated} ≥ {segments_critical:g}")
    elif max_width >= width_severe or total_separated >= segments_severe or avg_l >= length_severe:
        cat = "严重"
        if max_width >= width_severe:
            parts.append(f"最大宽度 {max_width:.2f}mm ≥ {width_severe:g}mm")
        if total_separated >= segments_severe:
            parts.append(f"分离段数 {total_separated} ≥ {segments_severe:g}")
        if avg_l >= length_severe:
            parts.append(f"平均长度 {avg_l:.2f}mm ≥ {length_severe:g}mm")
    elif max_width >= width_mid or total_separated >= segments_mid or avg_l >= length_mid:
        cat = "中等"
        if max_width >= width_mid:
            parts.append(f"最大宽度 {max_width:.2f}mm ≥ {width_mid:g}mm")
        if total_separated >= segments_mid:
            parts.append(f"分离段数 {total_separated} ≥ {segments_mid:g}")
        if avg_l >= length_mid:
            parts.append(f"平均长度 {avg_l:.2f}mm ≥ {length_mid:g}mm")
    else:
        parts.append(f"宽度{max_width:.2f}mm、长度{avg_l:.2f}mm、段数{total_separated}均低于阈值")

    score = (
        min(max_width * 10, 40)
        + min(avg_l * 0.5, 25)
        + min(total_separated * 3, 25)
        + min(len(detections) * 5, 10)
    )
    _ = avg_w
    return {
        "category": cat,
        "severity_score": round(min(score, 100), 1),
        "reason": "；".join(parts) + f"；分级依据：{basis}",
        "basis": basis,
        "profile": profile_name,
    }


@dataclass
class DetectionOutcome:
    """Everything a route needs to build its JSON response / history record."""

    detections: List[Dict[str, Any]] = field(default_factory=list)
    num_separated_cracks: int = 0
    classification: Dict[str, Any] = field(default_factory=dict)
    scene: Optional[Dict[str, Any]] = None
    result_image: Optional[str] = None  # filename inside the results folder
    report_url: Optional[str] = None
    summary_url: Optional[str] = None
    stage_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def num_detections(self) -> int:
        return len(self.detections)


class _StageTimer:
    """Accumulates per-stage milliseconds for one request."""

    def __init__(self) -> None:
        self.stage_ms: Dict[str, float] = {}
        self._t0 = time.perf_counter()

    def mark(self, stage: str, started_at: float) -> None:
        self.stage_ms[stage] = self.stage_ms.get(stage, 0.0) + (time.perf_counter() - started_at) * 1000

    def total(self) -> float:
        return (time.perf_counter() - self._t0) * 1000


class DetectionEngine:
    """
    Stateful-but-thread-tolerant orchestrator around the detection models.

    Args:
        model: ultralytics YOLO segmentation model (already moved to ``device``)
        separator: :class:`~src.measurement.crack_separator.CrackSeparator`
        device: "cuda" / "cpu"
        scale_mm_per_px: pixel -> millimetre calibration
        auditor: optional :class:`~src.audit.qwen_auditor.QwenAuditor` for reports
        scene_classifier: optional scene classifier (needs the VLM backend)
    """

    def __init__(
        self,
        model,
        separator,
        device: str = "cpu",
        scale_mm_per_px: float = 0.1,
        mask_coordinate_space: str = "original",
        auditor=None,
        scene_classifier=None,
        result_folder: Optional[str] = None,
        report_folder: Optional[str] = None,
        scene_cache_size: int = 16,
    ) -> None:
        self.model = model
        self.separator = separator
        self.device = device
        self.scale_mm_per_px = scale_mm_per_px
        if mask_coordinate_space not in {"original", "model_input"}:
            raise ValueError(
                "mask_coordinate_space must be 'original' or 'model_input', "
                f"got {mask_coordinate_space!r}"
            )
        self.mask_coordinate_space = mask_coordinate_space
        self.auditor = auditor
        self.scene_classifier = scene_classifier
        self.result_folder = result_folder
        self.report_folder = report_folder
        self.scene_cache_size = scene_cache_size
        self._scene_cache: "OrderedDict[str, Optional[Dict[str, Any]]]" = OrderedDict()
        self._inference_lock = RLock()

    # ------------------------------------------------------------------ #
    # inference helpers
    # ------------------------------------------------------------------ #
    def predict(self, image: np.ndarray, imgsz: int = 640, conf: float = 0.25, iou: float = 0.5):
        with self._inference_lock:
            return self.model(
                image,
                conf=conf,
                iou=iou,
                device=self.device,
                verbose=False,
                imgsz=imgsz,
                retina_masks=self.mask_coordinate_space == "original",
            )[0]

    def masks_to_numpy(self, result) -> List[np.ndarray]:
        """
        Per-detection binary masks as ``uint8`` arrays scaled to 0/255.

        Ultralytics may expose ``result.masks.data`` in the model-input
        coordinate system while boxes are already mapped to the original
        image.  Geometry must use one coordinate system consistently.  The
        default ``original`` mode resizes masks back to ``result.orig_shape``;
        ``model_input`` is retained only for reproducing the historical v3
        evidence package.
        """
        masks = getattr(result, "masks", None)
        if masks is None or masks.data is None:
            return []

        target_shape: Optional[Tuple[int, int]] = None
        if self.mask_coordinate_space == "original":
            orig_shape = getattr(result, "orig_shape", None)
            if orig_shape is not None and len(orig_shape) >= 2:
                target_shape = (int(orig_shape[0]), int(orig_shape[1]))

        output: List[np.ndarray] = []
        for mask in masks.data:
            array = mask.cpu().numpy()
            if target_shape is not None and tuple(array.shape[:2]) != target_shape:
                array = cv2.resize(
                    array,
                    (target_shape[1], target_shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            output.append((array > 0).astype(np.uint8) * 255)
        return output

    def separate_and_measure(self, mask: np.ndarray) -> Tuple[Any, List[Any]]:
        """
        Fast path used by image, video and camera routes: separate a mask into
        individual cracks and measure them without computing anything twice.
        """
        sep_result = self.separator.separate(mask, compute_features=False)
        measurements = batch_measure_advanced(sep_result.separated_cracks, scale_mm_per_px=self.scale_mm_per_px)
        return sep_result, measurements

    def measure_mask(self, mask: np.ndarray) -> List[Any]:
        return self.separate_and_measure(mask)[1]

    def describe_measurements(self, sep_result, measurements) -> List[Dict[str, Any]]:
        """Crack dicts in the shape the web API and the reports expect."""
        cracks = []
        for crack, measurement in zip(sep_result.separated_cracks, measurements):
            cracks.append({
                "id": crack.id,
                "method": crack.method.value,
                "length_mm": round(measurement.length_mm, 2),
                "width_mm": round(measurement.width_mm, 2),
                "dip_angle_deg": round(measurement.dip_angle_deg, 1),
                "length_px": round(measurement.length_px, 1),
                "width_px": round(measurement.width_px, 1),
            })
        return cracks

    # ------------------------------------------------------------------ #
    # scene recognition (cached)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _image_key(image: np.ndarray) -> str:
        digest = md5()
        digest.update(str(image.shape).encode("ascii"))
        digest.update(image.tobytes())
        return digest.hexdigest()

    def classify_scene(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Whole-image scene recognition via the local VLM, cached by image content.

        Re-running detection on the same upload (the "重新检测" button, repeated
        video frames of a still scene) then costs one hash instead of a full VLM
        round trip. Any failure degrades to ``None`` and never breaks detection.
        """
        if self.scene_classifier is None:
            return None
        key = self._image_key(image)
        cached = self._scene_cache.get(key, "miss")
        if cached != "miss":
            self._scene_cache.move_to_end(key)
            return cached
        try:
            t0 = time.perf_counter()
            result = self.scene_classifier.classify(image, scale_mm_per_px=self.scale_mm_per_px)
            scene = result.to_dict() if result is not None else None
            print(f"Scene: {getattr(result, 'label', None)} ({(time.perf_counter() - t0):.2f}s)")
        except Exception as exc:  # noqa: BLE001 - scene recognition is optional
            print(f"Scene classification failed (ignored): {exc}")
            scene = None
        self._scene_cache[key] = scene
        while len(self._scene_cache) > self.scene_cache_size:
            self._scene_cache.popitem(last=False)
        return scene

    # ------------------------------------------------------------------ #
    # main entry
    # ------------------------------------------------------------------ #
    def run(
        self,
        image: np.ndarray,
        image_path: Optional[str] = None,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.5,
        want_scene: bool = True,
        want_report: bool = True,
        save_artifacts: bool = True,
    ) -> DetectionOutcome:
        """
        Full single-image pipeline.

        Args:
            image: BGR image (numpy array)
            image_path: path used for report generation (the VLM crops the
                original file); falls back to the analysis of ``image``
            want_scene: run scene recognition when a VLM backend is available
            want_report: generate the (VLM-backed) Markdown reports
            save_artifacts: write the annotated image / report files to disk
        """
        timer = _StageTimer()
        outcome = DetectionOutcome()

        started = time.perf_counter()
        result = self.predict(image, imgsz=imgsz, conf=conf, iou=iou)
        timer.mark("yolo_infer", started)

        started = time.perf_counter()
        mask_arrays = self.masks_to_numpy(result)
        timer.mark("masks_to_numpy", started)

        boxes = result.boxes
        all_cracks: List[Dict[str, Any]] = []
        if boxes is not None and len(boxes) > 0:
            for i, box in enumerate(boxes):
                xyxy = box.xyxy[0].tolist()
                detection = {
                    "id": i,
                    "x1": float(xyxy[0]),
                    "y1": float(xyxy[1]),
                    "x2": float(xyxy[2]),
                    "y2": float(xyxy[3]),
                    "confidence": float(box.conf[0]),
                    "class": int(box.cls[0]),
                    "width": float(xyxy[2] - xyxy[0]),
                    "height": float(xyxy[3] - xyxy[1]),
                }
                if i < len(mask_arrays):
                    started = time.perf_counter()
                    sep_result, measurements = self.separate_and_measure(mask_arrays[i])
                    timer.mark("separate+measure", started)
                    cracks = self.describe_measurements(sep_result, measurements)
                    all_cracks.extend(cracks)
                    detection["separation"] = {
                        "num_separated": int(sep_result.num_separated_cracks),
                        "cracks": cracks,
                    }
                outcome.detections.append(detection)

        started = time.perf_counter()
        annotated = result.plot()
        timer.mark("plot", started)

        started = time.perf_counter()
        outcome.classification = classify_detection(outcome.detections, len(all_cracks))
        outcome.num_separated_cracks = len(all_cracks)
        timer.mark("classify", started)

        if want_scene:
            started = time.perf_counter()
            outcome.scene = self.classify_scene(image)
            timer.mark("scene_vlm", started)

        if save_artifacts and self.result_folder:
            started = time.perf_counter()
            result_name = f"{uuid.uuid4().hex}.jpg"
            if self._write_image(os.path.join(self.result_folder, result_name), annotated):
                outcome.result_image = result_name
            timer.mark("save_result_image", started)

        if want_report and self.auditor is not None:
            started = time.perf_counter()
            vlm_reports, measurements = prepare_vlm_reports(
                image_path, outcome.detections, self.auditor, scene=outcome.scene, image=image
            )
            timer.mark("report_vlm", started)

            started = time.perf_counter()
            kwargs = {
                "category": outcome.classification.get("category", ""),
                "severity_score": outcome.classification.get("severity_score", 0.0),
                "classification_reason": outcome.classification.get("reason", ""),
                "scene": outcome.scene,
            }
            detailed_md = build_markdown_report(image_path, outcome.detections, vlm_reports, measurements, **kwargs)
            summary_md = build_summary_markdown_report(image_path, outcome.detections, vlm_reports, measurements, **kwargs)
            timer.mark("report_markdown", started)

            if save_artifacts and self.report_folder:
                started = time.perf_counter()
                detailed_name = f"crack_report_{uuid.uuid4().hex}.md"
                summary_name = f"crack_report_summary_{uuid.uuid4().hex}.md"
                try:
                    with open(os.path.join(self.report_folder, detailed_name), "w", encoding="utf-8") as fh:
                        fh.write(detailed_md)
                    with open(os.path.join(self.report_folder, summary_name), "w", encoding="utf-8") as fh:
                        fh.write(summary_md)
                    outcome.report_url = f"/view_report/{detailed_name}"
                    outcome.summary_url = f"/view_report/{summary_name}"
                except Exception as exc:  # noqa: BLE001
                    print(f"Report write failed: {exc}")
                timer.mark("write_reports", started)

        outcome.stage_ms = timer.stage_ms
        outcome.stage_ms["TOTAL"] = timer.total()
        return outcome

    @staticmethod
    def _write_image(path: str, image: np.ndarray) -> bool:
        """
        Write an image to a possibly non-ASCII path.

        ``cv2.imwrite`` uses the Windows ANSI code page and silently returns
        False for paths such as ``D:\\...\\我的项目\\results\\x.jpg`` when the
        process runs in UTF-8 mode; encoding through ``imencode`` avoids that.
        """
        ok, buffer = cv2.imencode(os.path.splitext(path)[1] or ".jpg", image)
        if not ok:
            return False
        with open(path, "wb") as handle:
            handle.write(buffer.tobytes())
        return True
