"""
High-Precision Crack Geometric Measurement Module

Implements both traditional and advanced measurement methods for:
1. Crack length (pixels -> mm with scale calibration)
2. Crack width (pixels -> mm with scale calibration)
3. Crack dip angle (degrees)

Methods:
- Traditional: differential accumulation, box method, linear regression
- Advanced: spline interpolation, distance transform / medial axis, PCA with local weighting

Provides comparison analysis between methods.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from scipy.interpolate import splprep, splev
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist
import math


@dataclass
class MeasurementResult:
    """Measurement result from one method."""
    method_name: str
    length_px: float
    width_px: float
    dip_angle_deg: float
    length_mm: float = 0.0
    width_mm: float = 0.0
    computation_time_ms: float = 0.0
    # Optional extras
    width_std: float = 0.0
    length_uncertainty_px: float = 0.0
    angle_confidence: float = 0.0


@dataclass
class MeasurementComparison:
    """Comparison between traditional and advanced measurement methods."""
    traditional: MeasurementResult
    advanced: MeasurementResult
    length_diff_px: float = 0.0
    width_diff_px: float = 0.0
    angle_diff_deg: float = 0.0
    length_improvement_pct: float = 0.0
    width_improvement_pct: float = 0.0
    recommendation: str = ""


class CrackMeasurementEngine:
    """
    Engine for crack geometric measurement with multiple algorithms.
    Supports scale calibration (pixels to millimeters).
    """

    def __init__(self, scale_mm_per_px: Optional[float] = None):
        """
        Args:
            scale_mm_per_px: Conversion factor from pixels to millimeters.
                              If None, only pixel measurements are returned.
        """
        self.scale_mm_per_px = scale_mm_per_px

    def measure(
        self,
        skeleton_points: List[Tuple[int, int]],
        mask: np.ndarray,
        crack_id: int = 0,
    ) -> MeasurementComparison:
        """
        Measure crack parameters using both traditional and advanced methods,
        then compare them.

        Args:
            skeleton_points: Ordered list of (x, y) skeleton points
            mask: Binary mask of the individual crack
            crack_id: Crack identifier for reporting

        Returns:
            MeasurementComparison with both methods and analysis
        """
        import time

        if len(skeleton_points) < 2:
            # Edge case: single point
            empty = MeasurementResult("none", 0.0, 0.0, 0.0)
            return MeasurementComparison(empty, empty)

        # ---- Traditional methods ----
        t0 = time.perf_counter()
        trad_length = self.length_differential(skeleton_points)
        trad_width = self.width_box(skeleton_points, mask)
        trad_angle = self.angle_linear_regression(skeleton_points)
        trad_time = (time.perf_counter() - t0) * 1000

        traditional = MeasurementResult(
            method_name="traditional",
            length_px=trad_length,
            width_px=trad_width[0],
            dip_angle_deg=trad_angle,
            computation_time_ms=trad_time,
        )

        # ---- Advanced methods ----
        t0 = time.perf_counter()
        adv_length = self.length_spline(skeleton_points)
        adv_width, width_samples = self.width_distance_transform(skeleton_points, mask)
        adv_angle, angle_conf = self.angle_weighted_pca(skeleton_points)
        adv_time = (time.perf_counter() - t0) * 1000

        advanced = MeasurementResult(
            method_name="advanced",
            length_px=adv_length,
            width_px=adv_width,
            dip_angle_deg=adv_angle,
            computation_time_ms=adv_time,
            width_std=float(np.std(width_samples)) if width_samples else 0.0,
            angle_confidence=angle_conf,
        )

        # Convert to mm if scale provided
        if self.scale_mm_per_px is not None:
            traditional.length_mm = traditional.length_px * self.scale_mm_per_px
            traditional.width_mm = traditional.width_px * self.scale_mm_per_px
            advanced.length_mm = advanced.length_px * self.scale_mm_per_px
            advanced.width_mm = advanced.width_px * self.scale_mm_per_px

        # Build comparison
        comparison = self._compare(traditional, advanced)
        comparison.traditional = traditional
        comparison.advanced = advanced
        comparison.recommendation = self._recommend(comparison)

        return comparison

    def measure_advanced(
        self,
        skeleton_points: List[Tuple[int, int]],
        mask: np.ndarray,
        crack_id: int = 0,
    ) -> MeasurementResult:
        """
        Advanced-only measurement (spline length, distance-transform width,
        locally weighted PCA angle).

        This is the fast path used by the serving pipeline: exactly the same
        numbers as ``measure().advanced``, but it skips the traditional methods,
        the method comparison and the recommendation text, which roughly halves
        the per-crack CPU cost. Use ``measure()`` when you need the comparison.
        """
        if len(skeleton_points) < 2:
            return MeasurementResult("advanced", 0.0, 0.0, 0.0)

        length_px = self.length_spline(skeleton_points)
        width_px, width_samples = self.width_distance_transform(skeleton_points, mask)
        dip_angle_deg, angle_conf = self.angle_weighted_pca(skeleton_points)

        result = MeasurementResult(
            method_name="advanced",
            length_px=length_px,
            width_px=width_px,
            dip_angle_deg=dip_angle_deg,
            width_std=float(np.std(width_samples)) if width_samples else 0.0,
            angle_confidence=angle_conf,
        )
        if self.scale_mm_per_px is not None:
            result.length_mm = result.length_px * self.scale_mm_per_px
            result.width_mm = result.width_px * self.scale_mm_per_px
        return result

    # ==================== Length Methods ====================

    @staticmethod
    def length_differential(points: List[Tuple[int, int]]) -> float:
        """
        Traditional method: sum Euclidean distances between consecutive skeleton pixels.
        L = Σ sqrt(dx^2 + dy^2)
        """
        total = 0.0
        for i in range(1, len(points)):
            dx = points[i][0] - points[i - 1][0]
            dy = points[i][1] - points[i - 1][1]
            total += math.sqrt(dx * dx + dy * dy)
        return total

    @staticmethod
    def length_spline(points: List[Tuple[int, int]], smooth_factor: float = 1.0, num_samples: int = 200) -> float:
        """
        Advanced method: fit a B-spline to the skeleton points, then integrate arc length.
        This smooths pixel quantization noise and yields a sub-pixel accurate length.
        """
        if len(points) < 4:
            return CrackMeasurementEngine.length_differential(points)

        pts = np.array(points, dtype=np.float64)

        # Adaptive smoothing based on point count
        adaptive_smooth = smooth_factor * (len(pts) / 50.0)

        try:
            # Parametric spline fit (u parameter along the curve)
            tck, u = splprep([pts[:, 0], pts[:, 1]], s=adaptive_smooth, k=min(3, len(pts) - 1))
        except Exception:
            # Fallback if spline fitting fails (collinear points, etc.)
            return CrackMeasurementEngine.length_differential(points)

        u_fine = np.linspace(0, 1, num_samples)
        x_fine, y_fine = splev(u_fine, tck)

        # Arc length via differential accumulation on smooth curve
        dx = np.diff(x_fine)
        dy = np.diff(y_fine)
        length = float(np.sum(np.sqrt(dx * dx + dy * dy)))
        return length

    # ==================== Width Methods ====================

    @staticmethod
    def width_box(
        points: List[Tuple[int, int]],
        mask: np.ndarray,
        max_search: int = 50,
    ) -> Tuple[float, List[float]]:
        """
        Traditional method: at sample points along the skeleton, measure the crack width
        perpendicular to the local direction by counting mask pixels.
        Returns average width and per-sample widths.
        """
        if len(points) < 3:
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            return float(max(max(xs) - min(xs), max(ys) - min(ys))), []

        samples = []
        interval = max(1, len(points) // 30)

        for i in range(0, len(points), interval):
            prev_idx = max(0, i - 3)
            next_idx = min(len(points) - 1, i + 3)

            dx = points[next_idx][0] - points[prev_idx][0]
            dy = points[next_idx][1] - points[prev_idx][1]
            if dx == 0 and dy == 0:
                continue

            perp_dx = -dy
            perp_dy = dx
            norm = math.sqrt(perp_dx * perp_dx + perp_dy * perp_dy)
            if norm == 0:
                continue

            perp_dx /= norm
            perp_dy /= norm

            width = 0
            for direction in [1, -1]:
                for dist in range(1, max_search):
                    px = int(points[i][0] + direction * dist * perp_dx)
                    py = int(points[i][1] + direction * dist * perp_dy)
                    if 0 <= px < mask.shape[1] and 0 <= py < mask.shape[0]:
                        if mask[py, px] > 0:
                            width += 1
                        else:
                            break
                    else:
                        break

            if width > 0:
                samples.append(float(width))

        avg = float(np.mean(samples)) if samples else 0.0
        return avg, samples

    @staticmethod
    def width_distance_transform(
        points: List[Tuple[int, int]],
        mask: np.ndarray,
        num_samples: int = 20,
        max_search: int = 64,
    ) -> Tuple[float, List[float]]:
        """
        Advanced method: compute the Euclidean distance transform of the crack mask.
        The crack width at a skeleton point equals 2 * distance_to_background.
        This is more robust to direction estimation errors and gives a true local width.

        Performance note: the transform runs on a crop around the sampled
        skeleton points instead of the whole mask. That is mathematically
        identical whenever the local half-width is below ``max_search``, because
        the padded crop then already contains the nearest background pixel.
        Cracks whose samples span most of the frame fall back to the full mask,
        so the cost never exceeds the original implementation.
        """
        if mask.sum() == 0:
            return 0.0, []

        # Sample distance transform at evenly spaced skeleton locations
        n = len(points)
        if n <= num_samples:
            indices = list(range(n))
        else:
            indices = np.linspace(0, n - 1, num_samples, dtype=int).tolist()

        coords = np.array(points, dtype=np.int32)[indices]
        valid_mask = (
            (coords[:, 0] >= 0) & (coords[:, 0] < mask.shape[1]) &
            (coords[:, 1] >= 0) & (coords[:, 1] < mask.shape[0])
        )
        coords = coords[valid_mask]

        if len(coords) == 0:
            return 0.0, []

        ys = coords[:, 1]
        xs = coords[:, 0]
        height, width = mask.shape[:2]

        y0 = max(0, int(ys.min()) - max_search)
        y1 = min(height, int(ys.max()) + max_search + 1)
        x0 = max(0, int(xs.min()) - max_search)
        x1 = min(width, int(xs.max()) + max_search + 1)

        if (y1 - y0) * (x1 - x0) * 4 <= height * width:
            window = (mask[y0:y1, x0:x1] > 0).astype(np.uint8)
            dist = distance_transform_edt(window)
            samples = (2.0 * dist[ys - y0, xs - x0]).tolist()
        else:
            dist = distance_transform_edt((mask > 0).astype(np.uint8))
            samples = (2.0 * dist[ys, xs]).tolist()

        # Robust width: median to reduce skeleton-centering errors
        width = float(np.median(samples))
        return width, samples

    # ==================== Angle Methods ====================

    @staticmethod
    def angle_linear_regression(points: List[Tuple[int, int]]) -> float:
        """
        Traditional method: total least squares (orthogonal regression) via SVD.
        Returns the principal direction angle in [0, 180].
        """
        if len(points) < 2:
            return 0.0

        xs = np.array([p[0] for p in points], dtype=np.float64)
        ys = np.array([p[1] for p in points], dtype=np.float64)

        x_var = np.var(xs)
        y_var = np.var(ys)
        if x_var < 1e-6:
            return 90.0
        if y_var < 1e-6:
            return 0.0

        center = np.array([xs.mean(), ys.mean()])
        centered = np.column_stack([xs - center[0], ys - center[1]])

        try:
            _, _, Vt = np.linalg.svd(centered, full_matrices=False)
            principal = Vt[0]
        except Exception:
            return 0.0

        angle = math.degrees(math.atan2(principal[1], principal[0]))
        if angle < 0:
            angle += 180
        return angle

    @staticmethod
    def angle_weighted_pca(points: List[Tuple[int, int]], window_size: int = 5) -> Tuple[float, float]:
        """
        Advanced method: locally weighted PCA along the crack skeleton.
        Each skeleton point contributes a local direction estimate weighted by its
        distance from neighbors, improving robustness for curved cracks.
        Returns the weighted-mean direction and a confidence score.
        """
        if len(points) < 2:
            return 0.0, 0.0

        pts = np.array(points, dtype=np.float64)

        # Subsample for very long cracks to improve speed
        max_local_points = 50
        if len(pts) > max_local_points:
            indices = np.linspace(0, len(pts) - 1, max_local_points, dtype=int)
            pts = pts[indices]

        local_directions = []
        local_weights = []

        half_window = max(2, window_size // 2)

        for i in range(len(pts)):
            start = max(0, i - half_window)
            end = min(len(pts), i + half_window + 1)
            local_pts = pts[start:end]

            if len(local_pts) < 2:
                continue

            centered = local_pts - local_pts.mean(axis=0)
            try:
                _, _, Vt = np.linalg.svd(centered, full_matrices=False)
                principal = Vt[0]
            except Exception:
                continue

            angle = math.degrees(math.atan2(principal[1], principal[0]))
            if angle < 0:
                angle += 180

            # Weight by local variance (higher variance = more reliable direction)
            variance = float(np.var(centered, axis=0).sum())
            weight = max(variance, 1e-6)

            local_directions.append(angle)
            local_weights.append(weight)

        if not local_directions:
            return CrackMeasurementEngine.angle_linear_regression(points), 0.0

        # Circular weighted mean for directions in [0, 180]
        angles_rad = np.radians(np.array(local_directions) * 2)  # Double angle trick
        weights = np.array(local_weights)

        mean_cos = float(np.average(np.cos(angles_rad), weights=weights))
        mean_sin = float(np.average(np.sin(angles_rad), weights=weights))
        mean_angle = math.degrees(math.atan2(mean_sin, mean_cos)) / 2
        if mean_angle < 0:
            mean_angle += 180

        # Confidence: concentration of angles around mean
        r = math.sqrt(mean_cos ** 2 + mean_sin ** 2)
        confidence = float(r)

        return mean_angle, confidence

    # ==================== Comparison & Recommendation ====================

    def _compare(self, trad: MeasurementResult, adv: MeasurementResult) -> MeasurementComparison:
        """Compare two measurement methods."""
        length_diff = abs(adv.length_px - trad.length_px)
        width_diff = abs(adv.width_px - trad.width_px)
        angle_diff = abs(((adv.dip_angle_deg - trad.dip_angle_deg + 90) % 180) - 90)

        # Improvement percentages (advanced vs traditional), capped
        length_imp = self._safe_pct(length_diff, trad.length_px)
        width_imp = self._safe_pct(width_diff, trad.width_px)

        return MeasurementComparison(
            traditional=trad,
            advanced=adv,
            length_diff_px=length_diff,
            width_diff_px=width_diff,
            angle_diff_deg=angle_diff,
            length_improvement_pct=length_imp,
            width_improvement_pct=width_imp,
        )

    @staticmethod
    def _safe_pct(diff: float, base: float) -> float:
        if base < 1e-6:
            return 0.0
        return min((diff / base) * 100, 100.0)

    @staticmethod
    def _recommend(cmp: MeasurementComparison) -> str:
        """Decide whether to use advanced method or keep traditional."""
        reasons = []

        # Heuristic: advanced spline length is generally more accurate for curved cracks
        if cmp.advanced.length_px > cmp.traditional.length_px:
            reasons.append("advanced_length_smoothes_pixel_steps")

        # Distance transform width is more robust than box method
        if cmp.advanced.width_px > 0 and cmp.advanced.width_std < cmp.traditional.width_px * 0.5:
            reasons.append("advanced_width_robust")

        # Local PCA angle better for curved cracks
        if cmp.advanced.angle_confidence > 0.7:
            reasons.append("advanced_angle_high_confidence")

        # Efficiency check: if advanced is much slower, consider trade-off
        if cmp.advanced.computation_time_ms > cmp.traditional.computation_time_ms * 10:
            reasons.append("advanced_much_slower")

        if "advanced_much_slower" in reasons and len(reasons) <= 2:
            return "keep_traditional_due_to_efficiency"
        elif len(reasons) >= 2:
            return "use_advanced_higher_precision"
        else:
            return "use_advanced_with_fallback_to_traditional"


def batch_measure(
    separated_cracks: List,
    scale_mm_per_px: Optional[float] = None,
) -> List[MeasurementComparison]:
    """
    Convenience function to measure all separated cracks.

    Args:
        separated_cracks: List of SeparatedCrack objects
        scale_mm_per_px: Optional scale factor

    Returns:
        List of MeasurementComparison objects
    """
    engine = CrackMeasurementEngine(scale_mm_per_px=scale_mm_per_px)
    comparisons = []

    for crack in separated_cracks:
        cmp = engine.measure(crack.skeleton_points, crack.mask, crack.id)
        comparisons.append(cmp)

    return comparisons


def batch_measure_advanced(
    separated_cracks: List,
    scale_mm_per_px: Optional[float] = None,
) -> List[MeasurementResult]:
    """
    Advanced-only variant of :func:`batch_measure` for the serving path.

    Returns one MeasurementResult per crack with the same numbers as
    ``batch_measure(...)[i].advanced``, without paying for the traditional
    methods or the comparison bookkeeping.
    """
    engine = CrackMeasurementEngine(scale_mm_per_px=scale_mm_per_px)
    return [engine.measure_advanced(crack.skeleton_points, crack.mask, crack.id)
            for crack in separated_cracks]


def comparison_summary(comparisons: List[MeasurementComparison]) -> Dict:
    """Generate aggregate summary statistics for comparisons."""
    if not comparisons:
        return {}

    return {
        "num_cracks": len(comparisons),
        "avg_length_diff_px": float(np.mean([c.length_diff_px for c in comparisons])),
        "avg_width_diff_px": float(np.mean([c.width_diff_px for c in comparisons])),
        "avg_angle_diff_deg": float(np.mean([c.angle_diff_deg for c in comparisons])),
        "avg_trad_time_ms": float(np.mean([c.traditional.computation_time_ms for c in comparisons])),
        "avg_adv_time_ms": float(np.mean([c.advanced.computation_time_ms for c in comparisons])),
        "recommendations": [c.recommendation for c in comparisons],
        "advanced_recommended_count": sum(
            1 for c in comparisons if "use_advanced" in c.recommendation
        ),
    }


if __name__ == "__main__":
    # Synthetic test: a diagonal crack with width variation
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.line(mask, (20, 20), (180, 180), 255, 5)
    cv2.line(mask, (40, 30), (160, 170), 255, 3)

    ys, xs = np.where(mask > 0)
    skeleton = list(zip(xs.tolist(), ys.tolist()))
    # Approximate ordering for test
    skeleton = sorted(skeleton, key=lambda p: p[0])

    engine = CrackMeasurementEngine(scale_mm_per_px=0.5)
    cmp = engine.measure(skeleton, mask)

    print("Traditional method:")
    print(f"  Length: {cmp.traditional.length_px:.2f} px ({cmp.traditional.length_mm:.2f} mm)")
    print(f"  Width:  {cmp.traditional.width_px:.2f} px ({cmp.traditional.width_mm:.2f} mm)")
    print(f"  Angle:  {cmp.traditional.dip_angle_deg:.2f}°")
    print(f"  Time:   {cmp.traditional.computation_time_ms:.3f} ms")

    print("\nAdvanced method:")
    print(f"  Length: {cmp.advanced.length_px:.2f} px ({cmp.advanced.length_mm:.2f} mm)")
    print(f"  Width:  {cmp.advanced.width_px:.2f} px ({cmp.advanced.width_mm:.2f} mm)")
    print(f"  Angle:  {cmp.advanced.dip_angle_deg:.2f}° (conf={cmp.advanced.angle_confidence:.3f})")
    print(f"  Time:   {cmp.advanced.computation_time_ms:.3f} ms")

    print("\nComparison:")
    print(f"  Length diff: {cmp.length_diff_px:.2f} px")
    print(f"  Width diff:  {cmp.width_diff_px:.2f} px")
    print(f"  Angle diff:  {cmp.angle_diff_deg:.2f}°")
    print(f"  Recommendation: {cmp.recommendation}")
