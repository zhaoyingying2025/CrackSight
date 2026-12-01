"""
Cross-Crack Separation and Geometric Characterization Algorithm

Based on trace direction determination, this module implements:
1. Skeletonization of crack segmentation masks
2. Intersection point detection
3. Coincidence Tracking Method (CTM) for overlapping cracks
4. Fracture Tracking Method (FTM) for crossing cracks
5. Geometric feature extraction:
   - Length: differential accumulation method
   - Width: box method
   - Dip angle: linear regression method
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum
import math
from skimage.morphology import skeletonize, thin
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


class SeparationMethod(Enum):
    """Crack separation method selected adaptively."""
    COINCIDENCE_TRACKING = "coincidence_tracking"
    FRACTURE_TRACKING = "fracture_tracking"
    SINGLE_CRACK = "single_crack"


@dataclass
class CrackBranch:
    """A branch segment of a crack skeleton."""
    points: List[Tuple[int, int]]  # Ordered list of (x, y) points
    start_point: Tuple[int, int]
    end_point: Tuple[int, int]
    direction: float  # Average direction angle in degrees


@dataclass
class SeparatedCrack:
    """A single separated crack with geometric features."""
    id: int
    skeleton_points: List[Tuple[int, int]]
    mask: np.ndarray  # Binary mask of this individual crack
    method: SeparationMethod
    # Geometric features
    length: float = 0.0  # in pixels
    width: float = 0.0  # in pixels
    dip_angle: float = 0.0  # in degrees
    # Detailed measurements
    width_samples: List[float] = field(default_factory=list)
    direction_profile: List[float] = field(default_factory=list)


@dataclass
class SeparationResult:
    """Complete result of crack separation."""
    num_original_detections: int
    num_separated_cracks: int
    separated_cracks: List[SeparatedCrack]
    intersection_points: List[Tuple[int, int]]
    separation_methods: List[str]
    visualization: Optional[np.ndarray] = None


class CrackSeparator:
    """
    Main class for separating intersecting cracks and extracting geometric features.

    Algorithm flow:
    1. Skeletonize the segmentation mask
    2. Detect intersection points (junctions with >2 neighbors)
    3. At each intersection, analyze branch directions
    4. Select CTM or FTM based on intersection characteristics:
       - CTM: when cracks overlap (coincide) along a segment
       - FTM: when cracks cross at a point with distinct directions
    5. Separate cracks by tracing branches
    6. Calculate geometric features for each separated crack
    """

    def __init__(
        self,
        min_branch_length: int = 5,
        angle_threshold: float = 30.0,
        overlap_ratio_threshold: float = 0.3,
    ):
        """
        Args:
            min_branch_length: Minimum pixels for a valid branch
            angle_threshold: Angle difference threshold for direction grouping (degrees)
            overlap_ratio_threshold: Overlap ratio to select CTM vs FTM
        """
        self.min_branch_length = min_branch_length
        self.angle_threshold = angle_threshold
        self.overlap_ratio_threshold = overlap_ratio_threshold

    def separate(self, mask: np.ndarray, compute_features: bool = True) -> SeparationResult:
        """
        Main entry: separate intersecting cracks from a binary mask.

        Args:
            mask: Binary mask (H, W) where crack pixels are non-zero
            compute_features: When False, skip the per-crack geometric feature
                pass (length/width/dip-angle/direction profile). Callers that
                measure cracks themselves -- the web service uses the
                measurement engine -- can skip it and save the duplicate work.
                The returned SeparatedCrack objects then carry zeroed features.

        Returns:
            SeparationResult with separated cracks and geometric features
        """
        # Step 1: Skeletonize
        skeleton = self._skeletonize(mask)
        if skeleton.sum() == 0:
            return SeparationResult(1, 0, [], [], [])

        # Step 2: Detect intersection points
        intersections = self._find_intersections(skeleton)

        # Step 3: If no intersections, treat as single crack
        if len(intersections) == 0:
            crack = self._extract_single_crack(skeleton, mask, 0, compute_features=compute_features)
            return SeparationResult(1, 1, [crack], [], [SeparationMethod.SINGLE_CRACK.value])

        # Step 4: Extract branches between intersections
        branches = self._extract_branches(skeleton, intersections)

        # Step 5: Group branches into individual cracks
        separated_cracks = self._group_branches_to_cracks(branches, intersections, skeleton, mask)

        # Step 6: Calculate geometric features for each crack
        if compute_features:
            for crack in separated_cracks:
                self._calculate_geometric_features(crack, mask)

        # Determine methods used
        methods = [c.method.value for c in separated_cracks]

        return SeparationResult(
            num_original_detections=1,
            num_separated_cracks=len(separated_cracks),
            separated_cracks=separated_cracks,
            intersection_points=intersections,
            separation_methods=methods,
        )

    def _skeletonize(self, mask: np.ndarray) -> np.ndarray:
        """Skeletonize binary mask using morphological thinning."""
        # Ensure binary
        binary = (mask > 0).astype(np.uint8)

        # Clean up: remove small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # Skeletonize using skimage
        skeleton = skeletonize(binary > 0).astype(np.uint8) * 255

        # Prune short spurs
        skeleton = self._prune_spurs(skeleton, min_length=self.min_branch_length)

        return skeleton

    def _prune_spurs(self, skeleton: np.ndarray, min_length: int = 5) -> np.ndarray:
        """Remove short spur branches from skeleton."""
        pruned = skeleton.copy()

        # Find endpoints (1 neighbor)
        endpoints = self._find_endpoints(pruned)

        for ep in endpoints:
            # Trace from endpoint until we hit a junction or another endpoint
            branch = self._trace_branch(pruned, ep, set())

            if len(branch) < min_length:
                # Remove this short branch
                for px, py in branch[:-1]:  # Keep the last point (junction)
                    pruned[py, px] = 0

        return pruned

    @staticmethod
    def _neighbor_count_map(skeleton: np.ndarray) -> np.ndarray:
        """
        8-connected neighbour count for every pixel, computed with a single
        convolution instead of a Python loop over the skeleton pixels.

        Out-of-image neighbours count as background, exactly like the
        bounds-checked per-pixel loop it replaces.
        """
        binary = np.ascontiguousarray(skeleton > 0, dtype=np.uint8)
        kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
        return cv2.filter2D(binary, cv2.CV_16U, kernel, borderType=cv2.BORDER_CONSTANT)

    def _find_endpoints(self, skeleton: np.ndarray) -> List[Tuple[int, int]]:
        """Find endpoints of the skeleton (pixels with exactly 1 neighbor)."""
        counts = self._neighbor_count_map(skeleton)
        ys, xs = np.nonzero((skeleton > 0) & (counts == 1))
        return list(zip(xs.tolist(), ys.tolist()))

    def _find_intersections(self, skeleton: np.ndarray) -> List[Tuple[int, int]]:
        """Find intersection points (pixels with >2 neighbors)."""
        counts = self._neighbor_count_map(skeleton)
        ys, xs = np.nonzero((skeleton > 0) & (counts > 2))
        return list(zip(xs.tolist(), ys.tolist()))

    def _count_neighbors(self, skeleton: np.ndarray, x: int, y: int) -> int:
        """Count 8-connected neighbors of a pixel."""
        count = 0
        h, w = skeleton.shape

        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and skeleton[ny, nx] > 0:
                    count += 1

        return count

    def _get_neighbors(self, skeleton: np.ndarray, x: int, y: int) -> List[Tuple[int, int]]:
        """Get list of 8-connected neighbor coordinates."""
        neighbors = []
        h, w = skeleton.shape

        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and skeleton[ny, nx] > 0:
                    neighbors.append((nx, ny))

        return neighbors

    def _trace_branch(
        self,
        skeleton: np.ndarray,
        start: Tuple[int, int],
        visited: set,
        max_length: int = 5000,
    ) -> List[Tuple[int, int]]:
        """
        Trace a branch from a starting point until hitting a junction or endpoint.

        Args:
            skeleton: Binary skeleton image
            start: Starting point (x, y)
            visited: Set of already visited points
            max_length: Maximum trace length to prevent infinite loops

        Returns:
            List of points along the branch
        """
        branch = [start]
        current = start
        visited.add(start)

        for _ in range(max_length):
            neighbors = self._get_neighbors(skeleton, current[0], current[1])

            # Filter unvisited neighbors
            unvisited = [n for n in neighbors if n not in visited]

            if len(unvisited) == 0:
                # Reached endpoint or dead end
                break
            elif len(unvisited) == 1:
                # Continue along the branch
                current = unvisited[0]
                visited.add(current)
                branch.append(current)
            else:
                # Reached a junction (>1 unvisited neighbor)
                break

        return branch

    def _extract_branches(
        self,
        skeleton: np.ndarray,
        intersections: List[Tuple[int, int]],
    ) -> List[CrackBranch]:
        """
        Extract all branches between intersection points and endpoints.

        A branch is a path from one node (intersection or endpoint) to another.

        Uses a single mutable "blocked" bitmap instead of copying the full
        skeleton (and a Python set) for every traced neighbour, which was the
        dominant cost on large frames. Traversal order and the resulting branch
        list are identical to the previous implementation.
        """
        blocked = np.zeros(skeleton.shape, dtype=bool)
        branches = []

        # Start tracing from each intersection point
        for intersection in intersections:
            ix, iy = intersection
            blocked[iy, ix] = True
            neighbors = self._get_neighbors(skeleton, ix, iy)

            for neighbor in neighbors:
                if blocked[neighbor[1], neighbor[0]]:
                    continue

                branch_points = self._trace_branch_blocked(skeleton, blocked, neighbor)
                # Restore the intersection point as the start
                branch_points.insert(0, intersection)

                if len(branch_points) >= self.min_branch_length:
                    direction = self._calculate_branch_direction(branch_points)
                    branches.append(CrackBranch(
                        points=branch_points,
                        start_point=branch_points[0],
                        end_point=branch_points[-1],
                        direction=direction,
                    ))

                # Branch points are already marked as blocked by the trace walk.

        # Also trace from endpoints that haven't been visited
        endpoints = self._find_endpoints(skeleton)
        for ep in endpoints:
            if blocked[ep[1], ep[0]]:
                continue

            branch_points = self._trace_branch_blocked(skeleton, blocked, ep)
            if len(branch_points) >= self.min_branch_length:
                direction = self._calculate_branch_direction(branch_points)
                branches.append(CrackBranch(
                    points=branch_points,
                    start_point=branch_points[0],
                    end_point=branch_points[-1],
                    direction=direction,
                ))

        return branches

    def _trace_branch_blocked(
        self,
        skeleton: np.ndarray,
        blocked: np.ndarray,
        start: Tuple[int, int],
        max_length: int = 5000,
    ) -> List[Tuple[int, int]]:
        """
        Trace a branch from ``start`` until a junction or dead end, marking every
        visited pixel in ``blocked`` (the in-place equivalent of passing a
        ``visited`` set around). Neighbour order matches :meth:`_get_neighbors`.
        """
        h, w = skeleton.shape
        branch = [start]
        blocked[start[1], start[0]] = True
        current = start

        for _ in range(max_length):
            cx, cy = current
            unvisited = []
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = cx + dx
                    if nx < 0 or nx >= w:
                        continue
                    if skeleton[ny, nx] > 0 and not blocked[ny, nx]:
                        unvisited.append((nx, ny))

            if len(unvisited) == 0:
                break
            if len(unvisited) == 1:
                current = unvisited[0]
                blocked[current[1], current[0]] = True
                branch.append(current)
            else:
                break

        return branch

    def _calculate_branch_direction(self, points: List[Tuple[int, int]]) -> float:
        """
        Calculate the average direction angle of a branch.
        Uses linear regression on the branch points.

        Returns:
            Angle in degrees (0-180)
        """
        if len(points) < 2:
            return 0.0

        xs = np.array([p[0] for p in points])
        ys = np.array([p[1] for p in points])

        # Use PCA-like approach for direction
        center = np.array([xs.mean(), ys.mean()])
        centered = np.column_stack([xs - center[0], ys - center[1]])

        if len(centered) < 2:
            return 0.0

        # SVD for principal direction
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        principal_dir = Vt[0]

        # Calculate angle (0-180 degrees)
        angle = math.degrees(math.atan2(principal_dir[1], principal_dir[0]))
        if angle < 0:
            angle += 180

        return angle

    def _group_branches_to_cracks(
        self,
        branches: List[CrackBranch],
        intersections: List[Tuple[int, int]],
        skeleton: np.ndarray,
        mask: np.ndarray,
    ) -> List[SeparatedCrack]:
        """
        Group branches into individual cracks using direction-based matching.

        At each intersection, branches are matched based on direction continuity:
        - If two branches have similar directions (within threshold), they belong
          to the same crack -> Coincidence Tracking Method (CTM)
        - If branches cross with significantly different directions -> 
          Fracture Tracking Method (FTM)
        """
        if not branches:
            return []

        # Build a graph: branches connected at intersections
        # Then use direction matching to pair branches

        crack_id = 0
        separated_cracks = []
        used_branches = set()

        # Group branches by their connected intersection points
        intersection_to_branches: Dict[Tuple[int, int], List[int]] = {}
        for i, branch in enumerate(branches):
            for endpoint in [branch.start_point, branch.end_point]:
                if endpoint in intersections:
                    if endpoint not in intersection_to_branches:
                        intersection_to_branches[endpoint] = []
                    intersection_to_branches[endpoint].append(i)

        # At each intersection, match branches by direction
        branch_pairs: Dict[int, int] = {}  # branch_idx -> paired_branch_idx

        for intersection, branch_indices in intersection_to_branches.items():
            if len(branch_indices) < 2:
                continue

            # Calculate direction from intersection to each branch
            branch_dirs = []
            for bi in branch_indices:
                branch = branches[bi]
                # Direction from intersection into the branch
                if branch.start_point == intersection:
                    ref_point = branch.points[1] if len(branch.points) > 1 else branch.start_point
                else:
                    ref_point = branch.points[-2] if len(branch.points) > 1 else branch.end_point

                dx = ref_point[0] - intersection[0]
                dy = ref_point[1] - intersection[1]
                angle = math.degrees(math.atan2(dy, dx))
                branch_dirs.append(angle)

            # Match branches with most similar (opposite) directions
            # Two branches belong to the same crack if their directions are ~180° apart
            n = len(branch_indices)
            matched = set()

            for i in range(n):
                if i in matched:
                    continue
                best_j = -1
                best_diff = float('inf')

                for j in range(i + 1, n):
                    if j in matched:
                        continue

                    # Direction difference (considering 180° symmetry)
                    diff = abs(branch_dirs[i] - branch_dirs[j])
                    diff = min(diff, 360 - diff)
                    # We want directions that are ~180° apart (same line, opposite direction)
                    alignment = abs(diff - 180)
                    if alignment < best_diff:
                        best_diff = alignment
                        best_j = j

                if best_j >= 0 and best_diff < self.angle_threshold:
                    # These two branches form one crack (CTM if overlap, FTM if crossing)
                    branch_pairs[branch_indices[i]] = branch_indices[best_j]
                    branch_pairs[branch_indices[best_j]] = branch_indices[i]
                    matched.add(i)
                    matched.add(best_j)

            # Determine method: CTM vs FTM
            # If branches overlap (share a common sub-path) -> CTM
            # If branches cross at a single point -> FTM

        # Build cracks from paired branches
        for i, branch in enumerate(branches):
            if i in used_branches:
                continue

            crack_points = list(branch.points)
            used_branches.add(i)

            # Determine separation method
            method = SeparationMethod.FRACTURE_TRACKING

            # Check if this branch is paired with another
            if i in branch_pairs:
                paired_idx = branch_pairs[i]
                if paired_idx not in used_branches:
                    paired_branch = branches[paired_idx]

                    # Check for overlap (CTM) vs crossing (FTM)
                    overlap = self._check_branch_overlap(branch, paired_branch)

                    if overlap > self.overlap_ratio_threshold:
                        method = SeparationMethod.COINCIDENCE_TRACKING
                        # Merge: reverse paired branch and append
                        reversed_points = list(reversed(paired_branch.points))
                        # Remove duplicate junction point
                        if crack_points[-1] == reversed_points[0]:
                            crack_points.extend(reversed_points[1:])
                        else:
                            crack_points.extend(reversed_points)
                    else:
                        method = SeparationMethod.FRACTURE_TRACKING
                        # For FTM, keep branches separate but connected at intersection
                        reversed_points = list(reversed(paired_branch.points))
                        if crack_points[-1] == reversed_points[0]:
                            crack_points.extend(reversed_points[1:])
                        else:
                            crack_points.extend(reversed_points)

                    used_branches.add(paired_idx)
            else:
                method = SeparationMethod.SINGLE_CRACK

            # Create individual crack mask
            crack_mask = self._create_crack_mask(crack_points, mask)

            separated_cracks.append(SeparatedCrack(
                id=crack_id,
                skeleton_points=crack_points,
                mask=crack_mask,
                method=method,
            ))
            crack_id += 1

        return separated_cracks

    def _check_branch_overlap(self, branch1: CrackBranch, branch2: CrackBranch) -> float:
        """
        Check overlap ratio between two branches.
        High overlap indicates coincidence (CTM), low indicates crossing (FTM).

        Returns:
            Overlap ratio (0.0 to 1.0)
        """
        set1 = set(branch1.points)
        set2 = set(branch2.points)

        intersection = set1 & set2
        union = set1 | set2

        if len(union) == 0:
            return 0.0

        return len(intersection) / len(union)

    def _create_crack_mask(self, points: List[Tuple[int, int]], original_mask: np.ndarray) -> np.ndarray:
        """Create a binary mask for an individual crack from its skeleton points."""
        h, w = original_mask.shape
        crack_mask = np.zeros((h, w), dtype=np.uint8)

        # Draw the skeleton
        for i in range(len(points) - 1):
            cv2.line(crack_mask, points[i], points[i + 1], 255, 1)

        # Dilate to cover the original crack width
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        crack_mask = cv2.dilate(crack_mask, kernel, iterations=1)

        # Intersect with original mask to get actual crack region
        crack_mask = cv2.bitwise_and(crack_mask, original_mask)

        return crack_mask

    def _extract_single_crack(
        self,
        skeleton: np.ndarray,
        mask: np.ndarray,
        crack_id: int,
        compute_features: bool = True,
    ) -> SeparatedCrack:
        """Extract a single crack when no intersections are found."""
        points = list(zip(*np.where(skeleton > 0)[::-1]))

        # Order points along the skeleton
        if len(points) > 2:
            points = self._order_skeleton_points(points)

        crack_mask = self._create_crack_mask(points, mask)

        crack = SeparatedCrack(
            id=crack_id,
            skeleton_points=points,
            mask=crack_mask,
            method=SeparationMethod.SINGLE_CRACK,
        )

        if compute_features:
            self._calculate_geometric_features(crack, mask)
        return crack

    def _order_skeleton_points(self, points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Order skeleton points into a continuous path."""
        if len(points) <= 2:
            return points

        points_set = set(points)
        ordered = [points[0]]
        visited = {points[0]}

        current = points[0]
        while True:
            found_next = False
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    neighbor = (current[0] + dx, current[1] + dy)
                    if neighbor in points_set and neighbor not in visited:
                        ordered.append(neighbor)
                        visited.add(neighbor)
                        current = neighbor
                        found_next = True
                        break
                if found_next:
                    break
            if not found_next:
                break

        return ordered

    def _calculate_geometric_features(self, crack: SeparatedCrack, mask: np.ndarray):
        """
        Calculate geometric features for a separated crack:
        1. Length: differential accumulation method
        2. Width: box method
        3. Dip angle: linear regression method
        """
        points = crack.skeleton_points

        if len(points) < 2:
            return

        # 1. Length: Differential Accumulation Method
        crack.length = self._calculate_length_differential(points)

        # 2. Width: Box Method
        crack.width, crack.width_samples = self._calculate_width_box(points, mask)

        # 3. Dip Angle: Linear Regression Method
        crack.dip_angle = self._calculate_dip_angle_regression(points)

        # Direction profile
        crack.direction_profile = self._calculate_direction_profile(points)

    def _calculate_length_differential(self, points: List[Tuple[int, int]]) -> float:
        """
        Calculate crack length using differential accumulation method.
        Sums the Euclidean distances between consecutive skeleton points.

        L = Σ √(Δx² + Δy²)
        """
        total_length = 0.0

        for i in range(1, len(points)):
            dx = points[i][0] - points[i - 1][0]
            dy = points[i][1] - points[i - 1][1]
            segment_length = math.sqrt(dx * dx + dy * dy)
            total_length += segment_length

        return total_length

    def _calculate_width_box(
        self,
        points: List[Tuple[int, int]],
        mask: np.ndarray,
    ) -> Tuple[float, List[float]]:
        """
        Calculate crack width using the Box Method.
        
        For each skeleton point, measure the crack width perpendicular
        to the local crack direction by placing a measurement box.

        Algorithm:
        1. At each sample point, determine local direction
        2. Draw a line perpendicular to the direction
        3. Count the number of crack pixels along this perpendicular line
        4. This count is the local width

        Returns:
            (average_width, list_of_width_samples)
        """
        if len(points) < 3:
            # Fallback: use bounding box width
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            return float(max(max(xs) - min(xs), max(ys) - min(ys))), []

        width_samples = []
        sample_interval = max(1, len(points) // 30)  # Sample ~30 points

        for i in range(0, len(points), sample_interval):
            point = points[i]

            # Determine local direction using neighboring points
            prev_idx = max(0, i - 3)
            next_idx = min(len(points) - 1, i + 3)

            dx = points[next_idx][0] - points[prev_idx][0]
            dy = points[next_idx][1] - points[prev_idx][1]

            if dx == 0 and dy == 0:
                continue

            # Perpendicular direction
            perp_dx = -dy
            perp_dy = dx
            norm = math.sqrt(perp_dx * perp_dx + perp_dy * perp_dy)
            if norm == 0:
                continue

            perp_dx /= norm
            perp_dy /= norm

            # Measure width along perpendicular direction
            width = 0
            max_search = 50  # Maximum search distance

            # Search in both perpendicular directions
            for direction in [1, -1]:
                for dist in range(1, max_search):
                    px = int(point[0] + direction * dist * perp_dx)
                    py = int(point[1] + direction * dist * perp_dy)

                    if 0 <= px < mask.shape[1] and 0 <= py < mask.shape[0]:
                        if mask[py, px] > 0:
                            width += 1
                        else:
                            break
                    else:
                        break

            if width > 0:
                width_samples.append(float(width))

        avg_width = float(np.mean(width_samples)) if width_samples else 0.0
        return avg_width, width_samples

    def _calculate_dip_angle_regression(self, points: List[Tuple[int, int]]) -> float:
        """
        Calculate crack dip angle using linear regression method.
        
        Fits a line to the skeleton points using least squares regression.
        The angle of this line relative to horizontal is the dip angle.

        For vertical cracks: angle ≈ 90°
        For horizontal cracks: angle ≈ 0°

        Returns:
            Dip angle in degrees (0-180)
        """
        if len(points) < 2:
            return 0.0

        xs = np.array([p[0] for p in points], dtype=np.float64)
        ys = np.array([p[1] for p in points], dtype=np.float64)

        # Linear regression: y = a*x + b
        # We need to handle near-vertical lines where x variance is small
        x_var = np.var(xs)
        y_var = np.var(ys)

        if x_var < 1e-6:
            # Near-vertical line
            return 90.0

        if y_var < 1e-6:
            # Near-horizontal line
            return 0.0

        # Use total least squares (orthogonal regression) for better angle estimation
        # This handles both near-horizontal and near-vertical lines correctly
        center = np.array([xs.mean(), ys.mean()])
        centered = np.column_stack([xs - center[0], ys - center[1]])

        # SVD for principal component
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        principal_dir = Vt[0]

        angle = math.degrees(math.atan2(principal_dir[1], principal_dir[0]))
        if angle < 0:
            angle += 180

        return angle

    def _calculate_direction_profile(self, points: List[Tuple[int, int]]) -> List[float]:
        """
        Calculate direction angle profile along the crack.
        Useful for analyzing crack curvature and direction changes.
        """
        if len(points) < 3:
            return []

        profile = []
        window = min(5, len(points) // 3)

        for i in range(window, len(points) - window):
            dx = points[i + window][0] - points[i - window][0]
            dy = points[i + window][1] - points[i - window][1]

            if dx == 0 and dy == 0:
                profile.append(profile[-1] if profile else 0.0)
                continue

            angle = math.degrees(math.atan2(dy, dx))
            if angle < 0:
                angle += 180
            profile.append(angle)

        return profile

    def visualize_separation(
        self,
        mask: np.ndarray,
        result: SeparationResult,
        background: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Create visualization of crack separation results.
        Each separated crack is shown in a different color.
        """
        h, w = mask.shape

        if background is not None:
            vis = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR) if len(background.shape) == 2 else background.copy()
        else:
            vis = np.zeros((h, w, 3), dtype=np.uint8)

        # Color palette for different cracks
        colors = [
            (0, 0, 255),    # Red
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 255, 255),  # Yellow
            (255, 0, 255),  # Magenta
            (255, 255, 0),  # Cyan
            (128, 0, 255),  # Purple
            (0, 128, 255),  # Orange
        ]

        # Draw each separated crack
        for i, crack in enumerate(result.separated_cracks):
            color = colors[i % len(colors)]

            # Draw crack mask
            colored_mask = np.zeros_like(vis)
            colored_mask[crack.mask > 0] = color
            vis = cv2.addWeighted(vis, 1.0, colored_mask, 0.5, 0)

            # Draw skeleton
            for j in range(len(crack.skeleton_points) - 1):
                cv2.line(vis, crack.skeleton_points[j], crack.skeleton_points[j + 1], color, 2)

            # Draw crack ID and features
            center = crack.skeleton_points[len(crack.skeleton_points) // 2]
            label = f"#{crack.id}: L={crack.length:.0f} W={crack.width:.1f} A={crack.dip_angle:.0f}°"
            cv2.putText(vis, label, (center[0] + 5, center[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # Mark intersection points
        for pt in result.intersection_points:
            cv2.drawMarker(vis, pt, (255, 255, 255), cv2.MARKER_CROSS, 15, 2)

        return vis


# Convenience function for batch processing
def separate_cracks_from_masks(masks: List[np.ndarray]) -> List[SeparationResult]:
    """
    Process multiple crack masks and return separation results.

    Args:
        masks: List of binary masks, one per detected crack region

    Returns:
        List of SeparationResult, one per input mask
    """
    separator = CrackSeparator()
    results = []

    for mask in masks:
        result = separator.separate(mask)
        results.append(result)

    return results


if __name__ == "__main__":
    # Test with a synthetic crossing crack pattern
    print("Testing Crack Separator...")

    # Create a test mask with two crossing cracks
    test_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.line(test_mask, (20, 20), (180, 180), 255, 5)   # Diagonal crack 1
    cv2.line(test_mask, (20, 180), (180, 20), 255, 5)   # Diagonal crack 2

    separator = CrackSeparator()
    result = separator.separate(test_mask)

    print(f"\nSeparation Results:")
    print(f"  Intersection points: {len(result.intersection_points)}")
    print(f"  Separated cracks: {result.num_separated_cracks}")

    for crack in result.separated_cracks:
        print(f"\n  Crack #{crack.id}:")
        print(f"    Method: {crack.method.value}")
        print(f"    Length: {crack.length:.1f} pixels")
        print(f"    Width: {crack.width:.1f} pixels")
        print(f"    Dip angle: {crack.dip_angle:.1f}°")
        print(f"    Skeleton points: {len(crack.skeleton_points)}")

    # Visualize
    vis = separator.visualize_separation(test_mask, result)
    cv2.imwrite("separation_test.png", vis)
    print("\nVisualization saved to: separation_test.png")
