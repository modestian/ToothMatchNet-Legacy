"""Extract red/blue/green anatomical markings from existing PNG images.

The module intentionally works from marked PNGs, because the current project
already has manually marked projection images.  JSON coordinates are still a
better long-term export format, but they are not required for the first
geometry-verification pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import label as cc_label


@dataclass
class ExtractedMarkings:
    """Raw pixel-space markings extracted from one marked projection image."""

    curve_px: np.ndarray
    midline_px: np.ndarray
    green_px: np.ndarray
    anchor_px: np.ndarray
    x_axis_px: np.ndarray
    y_axis_px: np.ndarray
    curve_mm: np.ndarray
    quality: Dict[str, float]


def read_image(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def extract_color_masks(img_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract red curve, blue midline, and green anterior reference masks."""

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 80, 50]), np.array([15, 255, 255])),
        cv2.inRange(hsv, np.array([165, 80, 50]), np.array([180, 255, 255])),
    )
    blue = cv2.inRange(hsv, np.array([100, 150, 50]), np.array([130, 255, 255]))
    green = cv2.inRange(hsv, np.array([35, 80, 50]), np.array([75, 255, 255]))

    return {
        "red": red,
        "blue": blue,
        "green": green,
    }


def connected_components(mask: np.ndarray, min_pixels: int) -> List[np.ndarray]:
    labels, n_labels = cc_label(mask > 0)
    comps: List[np.ndarray] = []
    for idx in range(1, n_labels + 1):
        pts = np.stack(np.where(labels == idx)[::-1], axis=1).astype(np.float64)
        if len(pts) >= min_pixels:
            comps.append(pts)
    return comps


def fit_line_pca(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)
    direction = vt[0]
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError("Cannot fit a line to degenerate points.")
    return direction / norm, center


def line_aspect(points: np.ndarray) -> float:
    if len(points) < 10:
        return 0.0
    rect = cv2.minAreaRect(points.astype(np.float32))
    w, h = rect[1]
    if min(w, h) < 1:
        return 0.0
    return float(max(w, h) / (min(w, h) + 1e-6))


def is_straight_line(points: np.ndarray, aspect: float = 2.0) -> bool:
    return line_aspect(points) > aspect


def merge_curve_components(comps: List[np.ndarray]) -> Optional[np.ndarray]:
    """Merge disconnected red components like curve_similarity_english.py."""

    if not comps:
        return None
    if len(comps) == 1:
        return comps[0]

    def endpoints(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        center = points.mean(axis=0)
        _, _, vt = np.linalg.svd(points - center, full_matrices=False)
        proj = (points - center) @ vt[0]
        return points[np.argmin(proj)], points[np.argmax(proj)]

    merged = comps[0].copy()
    used = {0}
    while len(used) < len(comps):
        e1, e2 = endpoints(merged)
        best = (float("inf"), -1, False, False)
        for idx, comp in enumerate(comps):
            if idx in used:
                continue
            ce1, ce2 = endpoints(comp)
            for dist, reverse, prepend in [
                (np.linalg.norm(e1 - ce1), False, True),
                (np.linalg.norm(e1 - ce2), True, True),
                (np.linalg.norm(e2 - ce1), False, False),
                (np.linalg.norm(e2 - ce2), True, False),
            ]:
                if dist < best[0]:
                    best = (dist, idx, reverse, prepend)
        _, best_idx, reverse, prepend = best
        comp = comps[best_idx][::-1] if reverse else comps[best_idx]
        merged = np.vstack([comp, merged]) if prepend else np.vstack([merged, comp])
        used.add(best_idx)
    return merged


def select_reference_line(comps: List[np.ndarray], *, prefer: str) -> Optional[np.ndarray]:
    """Select a straight reference line from connected components."""

    if not comps:
        return None

    straight = [c for c in comps if is_straight_line(c, 2.0)]
    candidates = straight if straight else comps

    if prefer == "longest":
        return max(candidates, key=len)
    if prefer == "shortest_straight":
        green_straight = [c for c in comps if is_straight_line(c, 1.5)]
        return min(green_straight, key=len) if green_straight else max(comps, key=len)
    raise ValueError(f"Unknown preference: {prefer}")


def line_intersection(
    point_a: np.ndarray,
    dir_a: np.ndarray,
    point_b: np.ndarray,
    dir_b: np.ndarray,
) -> np.ndarray:
    """Least-squares intersection of two 2-D lines."""

    a = np.column_stack([dir_a, -dir_b])
    b = point_b - point_a
    sol = np.linalg.lstsq(a, b, rcond=None)[0]
    return point_a + sol[0] * dir_a


def angle_degrees(dir_a: np.ndarray, dir_b: np.ndarray) -> float:
    cos_v = abs(float(np.dot(dir_a, dir_b)))
    cos_v = max(-1.0, min(1.0, cos_v))
    return float(np.degrees(np.arccos(cos_v)))


def build_reference_frame(
    curve_px: np.ndarray,
    midline_px: np.ndarray,
    green_px: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Build a rigid 2-D frame from the blue midline and green anterior line."""

    mid_dir, mid_center = fit_line_pca(midline_px)
    green_dir, green_center = fit_line_pca(green_px)

    anchor = line_intersection(mid_center, mid_dir, green_center, green_dir)

    # Follow curve_similarity_english.py exactly: the y-axis is the midline
    # direction pointing toward the curve opening.  The farthest red point is
    # used only to choose the sign; this prevents upside-down frames.  The x
    # axis is then derived by a clockwise 90-degree rotation and constrained
    # to point right, preventing reflection.
    centered = curve_px - anchor
    far_point = centered[np.argmax(np.linalg.norm(centered, axis=1))]
    y_axis = mid_dir if np.dot(mid_dir, far_point) > 0 else -mid_dir
    x_axis = np.array([y_axis[1], -y_axis[0]])

    if x_axis[0] < 0:
        x_axis = -x_axis
        y_axis = -y_axis

    rotation = np.array([x_axis, y_axis])
    if np.linalg.det(rotation) < 0:
        x_axis = -x_axis
        y_axis = -y_axis
        rotation = np.array([x_axis, y_axis])

    quality = {
        "midline_green_angle_deg": angle_degrees(mid_dir, green_dir),
        "midline_aspect": line_aspect(midline_px),
        "green_aspect": line_aspect(green_px),
        "frame_det": float(np.linalg.det(rotation)),
    }
    return anchor, x_axis, y_axis, quality


def transform_points_to_mm(
    points_px: np.ndarray,
    anchor_px: np.ndarray,
    x_axis_px: np.ndarray,
    y_axis_px: np.ndarray,
    pixels_per_mm: float,
) -> np.ndarray:
    centered = points_px - anchor_px
    x_mm = centered @ x_axis_px / pixels_per_mm
    y_mm = centered @ y_axis_px / pixels_per_mm
    return np.column_stack([x_mm, y_mm])


def extract_markings_from_image(
    image_path: Path,
    *,
    pixels_per_mm: float = 20.0,
    red_min_pixels: int = 50,
    blue_min_pixels: int = 100,
    green_min_pixels: int = 20,
) -> ExtractedMarkings:
    """Extract marked geometry and convert the red curve to millimetres."""

    img = read_image(image_path)
    masks = extract_color_masks(img)
    red_comps = connected_components(masks["red"], red_min_pixels)
    blue_comps = connected_components(masks["blue"], blue_min_pixels)
    green_comps = connected_components(masks["green"], green_min_pixels)

    if not red_comps:
        raise ValueError("No red curve component found.")

    curve_px = merge_curve_components(red_comps)
    midline_px = select_reference_line(blue_comps, prefer="longest")
    green_px = select_reference_line(green_comps, prefer="shortest_straight")

    if curve_px is None:
        raise ValueError("No red curve component found.")
    if midline_px is None:
        raise ValueError("No blue midline component found.")
    if green_px is None:
        raise ValueError("No green anterior reference component found.")

    anchor, x_axis, y_axis, quality = build_reference_frame(
        curve_px, midline_px, green_px
    )
    curve_mm = transform_points_to_mm(
        curve_px, anchor, x_axis, y_axis, pixels_per_mm
    )

    # Standardize the comparison half-plane.  Some marked projections have the
    # blue-line direction pointing to the opposite side after normalization,
    # which puts one curve above the green anchor and the other below it.  The
    # geometry comparison expects the arch/ridge body to lie at positive y.
    # This fixes the sign after extraction without changing the red curve shape.
    flipped_y_to_positive = False
    if np.nanmedian(curve_mm[:, 1]) < 0:
        curve_mm[:, 1] *= -1.0
        y_axis = -y_axis
        flipped_y_to_positive = True

    quality.update(
        {
            "red_components": float(len(red_comps)),
            "blue_components": float(len(blue_comps)),
            "green_components": float(len(green_comps)),
            "red_points": float(len(curve_px)),
            "blue_points": float(len(midline_px)),
            "green_points": float(len(green_px)),
            "anchor_x_px": float(anchor[0]),
            "anchor_y_px": float(anchor[1]),
            "flipped_y_to_positive": float(flipped_y_to_positive),
        }
    )

    return ExtractedMarkings(
        curve_px=curve_px,
        midline_px=midline_px,
        green_px=green_px,
        anchor_px=anchor,
        x_axis_px=x_axis,
        y_axis_px=y_axis,
        curve_mm=curve_mm,
        quality=quality,
    )
