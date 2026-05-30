"""Paper-oriented geometry metrics for dentate-edentulous curve consistency.

This module is intentionally designed for reporting and reliability analysis,
not for replacing the neural matching model with another classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from GeometryVerification.metrics import prepare_continuous_curve


@dataclass
class PaperGeometryMetrics:
    chamfer_mean_mm: float
    hd95_mm: float
    dmax_mm: float
    width_area_mm2: float
    normalized_width_area: float
    out_support_ratio: float
    support_excess_mean_mm: float
    valid_support_sections: int
    geo_discrepancy_score: float
    reliability_score: float
    flag_extreme_local_discrepancy: bool
    details: Dict[str, float]


def _downsample(points: np.ndarray, max_points: int = 5000) -> np.ndarray:
    if len(points) <= max_points:
        return points
    idx = np.linspace(0, len(points) - 1, max_points).astype(int)
    return points[idx]


def bidirectional_distance_metrics(
    tooth: np.ndarray,
    ridge: np.ndarray,
) -> Tuple[float, float, float, np.ndarray]:
    """Return Chamfer mean, HD95, maximum distance, and all nearest distances."""

    tooth = _downsample(tooth)
    ridge = _downsample(ridge)
    tooth_tree = cKDTree(tooth)
    ridge_tree = cKDTree(ridge)
    d_tooth_to_ridge, _ = ridge_tree.query(tooth, k=1)
    d_ridge_to_tooth, _ = tooth_tree.query(ridge, k=1)
    all_d = np.concatenate([d_tooth_to_ridge, d_ridge_to_tooth])
    return (
        float(np.mean(all_d)),
        float(np.percentile(all_d, 95)),
        float(np.max(all_d)),
        all_d,
    )


def width_bounds_at_y(
    points: np.ndarray,
    y: float,
    *,
    bin_half_width: float = 0.75,
    left_percentile: float = 10.0,
    right_percentile: float = 90.0,
) -> Optional[Tuple[float, float]]:
    """Estimate left and right curve bounds around one anterior-posterior section."""

    band = points[np.abs(points[:, 1] - y) <= bin_half_width]
    if len(band) < 6:
        return None
    left = band[band[:, 0] < 0]
    right = band[band[:, 0] >= 0]
    if len(left) < 3 or len(right) < 3:
        return None
    return (
        float(np.percentile(left[:, 0], left_percentile)),
        float(np.percentile(right[:, 0], right_percentile)),
    )


def width_area_and_support_metrics(
    tooth: np.ndarray,
    ridge: np.ndarray,
    *,
    bin_half_width: float = 0.75,
    step_mm: float = 1.0,
    support_margin_mm: float = 1.0,
) -> Tuple[float, float, float, float, int, Dict[str, float]]:
    """Compute width-envelope area and support-overrun measurements.

    The area term integrates absolute arch-width mismatch along the shared
    anterior-posterior range.  The support term checks whether the dentate arch
    extends beyond the residual ridge envelope by more than a fixed margin.
    """

    y_min = max(float(np.min(tooth[:, 1])), float(np.min(ridge[:, 1])))
    y_max = min(float(np.max(tooth[:, 1])), float(np.max(ridge[:, 1])))
    if y_max <= y_min + step_mm:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0, {}

    ys = np.arange(y_min, y_max + 1e-6, step_mm)
    valid_ys: List[float] = []
    width_diffs: List[float] = []
    excess_values: List[float] = []
    out_sections = 0
    details: Dict[str, float] = {
        "shared_y_min_mm": y_min,
        "shared_y_max_mm": y_max,
    }

    for y in ys:
        tooth_bounds = width_bounds_at_y(tooth, float(y), bin_half_width=bin_half_width)
        ridge_bounds = width_bounds_at_y(ridge, float(y), bin_half_width=bin_half_width)
        if tooth_bounds is None or ridge_bounds is None:
            continue

        tooth_left, tooth_right = tooth_bounds
        ridge_left, ridge_right = ridge_bounds
        tooth_width = tooth_right - tooth_left
        ridge_width = ridge_right - ridge_left
        width_diffs.append(abs(tooth_width - ridge_width))
        valid_ys.append(float(y))

        left_excess = max(0.0, ridge_left - tooth_left - support_margin_mm)
        right_excess = max(0.0, tooth_right - ridge_right - support_margin_mm)
        section_excess = left_excess + right_excess
        excess_values.append(section_excess)
        if section_excess > 0:
            out_sections += 1

    if len(valid_ys) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan"), len(valid_ys), details

    y_arr = np.asarray(valid_ys, dtype=float)
    diff_arr = np.asarray(width_diffs, dtype=float)
    area = float(np.trapz(diff_arr, y_arr))

    union = np.vstack([tooth, ridge])
    bbox_area = float((np.max(union[:, 0]) - np.min(union[:, 0])) * (y_max - y_min))
    normalized_area = area / bbox_area if bbox_area > 0 else float("nan")

    out_ratio = float(out_sections / len(valid_ys))
    support_excess = float(np.mean(excess_values)) if excess_values else float("nan")
    details.update(
        {
            "width_bbox_area_mm2": bbox_area,
            "valid_y_start_mm": float(y_arr[0]),
            "valid_y_end_mm": float(y_arr[-1]),
            "mean_abs_width_diff_mm": float(np.mean(diff_arr)),
            "max_abs_width_diff_mm": float(np.max(diff_arr)),
        }
    )
    return area, float(normalized_area), out_ratio, support_excess, len(valid_ys), details


def compute_discrepancy_score(
    normalized_width_area: float,
    hd95_mm: float,
    out_support_ratio: float,
    *,
    area_scale: float = 0.10,
    hd95_scale_mm: float = 8.0,
    area_weight: float = 0.50,
    hd95_weight: float = 0.30,
    support_weight: float = 0.20,
) -> Tuple[float, float, Dict[str, float]]:
    """Convert interpretable errors to a 0-100 discrepancy score.

    The scale constants are reporting defaults, not clinical thresholds.  They
    should be fixed on a development set before being used as decision rules.
    """

    area_component = 1.0 if np.isnan(normalized_width_area) else normalized_width_area / area_scale
    hd95_component = 1.0 if np.isnan(hd95_mm) else hd95_mm / hd95_scale_mm
    support_component = 1.0 if np.isnan(out_support_ratio) else out_support_ratio
    weighted = (
        area_weight * area_component
        + hd95_weight * hd95_component
        + support_weight * support_component
    )
    discrepancy = float(100.0 * weighted)
    reliability = float(100.0 / (1.0 + weighted))
    details = {
        "area_component": float(area_component),
        "hd95_component": float(hd95_component),
        "support_component": float(support_component),
        "area_weight": float(area_weight),
        "hd95_weight": float(hd95_weight),
        "support_weight": float(support_weight),
    }
    return discrepancy, reliability, details


def compute_paper_geometry_metrics(
    tooth_curve_mm: np.ndarray,
    ridge_curve_mm: np.ndarray,
    *,
    bin_half_width: float = 0.75,
    step_mm: float = 1.0,
    support_margin_mm: float = 1.0,
    extreme_max_mm: float = 12.0,
) -> PaperGeometryMetrics:
    """Compute the proposed paper-friendly verification metrics."""

    tooth_eval = prepare_continuous_curve(tooth_curve_mm)
    ridge_eval = prepare_continuous_curve(ridge_curve_mm)

    chamfer, hd95, dmax, all_distances = bidirectional_distance_metrics(tooth_eval, ridge_eval)
    area, normalized_area, out_ratio, support_excess, valid_sections, area_details = (
        width_area_and_support_metrics(
            tooth_eval,
            ridge_eval,
            bin_half_width=bin_half_width,
            step_mm=step_mm,
            support_margin_mm=support_margin_mm,
        )
    )
    discrepancy, reliability, score_details = compute_discrepancy_score(
        normalized_area,
        hd95,
        out_ratio,
    )

    details: Dict[str, float] = {
        "tooth_eval_points": float(len(tooth_eval)),
        "ridge_eval_points": float(len(ridge_eval)),
        "distance_p50_mm": float(np.percentile(all_distances, 50)),
        "distance_p90_mm": float(np.percentile(all_distances, 90)),
        "distance_p99_mm": float(np.percentile(all_distances, 99)),
        "extreme_max_threshold_mm": float(extreme_max_mm),
    }
    details.update(area_details)
    details.update(score_details)

    return PaperGeometryMetrics(
        chamfer_mean_mm=chamfer,
        hd95_mm=hd95,
        dmax_mm=dmax,
        width_area_mm2=area,
        normalized_width_area=normalized_area,
        out_support_ratio=out_ratio,
        support_excess_mean_mm=support_excess,
        valid_support_sections=valid_sections,
        geo_discrepancy_score=discrepancy,
        reliability_score=reliability,
        flag_extreme_local_discrepancy=bool(dmax > extreme_max_mm),
        details=details,
    )

