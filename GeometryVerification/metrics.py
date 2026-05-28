"""Geometry metrics for aligned dental arch and edentulous ridge curves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree


@dataclass
class GeometryMetrics:
    similarity_index: float
    chamfer_mean_mm: float
    curve_p95_mm: float
    curve_max_mm: float
    width_mae_mm: float
    width_max_error_mm: float
    area_between_mm2: float
    normalized_area: float
    valid_width_sections: int
    details: Dict[str, float]


def _downsample(points: np.ndarray, max_points: int = 5000) -> np.ndarray:
    if len(points) <= max_points:
        return points
    idx = np.linspace(0, len(points) - 1, max_points).astype(int)
    return points[idx]


def sort_normalized_curve(curve_norm: np.ndarray) -> np.ndarray:
    """Sort unordered red pixels left end -> vertex -> right end."""

    left = curve_norm[curve_norm[:, 0] < 0]
    right = curve_norm[curve_norm[:, 0] >= 0]
    if len(left) == 0 or len(right) == 0:
        return curve_norm[np.argsort(curve_norm[:, 0])]

    x_abs = np.abs(curve_norm[:, 0])
    corr = np.corrcoef(x_abs, curve_norm[:, 1])[0, 1]
    if np.isnan(corr):
        corr = 0.0
    ends_at_ymax = corr > 0

    if ends_at_ymax:
        left_sorted = left[np.argsort(-left[:, 1])]
        right_sorted = right[np.argsort(right[:, 1])]
    else:
        left_sorted = left[np.argsort(left[:, 1])]
        right_sorted = right[np.argsort(-right[:, 1])]
    return np.vstack([left_sorted, right_sorted])


def bridge_curve_gaps(points: np.ndarray, gap_factor: float = 3.5) -> np.ndarray:
    """Linearly interpolate large gaps after sorting."""

    if len(points) < 4:
        return points
    dists = np.linalg.norm(np.diff(points, axis=0), axis=1)
    median = np.median(dists)
    if median < 1e-6:
        return points
    gap_idx = np.where(dists > median * gap_factor)[0]
    if len(gap_idx) == 0:
        return points

    result = []
    prev = 0
    for idx in gap_idx:
        result.append(points[prev : idx + 1])
        p1, p2 = points[idx], points[idx + 1]
        n_fill = max(3, int(dists[idx] / median))
        ts = np.linspace(0, 1, n_fill + 2)[1:-1]
        result.append(np.outer(1 - ts, p1) + np.outer(ts, p2))
        prev = idx + 1
    result.append(points[prev:])
    return np.vstack(result)


def smooth_curve_points(points: np.ndarray, window: int = 31) -> np.ndarray:
    """Moving-average smoothing, matching curve_similarity_english.py."""

    n = len(points)
    if n < 5:
        return points
    w = min(window, max(3, (n // 3) * 2 - 1))
    w = w if w % 2 == 1 else w - 1
    w = max(3, w)
    out = np.zeros_like(points, dtype=float)
    for dim in range(points.shape[1]):
        out[:, dim] = uniform_filter1d(points[:, dim].astype(float), size=w, mode="nearest")
    return out


def prepare_continuous_curve(curve_norm: np.ndarray, smooth_window: int = 31) -> np.ndarray:
    """Convert raw extracted red pixels to a continuous smoothed curve."""

    sorted_points = sort_normalized_curve(curve_norm)
    bridged = bridge_curve_gaps(sorted_points)
    return smooth_curve_points(bridged, window=smooth_window)


def nearest_distance_metrics(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    a = _downsample(a)
    b = _downsample(b)
    tree_a = cKDTree(a)
    tree_b = cKDTree(b)
    d_ab, _ = tree_b.query(a, k=1)
    d_ba, _ = tree_a.query(b, k=1)
    all_d = np.concatenate([d_ab, d_ba])
    return float(np.mean(all_d)), float(np.percentile(all_d, 95)), float(np.max(all_d))


def width_at_y(points: np.ndarray, y: float, *, bin_half_width: float = 0.75) -> Optional[float]:
    band = points[np.abs(points[:, 1] - y) <= bin_half_width]
    if len(band) < 6:
        return None
    left = band[band[:, 0] < 0]
    right = band[band[:, 0] >= 0]
    if len(left) < 3 or len(right) < 3:
        return None
    return float(np.percentile(right[:, 0], 90) - np.percentile(left[:, 0], 10))


def width_metrics(
    tooth: np.ndarray,
    ridge: np.ndarray,
    *,
    sections_mm: Iterable[float] = (5, 10, 15, 20, 25),
    bin_half_width: float = 0.75,
) -> Tuple[float, float, int, Dict[str, float]]:
    errors = []
    detail: Dict[str, float] = {}
    for y in sections_mm:
        wt = width_at_y(tooth, y, bin_half_width=bin_half_width)
        wr = width_at_y(ridge, y, bin_half_width=bin_half_width)
        key = str(float(y)).rstrip("0").rstrip(".")
        if wt is None or wr is None:
            detail[f"width_tooth_y{key}_mm"] = np.nan
            detail[f"width_ridge_y{key}_mm"] = np.nan
            detail[f"delta_width_y{key}_mm"] = np.nan
            continue
        err = wt - wr
        errors.append(err)
        detail[f"width_tooth_y{key}_mm"] = wt
        detail[f"width_ridge_y{key}_mm"] = wr
        detail[f"delta_width_y{key}_mm"] = float(err)

    if not errors:
        return float("nan"), float("nan"), 0, detail

    abs_errors = np.abs(np.asarray(errors, dtype=float))
    return float(np.mean(abs_errors)), float(np.max(abs_errors)), len(errors), detail


def area_between_width_envelopes(
    tooth: np.ndarray,
    ridge: np.ndarray,
    *,
    bin_half_width: float = 0.75,
    step_mm: float = 1.0,
) -> Tuple[float, float]:
    """Approximate between-curve area by integrating width differences over y."""

    y_min = max(float(np.min(tooth[:, 1])), float(np.min(ridge[:, 1])))
    y_max = min(float(np.max(tooth[:, 1])), float(np.max(ridge[:, 1])))
    if y_max <= y_min + step_mm:
        return float("nan"), float("nan")

    ys = np.arange(y_min, y_max + 1e-6, step_mm)
    diffs = []
    valid_ys = []
    for y in ys:
        wt = width_at_y(tooth, float(y), bin_half_width=bin_half_width)
        wr = width_at_y(ridge, float(y), bin_half_width=bin_half_width)
        if wt is None or wr is None:
            continue
        diffs.append(abs(wt - wr))
        valid_ys.append(y)

    if len(diffs) < 2:
        return float("nan"), float("nan")

    area = float(np.trapz(np.asarray(diffs), np.asarray(valid_ys)))
    union = np.vstack([tooth, ridge])
    bbox_area = float((np.max(union[:, 0]) - np.min(union[:, 0])) * (y_max - y_min))
    normalized = area / bbox_area if bbox_area > 0 else float("nan")
    return area, float(normalized)


def score_from_metrics(
    chamfer_mean_mm: float,
    curve_p95_mm: float,
    width_mae_mm: float,
    normalized_area: float,
) -> float:
    """Convert continuous errors to a 0-100 descriptive similarity index.

    This score is useful for ranking and pilot analysis.  Its cut-off must be
    calibrated on the development set before being reported as a decision rule.
    """

    chamfer_score = np.exp(-chamfer_mean_mm / 2.5)
    p95_score = np.exp(-curve_p95_mm / 5.0)
    width_score = 0.0 if np.isnan(width_mae_mm) else np.exp(-width_mae_mm / 3.0)
    area_score = 0.0 if np.isnan(normalized_area) else np.exp(-normalized_area / 0.10)
    score = 0.35 * chamfer_score + 0.25 * p95_score + 0.25 * width_score + 0.15 * area_score
    return float(100.0 * score)


def compute_geometry_metrics(
    tooth_curve_mm: np.ndarray,
    ridge_curve_mm: np.ndarray,
    *,
    sections_mm: Iterable[float] = (5, 10, 15, 20, 25),
    bin_half_width: float = 0.75,
) -> GeometryMetrics:
    tooth_curve_eval = prepare_continuous_curve(tooth_curve_mm)
    ridge_curve_eval = prepare_continuous_curve(ridge_curve_mm)

    chamfer, p95, max_d = nearest_distance_metrics(tooth_curve_eval, ridge_curve_eval)
    width_mae, width_max, n_sections, width_detail = width_metrics(
        tooth_curve_eval,
        ridge_curve_eval,
        sections_mm=sections_mm,
        bin_half_width=bin_half_width,
    )
    area, normalized_area = area_between_width_envelopes(
        tooth_curve_eval,
        ridge_curve_eval,
        bin_half_width=bin_half_width,
    )
    similarity = score_from_metrics(chamfer, p95, width_mae, normalized_area)

    details = dict(width_detail)
    details.update(
        {
            "tooth_eval_points": float(len(tooth_curve_eval)),
            "ridge_eval_points": float(len(ridge_curve_eval)),
        }
    )
    details.update(
        {
            "chamfer_score_component": float(np.exp(-chamfer / 2.5)),
            "p95_score_component": float(np.exp(-p95 / 5.0)),
            "width_score_component": float(0.0 if np.isnan(width_mae) else np.exp(-width_mae / 3.0)),
            "area_score_component": float(0.0 if np.isnan(normalized_area) else np.exp(-normalized_area / 0.10)),
        }
    )

    return GeometryMetrics(
        similarity_index=similarity,
        chamfer_mean_mm=chamfer,
        curve_p95_mm=p95,
        curve_max_mm=max_d,
        width_mae_mm=width_mae,
        width_max_error_mm=width_max,
        area_between_mm2=area,
        normalized_area=normalized_area,
        valid_width_sections=n_sections,
        details=details,
    )
