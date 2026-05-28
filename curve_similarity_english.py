"""
Dental-Edentulous Curve Similarity Calculation (Improved Version)
=================================================================
New: Configurable decay (inverse / exponential / gaussian / lorentzian)
     with relaxed default thresholds for 1920 px orthographic projections.
     Global threshold scaling via --scale.

Input: Dental arch marked projection (arch) and edentulous ridge marked projection (ridge)
Output: Closed area + Similarity Index SI + Visualization

Marking color convention:
- Red:   curve (dental arch line / residual ridge line)
- Blue:  midline
- Green: perpendicular line (incisor anterior line / incisive papilla perpendicular)

Coordinate system (after normalization):
- Origin = intersection of midline and perpendicular (anchor point)
- Y-axis = midline direction, positive toward curve opening (far from vertex)
- X-axis = perpendicular direction, orthogonal to Y-axis
- Curve is approximately symmetric about x=0, gap at x≈0 (blue midline occludes red)
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.ndimage import label as nd_label, uniform_filter1d
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
from shapely.geometry import Polygon
import os
import sys


# ------------------------------------------------------------
# Data structures
# ------------------------------------------------------------

@dataclass
class CurveData:
    curve:      np.ndarray
    midline:    np.ndarray
    perp:       np.ndarray
    anchor:     np.ndarray
    mid_dir:    np.ndarray
    perp_dir:   np.ndarray
    curve_norm: np.ndarray


# ------------------------------------------------------------
# Image extraction (original logic, unchanged)
# ------------------------------------------------------------

def extract_color_masks(img_bgr: np.ndarray) -> Dict:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0,  80, 50]), np.array([15,  255, 255])),
        cv2.inRange(hsv, np.array([165,80, 50]), np.array([180, 255, 255]))
    )
    blue  = cv2.inRange(hsv, np.array([100,150,50]), np.array([130,255,255]))
    green = cv2.inRange(hsv, np.array([35,  80,50]), np.array([75, 255,255]))
    return {'red': red, 'blue': blue, 'green': green}


def get_connected_components(mask: np.ndarray, min_pixels: int = 30) -> List[np.ndarray]:
    lbl, n = nd_label(mask > 0)
    comps = []
    for i in range(1, n + 1):
        coords = np.stack(np.where(lbl == i)[::-1], axis=1).astype(np.float32)
        if len(coords) >= min_pixels:
            comps.append(coords)
    return comps


def is_straight_line(pts: np.ndarray, aspect: float = 2.0) -> bool:
    if len(pts) < 10:
        return False
    rect = cv2.minAreaRect(pts)
    w, h = rect[1]
    if min(w, h) < 1:
        return False
    return max(w, h) / (min(w, h) + 1e-6) > aspect


def get_line_direction(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return vt[0], c


def merge_curve_components(comps: List[np.ndarray]) -> Optional[np.ndarray]:
    if not comps:
        return None
    if len(comps) == 1:
        return comps[0]

    def endpoints(pts):
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        proj = (pts - c) @ vt[0]
        return pts[np.argmin(proj)], pts[np.argmax(proj)]

    merged, used = comps[0].copy(), {0}
    while len(used) < len(comps):
        e1, e2 = endpoints(merged)
        best = (float('inf'), -1, False, False)
        for i, c in enumerate(comps):
            if i in used:
                continue
            ce1, ce2 = endpoints(c)
            for d, rev, first in [
                (np.linalg.norm(e1-ce1), False, True),
                (np.linalg.norm(e1-ce2), True,  True),
                (np.linalg.norm(e2-ce1), False, False),
                (np.linalg.norm(e2-ce2), True,  False),
            ]:
                if d < best[0]:
                    best = (d, i, rev, first)
        _, bi, rev, first = best
        c = comps[bi][::-1] if rev else comps[bi]
        merged = np.vstack([c, merged]) if first else np.vstack([merged, c])
        used.add(bi)
    return merged


def extract_lines_from_image(img_bgr: np.ndarray, name: str = "image") -> Dict:
    masks = extract_color_masks(img_bgr)
    red_comps   = get_connected_components(masks['red'],   50)
    blue_comps  = get_connected_components(masks['blue'],  100)
    green_comps = get_connected_components(masks['green'], 20)

    blue_lines  = [c for c in blue_comps  if is_straight_line(c, 2.0)]
    green_lines = [c for c in green_comps if is_straight_line(c, 1.5)]

    curve   = merge_curve_components(red_comps)
    midline = (max(blue_lines, key=len) if blue_lines
               else (max(blue_comps, key=len) if blue_comps else None))
    perp    = (min(green_lines, key=len) if len(green_lines) > 1
               else (green_lines[0] if green_lines
               else (max(green_comps, key=len) if green_comps else None)))

    if curve is None or midline is None or perp is None:
        raise ValueError(f"[{name}] Unable to extract complete markings")

    print(f"[{name}] Red:{len(curve)}pts  Blue:{len(midline)}pts  Green:{len(perp)}pts")
    return {'curve': curve, 'midline': midline, 'perp': perp}


# ------------------------------------------------------------
# Normalization (original logic, unchanged)
# ------------------------------------------------------------

def compute_anchor_and_directions(midline_pts: np.ndarray,
                                  perp_pts: np.ndarray) -> Tuple:
    mid_dir, mid_c   = get_line_direction(midline_pts)
    perp_dir, perp_c = get_line_direction(perp_pts)
    mid_dir  /= np.linalg.norm(mid_dir)
    perp_dir /= np.linalg.norm(perp_dir)

    A = np.column_stack([mid_dir, -perp_dir])
    b = perp_c - mid_c
    try:
        ts = np.linalg.lstsq(A, b, rcond=None)[0]
        anchor = mid_c + ts[0] * mid_dir
    except Exception:
        anchor = (mid_c + perp_c) / 2
    return anchor, mid_dir, perp_dir


def normalize_curve(curve_pts: np.ndarray, anchor: np.ndarray,
                    mid_dir: np.ndarray, perp_dir: np.ndarray) -> Tuple:
    centered  = curve_pts - anchor
    far_point = centered[np.argmax(np.linalg.norm(centered, axis=1))]
    y_dir = mid_dir if np.dot(mid_dir, far_point) > 0 else -mid_dir
    x_dir = np.array([y_dir[1], -y_dir[0]])

    if x_dir[0] < 0:
        x_dir = -x_dir
        y_dir = -y_dir

    R = np.array([x_dir, y_dir])
    det = np.linalg.det(R)
    if det < 0:
        R = -R
        x_dir = -x_dir
        y_dir = -y_dir

    curve_norm = centered @ R.T
    return curve_norm, {'R': R, 'y_dir': y_dir, 'x_dir': x_dir, 'anchor': anchor}


# ------------------------------------------------------------
# Continuization: Sort -> Bridge gaps -> Smooth
# ------------------------------------------------------------

def sort_normalized_curve(curve_norm: np.ndarray) -> np.ndarray:
    left  = curve_norm[curve_norm[:, 0] <  0]
    right = curve_norm[curve_norm[:, 0] >= 0]

    if len(left) == 0 or len(right) == 0:
        return curve_norm[np.argsort(curve_norm[:, 0])]

    x_abs = np.abs(curve_norm[:, 0])
    corr  = np.corrcoef(x_abs, curve_norm[:, 1])[0, 1]
    ends_at_ymax = corr > 0

    if ends_at_ymax:
        left_sorted  = left [np.argsort(-left [:, 1])]
        right_sorted = right[np.argsort( right[:, 1])]
    else:
        left_sorted  = left [np.argsort( left [:, 1])]
        right_sorted = right[np.argsort(-right[:, 1])]

    print(f"    [Sort] corr={corr:.3f}, ends at {'y_max(normal U)' if ends_at_ymax else 'y_min(inverted U)'}")
    return np.vstack([left_sorted, right_sorted])


def bridge_curve_gaps(pts: np.ndarray, gap_factor: float = 3.5) -> np.ndarray:
    if len(pts) < 4:
        return pts
    dists  = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    median = np.median(dists)
    if median < 1e-6:
        return pts

    gap_idx = np.where(dists > median * gap_factor)[0]
    if len(gap_idx) == 0:
        return pts

    print(f"    [Bridge] {len(gap_idx)} gap(s) detected, filling...")
    result, prev = [], 0
    for gi in gap_idx:
        result.append(pts[prev:gi + 1])
        p1, p2  = pts[gi], pts[gi + 1]
        n_fill  = max(3, int(dists[gi] / median))
        ts      = np.linspace(0, 1, n_fill + 2)[1:-1]
        result.append(np.outer(1 - ts, p1) + np.outer(ts, p2))
        prev = gi + 1
    result.append(pts[prev:])
    return np.vstack(result)


def smooth_curve_points(pts: np.ndarray, window: int = 31) -> np.ndarray:
    n = len(pts)
    if n < 5:
        return pts
    w = min(window, max(3, (n // 3) * 2 - 1))
    w = w if w % 2 == 1 else w - 1
    w = max(3, w)
    out = np.zeros_like(pts, dtype=float)
    for d in range(pts.shape[1]):
        out[:, d] = uniform_filter1d(pts[:, d].astype(float), size=w, mode='nearest')
    return out


def prepare_continuous_curve(curve_norm: np.ndarray, smooth_window: int = 31) -> np.ndarray:
    sorted_pts = sort_normalized_curve(curve_norm)
    bridged    = bridge_curve_gaps(sorted_pts)
    smoothed   = smooth_curve_points(bridged, window=smooth_window)
    return smoothed


# ------------------------------------------------------------
# Resampling & scoring region
# ------------------------------------------------------------

def resample_equidistant(pts: np.ndarray, n: int = 1000) -> np.ndarray:
    if len(pts) < 2:
        return pts
    segs   = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumlen = np.concatenate([[0], np.cumsum(segs)])
    total  = cumlen[-1]
    if total < 1e-6:
        return pts
    tgt    = np.linspace(0, total, n)
    out    = np.zeros((n, pts.shape[1]))
    for d in range(pts.shape[1]):
        out[:, d] = np.interp(tgt, cumlen, pts[:, d])
    return out


def extract_scoring_region(curve_cont: np.ndarray, ratio: float = 0.33) -> np.ndarray:
    y = curve_cont[:, 1]
    cutoff = y.min() + ratio * (y.max() - y.min())
    region = curve_cont[y >= cutoff]
    if len(region) < 10:
        region = curve_cont
    return region


# ------------------------------------------------------------
# Closed area calculation (original logic, unchanged)
# ------------------------------------------------------------

def compute_closed_area(arch_cont: np.ndarray, ridge_cont: np.ndarray) -> Dict:
    N       = 1000
    arch_rs = resample_equidistant(arch_cont, N)
    ridge_rs= resample_equidistant(ridge_cont, N)

    dA = (np.linalg.norm(arch_rs[0] - ridge_rs[0]) +
          np.linalg.norm(arch_rs[-1]- ridge_rs[-1]))
    dB = (np.linalg.norm(arch_rs[0] - ridge_rs[-1]) +
          np.linalg.norm(arch_rs[-1]- ridge_rs[0]))

    if dA <= dB:
        polygon  = np.vstack([arch_rs, ridge_rs[::-1]])
        conn     = "same-side (L-L, R-R)"
        arch_e   = np.array([arch_rs[0],  arch_rs[-1]])
        ridge_e  = np.array([ridge_rs[0], ridge_rs[-1]])
        ridge_draw = ridge_rs
    else:
        ridge_rs  = ridge_rs[::-1]
        polygon   = np.vstack([arch_rs, ridge_rs[::-1]])
        conn      = "opposite-side (L-R, R-L)"
        arch_e    = np.array([arch_rs[0],  arch_rs[-1]])
        ridge_e   = np.array([ridge_rs[0], ridge_rs[-1]])
        ridge_draw = ridge_rs

    try:
        poly = Polygon(polygon)
        if not poly.is_valid:
            poly = poly.buffer(0)
        area = float(poly.area)
    except Exception:
        x, y = polygon[:, 0], polygon[:, 1]
        area = 0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:]))

    all_pts  = np.vstack([arch_cont, ridge_cont])
    bbox     = ((all_pts[:, 0].max() - all_pts[:, 0].min()) *
                (all_pts[:, 1].max() - all_pts[:, 1].min()))
    norm_area= area / bbox if bbox > 0 else 0

    ta = cKDTree(arch_cont)
    tr = cKDTree(ridge_cont)
    avg_dist = (ta.query(ridge_cont)[0].mean() + tr.query(arch_cont)[0].mean()) / 2

    return {
        'area':           area,
        'normalized_area':norm_area,
        'bbox_area':      float(bbox),
        'avg_distance':   float(avg_dist),
        'connection_type':conn,
        'arch_endpoints': arch_e,
        'ridge_endpoints':ridge_e,
        'polygon':        polygon,
        'arch_draw':      arch_rs,
        'ridge_draw':     ridge_draw,
    }


# ------------------------------------------------------------
# New: Posterior region extraction
# ------------------------------------------------------------

def extract_posterior_region(curve_cont: np.ndarray, ratio: float = 0.30) -> np.ndarray:
    if len(curve_cont) < 10:
        return curve_cont
    
    segs = np.linalg.norm(np.diff(curve_cont, axis=0), axis=1)
    cumlen = np.concatenate([[0], np.cumsum(segs)])
    total = cumlen[-1]
    if total < 1e-6:
        return curve_cont
    
    half_len = total * ratio / 2.0
    left_idx = int(np.searchsorted(cumlen, half_len, side='right'))
    left_idx = max(1, min(left_idx, len(curve_cont) - 1))
    right_start = int(np.searchsorted(cumlen, total - half_len, side='left'))
    right_start = max(0, min(right_start, len(curve_cont) - 2))
    
    left_part = curve_cont[:left_idx]
    right_part = curve_cont[right_start:]
    
    parts = []
    if len(left_part) > 0:
        parts.append(left_part)
    if len(right_part) > 0:
        parts.append(right_part)
    if not parts:
        return curve_cont
    return np.vstack(parts)


# ------------------------------------------------------------
# Improved: Configurable decay similarity index
# ------------------------------------------------------------

def _decay(distance: float, threshold: float, mode: str = 'inverse') -> float:
    """
    Unified decay function. Four modes available:
      - 'inverse'       : 1 / (1 + d/T)       [DEFAULT, most tolerant, never reaches 0]
      - 'exponential'   : exp(-d / (2*T))     [moderate tolerance]
      - 'gaussian'      : exp(-(d/T)^2)       [steep, original]
      - 'lorentzian'    : 1 / (1 + (d/T)^2)   [moderate tolerance]
    """
    if threshold < 1e-6:
        return 1.0 if distance < 1e-6 else 0.0
    ratio = distance / threshold

    if mode == 'inverse':
        return float(1.0 / (1.0 + ratio))
    elif mode == 'exponential':
        return float(np.exp(-ratio / 2.0))
    elif mode == 'gaussian':
        return float(np.exp(-ratio ** 2))
    elif mode == 'lorentzian':
        return float(1.0 / (1.0 + ratio ** 2))
    else:
        raise ValueError(f"Unknown decay mode: {mode}")


def compute_similarity_index(arch_cont: np.ndarray, ridge_cont: np.ndarray,
                             arch_score: np.ndarray, ridge_score: np.ndarray,
                             score_closed: Dict,
                             T_align: float = 250.0,
                             T_contain: float = 200.0,
                             T_post: float = 150.0,
                             T_overall: float = 200.0,
                             decay_mode: str = 'inverse',
                             pcs_penalty_threshold: float = 0.30,
                             penalty_factor: float = 0.5) -> Dict:
    """
    Compute Similarity Index with configurable decay and relaxed thresholds.

    Default thresholds are tuned for 1920 px orthographic projections.
    The 'inverse' decay (1/(1+d/T)) is the most tolerant and recommended default.

    Indicators:
        EAS (0.25): Endpoint alignment
        PCS (0.30): Posterior containment (asymmetric)
        PSS (0.25): Posterior shape adhesion (one-way arch->ridge)
        OAS (0.20): Overall adhesion (one-way arch->ridge)

    Combined: SI = EAS^0.25 * PCS^0.30 * PSS^0.25 * OAS^0.20
    """
    # --- 1. EAS: Endpoint Alignment ---
    arch_e = score_closed['arch_endpoints']
    ridge_e = score_closed['ridge_endpoints']

    d_L = float(np.linalg.norm(arch_e[0] - ridge_e[0]))
    d_R = float(np.linalg.norm(arch_e[1] - ridge_e[1]))
    d_end = (d_L + d_R) / 2.0
    EAS = _decay(d_end, T_align, decay_mode)

    # --- 2. PCS: Posterior Containment (asymmetric) ---
    dy = arch_e[:, 1] - ridge_e[:, 1]
    e = np.maximum(0, dy)
    e_avg = float(np.mean(e))
    e_max = float(np.max(e))

    pcs_avg = _decay(e_avg, T_contain, decay_mode)
    # e_max uses a softer threshold (2*T instead of 1.5*T) to reduce penalty
    pcs_max = _decay(e_max, 2.0 * T_contain, decay_mode)
    PCS = pcs_avg * pcs_max

    # --- 3. PSS: Posterior Shape (arch -> ridge one-way) ---
    arch_post = extract_posterior_region(arch_cont, ratio=0.30)
    ridge_post = extract_posterior_region(ridge_cont, ratio=0.30)

    if len(arch_post) > 0 and len(ridge_post) > 0:
        kdtree_ridge_post = cKDTree(ridge_post)
        d_post = float(kdtree_ridge_post.query(arch_post)[0].mean())
    else:
        d_post = float('inf')
    PSS = _decay(d_post, T_post, decay_mode) if np.isfinite(d_post) else 0.0

    # --- 4. OAS: Overall Adhesion (arch -> ridge one-way) ---
    if len(arch_score) > 0 and len(ridge_score) > 0:
        kdtree_ridge_score = cKDTree(ridge_score)
        d_overall = float(kdtree_ridge_score.query(arch_score)[0].mean())
    else:
        d_overall = float('inf')
    OAS = _decay(d_overall, T_overall, decay_mode) if np.isfinite(d_overall) else 0.0

    # --- Combined Index ---
    SI = (EAS ** 0.25) * (PCS ** 0.30) * (PSS ** 0.25) * (OAS ** 0.20)

    downgrade_triggered = PCS < pcs_penalty_threshold
    if downgrade_triggered:
        SI = SI * penalty_factor

    return {
        'SI': float(SI),
        'EAS': float(EAS),
        'PCS': float(PCS),
        'PSS': float(PSS),
        'OAS': float(OAS),
        'd_end': float(d_end),
        'd_L': d_L,
        'd_R': d_R,
        'd_post': float(d_post),
        'd_overall': float(d_overall),
        'e_avg': e_avg,
        'e_max': e_max,
        'e_left': float(e[0]),
        'e_right': float(e[1]),
        'downgrade_triggered': downgrade_triggered,
        'decay_mode': decay_mode,
    }


# ------------------------------------------------------------
# Visualization (improved lower-right panel)
# ------------------------------------------------------------

def visualize_result(arch_data: CurveData, ridge_data: CurveData,
                     arch_cont: np.ndarray, ridge_cont: np.ndarray,
                     arch_score_pts: np.ndarray, ridge_score_pts: np.ndarray,
                     score: Dict, sim_index: Dict,
                     output_path: str = None):
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # --- Top-left: normalized full continuous curves ---
    ax = axes[0, 0]
    ax.scatter(arch_data.curve_norm[:, 0], arch_data.curve_norm[:, 1],
               c='lightgray', s=1, alpha=0.4, label='Raw pixels')
    ax.plot(arch_cont[:, 0], arch_cont[:, 1],
            '-', c='darkorange', linewidth=2, alpha=0.9, label='Arch (continuous)')
    ax.plot(ridge_cont[:, 0], ridge_cont[:, 1],
            '-', c='steelblue', linewidth=2, alpha=0.9, label='Ridge (continuous)')
    ax.scatter([0], [0], c='red', s=120, marker='^', zorder=6, label='Anchor')
    ax.set_title('Normalized Curves — Gap Bridged & Smoothed')
    ax.legend(fontsize=8)
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()

    # --- Top-right: closed area ---
    ax   = axes[0, 1]
    poly = score['polygon']
    arch_draw  = score['arch_draw']
    ridge_draw = score['ridge_draw']
    arch_e     = score['arch_endpoints']
    ridge_e    = score['ridge_endpoints']

    if len(poly) > 2:
        ax.add_patch(plt.Polygon(poly, alpha=0.22, facecolor='mediumpurple',
                                 edgecolor='indigo', linewidth=1.5))

    ax.plot(arch_draw[:, 0],  arch_draw[:, 1],  '-', c='darkorange',
            linewidth=2.5, alpha=0.9, label='Arch')
    ax.plot(ridge_draw[:, 0], ridge_draw[:, 1], '-', c='limegreen',
            linewidth=2.5, alpha=0.9, label='Ridge')

    ax.scatter(arch_score_pts[:, 0],  arch_score_pts[:, 1],
               c='darkorange', s=3, alpha=0.5, label='Arch scoring')
    ax.scatter(ridge_score_pts[:, 0], ridge_score_pts[:, 1],
               c='limegreen',  s=3, alpha=0.5, label='Ridge scoring')

    ax.scatter(arch_e[:, 0],  arch_e[:, 1],  c='darkorange', s=180,
               marker='D', zorder=7, edgecolors='black', linewidth=1.5)
    ax.scatter(ridge_e[:, 0], ridge_e[:, 1], c='limegreen',  s=180,
               marker='s', zorder=7, edgecolors='black', linewidth=1.5)

    if 'same-side' in score['connection_type']:
        ax.plot([arch_e[0,0], ridge_e[0,0]], [arch_e[0,1], ridge_e[0,1]],
                'r--', linewidth=2, alpha=0.8, label='Connect L')
        ax.plot([arch_e[1,0], ridge_e[1,0]], [arch_e[1,1], ridge_e[1,1]],
                'b--', linewidth=2, alpha=0.8, label='Connect R')
    else:
        ax.plot([arch_e[0,0], ridge_e[1,0]], [arch_e[0,1], ridge_e[1,1]],
                'r--', linewidth=2, alpha=0.8, label='Connect 1')
        ax.plot([arch_e[1,0], ridge_e[0,0]], [arch_e[1,1], ridge_e[0,1]],
                'b--', linewidth=2, alpha=0.8, label='Connect 2')

    ax.scatter([0], [0], c='red', s=120, marker='^', zorder=6)
    ax.set_title(f"Closed Area: {score['area']:.1f} px^2  |  Normalized: {score['normalized_area']:.4f}\n"
                 f"{score['connection_type']}")
    ax.legend(fontsize=7, loc='best')
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()

    # --- Bottom-left: distance distribution ---
    ax = axes[1, 0]
    ta = cKDTree(arch_score_pts)
    tr = cKDTree(ridge_score_pts)
    d_ar = ta.query(ridge_score_pts)[0]
    d_ra = tr.query(arch_score_pts)[0]
    ax.hist(d_ar, bins=50, alpha=0.55, color='orange', label='Arch->Ridge')
    ax.hist(d_ra, bins=50, alpha=0.55, color='lime',   label='Ridge->Arch')
    ax.axvline(score['avg_distance'], color='red', linestyle='--',
               label=f"Mean={score['avg_distance']:.1f}px")
    ax.set_title('Distance Distribution (scoring region)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Bottom-right: similarity index bar chart ---
    ax = axes[1, 1]
    keys = ['SI', 'EAS', 'PCS', 'PSS', 'OAS']
    vals = [sim_index[k] for k in keys]
    labels = ['SI (Combined)', 'EAS (End Align)', 'PCS (Post Contain)',
              'PSS (Post Shape)', 'OAS (Overall)']
    colors = ['#2c3e50', '#e74c3c', '#27ae60', '#f39c12', '#3498db']
    bars = ax.bar(range(5), vals, color=colors, alpha=0.85, width=0.6)

    ax.axhline(0.85, color='red', linestyle='--', linewidth=1.5,
               label='High similarity (0.85)')
    ax.axhline(0.30, color='darkred', linestyle=':', linewidth=1.2, alpha=0.7,
               label='PCS danger (0.30)')

    ax.set_xticks(range(5))
    ax.set_xticklabels(labels, fontsize=8, rotation=15, ha='right')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.05)

    grade = "High Similarity" if sim_index['SI'] >= 0.85 else \
            ("Medium Similarity" if sim_index['SI'] >= 0.60 else "Low Similarity")
    downgrade = " | PCS Forced Downgrade" if sim_index.get('downgrade_triggered') else ""
    mode_info = f" | Decay: {sim_index.get('decay_mode', 'inverse')}"
    ax.set_title(f'Similarity Index: {sim_index["SI"]:.3f} ({grade}){downgrade}{mode_info}\n'
                 f'(higher = more similar)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.02,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
    plt.show()
    return fig


# ------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------

def run_similarity_analysis(arch_path: str, ridge_path: str,
                            output_dir: str = None,
                            sim_thresholds: Dict = None,
                            decay_mode: str = 'inverse',
                            pcs_penalty_threshold: float = 0.30,
                            penalty_factor: float = 0.5,
                            scale: float = 1.0) -> Dict:
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(arch_path)) or '.'
    os.makedirs(output_dir, exist_ok=True)

    # Relaxed defaults for 1920 px orthographic projection
    # Apply global scale factor to all thresholds
    if sim_thresholds is None:
        sim_thresholds = {
            'T_align': 250.0 * scale,
            'T_contain': 200.0 * scale,
            'T_post': 150.0 * scale,
            'T_overall': 200.0 * scale,
        }
    else:
        sim_thresholds = {k: v * scale for k, v in sim_thresholds.items()}

    img_arch  = cv2.imread(arch_path)
    img_ridge = cv2.imread(ridge_path)
    if img_arch is None or img_ridge is None:
        raise ValueError("Unable to load images, please check paths")
    print(f"Image size: Arch {img_arch.shape}  Ridge {img_ridge.shape}")

    # 1. Extract markings
    arch_raw  = extract_lines_from_image(img_arch,  "Arch")
    ridge_raw = extract_lines_from_image(img_ridge, "Ridge")

    # 2. Anchor & directions
    anchor_a, mid_a, perp_a = compute_anchor_and_directions(
        arch_raw['midline'], arch_raw['perp'])
    anchor_r, mid_r, perp_r = compute_anchor_and_directions(
        ridge_raw['midline'], ridge_raw['perp'])

    # 3. Normalization
    arch_norm,  _ = normalize_curve(arch_raw['curve'],  anchor_a, mid_a, perp_a)
    ridge_norm, _ = normalize_curve(ridge_raw['curve'], anchor_r, mid_r, perp_r)

    # 4. Continuization
    print("\nProcessing Arch curve...")
    arch_cont  = prepare_continuous_curve(arch_norm,  smooth_window=31)
    print("Processing Ridge curve...")
    ridge_cont = prepare_continuous_curve(ridge_norm, smooth_window=31)

    # 5. Scoring region
    arch_score  = extract_scoring_region(arch_cont,  ratio=0.33)
    ridge_score = extract_scoring_region(ridge_cont, ratio=0.33)
    print(f"\nScoring region: Arch {len(arch_score)}pts  Ridge {len(ridge_score)}pts")

    # 6. Closed area
    score = compute_closed_area(arch_cont, ridge_cont)

    # 6.5 Similarity index with configurable decay
    sim_index = compute_similarity_index(
        arch_cont, ridge_cont,
        arch_score, ridge_score,
        score,
        T_align=sim_thresholds['T_align'],
        T_contain=sim_thresholds['T_contain'],
        T_post=sim_thresholds['T_post'],
        T_overall=sim_thresholds['T_overall'],
        decay_mode=decay_mode,
        pcs_penalty_threshold=pcs_penalty_threshold,
        penalty_factor=penalty_factor,
    )

    # 7. Data structures
    arch_data = CurveData(
        curve=arch_raw['curve'], midline=arch_raw['midline'],
        perp=arch_raw['perp'],   anchor=anchor_a,
        mid_dir=mid_a, perp_dir=perp_a, curve_norm=arch_norm)
    ridge_data = CurveData(
        curve=ridge_raw['curve'], midline=ridge_raw['midline'],
        perp=ridge_raw['perp'],   anchor=anchor_r,
        mid_dir=mid_r, perp_dir=perp_r, curve_norm=ridge_norm)

    # 8. Visualization
    vis_path = os.path.join(output_dir, "similarity_result.png")
    visualize_result(arch_data, ridge_data,
                     arch_cont, ridge_cont,
                     arch_score, ridge_score,
                     score, sim_index, vis_path)

    # 9. Report
    grade = "High Similarity" if sim_index['SI'] >= 0.85 else \
            ("Medium Similarity" if sim_index['SI'] >= 0.60 else "Low Similarity")

    print(f"\n{'='*60}")
    print(f"Closed area       : {score['area']:.2f} px^2")
    print(f"Normalized area   : {score['normalized_area']:.4f}")
    print(f"Average distance  : {score['avg_distance']:.2f} px")
    print(f"Connection type   : {score['connection_type']}")
    print(f"{'-'*60}")
    print(f"Decay mode        : {decay_mode}")
    print(f"Threshold scale   : {scale:.2f}x")
    print(f"Similarity Index SI : {sim_index['SI']:.3f}  [{grade}]")
    print(f"  EAS (End Align) : {sim_index['EAS']:.3f}  (d_end={sim_index['d_end']:.1f}px)")
    print(f"  PCS (Post Contain): {sim_index['PCS']:.3f}  (e_avg={sim_index['e_avg']:.1f}px, e_max={sim_index['e_max']:.1f}px)")
    print(f"  PSS (Post Shape): {sim_index['PSS']:.3f}  (d_post={sim_index['d_post']:.1f}px)")
    print(f"  OAS (Overall)   : {sim_index['OAS']:.3f}  (d_overall={sim_index['d_overall']:.1f}px)")
    if sim_index['downgrade_triggered']:
        print(f"  ! PCS < {pcs_penalty_threshold}, forced downgrade applied (x{penalty_factor})")
    print(f"{'='*60}")

    result = {**score, **sim_index, 'grade': grade}
    return result


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description='Dental-Edentulous Curve Similarity (Improved)')
    p.add_argument('arch_image',  help='Dental arch marked projection image')
    p.add_argument('ridge_image', help='Edentulous ridge marked projection image')
    p.add_argument('--output', '-o', dest='output_dir', default=None,
                   help='Output directory (default: same as input images)')

    # Thresholds (relaxed defaults for 1920 px)
    p.add_argument('--t-align',    type=float, default=250.0,
                   help='Endpoint alignment threshold px (default 250)')
    p.add_argument('--t-contain',  type=float, default=200.0,
                   help='Posterior containment threshold px (default 200)')
    p.add_argument('--t-post',     type=float, default=150.0,
                   help='Posterior shape threshold px (default 150)')
    p.add_argument('--t-overall',  type=float, default=200.0,
                   help='Overall adhesion threshold px (default 200)')

    # Global scale factor (multiply all thresholds)
    p.add_argument('--scale',      type=float, default=1.0,
                   help='Global threshold scaling factor (default 1.0, try 1.5 or 2.0 if scores are too low)')

    # Decay mode selection
    p.add_argument('--decay-mode', choices=['inverse', 'exponential', 'gaussian', 'lorentzian'],
                   default='inverse',
                   help='Score decay function (default: inverse, most tolerant)')

    # PCS penalty settings
    p.add_argument('--pcs-penalty', type=float, default=0.30,
                   help='PCS threshold below which SI is penalized (default 0.30)')
    p.add_argument('--penalty-factor', type=float, default=0.5,
                   help='Multiplier applied to SI when PCS is below threshold (default 0.5)')

    args = p.parse_args()

    sim_thresholds = {
        'T_align': args.t_align,
        'T_contain': args.t_contain,
        'T_post': args.t_post,
        'T_overall': args.t_overall,
    }

    result = run_similarity_analysis(
        args.arch_image, args.ridge_image,
        args.output_dir, sim_thresholds,
        decay_mode=args.decay_mode,
        pcs_penalty_threshold=args.pcs_penalty,
        penalty_factor=args.penalty_factor,
        scale=args.scale,
    )

    print("\nResult details:")
    for k, v in result.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif isinstance(v, np.ndarray):
            print(f"  {k}: array{v.shape}")
        else:
            print(f"  {k}: {v}")