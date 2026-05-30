"""Generate Fig. 5(d): area-based discrepancy and HD95 illustration.

Example:
    python PaperGeometryVerification/make_fig5d_area_hd95.py ^
      --pairs GeometryVerification/pairs_dataset_simplified_usable.csv ^
      --sample-id sample_0002 ^
      --output docs/IEEE/fig5d_area_hd95.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from GeometryVerification.image_extraction import extract_markings_from_image
from GeometryVerification.metrics import prepare_continuous_curve
from PaperGeometryVerification.paper_metrics import (
    compute_paper_geometry_metrics,
    width_bounds_at_y,
)


def read_pairs(path: Path) -> list[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def resolve_path(value: str) -> Path:
    path = Path(value.replace("\\", "/"))
    return path if path.is_absolute() else Path.cwd() / path


def choose_row(rows: list[Dict[str, str]], sample_id: str) -> Dict[str, str]:
    if sample_id:
        for row in rows:
            if row.get("sample_id") == sample_id:
                return row
        raise ValueError(f"sample_id not found: {sample_id}")

    # Prefer a visually informative non-compatible sample with high area error.
    # sample_0002 is available in the current project manifest.
    for row in rows:
        if row.get("sample_id") == "sample_0002":
            return row
    return rows[0]


def nearest_hd95_segment(
    source: np.ndarray,
    target: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    tree = cKDTree(target)
    dists, idx = tree.query(source, k=1)
    rank = int(np.clip(round(0.95 * (len(dists) - 1)), 0, len(dists) - 1))
    order = np.argsort(dists)
    source_idx = order[rank]
    return source[source_idx], target[idx[source_idx]], float(dists[source_idx])


def make_figure(args: argparse.Namespace) -> None:
    rows = read_pairs(Path(args.pairs))
    row = choose_row(rows, args.sample_id)

    tooth_path = resolve_path(row[args.tooth_col])
    eden_path = resolve_path(row[args.eden_col])
    tooth = extract_markings_from_image(tooth_path, pixels_per_mm=args.pixels_per_mm)
    eden = extract_markings_from_image(eden_path, pixels_per_mm=args.pixels_per_mm)

    tooth_curve = prepare_continuous_curve(tooth.curve_mm)
    ridge_curve = prepare_continuous_curve(eden.curve_mm)
    metrics = compute_paper_geometry_metrics(
        tooth.curve_mm,
        eden.curve_mm,
        bin_half_width=args.bin_half_width,
        step_mm=args.step_mm,
        support_margin_mm=args.support_margin_mm,
        extreme_max_mm=args.extreme_max_mm,
    )

    y_min = max(float(np.min(tooth_curve[:, 1])), float(np.min(ridge_curve[:, 1])))
    y_max = min(float(np.max(tooth_curve[:, 1])), float(np.max(ridge_curve[:, 1])))
    ys = np.linspace(y_min, y_max, args.sections)

    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot(ridge_curve[:, 0], ridge_curve[:, 1], color="#2f80ed", linewidth=2.4, label="Residual ridge")
    ax.plot(tooth_curve[:, 0], tooth_curve[:, 1], color="#d94b35", linewidth=2.4, label="Dental arch")

    first_area_label = True
    for y in ys:
        tooth_bounds = width_bounds_at_y(tooth_curve, float(y), bin_half_width=args.bin_half_width)
        ridge_bounds = width_bounds_at_y(ridge_curve, float(y), bin_half_width=args.bin_half_width)
        if tooth_bounds is None or ridge_bounds is None:
            continue
        tooth_left, tooth_right = tooth_bounds
        ridge_left, ridge_right = ridge_bounds

        left0, left1 = sorted([tooth_left, ridge_left])
        right0, right1 = sorted([tooth_right, ridge_right])
        label = "Width-envelope discrepancy" if first_area_label else None
        ax.plot([tooth_left, tooth_right], [y, y], color="#d94b35", alpha=0.28, linewidth=1.0)
        ax.plot([ridge_left, ridge_right], [y, y], color="#2f80ed", alpha=0.28, linewidth=1.0)
        ax.fill_betweenx([y - 0.14, y + 0.14], left0, left1, color="#8f67d6", alpha=0.28, label=label)
        ax.fill_betweenx([y - 0.14, y + 0.14], right0, right1, color="#8f67d6", alpha=0.28)
        first_area_label = False

    p_tooth, p_ridge, d_to_ridge = nearest_hd95_segment(tooth_curve, ridge_curve)
    p_ridge2, p_tooth2, d_to_tooth = nearest_hd95_segment(ridge_curve, tooth_curve)
    if d_to_ridge >= d_to_tooth:
        p0, p1, d_show = p_tooth, p_ridge, d_to_ridge
    else:
        p0, p1, d_show = p_ridge2, p_tooth2, d_to_tooth

    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#111111", linewidth=2.0, linestyle="--", label="Representative HD95 distance")
    ax.scatter([p0[0], p1[0]], [p0[1], p1[1]], color="#111111", s=24, zorder=5)

    ax.axvline(0, color="#555555", linestyle=":", linewidth=1.0)
    ax.axhline(0, color="#888888", linestyle=":", linewidth=0.9)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Left-right axis (mm)", fontsize=9)
    ax.set_ylabel("Anterior-posterior axis (mm)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.22)

    text = (
        f"$A_W$={metrics.width_area_mm2:.1f} mm$^2$\n"
        f"$A_N$={metrics.normalized_width_area:.4f}\n"
        f"$d_{{HD95}}$={metrics.hd95_mm:.2f} mm\n"
        f"$d_{{max}}$={metrics.dmax_mm:.2f} mm"
    )
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.92},
    )

    ax.legend(loc="lower right", fontsize=7, framealpha=0.92)
    ax.set_title(row.get("sample_id", ""), fontsize=10)
    fig.tight_layout(pad=0.7)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved Fig. 5(d): {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Fig. 5(d) area/HD95 illustration.")
    parser.add_argument("--pairs", default="GeometryVerification/pairs_dataset_simplified_usable.csv")
    parser.add_argument("--sample-id", default="sample_0002")
    parser.add_argument("--output", default="docs/IEEE/fig5d_area_hd95.png")
    parser.add_argument("--tooth-col", default="tooth_image")
    parser.add_argument("--eden-col", default="eden_image")
    parser.add_argument("--pixels-per-mm", type=float, default=20.0)
    parser.add_argument("--bin-half-width", type=float, default=0.75)
    parser.add_argument("--step-mm", type=float, default=1.0)
    parser.add_argument("--support-margin-mm", type=float, default=1.0)
    parser.add_argument("--extreme-max-mm", type=float, default=12.0)
    parser.add_argument("--sections", type=int, default=12)
    return parser


if __name__ == "__main__":
    make_figure(build_parser().parse_args())

