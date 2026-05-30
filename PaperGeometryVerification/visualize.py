"""Visualization helpers for paper-oriented geometry verification."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from GeometryVerification.metrics import prepare_continuous_curve
from PaperGeometryVerification.paper_metrics import PaperGeometryMetrics


def save_paper_alignment_plot(
    tooth_curve_mm: np.ndarray,
    ridge_curve_mm: np.ndarray,
    output_path: Path,
    *,
    sample_id: str = "",
    metrics: Optional[PaperGeometryMetrics] = None,
) -> None:
    """Save a compact QC figure for aligned tooth/ridge curves."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    tooth_eval = prepare_continuous_curve(tooth_curve_mm)
    ridge_eval = prepare_continuous_curve(ridge_curve_mm)

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.plot(ridge_eval[:, 0], ridge_eval[:, 1], color="#2f80ed", linewidth=2.2, label="Residual ridge")
    ax.plot(tooth_eval[:, 0], tooth_eval[:, 1], color="#d94b35", linewidth=2.2, label="Dental arch")

    y_min = max(float(np.min(tooth_eval[:, 1])), float(np.min(ridge_eval[:, 1])))
    y_max = min(float(np.max(tooth_eval[:, 1])), float(np.max(ridge_eval[:, 1])))
    if y_max > y_min:
        ax.axhspan(y_min, y_max, color="#e8eef7", alpha=0.35, label="Shared evaluation range")

    ax.axvline(0, color="#444444", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.axhline(0, color="#777777", linestyle=":", linewidth=1.0, alpha=0.6)
    ax.scatter([0], [0], marker="+", s=80, color="#111111", zorder=5)

    title = sample_id or "Paper geometry verification"
    ax.set_title(title)
    ax.set_xlabel("Left-right axis (mm)")
    ax.set_ylabel("Anterior-posterior axis (mm)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9)

    if metrics is not None:
        text = (
            f"A_norm = {metrics.normalized_width_area:.4f}\n"
            f"HD95 = {metrics.hd95_mm:.2f} mm\n"
            f"Dmax = {metrics.dmax_mm:.2f} mm\n"
            f"Out = {metrics.out_support_ratio:.2f}\n"
            f"E_geo = {metrics.geo_discrepancy_score:.1f}"
        )
        ax.text(
            0.02,
            0.98,
            text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.9},
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

