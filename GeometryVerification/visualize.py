"""Visualization helpers for geometry verification."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from GeometryVerification.metrics import prepare_continuous_curve


def save_alignment_plot(
    tooth_curve_mm: np.ndarray,
    ridge_curve_mm: np.ndarray,
    output_path: Path,
    *,
    title: str = "",
    similarity_index: Optional[float] = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tooth_cont = prepare_continuous_curve(tooth_curve_mm)
    ridge_cont = prepare_continuous_curve(ridge_curve_mm)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(tooth_curve_mm[:, 0], tooth_curve_mm[:, 1], c="lightgray", s=1, alpha=0.35, label="raw pixels")
    ax.plot(tooth_cont[:, 0], tooth_cont[:, 1], "-", c="darkorange", linewidth=2.0, alpha=0.9, label="dental arch")
    ax.plot(ridge_cont[:, 0], ridge_cont[:, 1], "-", c="steelblue", linewidth=2.0, alpha=0.9, label="edentulous ridge")
    ax.scatter([0], [0], c="red", s=90, marker="^", zorder=6, label="anchor")
    ax.axhline(0, color="green", linestyle="--", linewidth=1.0, alpha=0.8, label="incisal anchor")
    ax.axvline(0, color="blue", linestyle="--", linewidth=1.0, alpha=0.8, label="midline")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    if similarity_index is not None:
        title = f"{title} | SI={similarity_index:.1f}%".strip(" |")
    ax.set_title(title or "Geometry alignment")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
