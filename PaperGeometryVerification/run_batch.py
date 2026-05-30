"""Batch runner for paper-oriented geometry verification.

Example:
    python PaperGeometryVerification/run_batch.py ^
      --pairs GeometryVerification/pairs_dataset_simplified_usable.csv ^
      --output-dir PaperGeometryVerification/results_dataset_simplified
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from GeometryVerification.image_extraction import extract_markings_from_image
from PaperGeometryVerification.paper_metrics import compute_paper_geometry_metrics


def as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    return str(value)


def read_pairs(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def resolve_image_path(row: Dict[str, str], column: str) -> Path:
    raw = row.get(column, "").strip()
    if not raw:
        raise FileNotFoundError(f"Missing image column: {column}")
    raw = raw.replace("\\", "/")
    path = Path(raw)
    return path if path.is_absolute() else Path.cwd() / path


def numeric_summary(rows: List[Dict[str, str]], columns: List[str]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    for col in columns:
        vals = []
        for row in ok_rows:
            try:
                vals.append(float(row[col]))
            except Exception:
                continue
        if vals:
            summary[col] = {
                "mean": float(sum(vals) / len(vals)),
                "min": float(min(vals)),
                "max": float(max(vals)),
            }
    return summary


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = output_dir / "visualizations"
    rows = read_pairs(Path(args.pairs))
    if args.limit:
        rows = rows[: args.limit]

    result_rows: List[Dict[str, str]] = []
    fieldnames = set()

    for idx, row in enumerate(rows, start=1):
        sample_id = row.get(args.sample_col, f"pair_{idx:04d}").strip() or f"pair_{idx:04d}"
        result = dict(row)
        result.setdefault("sample_id", sample_id)
        try:
            tooth_path = resolve_image_path(row, args.tooth_col)
            eden_path = resolve_image_path(row, args.eden_col)
            if not tooth_path.exists():
                raise FileNotFoundError(f"Tooth image not found: {tooth_path}")
            if not eden_path.exists():
                raise FileNotFoundError(f"Edentulous image not found: {eden_path}")

            tooth = extract_markings_from_image(tooth_path, pixels_per_mm=args.pixels_per_mm)
            eden = extract_markings_from_image(eden_path, pixels_per_mm=args.pixels_per_mm)
            metrics = compute_paper_geometry_metrics(
                tooth.curve_mm,
                eden.curve_mm,
                bin_half_width=args.bin_half_width,
                step_mm=args.step_mm,
                support_margin_mm=args.support_margin_mm,
                extreme_max_mm=args.extreme_max_mm,
            )

            result.update(
                {
                    "status": "ok",
                    "error": "",
                    "tooth_image": str(tooth_path),
                    "eden_image": str(eden_path),
                    "chamfer_mean_mm": metrics.chamfer_mean_mm,
                    "hd95_mm": metrics.hd95_mm,
                    "dmax_mm": metrics.dmax_mm,
                    "width_area_mm2": metrics.width_area_mm2,
                    "normalized_width_area": metrics.normalized_width_area,
                    "out_support_ratio": metrics.out_support_ratio,
                    "support_excess_mean_mm": metrics.support_excess_mean_mm,
                    "valid_support_sections": metrics.valid_support_sections,
                    "geo_discrepancy_score": metrics.geo_discrepancy_score,
                    "reliability_score": metrics.reliability_score,
                    "flag_extreme_local_discrepancy": int(metrics.flag_extreme_local_discrepancy),
                }
            )
            for key, value in tooth.quality.items():
                result[f"tooth_{key}"] = value
            for key, value in eden.quality.items():
                result[f"eden_{key}"] = value
            for key, value in metrics.details.items():
                result[key] = value

            if args.save_viz:
                try:
                    from PaperGeometryVerification.visualize import save_paper_alignment_plot
                except ModuleNotFoundError as exc:
                    raise ModuleNotFoundError(
                        "Visualization requested with --save-viz, but "
                        "PaperGeometryVerification/visualize.py is missing. "
                        "Please sync the full PaperGeometryVerification directory."
                    ) from exc
                save_paper_alignment_plot(
                    tooth.curve_mm,
                    eden.curve_mm,
                    viz_dir / f"{sample_id}_paper_geometry.png",
                    sample_id=sample_id,
                    metrics=metrics,
                )
        except Exception as exc:
            result.update({"status": "failed", "error": str(exc)})

        row_text = {key: as_text(value) for key, value in result.items()}
        result_rows.append(row_text)
        fieldnames.update(row_text.keys())
        print(f"[{idx}/{len(rows)}] {sample_id}: {row_text.get('status')}")

    preferred = [
        "sample_id",
        "split",
        "label",
        "category",
        "tooth_id",
        "eden_id",
        "tooth_image",
        "eden_image",
        "status",
        "error",
        "geo_discrepancy_score",
        "reliability_score",
        "normalized_width_area",
        "width_area_mm2",
        "hd95_mm",
        "dmax_mm",
        "out_support_ratio",
        "support_excess_mean_mm",
        "flag_extreme_local_discrepancy",
    ]
    ordered_fields = [f for f in preferred if f in fieldnames] + sorted(fieldnames - set(preferred))

    out_csv = output_dir / "paper_geometry_results.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=ordered_fields)
        writer.writeheader()
        writer.writerows(result_rows)

    ok_count = sum(1 for r in result_rows if r.get("status") == "ok")
    summary = {
        "total_pairs": len(result_rows),
        "ok_pairs": ok_count,
        "failed_pairs": len(result_rows) - ok_count,
        "metrics": numeric_summary(
            result_rows,
            [
                "geo_discrepancy_score",
                "reliability_score",
                "normalized_width_area",
                "width_area_mm2",
                "hd95_mm",
                "dmax_mm",
                "out_support_ratio",
                "support_excess_mean_mm",
            ],
        ),
    }
    out_json = output_dir / "summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSaved results: {out_csv}")
    print(f"Saved summary: {out_json}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run paper-oriented geometry verification.")
    parser.add_argument("--pairs", required=True, help="Pair manifest CSV.")
    parser.add_argument("--output-dir", required=True, help="Directory for paper_geometry_results.csv.")
    parser.add_argument("--sample-col", default="sample_id")
    parser.add_argument("--tooth-col", default="tooth_image")
    parser.add_argument("--eden-col", default="eden_image")
    parser.add_argument("--pixels-per-mm", type=float, default=20.0)
    parser.add_argument("--bin-half-width", type=float, default=0.75)
    parser.add_argument("--step-mm", type=float, default=1.0)
    parser.add_argument("--support-margin-mm", type=float, default=1.0)
    parser.add_argument("--extreme-max-mm", type=float, default=12.0)
    parser.add_argument("--limit", type=int, default=0, help="Optional first-N debug limit.")
    parser.add_argument("--save-viz", action="store_true", help="Save per-pair paper geometry QC figures.")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
