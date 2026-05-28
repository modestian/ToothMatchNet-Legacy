"""Batch geometry verification from existing marked PNG images.

Example:
    python GeometryVerification/batch_verify.py ^
      --pairs GeometryVerification/pairs_template.csv ^
      --output-dir GeometryVerification/results ^
      --save-viz
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))


DEFAULT_SECTIONS = (5.0, 10.0, 15.0, 20.0, 25.0)


def parse_sections(value: str) -> List[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    return str(value)


def read_pairs(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def find_image_for_sample(
    row: Dict[str, str],
    *,
    data_root: Optional[Path],
    sample_col: str,
    split_col: str,
    glob_pattern: str,
) -> Optional[Path]:
    if data_root is None:
        return None

    sample_id = row.get(sample_col, "").strip()
    split = row.get(split_col, "").strip()
    if not sample_id:
        return None

    candidate_dirs = []
    if split:
        candidate_dirs.append((data_root / split / sample_id, True))
    candidate_dirs.append((data_root / sample_id, True))
    if split:
        candidate_dirs.append((data_root / split, False))
    candidate_dirs.append((data_root, False))

    for root, is_sample_dir in candidate_dirs:
        if not root.exists():
            continue
        direct = sorted(root.glob(glob_pattern))
        if direct and is_sample_dir:
            return direct[0]
        recursive = sorted(
            p for p in root.rglob(glob_pattern)
            if is_sample_dir or sample_id in str(p)
        )
        if recursive:
            return recursive[0]
    return None


def resolve_image_path(
    row: Dict[str, str],
    *,
    explicit_col: str,
    data_root: Optional[Path],
    sample_col: str,
    split_col: str,
    glob_pattern: str,
) -> Optional[Path]:
    raw = row.get(explicit_col, "").strip()
    if raw:
        # Manifests may be generated on Windows and then run on Linux servers.
        # Normalize separators so paths like Data_Projection\tooth\023.png work
        # on both systems.
        raw = raw.replace("\\", "/")
        path = Path(raw)
        return path if path.is_absolute() else Path.cwd() / path
    return find_image_for_sample(
        row,
        data_root=data_root,
        sample_col=sample_col,
        split_col=split_col,
        glob_pattern=glob_pattern,
    )


def summarize(rows: List[Dict[str, str]]) -> Dict:
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    fail_rows = [r for r in rows if r.get("status") != "ok"]

    def numeric(col: str) -> List[float]:
        vals = []
        for r in ok_rows:
            try:
                vals.append(float(r[col]))
            except Exception:
                pass
        return vals

    summary = {
        "total_pairs": len(rows),
        "ok_pairs": len(ok_rows),
        "failed_pairs": len(fail_rows),
        "failure_examples": [
            {"sample_id": r.get("sample_id", ""), "error": r.get("error", "")}
            for r in fail_rows[:10]
        ],
        "metrics": {},
    }

    for col in [
        "similarity_index",
        "chamfer_mean_mm",
        "curve_p95_mm",
        "width_mae_mm",
        "area_between_mm2",
        "normalized_area",
    ]:
        vals = numeric(col)
        if vals:
            summary["metrics"][col] = {
                "mean": sum(vals) / len(vals),
                "min": min(vals),
                "max": max(vals),
            }

    return summary


def run_batch(args: argparse.Namespace) -> None:
    try:
        from GeometryVerification.image_extraction import extract_markings_from_image
        from GeometryVerification.metrics import compute_geometry_metrics
        from GeometryVerification.visualize import save_alignment_plot
    except ModuleNotFoundError as exc:
        missing = exc.name or str(exc)
        raise SystemExit(
            f"Missing dependency: {missing}\n"
            "Install project dependencies first:\n"
            "  pip install -r requirements.txt"
        ) from exc

    pairs_path = Path(args.pairs)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = output_dir / "visualizations"
    data_root = Path(args.data_root) if args.data_root else None
    sections = parse_sections(args.sections)

    rows = read_pairs(pairs_path)
    if args.limit:
        rows = rows[: args.limit]

    result_rows: List[Dict[str, str]] = []
    fieldnames = set()

    for i, row in enumerate(rows, start=1):
        sample_id = row.get(args.sample_col, f"pair_{i:04d}").strip() or f"pair_{i:04d}"
        result = dict(row)
        result.setdefault("sample_id", sample_id)

        try:
            tooth_path = resolve_image_path(
                row,
                explicit_col=args.tooth_col,
                data_root=data_root,
                sample_col=args.sample_col,
                split_col=args.split_col,
                glob_pattern=args.tooth_glob,
            )
            eden_path = resolve_image_path(
                row,
                explicit_col=args.eden_col,
                data_root=data_root,
                sample_col=args.sample_col,
                split_col=args.split_col,
                glob_pattern=args.eden_glob,
            )
            if tooth_path is None or not tooth_path.exists():
                raise FileNotFoundError(f"Tooth image not found for {sample_id}: {tooth_path}")
            if eden_path is None or not eden_path.exists():
                raise FileNotFoundError(f"Edentulous image not found for {sample_id}: {eden_path}")

            tooth = extract_markings_from_image(tooth_path, pixels_per_mm=args.pixels_per_mm)
            eden = extract_markings_from_image(eden_path, pixels_per_mm=args.pixels_per_mm)
            metrics = compute_geometry_metrics(
                tooth.curve_mm,
                eden.curve_mm,
                sections_mm=sections,
                bin_half_width=args.bin_half_width,
            )

            result.update(
                {
                    "status": "ok",
                    "error": "",
                    "tooth_image": str(tooth_path),
                    "eden_image": str(eden_path),
                    "similarity_index": metrics.similarity_index,
                    "chamfer_mean_mm": metrics.chamfer_mean_mm,
                    "curve_p95_mm": metrics.curve_p95_mm,
                    "curve_max_mm": metrics.curve_max_mm,
                    "width_mae_mm": metrics.width_mae_mm,
                    "width_max_error_mm": metrics.width_max_error_mm,
                    "area_between_mm2": metrics.area_between_mm2,
                    "normalized_area": metrics.normalized_area,
                    "valid_width_sections": metrics.valid_width_sections,
                }
            )
            for k, v in tooth.quality.items():
                result[f"tooth_{k}"] = v
            for k, v in eden.quality.items():
                result[f"eden_{k}"] = v
            for k, v in metrics.details.items():
                result[k] = v

            if args.save_viz:
                save_alignment_plot(
                    tooth.curve_mm,
                    eden.curve_mm,
                    viz_dir / f"{sample_id}_alignment.png",
                    title=sample_id,
                    similarity_index=metrics.similarity_index,
                )
        except Exception as exc:
            result.update({"status": "failed", "error": str(exc)})

        result_rows.append({k: as_text(v) for k, v in result.items()})
        fieldnames.update(result_rows[-1].keys())
        print(f"[{i}/{len(rows)}] {sample_id}: {result_rows[-1].get('status')}")

    preferred = [
        "sample_id",
        "split",
        "label",
        "tooth_id",
        "eden_id",
        "tooth_image",
        "eden_image",
        "status",
        "error",
        "similarity_index",
        "chamfer_mean_mm",
        "curve_p95_mm",
        "width_mae_mm",
        "area_between_mm2",
        "normalized_area",
    ]
    ordered_fields = [f for f in preferred if f in fieldnames] + sorted(fieldnames - set(preferred))

    out_csv = output_dir / "geometry_results.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=ordered_fields)
        writer.writeheader()
        writer.writerows(result_rows)

    summary = summarize(result_rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSaved results: {out_csv}")
    print(f"Saved summary: {output_dir / 'summary.json'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch geometry verification from marked PNGs.")
    parser.add_argument("--pairs", required=True, help="CSV with at least sample_id plus image paths or resolvable sample dirs.")
    parser.add_argument("--output-dir", required=True, help="Directory for geometry_results.csv and visualizations.")
    parser.add_argument("--data-root", default="", help="Optional root used when image path columns are absent.")
    parser.add_argument("--sample-col", default="sample_id")
    parser.add_argument("--split-col", default="split")
    parser.add_argument("--tooth-col", default="tooth_image")
    parser.add_argument("--eden-col", default="eden_image")
    parser.add_argument("--tooth-glob", default="*tooth*marked*.png", help="Used under data-root when tooth_image is absent.")
    parser.add_argument("--eden-glob", default="*eden*marked*.png", help="Used under data-root when eden_image is absent.")
    parser.add_argument("--pixels-per-mm", type=float, default=20.0)
    parser.add_argument("--sections", default="5,10,15,20,25", help="Comma-separated y sections in mm.")
    parser.add_argument("--bin-half-width", type=float, default=0.75)
    parser.add_argument("--limit", type=int, default=0, help="Optional first-N debug limit.")
    parser.add_argument("--save-viz", action="store_true", help="Save per-pair alignment PNGs.")
    return parser


if __name__ == "__main__":
    run_batch(build_parser().parse_args())
