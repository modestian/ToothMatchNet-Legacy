"""Generate a compact paper-oriented report from paper_geometry_results.csv."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Dict, Iterable, List

import numpy as np
from scipy.stats import spearmanr


DEFAULT_METRICS = [
    "geo_discrepancy_score",
    "reliability_score",
    "normalized_width_area",
    "width_area_mm2",
    "hd95_mm",
    "dmax_mm",
    "out_support_ratio",
]


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def usable_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    return [r for r in rows if r.get("status", "ok") == "ok"]


def to_float(row: Dict[str, str], column: str) -> float:
    try:
        return float(row[column])
    except Exception:
        return float("nan")


def summarize_values(values: List[float]) -> str:
    values = sorted(v for v in values if math.isfinite(v))
    if not values:
        return "n=0"
    q1 = values[len(values) // 4]
    q3 = values[(3 * len(values)) // 4]
    return (
        f"n={len(values)}, mean={mean(values):.4g}, median={median(values):.4g}, "
        f"Q1={q1:.4g}, Q3={q3:.4g}, min={values[0]:.4g}, max={values[-1]:.4g}"
    )


def auc_score(labels: List[int], scores: List[float]) -> float:
    pairs = sorted((s, y) for y, s in zip(labels, scores) if math.isfinite(s))
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        rank_sum += avg_rank * sum(1 for k in range(i, j) if pairs[k][1] == 1)
        i = j
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def write_report(args: argparse.Namespace) -> None:
    rows = usable_rows(read_csv(Path(args.results)))
    lines: List[str] = [
        "# Paper Geometry Verification Report",
        "",
        f"- Results file: `{args.results}`",
        f"- Usable rows: `{len(rows)}`",
    ]

    if rows and args.label_col in rows[0]:
        labels = []
        for r in rows:
            try:
                labels.append(int(float(r[args.label_col])))
            except Exception:
                labels.append(-1)
        lines.append(f"- Label counts: `{dict(Counter(labels))}`")

    lines.extend(["", "## Metric Distributions", ""])
    for metric in DEFAULT_METRICS:
        if not rows or metric not in rows[0]:
            continue
        lines.append(f"### `{metric}`")
        all_values = [to_float(r, metric) for r in rows]
        lines.append(f"- All: {summarize_values(all_values)}")
        if args.label_col in rows[0]:
            for label in [0, 1]:
                vals = [
                    to_float(r, metric)
                    for r in rows
                    if r.get(args.label_col, "") not in ("", None)
                    and int(float(r[args.label_col])) == label
                ]
                lines.append(f"- Label {label}: {summarize_values(vals)}")

        if args.label_col in rows[0]:
            y = []
            s = []
            for r in rows:
                try:
                    y.append(int(float(r[args.label_col])))
                    value = to_float(r, metric)
                    if metric == "reliability_score":
                        s.append(value)
                    else:
                        s.append(-value)
                except Exception:
                    pass
            if len(set(y)) == 2:
                lines.append(f"- AUC using this metric alone: `{auc_score(y, s):.4f}`")
        lines.append("")

    if rows and args.net_prob_col in rows[0]:
        usable = [
            r
            for r in rows
            if math.isfinite(to_float(r, args.net_prob_col))
            and math.isfinite(to_float(r, "geo_discrepancy_score"))
        ]
        if usable:
            net = np.asarray([to_float(r, args.net_prob_col) for r in usable], dtype=float)
            geo = np.asarray([to_float(r, "geo_discrepancy_score") for r in usable], dtype=float)
            corr, p_value = spearmanr(net, geo)
            lines.extend(
                [
                    "## Network-Geometry Relationship",
                    "",
                    f"- Spearman correlation between `{args.net_prob_col}` and `geo_discrepancy_score`: `{corr:.4f}`",
                    f"- p-value: `{p_value:.4g}`",
                    "",
                ]
            )

            if args.label_col in rows[0]:
                groups = {"TP": [], "TN": [], "FP": [], "FN": []}
                for r in usable:
                    label = int(float(r[args.label_col]))
                    pred = int(to_float(r, args.net_prob_col) >= args.net_threshold)
                    if pred == 1 and label == 1:
                        groups["TP"].append(r)
                    elif pred == 0 and label == 0:
                        groups["TN"].append(r)
                    elif pred == 1 and label == 0:
                        groups["FP"].append(r)
                    else:
                        groups["FN"].append(r)
                lines.extend(["### Network Outcome Groups", ""])
                for name, group_rows in groups.items():
                    vals = [to_float(r, "geo_discrepancy_score") for r in group_rows]
                    lines.append(f"- `{name}` geo discrepancy: {summarize_values(vals)}")
                lines.append("")

    lines.extend(
        [
            "## Reporting Note",
            "",
            "These metrics should be reported as post-hoc geometric plausibility evidence. "
            "They are not proof of clinical correctness and should not be presented as a replacement classifier.",
        ]
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report: {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze paper geometry results.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", default="PaperGeometryVerification/results/analysis_report.md")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--net-prob-col", default="net_prob")
    parser.add_argument("--net-threshold", type=float, default=0.5)
    return parser


if __name__ == "__main__":
    write_report(build_parser().parse_args())

