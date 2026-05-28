"""Analyze geometry-verification results for reporting and threshold selection."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def usable_rows(rows: List[Dict[str, str]], label_col: str, score_col: str) -> List[Dict[str, str]]:
    out = []
    for r in rows:
        if r.get("status", "ok") != "ok":
            continue
        try:
            int(float(r[label_col]))
            float(r[score_col])
        except Exception:
            continue
        out.append(r)
    return out


def arrays(rows: List[Dict[str, str]], label_col: str, score_col: str) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray([int(float(r[label_col])) for r in rows], dtype=int)
    s = np.asarray([float(r[score_col]) for r in rows], dtype=float)
    return y, s


def best_threshold_by_f1(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    thresholds = np.unique(scores)
    best_t = float(thresholds[0])
    best_f1 = -1.0
    for t in thresholds:
        pred = scores >= t
        val = f1_score(y_true, pred, zero_division=0)
        if val > best_f1:
            best_f1 = float(val)
            best_t = float(t)
    return best_t, best_f1


def metric_block(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    block = {
        "n": float(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }
    if len(np.unique(y_true)) > 1:
        block["roc_auc"] = float(roc_auc_score(y_true, scores))
        block["pr_auc"] = float(average_precision_score(y_true, scores))
    return block


def split_rows(rows: List[Dict[str, str]], split_col: str, split_name: str) -> List[Dict[str, str]]:
    return [r for r in rows if r.get(split_col, "") == split_name]


def leakage_report(rows: List[Dict[str, str]], split_col: str, id_col: str) -> List[str]:
    if not id_col or id_col not in rows[0]:
        return []

    by_split: Dict[str, set] = {}
    for r in rows:
        split = r.get(split_col, "")
        value = r.get(id_col, "")
        if not split or not value:
            continue
        by_split.setdefault(split, set()).add(value)

    lines = []
    splits = sorted(by_split)
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            overlap = by_split[a] & by_split[b]
            lines.append(f"- `{id_col}` overlap {a} vs {b}: {len(overlap)}")
    return lines


def write_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    rows = usable_rows(read_csv(Path(args.results)), args.label_col, args.score_col)
    if not rows:
        raise SystemExit("No usable rows with status=ok, label, and score.")

    if args.lower_is_better:
        for r in rows:
            r[args.score_col] = str(-float(r[args.score_col]))

    dev = split_rows(rows, args.split_col, args.dev_split)
    test = split_rows(rows, args.split_col, args.test_split)
    if not dev:
        dev = rows
    if not test:
        test = rows

    y_dev, s_dev = arrays(dev, args.label_col, args.score_col)
    threshold, dev_best_f1 = best_threshold_by_f1(y_dev, s_dev)
    y_test, s_test = arrays(test, args.label_col, args.score_col)

    dev_metrics = metric_block(y_dev, s_dev, threshold)
    test_metrics = metric_block(y_test, s_test, threshold)

    lines = [
        "# Geometry Verification Analysis",
        "",
        f"- Score column: `{args.score_col}`",
        f"- Development split for threshold: `{args.dev_split}` ({len(dev)} rows)",
        f"- Test split for reporting: `{args.test_split}` ({len(test)} rows)",
        f"- Selected threshold by development F1: `{threshold:.6g}`",
        "",
        "## Development Metrics",
        "",
    ]
    for k, v in dev_metrics.items():
        lines.append(f"- `{k}`: {v:.4f}")

    lines.extend(["", "## Test Metrics", ""])
    for k, v in test_metrics.items():
        lines.append(f"- `{k}`: {v:.4f}")

    lines.extend(["", "## Leakage Check", ""])
    leakage_lines = []
    leakage_lines += leakage_report(rows, args.split_col, args.tooth_id_col)
    leakage_lines += leakage_report(rows, args.split_col, args.eden_id_col)
    if leakage_lines:
        lines.extend(leakage_lines)
        lines.append("")
        lines.append("Any non-zero overlap means pair-level splitting is not independent by source model. For a final paper, prefer model-grouped splits.")
    else:
        lines.append("No tooth_id/eden_id columns were available, so source-model leakage could not be checked.")

    lines.extend(
        [
            "",
            "## Reporting Note",
            "",
            "The threshold above is calibrated from the development split. Do not tune it on the locked test split. The geometry score should be reported as an independent plausibility check, not as proof of clinical correctness.",
        ]
    )

    write_report(Path(args.output), "\n".join(lines) + "\n")
    print(f"Saved analysis report: {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze geometry_results.csv.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", default="GeometryVerification/results/analysis_report.md")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--score-col", default="similarity_index")
    parser.add_argument("--split-col", default="split")
    parser.add_argument("--dev-split", default="val")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--tooth-id-col", default="tooth_id")
    parser.add_argument("--eden-id-col", default="eden_id")
    parser.add_argument("--lower-is-better", action="store_true", help="Use when score_col is an error such as normalized_area.")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
