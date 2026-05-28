"""Build geometry pair CSV from the simplified training dataset.

The simplified dataset stores pair samples as folders such as:

    DataSet _SimplifiedName/不匹配/sample_0001/023_tooth_depth.png
    DataSet _SimplifiedName/不匹配/sample_0001/023_eden_depth.png

The numeric prefix is the dentate/tooth number after renaming.  It is not a
reliable edentulous number.  This script recovers the edentulous number from
the pair table by matching:

    label + tooth_num + occurrence order within that tooth/label group

and merges split information from MatchingData/labels.csv.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


LABEL_TO_DIR = {"0": "不匹配", "1": "匹配"}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def norm_num(value: str) -> str:
    return str(int(str(value).strip())).zfill(3)


def parse_tooth_num(sample_dir: Path) -> str:
    tooth_files = sorted(sample_dir.glob("*_tooth_depth.png"))
    if not tooth_files:
        raise ValueError(f"No *_tooth_depth.png found in {sample_dir}")
    match = re.match(r"(\d+)_tooth_depth\.png$", tooth_files[0].name)
    if not match:
        match = re.search(r"dentition_(\d+)", tooth_files[0].name)
    if not match:
        raise ValueError(f"Cannot parse tooth number from {tooth_files[0].name}")
    return norm_num(match.group(1))


def load_label_map(labels_csv: Path) -> Dict[str, Dict[str, str]]:
    rows = read_csv(labels_csv)
    out = {}
    for row in rows:
        sid = row.get("sample_id", "").strip()
        if sid:
            out[sid] = row
    return out


def load_pair_candidates(pair_table_csv: Path) -> Dict[Tuple[str, str], List[Dict[str, str]]]:
    rows = read_csv(pair_table_csv)
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        label = row.get("label", "").strip()
        tooth_num = norm_num(row.get("tooth_num", ""))
        grouped[(label, tooth_num)].append(row)
    return grouped


def iter_samples(dataset_root: Path) -> Iterable[Tuple[str, str, Path]]:
    for label, dirname in LABEL_TO_DIR.items():
        root = dataset_root / dirname
        if not root.exists():
            continue
        for sample_dir in sorted(root.glob("sample_*")):
            if sample_dir.is_dir():
                yield sample_dir.name, label, sample_dir


def build_rows(args: argparse.Namespace) -> List[Dict[str, str]]:
    dataset_root = Path(args.dataset_root)
    projection_root = Path(args.projection_root)
    label_map = load_label_map(Path(args.labels_csv))
    candidates = load_pair_candidates(Path(args.pair_table_csv))
    used_counts: Dict[Tuple[str, str], int] = defaultdict(int)

    rows: List[Dict[str, str]] = []
    for sample_id, label_from_dir, sample_dir in iter_samples(dataset_root):
        label_row = label_map.get(sample_id, {})
        label = label_row.get("label", label_from_dir).strip()
        split = label_row.get("split", "").strip()

        try:
            tooth_num = parse_tooth_num(sample_dir)
        except ValueError:
            rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "label": label,
                    "category": LABEL_TO_DIR.get(label, ""),
                    "tooth_num": "",
                    "eden_num": "",
                    "tooth_id": "",
                    "eden_id": "",
                    "tooth_image": "",
                    "eden_image": "",
                    "dataset_sample_dir": str(sample_dir),
                    "source_pair_id": "",
                    "source_file": "",
                    "source_sheet": "",
                    "source_row": "",
                    "mapping_status": "missing_dataset_tooth_depth",
                }
            )
            continue

        if label != label_from_dir:
            mapping_status = "label_mismatch"
        else:
            mapping_status = "ok"

        key = (label, tooth_num)
        occurrence = used_counts[key]
        candidate_list = candidates.get(key, [])
        used_counts[key] += 1

        if occurrence < len(candidate_list):
            source = candidate_list[occurrence]
            eden_num = norm_num(source.get("eden_num", ""))
            source_pair_id = source.get("sample_id", "")
            source_file = source.get("source_file", "")
            source_sheet = source.get("source_sheet", "")
            source_row = source.get("source_row", "")
            if len(candidate_list) > 1 and mapping_status == "ok":
                mapping_status = "occurrence_mapped"
        else:
            eden_num = ""
            source_pair_id = ""
            source_file = ""
            source_sheet = ""
            source_row = ""
            mapping_status = "no_pair_table_candidate"

        tooth_image = projection_root / "tooth" / f"{tooth_num}.png"
        eden_image = projection_root / "eden" / f"{eden_num}.png" if eden_num else Path("")
        tooth_exists = tooth_image.exists()
        eden_exists = eden_image.exists() if eden_num else False

        if not tooth_exists and mapping_status in {"ok", "occurrence_mapped"}:
            mapping_status = "missing_tooth_projection"
        if not eden_exists and mapping_status in {"ok", "occurrence_mapped"}:
            mapping_status = "missing_eden_projection"

        rows.append(
            {
                "sample_id": sample_id,
                "split": split,
                "label": label,
                "category": LABEL_TO_DIR.get(label, ""),
                "tooth_num": tooth_num,
                "eden_num": eden_num,
                "tooth_id": f"tooth_{tooth_num}",
                "eden_id": f"eden_{eden_num}" if eden_num else "",
                "tooth_image": str(Path(args.relative_projection_root) / "tooth" / f"{tooth_num}.png"),
                "eden_image": str(Path(args.relative_projection_root) / "eden" / f"{eden_num}.png") if eden_num else "",
                "dataset_sample_dir": str(sample_dir),
                "source_pair_id": source_pair_id,
                "source_file": source_file,
                "source_sheet": source_sheet,
                "source_row": source_row,
                "mapping_status": mapping_status,
            }
        )
    return rows


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "split",
        "label",
        "category",
        "tooth_num",
        "eden_num",
        "tooth_id",
        "eden_id",
        "tooth_image",
        "eden_image",
        "dataset_sample_dir",
        "source_pair_id",
        "source_file",
        "source_sheet",
        "source_row",
        "mapping_status",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def is_usable(row: Dict[str, str]) -> bool:
    return row.get("mapping_status") in {"ok", "occurrence_mapped"}


def summarize(rows: List[Dict[str, str]]) -> None:
    status_counts: Dict[str, int] = defaultdict(int)
    split_counts: Dict[str, int] = defaultdict(int)
    label_counts: Dict[str, int] = defaultdict(int)
    for row in rows:
        status_counts[row["mapping_status"]] += 1
        split_counts[row["split"]] += 1
        label_counts[row["label"]] += 1
    print(f"rows: {len(rows)}")
    print("mapping_status:", dict(sorted(status_counts.items())))
    print("split:", dict(sorted(split_counts.items())))
    print("label:", dict(sorted(label_counts.items())))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build geometry pairs from DataSet _SimplifiedName.")
    parser.add_argument("--dataset-root", default=r"D:\四川大学\大创\DataSet _SimplifiedName")
    parser.add_argument("--pair-table-csv", default=r"D:\四川大学\大创\Data_Projection\匹配表格\汇总配对.csv")
    parser.add_argument("--labels-csv", default="MatchingData/labels.csv")
    parser.add_argument("--projection-root", default="Data_Projection")
    parser.add_argument("--relative-projection-root", default="Data_Projection")
    parser.add_argument("--output", default="GeometryVerification/pairs_dataset_simplified.csv")
    parser.add_argument("--usable-output", default="GeometryVerification/pairs_dataset_simplified_usable.csv")
    return parser


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    built_rows = build_rows(parsed)
    write_csv(Path(parsed.output), built_rows)
    if parsed.usable_output:
        write_csv(Path(parsed.usable_output), [row for row in built_rows if is_usable(row)])
    summarize(built_rows)
    print(f"saved: {parsed.output}")
    if parsed.usable_output:
        print(f"saved usable rows: {parsed.usable_output}")
