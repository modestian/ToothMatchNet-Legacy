"""
test_kfold_siamese.py — Test KFold Siamese models on any data split.

Usage:
    # List available KFold directories
    python test_kfold_siamese.py --list

    # Test single fold on test set
    python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --fold 1

    # Ensemble all folds on test set
    python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --ensemble

    # Test on validation set
    python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --ensemble --split val

    # Test on all splits (train+val+test)
    python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --ensemble --split all

    # Test with custom data directory
    python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --ensemble --data-dir MatchingData/test
"""

import os
import sys
import argparse
import json
import csv
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset

sys.path.insert(0, str(Path(__file__).parent.parent))

from MatchingModel.config import Config
from MatchingModel.kfold_train_only_depth import (
    SiameseMatchNet, DepthOnlyDataset, Normalize1ch, DepthAugmentor, SCALE_DIM
)


def list_kfold_directories(base_dir: Path) -> List[Path]:
    if not base_dir.exists():
        return []
    kfold_dirs = []
    for d in base_dir.iterdir():
        if d.is_dir():
            has_folds = any(
                (d / f"fold_{i}" / "best_model.pth").exists()
                for i in range(1, 10)
            )
            if has_folds:
                kfold_dirs.append(d)
    return sorted(kfold_dirs, key=lambda p: p.stat().st_mtime, reverse=True)


def list_available_folds(kfold_dir: Path) -> List[Tuple[int, Path]]:
    folds = []
    for i in range(1, 20):
        fold_path = kfold_dir / f"fold_{i}" / "best_model.pth"
        if fold_path.exists():
            folds.append((i, fold_path))
    return folds


def load_model_config(kfold_dir: Path) -> Dict:
    summary_path = kfold_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            return json.load(f).get("config", {})

    folds = list_available_folds(kfold_dir)
    if folds:
        ckpt = torch.load(folds[0][1], map_location="cpu")
        head_hidden = ckpt.get("head_hidden", None)
        if head_hidden is not None and not isinstance(head_hidden, list):
            head_hidden = list(head_hidden)
        return {
            "backbone": ckpt.get("backbone", "resnet50"),
            "shared": ckpt.get("shared", False),
            "head_hidden": head_hidden or [512, 128],
            "head_dropout": ckpt.get("head_dropout", 0.1),
            "scale_dim": ckpt.get("scale_dim", 3),
        }

    return {"backbone": "resnet50", "shared": False, "head_hidden": [512, 128], "head_dropout": 0.1, "scale_dim": 6}


def load_siamese_model(checkpoint_path: Path, config: Dict, device: torch.device) -> SiameseMatchNet:
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    scale_dim = ckpt.get("scale_dim", config.get("scale_dim", 6))
    head_hidden = ckpt.get("head_hidden", None)
    if head_hidden is not None:
        head_hidden = tuple(head_hidden) if not isinstance(head_hidden, tuple) else head_hidden
    else:
        head_hidden = tuple(config.get("head_hidden", [512, 128]))

    model = SiameseMatchNet(
        backbone_name=config.get("backbone", "resnet50"),
        pretrained=False,
        shared=config.get("shared", False),
        head_hidden=head_hidden,
        head_dropout=ckpt.get("head_dropout", config.get("head_dropout", 0.1)),
        scale_dim=scale_dim,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model


def create_dataset_for_split(data_root: Path, split: str, image_size: Tuple[int, int] = (224, 224)):
    norm = Normalize1ch()
    csv_path = data_root / "labels.csv"

    if split == "all":
        datasets = []
        for sp in ["train", "val", "test"]:
            sdir = data_root / sp
            if sdir.is_dir():
                try:
                    ds = DepthOnlyDataset(
                        sdir, csv_path, image_size,
                        tooth_aug=None, eden_aug=None, normalizer=norm, split=sp
                    )
                    datasets.append(ds)
                    print(f"  [INFO] {sp}: {len(ds)} samples")
                except RuntimeError:
                    pass
        if not datasets:
            raise RuntimeError(f"No data found in {data_root}")

        if len(datasets) == 1:
            return datasets[0]

        merged = ConcatDataset(datasets)
        all_samples = []
        for ds in datasets:
            all_samples.extend(ds.samples)

        class MergedWrapper:
            def __init__(self, dataset, samples):
                self.dataset = dataset
                self.samples = samples
            def __len__(self):
                return len(self.dataset)
            def __getitem__(self, i):
                return self.dataset[i]

        return MergedWrapper(merged, all_samples)
    else:
        sdir = data_root / split
        if not sdir.is_dir():
            raise RuntimeError(f"Data directory not found: {sdir}")
        return DepthOnlyDataset(
            sdir, csv_path, image_size,
            tooth_aug=None, eden_aug=None, normalizer=norm, split=split
        )


@torch.no_grad()
def evaluate_model(model: SiameseMatchNet, dataloader: DataLoader, device: torch.device) -> Dict:
    all_probs = []
    all_labels = []

    for batch in dataloader:
        tooth = batch["tooth_img"].to(device)
        eden = batch["eden_img"].to(device)
        sf = batch["scale_feature"].to(device)
        labels = batch["label"]

        if sf.shape[-1] != model.scale_dim:
            if sf.shape[-1] > model.scale_dim:
                sf = sf[:, :model.scale_dim]
            else:
                pad = torch.zeros(sf.shape[0], model.scale_dim - sf.shape[-1],
                                  device=sf.device, dtype=sf.dtype)
                sf = torch.cat([sf, pad], dim=1)

        logits = model(tooth, eden, sf)
        probs = torch.sigmoid(logits).cpu().numpy()

        all_probs.extend(probs)
        all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    return {
        "probs": all_probs,
        "labels": all_labels,
    }


def compute_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> Dict:
    preds = (probs > threshold).astype(int)

    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    tn = int(np.sum((preds == 0) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))

    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1": f1,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "prob_mean": float(np.mean(probs)),
        "prob_std": float(np.std(probs)),
    }


def print_metrics(metrics: Dict, title: str = "Results"):
    print("")
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)
    print(f"  Accuracy    : {metrics['accuracy']:.4f}")
    print(f"  Precision   : {metrics['precision']:.4f}")
    print(f"  Recall      : {metrics['recall']:.4f}")
    print(f"  Specificity : {metrics['specificity']:.4f}")
    print(f"  F1 Score    : {metrics['f1']:.4f}")
    print("-" * 60)
    print(f"  TP={metrics['TP']}, FP={metrics['FP']}, TN={metrics['TN']}, FN={metrics['FN']}")
    print(f"  Prob μ={metrics['prob_mean']:.4f}, σ={metrics['prob_std']:.4f}")
    print("=" * 60)


def parse_args():
    p = argparse.ArgumentParser(description="Test KFold Siamese Models")

    p.add_argument("--list", action="store_true", help="List available KFold directories")
    p.add_argument("--kfold-dir", type=str, default=None, help="KFold directory name (e.g., KFold_Siamese_v2)")
    p.add_argument("--fold", type=int, default=None, help="Test specific fold (1-indexed)")
    p.add_argument("--ensemble", action="store_true", help="Ensemble all folds")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"],
                   help="Data split to test on (default: test)")
    p.add_argument("--data-dir", type=str, default=None, help="Data root directory (containing train/val/test subdirs)")
    p.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size")
    p.add_argument("--output", type=str, default=None, help="Output CSV path")
    p.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")

    return p.parse_args()


def main():
    args = parse_args()

    proj_root = Path(__file__).parent.parent
    checkpoint_base = proj_root / "MatchingCheckpoints"

    if args.list:
        print("")
        print("=" * 60)
        print("  Available KFold Directories")
        print("=" * 60)
        kfold_dirs = list_kfold_directories(checkpoint_base)
        if not kfold_dirs:
            print("  No KFold directories found.")
            return

        for i, d in enumerate(kfold_dirs, 1):
            folds = list_available_folds(d)
            summary_path = d / "summary.json"
            mean_f1 = "N/A"
            if summary_path.exists():
                with open(summary_path) as f:
                    summary = json.load(f)
                    mean_f1 = f"{summary.get('mean_f1', 0):.4f}"

            print(f"  {i}. {d.name}")
            print(f"     Folds: {len(folds)}, Mean F1: {mean_f1}")
            print(f"     Path: {d}")
            print("")
        return

    if not args.kfold_dir:
        print("Error: --kfold-dir is required (use --list to see available directories)")
        return

    kfold_dir = checkpoint_base / args.kfold_dir
    if not kfold_dir.exists():
        print(f"Error: KFold directory not found: {kfold_dir}")
        return

    available_folds = list_available_folds(kfold_dir)
    if not available_folds:
        print(f"Error: No folds found in {kfold_dir}")
        return

    print("")
    print("=" * 60)
    print("  KFold Siamese Test")
    print("=" * 60)
    print(f"  KFold Dir : {kfold_dir}")
    print(f"  Folds     : {len(available_folds)}")

    config = load_model_config(kfold_dir)
    print(f"  Backbone  : {config.get('backbone', 'resnet50')}")
    print(f"  Shared    : {config.get('shared', False)}")
    print(f"  Head      : {config.get('head_hidden', [512, 128])}")
    print(f"  Dropout   : {config.get('head_dropout', 0.1)}")
    print(f"  Scale Dim : {config.get('scale_dim', 6)}")

    data_root = Path(args.data_dir) if args.data_dir else proj_root / "MatchingData"
    split = args.split
    print(f"  Data Root : {data_root}")
    print(f"  Split     : {split}")
    print(f"  Threshold : {args.threshold}")
    print(f"  Batch Size: {args.batch_size}")
    print("")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"  Device    : {device}")
    if device.type == "cuda":
        print(f"  GPU       : {torch.cuda.get_device_name(0)}")
    print("")

    try:
        dataset = create_dataset_for_split(data_root, split)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=4, pin_memory=True
        )
        print(f"  Samples: {len(dataset)}")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    results = {}

    if args.ensemble:
        print("")
        print("-" * 60)
        print("  Ensemble Mode: Testing all folds...")
        print("-" * 60)

        all_probs = []

        for fold_idx, fold_path in available_folds:
            print(f"  Loading Fold {fold_idx}...", end=" ", flush=True)
            model = load_siamese_model(fold_path, config, device)

            result = evaluate_model(model, loader, device)
            all_probs.append(result["probs"])

            fold_metrics = compute_metrics(result["probs"], result["labels"], args.threshold)
            print(f"F1={fold_metrics['f1']:.4f}")

            results[f"fold_{fold_idx}"] = fold_metrics

        ensemble_probs = np.mean(all_probs, axis=0)
        ensemble_labels = result["labels"]
        ensemble_metrics = compute_metrics(ensemble_probs, ensemble_labels, args.threshold)

        print_metrics(ensemble_metrics, f"Ensemble Results (split={split})")
        results["ensemble"] = ensemble_metrics

    elif args.fold is not None:
        fold_path = None
        for idx, path in available_folds:
            if idx == args.fold:
                fold_path = path
                break

        if fold_path is None:
            print(f"Error: Fold {args.fold} not found")
            return

        print("")
        print(f"  Testing Fold {args.fold}...")
        print("-" * 60)

        model = load_siamese_model(fold_path, config, device)
        result = evaluate_model(model, loader, device)
        metrics = compute_metrics(result["probs"], result["labels"], args.threshold)

        print_metrics(metrics, f"Fold {args.fold} Results (split={split})")
        results[f"fold_{args.fold}"] = metrics

    else:
        print("")
        print("  Testing all folds individually...")
        print("-" * 60)

        for fold_idx, fold_path in available_folds:
            print(f"  Fold {fold_idx}...", end=" ", flush=True)
            model = load_siamese_model(fold_path, config, device)

            result = evaluate_model(model, loader, device)
            metrics = compute_metrics(result["probs"], result["labels"], args.threshold)

            print(f"F1={metrics['f1']:.4f} Acc={metrics['accuracy']:.4f}")
            results[f"fold_{fold_idx}"] = metrics

        f1s = [results[f"fold_{i}"]["f1"] for i, _ in available_folds]
        print("")
        print(f"  Mean F1: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["fold", "accuracy", "precision", "recall", "specificity", "f1", "TP", "FP", "TN", "FN"])
            writer.writeheader()
            for fold_name, metrics in results.items():
                row = {"fold": fold_name}
                row.update({k: v for k, v in metrics.items() if k in ["accuracy", "precision", "recall", "specificity", "f1", "TP", "FP", "TN", "FN"]})
                writer.writerow(row)

        print(f"\n  Results saved to: {output_path}")

    print("")
    print(f"  Done: {datetime.now():%Y-%m-%d %H:%M:%S}")


if __name__ == "__main__":
    main()
