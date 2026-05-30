"""
Prediction entry point for the selected depth-only IndependentSiamese model.

This script matches the model used by:
    MatchingModel/kfold_train_no_scale_feat.py

Default model:
    - Independent Siamese branches
    - ResNet-50 backbone
    - single-channel depth maps
    - four-way fusion [f_t, f_e, |f_t-f_e|, f_t*f_e]
    - no explicit scale_feature input (scale_dim=0)

Examples:
    # Single sample by sample directory
    python MatchingModel/predict_no_scale_feat.py ^
        --checkpoint MatchingCheckpoints/KFold_NoScaleFeat/fold_1/best_model.pth ^
        --sample-dir MatchingData/train/sample_0001

    # Single sample by explicit image paths
    python MatchingModel/predict_no_scale_feat.py ^
        --checkpoint path/to/best_model.pth ^
        --tooth-depth path/to/a_tooth_depth.png ^
        --eden-depth path/to/a_eden_depth.png

    # Batch predict all sample subdirectories under a split directory
    python MatchingModel/predict_no_scale_feat.py ^
        --checkpoint-dir MatchingCheckpoints/KFold_NoScaleFeat ^
        --data-dir MatchingData/train ^
        --labels-csv MatchingData/labels.csv ^
        --output predictions_no_scale_feat.csv
"""

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import torchvision.transforms.functional as TF
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_DIR = ROOT_DIR / "MatchingCheckpoints" / "KFold_NoScaleFeat"
DEFAULT_DATA_DIR = ROOT_DIR / "MatchingData" / "test"
DEFAULT_LABELS_CSV = ROOT_DIR / "MatchingData" / "labels.csv"


_CONVNEXT_REGISTRY = {
    "convnext_tiny": (tvm.convnext_tiny, tvm.ConvNeXt_Tiny_Weights.DEFAULT, 768),
    "convnext_small": (tvm.convnext_small, tvm.ConvNeXt_Small_Weights.DEFAULT, 768),
    "convnext_base": (tvm.convnext_base, tvm.ConvNeXt_Base_Weights.DEFAULT, 1024),
    "convnext_large": (tvm.convnext_large, tvm.ConvNeXt_Large_Weights.DEFAULT, 1536),
}

_RESNET_REGISTRY = {
    "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.DEFAULT, 512),
    "resnet34": (tvm.resnet34, tvm.ResNet34_Weights.DEFAULT, 512),
    "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.DEFAULT, 2048),
    "resnet101": (tvm.resnet101, tvm.ResNet101_Weights.DEFAULT, 2048),
}

_BACKBONE_REGISTRY = {**_CONVNEXT_REGISTRY, **_RESNET_REGISTRY}


def load_depth_only(depth_path: Path, image_size: Tuple[int, int]) -> torch.Tensor:
    """Load one depth map as [1, H, W], preserving aspect ratio by padding."""
    target_h, target_w = image_size
    img = Image.open(depth_path).convert("L")
    orig_w, orig_h = img.size

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    img = img.resize((new_w, new_h), Image.BILINEAR)

    pad_t = (target_h - new_h) // 2
    pad_l = (target_w - new_w) // 2
    tensor = TF.to_tensor(img)
    tensor = F.pad(
        tensor,
        [pad_l, target_w - new_w - pad_l, pad_t, target_h - new_h - pad_t],
    )
    return tensor


class Normalize1ch:
    def __init__(self, mean: float = 0.5, std: float = 0.5):
        self.mean = mean
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def _make_backbone(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    if name not in _BACKBONE_REGISTRY:
        raise ValueError(f"Unknown backbone '{name}'. Choose from: {list(_BACKBONE_REGISTRY)}")

    factory_fn, weights_enum, feat_dim = _BACKBONE_REGISTRY[name]
    weights = weights_enum if pretrained else None
    full = factory_fn(weights=weights)

    if "resnet" in name:
        layers = [
            full.conv1,
            full.bn1,
            full.relu,
            full.maxpool,
            full.layer1,
            full.layer2,
            full.layer3,
            full.layer4,
        ]
        backbone = nn.Sequential(*layers)
        old = full.conv1
        backbone[0] = nn.Conv2d(
            1,
            old.out_channels,
            old.kernel_size,
            old.stride,
            old.padding,
            bias=False,
        )
        nn.init.kaiming_normal_(backbone[0].weight, mode="fan_out", nonlinearity="relu")
    else:
        backbone = full.features
        stem = backbone[0][0]
        new_stem = nn.Conv2d(
            1,
            stem.out_channels,
            stem.kernel_size,
            stem.stride,
            stem.padding,
            bias=stem.bias is not None,
        )
        nn.init.kaiming_normal_(new_stem.weight, mode="fan_out", nonlinearity="relu")
        if new_stem.bias is not None:
            nn.init.zeros_(new_stem.bias)
        backbone[0][0] = new_stem

    return backbone, feat_dim


class SiameseMatchNet(nn.Module):
    """Depth-only Siamese network with optional branch sharing."""

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = False,
        shared: bool = False,
        head_hidden: Tuple[int, ...] = (512, 128),
        head_dropout: float = 0.1,
        scale_dim: int = 0,
    ):
        super().__init__()
        self.shared = shared
        self.scale_dim = scale_dim

        self.tooth_bb, feat_dim = _make_backbone(backbone_name, pretrained)
        if shared:
            self.eden_bb = self.tooth_bb
        else:
            self.eden_bb, _ = _make_backbone(backbone_name, pretrained)

        self.pool = nn.AdaptiveAvgPool2d(1)

        in_dim = feat_dim * 4 + scale_dim
        layers: List[nn.Module] = []
        prev = in_dim
        for hidden_dim in head_hidden:
            layers += [
                nn.Linear(prev, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(head_dropout),
            ]
            prev = hidden_dim
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)
        self._init_head()

    def _init_head(self) -> None:
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode(self, backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return self.pool(backbone(x)).flatten(1)

    def forward(
        self,
        tooth: torch.Tensor,
        eden: torch.Tensor,
        scale_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tooth_feat = self.encode(self.tooth_bb, tooth)
        eden_feat = self.encode(self.eden_bb, eden)
        fused = torch.cat(
            [
                tooth_feat,
                eden_feat,
                (tooth_feat - eden_feat).abs(),
                tooth_feat * eden_feat,
            ],
            dim=1,
        )

        if self.scale_dim > 0:
            if scale_feat is None:
                scale_feat = torch.zeros(
                    fused.shape[0],
                    self.scale_dim,
                    device=fused.device,
                    dtype=fused.dtype,
                )
            fused = torch.cat([fused, scale_feat], dim=1)

        return self.head(fused).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict with the depth-only IndependentSiamese model without explicit scale features."
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to one .pth checkpoint.")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(DEFAULT_CHECKPOINT_DIR),
        help="Directory containing fold_*/best_model.pth checkpoints.",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Average all .pth checkpoints found under --checkpoint-dir if no fold checkpoints are present.",
    )
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--sample-id", type=str, default=None)
    parser.add_argument("--sample-dir", type=str, default=None)
    parser.add_argument("--tooth-depth", type=str, default=None)
    parser.add_argument("--eden-depth", type=str, default=None)
    parser.add_argument("--labels-csv", type=str, default=None)
    parser.add_argument("--output", type=str, default="predictions_no_scale_feat.csv")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, nargs=2, default=(224, 224), metavar=("H", "W"))
    parser.add_argument("--backbone", type=str, default="resnet50", choices=list(_BACKBONE_REGISTRY))
    parser.add_argument("--shared-backbone", action="store_true")
    parser.add_argument("--head-hidden", type=int, nargs="+", default=[512, 128])
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp", action="store_true", help="Use autocast on CUDA.")
    parser.add_argument(
        "--pretrained-init",
        action="store_true",
        help="Initialize backbone from torchvision weights before loading checkpoint.",
    )
    return parser.parse_args()


def find_by_suffix(sample_dir: Path, suffix: str) -> Path:
    matches = sorted(p for p in sample_dir.iterdir() if p.is_file() and p.name.endswith(suffix))
    if not matches:
        raise FileNotFoundError(f"No file ending with '{suffix}' found in {sample_dir}")
    return matches[0]


def find_checkpoints(checkpoint: Optional[str], checkpoint_dir: str, ensemble: bool) -> List[Path]:
    if checkpoint:
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return [path]

    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {ckpt_dir}. Pass --checkpoint path/to/best_model.pth."
        )

    root_best = [p for p in [ckpt_dir / "best_model.pth", ckpt_dir / "best.pth"] if p.is_file()]
    if root_best:
        return [root_best[0]]

    fold_best = sorted(ckpt_dir.glob("fold_*/best_model.pth"))
    if fold_best:
        return fold_best

    paths = sorted(ckpt_dir.rglob("*.pth"))
    if paths and not ensemble:
        paths = [paths[-1]]

    if not paths:
        raise FileNotFoundError(
            f"No checkpoint found under {ckpt_dir}. Expected fold_*/best_model.pth."
        )
    return paths


def torch_load(path: Path, device: torch.device) -> Dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def build_model_from_checkpoint(
    checkpoint_path: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> SiameseMatchNet:
    ckpt = torch_load(checkpoint_path, device)
    backbone = ckpt.get("backbone", args.backbone)
    shared = bool(ckpt.get("shared", args.shared_backbone))
    head_hidden = tuple(ckpt.get("head_hidden", tuple(args.head_hidden)))
    head_dropout = float(ckpt.get("head_dropout", args.head_dropout))
    scale_dim = int(ckpt.get("scale_dim", 0))

    if scale_dim != 0:
        raise ValueError(
            f"{checkpoint_path} has scale_dim={scale_dim}; this script is for no-scale-feature checkpoints."
        )

    model = SiameseMatchNet(
        backbone_name=backbone,
        pretrained=args.pretrained_init,
        shared=shared,
        head_hidden=head_hidden,
        head_dropout=head_dropout,
        scale_dim=0,
    ).to(device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_pair(
    tooth_depth: Path,
    eden_depth: Path,
    image_size: Tuple[int, int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    normalizer = Normalize1ch()
    tooth = normalizer(load_depth_only(tooth_depth, image_size)).unsqueeze(0).to(device)
    eden = normalizer(load_depth_only(eden_depth, image_size)).unsqueeze(0).to(device)
    return tooth, eden


@torch.no_grad()
def predict_pair(
    models: Sequence[SiameseMatchNet],
    tooth_depth: Path,
    eden_depth: Path,
    image_size: Tuple[int, int],
    device: torch.device,
    use_amp: bool,
) -> float:
    tooth, eden = load_pair(tooth_depth, eden_depth, image_size, device)
    probs = []
    amp_enabled = bool(use_amp and device.type == "cuda")
    for model in models:
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logit = model(tooth, eden)
            prob = torch.sigmoid(logit).item()
        probs.append(prob)
    return float(np.mean(probs))


def read_labels(labels_csv: Optional[str]) -> Dict[str, int]:
    if not labels_csv:
        return {}
    path = Path(labels_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Labels CSV not found: {path}")
    labels: Dict[str, int] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            labels[row["sample_id"].strip()] = int(row["label"])
    return labels


def iter_sample_dirs(data_dir: Path, sample_id: Optional[str]) -> Iterable[Path]:
    if sample_id:
        yield data_dir / sample_id
        return
    for child in sorted(data_dir.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            yield child


def binary_metrics(rows: List[Dict]) -> Dict[str, float]:
    labeled = [r for r in rows if r["label"] != ""]
    if not labeled:
        return {}

    y_true = np.array([int(r["label"]) for r in labeled])
    y_pred = np.array([int(r["prediction"]) for r in labeled])
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(labeled)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def write_rows(output_path: Path, rows: List[Dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "tooth_depth", "eden_depth", "probability", "prediction", "label", "correct"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    image_size = (int(args.image_size[0]), int(args.image_size[1]))

    checkpoint_paths = find_checkpoints(args.checkpoint, args.checkpoint_dir, args.ensemble)
    models = [build_model_from_checkpoint(path, args, device) for path in checkpoint_paths]
    print(f"Device: {device}")
    print("Loaded checkpoints:")
    for path in checkpoint_paths:
        print(f"  {path}")

    labels = read_labels(args.labels_csv)
    rows: List[Dict] = []

    if args.tooth_depth and args.eden_depth:
        sample_id = args.sample_id or Path(args.tooth_depth).parent.name
        pairs = [(sample_id, Path(args.tooth_depth), Path(args.eden_depth))]
    else:
        if args.sample_dir:
            sample_dirs = [Path(args.sample_dir)]
        else:
            sample_dirs = list(iter_sample_dirs(Path(args.data_dir), args.sample_id))

        pairs = []
        for sample_dir in sample_dirs:
            try:
                tooth_depth = find_by_suffix(sample_dir, "_tooth_depth.png")
                eden_depth = find_by_suffix(sample_dir, "_eden_depth.png")
            except FileNotFoundError as exc:
                print(f"Skip {sample_dir.name}: {exc}")
                continue
            pairs.append((sample_dir.name, tooth_depth, eden_depth))

    if not pairs:
        raise RuntimeError("No prediction pairs found.")

    for sample_id, tooth_depth, eden_depth in pairs:
        prob = predict_pair(models, tooth_depth, eden_depth, image_size, device, args.amp)
        pred = int(prob >= args.threshold)
        label = labels.get(sample_id, "")
        correct = int(pred == label) if label != "" else ""
        row = {
            "sample_id": sample_id,
            "tooth_depth": str(tooth_depth),
            "eden_depth": str(eden_depth),
            "probability": f"{prob:.6f}",
            "prediction": pred,
            "label": label,
            "correct": correct,
        }
        rows.append(row)
        label_text = f", label={label}, correct={correct}" if label != "" else ""
        print(
            f"{sample_id}: prob={prob:.4f}, pred={'MATCH' if pred else 'NO_MATCH'}"
            f"{label_text}"
        )

    output_path = Path(args.output)
    write_rows(output_path, rows)
    print(f"Saved predictions to: {output_path}")

    metrics = binary_metrics(rows)
    if metrics:
        print("Metrics:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
