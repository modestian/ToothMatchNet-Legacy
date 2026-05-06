"""
build_index.py — 离线构建牙列深度图特征库

用训练好的 SiameseMatchNet 的 tooth_bb 编码器提取所有牙列深度图的特征向量，
保存为 tooth_index.npy（特征矩阵）和 tooth_ids.json（序号→sample_id 映射）。

用法:
    # 使用默认路径（KFold_Siamese/fold_1/best_model.pth）
    python build_index.py

    # 指定检查点路径
    python build_index.py --checkpoint ../MatchingCheckpoints/KFold_Siamese/fold_1/best_model.pth

    # 指定数据目录
    python build_index.py --data-dir ../MatchingData

    # 指定输出目录
    python build_index.py --output-dir ./my_index
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

from model import SiameseMatchNet, Normalize1ch


def load_depth_only(depth_path: Path,
                    image_size: Tuple[int, int]) -> Tuple[torch.Tensor, float]:
    target_h, target_w = image_size
    img = Image.open(depth_path).convert("L")
    orig_w, orig_h = img.size

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    img = img.resize((new_w, new_h), Image.BILINEAR)
    pad_t = (target_h - new_h) // 2
    pad_l = (target_w - new_w) // 2
    t = TF.to_tensor(img)
    t = F.pad(t, [pad_l, target_w - new_w - pad_l, pad_t, target_h - new_h - pad_t])
    return t, scale


def find_file_by_suffix(sample_dir: Path, suffix: str) -> Path:
    matches = sorted([
        p for p in sample_dir.iterdir()
        if p.is_file() and p.name.endswith(suffix)
    ])
    if not matches:
        return None
    return matches[0]


def load_siamese_encoder(checkpoint_path: Path,
                         device: torch.device) -> Tuple[torch.nn.Module, Dict]:
    ckpt = torch.load(checkpoint_path, map_location=device)

    backbone_name = ckpt.get("backbone", "resnet50")
    shared = ckpt.get("shared", False)
    head_hidden = ckpt.get("head_hidden", (512, 128))
    head_dropout = ckpt.get("head_dropout", 0.1)

    if not isinstance(head_hidden, (tuple, list)):
        head_hidden = (512, 128)
    head_hidden = tuple(head_hidden)

    model = SiameseMatchNet(
        backbone_name=backbone_name,
        pretrained=False,
        shared=shared,
        head_hidden=head_hidden,
        head_dropout=head_dropout,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    config_info = {
        "backbone": backbone_name,
        "shared": shared,
        "head_hidden": list(head_hidden),
        "head_dropout": head_dropout,
    }

    return model, config_info


def discover_tooth_images(data_dir: Path) -> List[Dict]:
    samples = []
    for split_dir in sorted(data_dir.iterdir()):
        if not split_dir.is_dir() or split_dir.name.startswith("."):
            continue
        for sample_dir in sorted(split_dir.iterdir()):
            if not sample_dir.is_dir() or sample_dir.name.startswith("."):
                continue
            tooth_path = find_file_by_suffix(sample_dir, "_tooth_depth.png")
            if tooth_path is not None:
                samples.append({
                    "sample_id": sample_dir.name,
                    "tooth_depth": tooth_path,
                    "split": split_dir.name,
                })
    return samples


@torch.no_grad()
def extract_tooth_features(model: SiameseMatchNet,
                           samples: List[Dict],
                           image_size: Tuple[int, int],
                           device: torch.device,
                           batch_size: int = 16) -> Tuple[np.ndarray, List[str]]:
    normalizer = Normalize1ch()
    all_features = []
    all_ids = []

    batch_imgs = []
    batch_ids = []

    for i, s in enumerate(samples):
        img, _ = load_depth_only(s["tooth_depth"], image_size)
        img = normalizer(img)
        batch_imgs.append(img)
        batch_ids.append(s["sample_id"])

        if len(batch_imgs) == batch_size or i == len(samples) - 1:
            batch_tensor = torch.stack(batch_imgs).to(device)
            feat = model.encode(model.tooth_bb, batch_tensor)
            feat = F.normalize(feat, p=2, dim=1)
            all_features.append(feat.cpu().numpy())
            all_ids.extend(batch_ids)
            batch_imgs = []
            batch_ids = []

            if (i + 1) % 50 == 0 or i == len(samples) - 1:
                print(f"  已处理 {i + 1}/{len(samples)} 个牙列深度图")

    features = np.concatenate(all_features, axis=0)
    return features, all_ids


def parse_args():
    p = argparse.ArgumentParser(description="构建牙列深度图特征库")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Siamese 模型检查点路径（默认自动查找）")
    p.add_argument("--data-dir", type=str, default=None,
                   help="数据根目录（包含 train/val/test 子目录）")
    p.add_argument("--output-dir", type=str, default=None,
                   help="输出目录（默认为脚本所在目录）")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--image-size", type=int, nargs=2, default=[224, 224],
                   help="图像尺寸 H W")
    return p.parse_args()


def main():
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    proj_root = script_dir.parent

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        ckpt_base = proj_root / "MatchingCheckpoints"
        candidates = [
            ckpt_base / "KFold_Siamese" / "fold_1" / "best_model.pth",
            ckpt_base / "KFold_Siamese_v2" / "fold_1" / "best_model.pth",
        ]
        for c in candidates:
            if c.exists():
                checkpoint_path = str(c)
                break
        if checkpoint_path is None:
            pths = sorted(ckpt_base.rglob("best_model.pth"))
            if pths:
                checkpoint_path = str(pths[0])

    if checkpoint_path is None or not Path(checkpoint_path).exists():
        print(f"错误：找不到检查点文件，请用 --checkpoint 指定")
        sys.exit(1)

    data_dir = Path(args.data_dir) if args.data_dir else proj_root / "MatchingData"
    output_dir = Path(args.output_dir) if args.output_dir else script_dir

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    image_size = tuple(args.image_size)

    print("=" * 60)
    print("  牙列深度图特征库构建")
    print("=" * 60)
    print(f"  检查点: {checkpoint_path}")
    print(f"  数据目录: {data_dir}")
    print(f"  输出目录: {output_dir}")
    print(f"  设备: {device}")
    print(f"  图像尺寸: {image_size}")
    print()

    print("[1/3] 加载模型...")
    model, config_info = load_siamese_encoder(Path(checkpoint_path), device)
    print(f"  Backbone: {config_info['backbone']}")
    print(f"  Shared: {config_info['shared']}")

    print("\n[2/3] 扫描牙列深度图...")
    samples = discover_tooth_images(data_dir)
    if not samples:
        print(f"错误：在 {data_dir} 中未找到任何牙列深度图")
        sys.exit(1)
    print(f"  共发现 {len(samples)} 个牙列深度图")

    print("\n[3/3] 提取特征向量...")
    features, tooth_ids = extract_tooth_features(
        model, samples, image_size, device, args.batch_size
    )

    print(f"\n  特征矩阵形状: {features.shape}")
    print(f"  特征维度: {features.shape[1]}")

    output_dir.mkdir(parents=True, exist_ok=True)

    npy_path = output_dir / "tooth_index.npy"
    json_path = output_dir / "tooth_ids.json"
    meta_path = output_dir / "index_meta.json"

    np.save(npy_path, features)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(tooth_ids, f, ensure_ascii=False, indent=2)

    meta = {
        "num_tooth": len(tooth_ids),
        "feat_dim": features.shape[1],
        "image_size": list(image_size),
        "checkpoint": str(checkpoint_path),
        "model_config": config_info,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n保存完成:")
    print(f"  特征矩阵: {npy_path}")
    print(f"  序号映射: {json_path}")
    print(f"  元信息:   {meta_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
