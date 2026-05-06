"""
retrieve.py — 在线检索：给定无牙颌深度图，返回 Top-3 最匹配的牙列

核心流程:
    1. 加载预计算的牙列特征库 (tooth_index.npy + tooth_ids.json)
    2. 加载 SiameseMatchNet 的 eden_bb 编码器
    3. 提取用户上传的无牙颌深度图特征
    4. 计算余弦相似度，返回 Top-3

用法:
    # 命令行检索
    python retrieve.py --eden-image path/to/eden_depth.png

    # 指定 Top-K
    python retrieve.py --eden-image path/to/eden_depth.png --top-k 5

    # 指定检查点和索引目录
    python retrieve.py --eden-image path/to/eden_depth.png \
        --checkpoint ../MatchingCheckpoints/KFold_Siamese/fold_1/best_model.pth \
        --index-dir ./
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

from model import SiameseMatchNet, Normalize1ch


def load_depth_only(depth_path,
                    image_size: Tuple[int, int]) -> Tuple[torch.Tensor, float]:
    if isinstance(depth_path, str):
        depth_path = Path(depth_path)

    target_h, target_w = image_size

    if isinstance(depth_path, Path):
        img = Image.open(depth_path).convert("L")
    else:
        img = depth_path.convert("L") if hasattr(depth_path, "convert") else depth_path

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


class ToothIndex:
    def __init__(self, index_dir: Path):
        npy_path = index_dir / "tooth_index.npy"
        json_path = index_dir / "tooth_ids.json"
        meta_path = index_dir / "index_meta.json"

        if not npy_path.exists() or not json_path.exists():
            raise FileNotFoundError(
                f"特征库文件不存在，请先运行 build_index.py 构建。\n"
                f"  缺少: {npy_path} 或 {json_path}"
            )

        self.features = np.load(npy_path)
        with open(json_path, "r", encoding="utf-8") as f:
            self.tooth_ids = json.load(f)

        self.meta = {}
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)

        self.feat_dim = self.features.shape[1]
        self.num_tooth = len(self.tooth_ids)

        norms = np.linalg.norm(self.features, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self.features_normalized = self.features / norms

    def search(self, query_feat: np.ndarray, top_k: int = 3) -> List[Dict]:
        if query_feat.ndim == 1:
            query_feat = query_feat.reshape(1, -1)

        query_norm = np.linalg.norm(query_feat, axis=1, keepdims=True)
        query_norm = np.maximum(query_norm, 1e-8)
        query_normalized = query_feat / query_norm

        similarities = np.dot(query_normalized, self.features_normalized.T)[0]

        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "rank": len(results) + 1,
                "sample_id": self.tooth_ids[idx],
                "similarity": float(similarities[idx]),
                "index": int(idx),
            })

        return results


class EdenEncoder:
    def __init__(self, checkpoint_path: Path, device: torch.device):
        self.device = device
        self.image_size = (224, 224)
        self.normalizer = Normalize1ch()

        ckpt = torch.load(checkpoint_path, map_location=device)

        backbone_name = ckpt.get("backbone", "resnet50")
        shared = ckpt.get("shared", False)
        head_hidden = ckpt.get("head_hidden", (512, 128))
        head_dropout = ckpt.get("head_dropout", 0.1)

        if not isinstance(head_hidden, (tuple, list)):
            head_hidden = (512, 128)
        head_hidden = tuple(head_hidden)

        self.model = SiameseMatchNet(
            backbone_name=backbone_name,
            pretrained=False,
            shared=shared,
            head_hidden=head_hidden,
            head_dropout=head_dropout,
        ).to(device)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.config_info = {
            "backbone": backbone_name,
            "shared": shared,
        }

    @torch.no_grad()
    def encode(self, eden_image) -> np.ndarray:
        if isinstance(eden_image, (str, Path)):
            img, _ = load_depth_only(eden_image, self.image_size)
        elif isinstance(eden_image, Image.Image):
            img, _ = load_depth_only(eden_image, self.image_size)
        elif isinstance(eden_image, torch.Tensor):
            img = eden_image
        else:
            raise TypeError(f"不支持的输入类型: {type(eden_image)}")

        if img.dim() == 3:
            img = img.unsqueeze(0)

        img = self.normalizer(img).to(self.device)

        feat = self.model.encode(self.model.eden_bb, img)
        feat = F.normalize(feat, p=2, dim=1)

        return feat.cpu().numpy().flatten()


def find_checkpoint(proj_root: Path) -> Optional[str]:
    ckpt_base = proj_root / "MatchingCheckpoints"
    candidates = [
        ckpt_base / "KFold_Siamese" / "fold_1" / "best_model.pth",
        ckpt_base / "KFold_Siamese_v2" / "fold_1" / "best_model.pth",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    pths = sorted(ckpt_base.rglob("best_model.pth"))
    if pths:
        return str(pths[0])
    return None


def retrieve(eden_image,
             checkpoint_path: str,
             index_dir: str,
             top_k: int = 3,
             device: str = "cuda") -> List[Dict]:
    device_obj = torch.device(device if torch.cuda.is_available() else "cpu")

    index = ToothIndex(Path(index_dir))
    encoder = EdenEncoder(Path(checkpoint_path), device_obj)

    query_feat = encoder.encode(eden_image)
    results = index.search(query_feat, top_k=top_k)

    return results


def parse_args():
    p = argparse.ArgumentParser(description="无牙颌深度图检索 Top-K 牙列")
    p.add_argument("--eden-image", type=str, required=True,
                   help="无牙颌深度图路径")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Siamese 模型检查点路径")
    p.add_argument("--index-dir", type=str, default=None,
                   help="特征库目录（包含 tooth_index.npy 和 tooth_ids.json）")
    p.add_argument("--top-k", type=int, default=3,
                   help="返回最匹配的 Top-K 牙列")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main():
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    proj_root = script_dir.parent

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = find_checkpoint(proj_root)
    if checkpoint_path is None:
        print("错误：找不到检查点文件，请用 --checkpoint 指定")
        sys.exit(1)

    index_dir = args.index_dir or str(script_dir)

    print("=" * 60)
    print("  无牙颌深度图检索")
    print("=" * 60)
    print(f"  输入图像: {args.eden_image}")
    print(f"  检查点:   {checkpoint_path}")
    print(f"  特征库:   {index_dir}")
    print(f"  Top-K:    {args.top_k}")
    print()

    results = retrieve(
        eden_image=args.eden_image,
        checkpoint_path=checkpoint_path,
        index_dir=index_dir,
        top_k=args.top_k,
        device=args.device,
    )

    print("检索结果:")
    print("-" * 60)
    for r in results:
        print(f"  Top-{r['rank']}: {r['sample_id']}  "
              f"相似度={r['similarity']:.4f}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()
