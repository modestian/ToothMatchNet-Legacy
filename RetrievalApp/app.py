"""
app.py — Gradio Web UI：无牙颌深度图 → Top-3 牙列匹配

启动:
    python app.py

    # 指定检查点
    python app.py --checkpoint ../MatchingCheckpoints/KFold_Siamese/fold_1/best_model.pth

    # 指定端口
    python app.py --port 7861
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import torch
from PIL import Image

import gradio as gr

from retrieve import ToothIndex, EdenEncoder, find_checkpoint


class RetrievalApp:
    def __init__(self, checkpoint_path: str, index_dir: str, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.index = ToothIndex(Path(index_dir))
        self.encoder = EdenEncoder(Path(checkpoint_path), self.device)
        self.data_dir = Path(__file__).resolve().parent.parent / "MatchingData"

    def search(self, eden_image, top_k: int = 3) -> List[Dict]:
        if eden_image is None:
            return []

        if isinstance(eden_image, str):
            img = Image.open(eden_image).convert("L")
        elif isinstance(eden_image, np.ndarray):
            img = Image.fromarray(eden_image).convert("L")
        else:
            img = eden_image

        query_feat = self.encoder.encode(img)
        results = self.index.search(query_feat, top_k=top_k)
        return results

    def get_tooth_image(self, sample_id: str) -> Optional[np.ndarray]:
        for split_dir in ["train", "val", "test"]:
            sample_dir = self.data_dir / split_dir / sample_id
            if not sample_dir.is_dir():
                continue
            for f in sample_dir.iterdir():
                if f.is_file() and f.name.endswith("_tooth_depth.png"):
                    img = Image.open(f).convert("L")
                    return np.array(img)
        return None

    def run_search(self, eden_image, top_k):
        if eden_image is None:
            return "请上传无牙颌深度图", None, None, None

        try:
            top_k = int(top_k)
        except (ValueError, TypeError):
            top_k = 3

        results = self.search(eden_image, top_k=top_k)

        if not results:
            return "未找到匹配结果", None, None, None

        text_parts = ["## 检索结果\n"]
        images = [None] * 3

        for i, r in enumerate(results):
            sim_pct = r["similarity"] * 100
            text_parts.append(
                f"### Top-{r['rank']}: {r['sample_id']}\n"
                f"- **相似度**: {sim_pct:.2f}%\n"
                f"- **特征库索引**: {r['index']}\n"
            )

            tooth_img = self.get_tooth_image(r["sample_id"])
            if tooth_img is not None and i < 3:
                images[i] = tooth_img

        result_text = "\n".join(text_parts)

        return result_text, images[0], images[1], images[2]


def parse_args():
    p = argparse.ArgumentParser(description="牙列检索 Gradio Web UI")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--index-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="生成公网分享链接")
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

    index_npy = Path(index_dir) / "tooth_index.npy"
    if not index_npy.exists():
        print(f"错误：特征库不存在 ({index_npy})")
        print("请先运行: python build_index.py")
        sys.exit(1)

    print("正在初始化检索引擎...")
    app = RetrievalApp(checkpoint_path, index_dir, args.device)
    print(f"  特征库: {app.index.num_tooth} 个牙列, 特征维度 {app.index.feat_dim}")
    print(f"  编码器: {app.encoder.config_info}")

    with gr.Blocks(
        title="牙列深度图检索系统",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            "# 牙列深度图检索系统\n"
            "上传无牙颌深度图，系统将检索最匹配的 Top-3 牙列深度图。\n\n"
            "**使用方法**: 上传无牙颌（edentulous）深度图 → 点击「检索」→ 查看匹配结果"
        )

        with gr.Row():
            with gr.Column(scale=1):
                eden_input = gr.Image(
                    label="上传无牙颌深度图",
                    type="numpy",
                    image_mode="L",
                )
                top_k_slider = gr.Slider(
                    minimum=1, maximum=10, value=3, step=1,
                    label="返回 Top-K 结果数",
                )
                search_btn = gr.Button("检索", variant="primary", size="lg")

            with gr.Column(scale=2):
                result_text = gr.Markdown(label="检索结果")

        gr.Markdown("## 匹配牙列深度图")
        with gr.Row():
            img1 = gr.Image(label="Top-1 匹配", type="numpy", image_mode="L")
            img2 = gr.Image(label="Top-2 匹配", type="numpy", image_mode="L")
            img3 = gr.Image(label="Top-3 匹配", type="numpy", image_mode="L")

        gr.Markdown(
            "---\n"
            "### 说明\n"
            "- **相似度**：基于余弦相似度计算，范围 [-1, 1]，越接近 1 越相似\n"
            "- **特征提取**：使用训练好的 SiameseMatchNet 的 eden_bb 编码器\n"
            "- **匹配逻辑**：无牙颌特征与预计算的牙列特征库进行余弦相似度比较"
        )

        search_btn.click(
            fn=app.run_search,
            inputs=[eden_input, top_k_slider],
            outputs=[result_text, img1, img2, img3],
        )

    print(f"\n启动 Gradio 服务 (端口 {args.port})...")
    demo.launch(
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
