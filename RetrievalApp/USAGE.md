# RetrievalApp — 牙列深度图检索系统

基于训练好的 SiameseMatchNet 模型，实现 **无牙颌深度图 → Top-K 牙列匹配** 的检索功能。

**本项目完全独立，不依赖父项目 ToothMatchNet**，只需提供：
- 检查点路径（`.pth` 文件）
- 牙列深度图数据目录
- 输出目录

## 整体架构

```
用户上传无牙颌深度图
        ↓
  图像预处理（灰度 → 保持宽高比缩放+零填充 → 归一化到[-1,1]）
        ↓
  eden_bb 编码器提取特征 → L2 归一化 → 查询向量 [feat_dim]
        ↓
  与预计算的牙列特征库做余弦相似度（矩阵点积）
        ↓
  排序 → 返回 Top-K 牙列序号 + 相似度分数
```

## 目录结构

```
RetrievalApp/
├── model.py             # 独立模型定义（SiameseMatchNet + backbone 注册表）
├── build_index.py       # 离线：构建牙列特征库
├── retrieve.py          # 在线：检索 Top-K（可命令行 / 供 app.py 调用）
├── app.py               # Gradio Web UI
├── requirements.txt     # 依赖（独立，无需父项目）
├── USAGE.md             # 本文件
│
│   ── 以下为运行后生成 ──
├── tooth_index.npy      # 特征向量矩阵 [N, feat_dim]
├── tooth_ids.json       # 序号→sample_id 映射
└── index_meta.json      # 元信息（backbone、特征维度等）
```

## 环境准备

```bash
pip install -r requirements.txt
```

依赖仅 5 个包：`torch`、`torchvision`、`Pillow`、`numpy`、`gradio`。

## 使用流程

### 第一步：离线构建特征库（只需运行一次）

用 `tooth_bb` 编码器提取所有牙列深度图的特征向量，保存为本地文件。

```bash
cd RetrievalApp

# 最简用法：指定检查点路径即可
python build_index.py --checkpoint /path/to/best_model.pth

# 指定数据目录（默认为 ../MatchingData）
python build_index.py --checkpoint /path/to/best_model.pth --data-dir /path/to/data

# 指定输出目录（默认为当前目录）
python build_index.py --checkpoint /path/to/best_model.pth --output-dir ./my_index

# 使用 CPU
python build_index.py --checkpoint /path/to/best_model.pth --device cpu
```

**数据目录结构要求：**

```
data_dir/
├── train/
│   ├── sample_0001/
│   │   └── xxx_tooth_depth.png      ← 牙列深度图（灰度 PNG）
│   ├── sample_0002/
│   └── ...
├── val/
└── test/
```

只需每个 sample 子目录下有 `_tooth_depth.png` 后缀的文件即可。

**完整参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--checkpoint` | （必填） | Siamese 模型检查点路径 |
| `--data-dir` | `../MatchingData` | 数据根目录（含 train/val/test 子目录） |
| `--output-dir` | 当前目录 | 特征库输出目录 |
| `--batch-size` | 16 | 批量提取的 batch size |
| `--device` | `cuda` | 计算设备 |
| `--image-size` | `224 224` | 图像尺寸（H W） |

**输出文件：**

- `tooth_index.npy` — 特征矩阵，形状 `[N, feat_dim]`，N 为牙列总数
- `tooth_ids.json` — 列表，`tooth_ids[i]` 对应 `tooth_index[i]` 的 sample_id
- `index_meta.json` — 元信息（backbone 名称、特征维度、检查点路径等）

### 第二步：在线检索

#### 方式 A：命令行检索

```bash
# 基本用法
python retrieve.py --eden-image /path/to/eden_depth.png --checkpoint /path/to/best_model.pth

# 返回 Top-5
python retrieve.py --eden-image /path/to/eden_depth.png --checkpoint /path/to/best_model.pth --top-k 5

# 指定特征库目录（默认为当前目录）
python retrieve.py --eden-image /path/to/eden_depth.png --checkpoint /path/to/best_model.pth --index-dir ./my_index
```

**完整参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--eden-image` | （必填） | 无牙颌深度图路径 |
| `--checkpoint` | （必填） | Siamese 模型检查点路径 |
| `--index-dir` | 当前目录 | 特征库目录 |
| `--top-k` | 3 | 返回最匹配的 Top-K 牙列 |
| `--device` | `cuda` | 计算设备 |

**输出示例：**

```
检索结果:
------------------------------------------------------------
  Top-1: sample_1001  相似度=0.8932
  Top-2: sample_1015  相似度=0.8521
  Top-3: sample_1042  相似度=0.8176
============================================================
```

#### 方式 B：Gradio Web UI

```bash
# 启动服务（默认端口 7860）
python app.py --checkpoint /path/to/best_model.pth

# 指定端口
python app.py --checkpoint /path/to/best_model.pth --port 7861

# 生成公网分享链接
python app.py --checkpoint /path/to/best_model.pth --share

# 使用 CPU
python app.py --checkpoint /path/to/best_model.pth --device cpu

# 指定特征库目录（默认为当前目录）
python app.py --checkpoint /path/to/best_model.pth --index-dir ./my_index
```

**完整参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--checkpoint` | （必填） | Siamese 模型检查点路径 |
| `--index-dir` | 当前目录 | 特征库目录 |
| `--device` | `cuda` | 计算设备 |
| `--port` | 7860 | 服务端口 |
| `--share` | False | 生成公网分享链接 |

**Web UI 操作：**

1. 上传无牙颌深度图（灰度 PNG）
2. 调整 Top-K 滑块（1~10，默认 3）
3. 点击「检索」按钮
4. 查看匹配结果：牙列序号 + 相似度 + 对应牙列深度图

## 在 Python 代码中调用

```python
from retrieve import ToothIndex, EdenEncoder
import torch

# 初始化
index = ToothIndex(index_dir="RetrievalApp/")
encoder = EdenEncoder(
    checkpoint_path="/path/to/best_model.pth",
    device=torch.device("cuda")
)

# 编码无牙颌图像
query_feat = encoder.encode("path/to/eden_depth.png")

# 检索 Top-3
results = index.search(query_feat, top_k=3)

for r in results:
    print(f"Top-{r['rank']}: {r['sample_id']}, 相似度={r['similarity']:.4f}")
```

## 技术细节

### 特征提取

- **牙列特征**：使用 `SiameseMatchNet.tooth_bb` 编码器，输入 `[1, 224, 224]` 灰度图 → backbone → GlobalAvgPool → `[feat_dim]` 向量
- **无牙颌特征**：使用 `SiameseMatchNet.eden_bb` 编码器，流程同上
- 两侧特征均做 **L2 归一化**，使余弦相似度退化为向量点积

### 相似度计算

余弦相似度 = `normalize(query) · normalize(database).T`，范围 [-1, 1]，越接近 1 越相似。

### 预处理一致性

检索时的图像预处理与训练时完全一致：
1. 灰度模式加载（`convert("L")`）
2. 保持宽高比缩放 + 零填充到 224×224
3. `Normalize1ch(mean=0.5, std=0.5)` 归一化到 [-1, 1]

### 支持的 Backbone

| Backbone | 特征维度 |
|----------|----------|
| convnext_tiny | 768 |
| convnext_small | 768 |
| convnext_base | 1024 |
| convnext_large | 1536 |
| resnet18 | 512 |
| resnet34 | 512 |
| resnet50 | 2048 |
| resnet101 | 2048 |

Backbone 类型从检查点中自动读取，无需手动指定。
