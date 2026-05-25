# ToothMatchNet 模型介绍

## 项目概述

**ToothMatchNet** 是一个用于牙列-牙颌匹配的二分类深度学习模型。该模型的核心任务是判断患者的牙列模型图像与无牙颌（牙列缺失）图像是否属于同一人，从而实现牙科修复体的自动匹配与识别。

---

## 目录

1. [核心架构](#核心架构)
2. [网络设计](#网络设计)
3. [模型变体](#模型变体)
4. [数据输入](#数据输入)
5. [数据增强策略](#数据增强策略)
6. [训练策略](#训练策略)
7. [损失函数](#损失函数)
8. [技术规格](#技术规格)
9. [文件结构](#文件结构)

---

## 核心架构

### 设计理念

ToothMatchNet 采用**双分支架构**处理牙科图像匹配问题，主要基于以下洞察：

| 分支 | 图像类型 | 特点 | 处理策略 |
|------|----------|------|----------|
| **Tooth（牙列）** | 牙列印模图像 | 方向固定（U形，开口向下） | 水平翻转增强，禁止垂直翻转 |
| **Eden（牙颌）** | 无牙颌印模图像 | 方向任意（0-360°） | 全角度旋转增强 |

**关键设计决策**：两个分支使用**独立的（不共享）权重编码器**

- 原因：牙列方向固定 vs 牙颌方向任意
- 共享权重会强制相同特征空间 → 错误的归纳偏置
- 独立权重让每个分支专门化

---

## 网络设计

### 架构图（ToothMatchNet + Cross-Attention）

```
┌─────────────────────────────────────────────────────────────────────┐
│                           输入层 (4通道)                              │
├─────────────────────────────────────────────────────────────────────┤
│  牙列图像 (Tooth)              │  牙颌图像 (Eden)                      │
│  [B, 4, H, W]                │  [B, 4, H, W]                        │
│         │                            │                                │
│         ▼                            ▼                                │
│  ┌─────────────┐              ┌─────────────┐                        │
│  │InputAdapter │              │InputAdapter │    4ch → 3ch           │
│  │ (4→3)      │              │ (4→3)      │                        │
│  └─────────────┘              └─────────────┘                        │
│         │                            │                                │
│         ▼                            ▼                                │
│  ┌─────────────┐              ┌─────────────┐                        │
│  │  Backbone   │              │  Backbone   │    ConvNeXt/ResNet      │
│  │ (separate)  │              │ (separate)  │                        │
│  └─────────────┘              └─────────────┘                        │
│         │                            │                                │
│         ▼                            ▼                                │
│  ┌─────────────┐              ┌─────────────┐                        │
│  │ Linear Proj │              │ Linear Proj │    feat_dim → embed_dim │
│  └─────────────┘              └─────────────┘                        │
│         │                            │                                │
│         └──────────┬─────────────────┘                                │
│                    ▼                                                   │
│         ┌──────────────────────┐                                       │
│         │  Cross-Attention    │    双向注意力融合                     │
│         │  (N layers)         │    tooth ↔ eden                      │
│         └──────────────────────┘                                       │
│                    │                                                   │
│                    ▼                                                   │
│         ┌──────────────────────┐                                       │
│         │ GlobalAvgPool +     │                                       │
│         │ Concatenate          │                                       │
│         └──────────────────────┘                                       │
│                    │                                                   │
│                    ▼                                                   │
│         ┌──────────────────────┐                                       │
│         │ Classification Head │    MLP → logit                        │
│         │ [fused | scale]     │                                       │
│         └──────────────────────┘                                       │
│                    │                                                   │
│                    ▼                                                   │
│              [B, 1] logit  →  sigmoid  →  probability                 │
└─────────────────────────────────────────────────────────────────────┘
```

### 架构图（SiameseMatchNet）

```
┌─────────────────────────────────────────────────────────────────────┐
│                           输入层 (单通道深度图)                         │
├─────────────────────────────────────────────────────────────────────┤
│  牙列图像 (Tooth)              │  牙颌图像 (Eden)                      │
│  [B, 1, H, W]                │  [B, 1, H, W]                        │
│         │                            │                                │
│         ▼                            ▼                                │
│  ┌─────────────┐              ┌─────────────┐                        │
│  │  Backbone   │              │  Backbone   │    1ch 输入               │
│  │ (separate/  │              │ (separate/  │    (可选共享)              │
│  │  shared)   │              │  shared)    │                        │
│  └─────────────┘              └─────────────┘                        │
│         │                            │                                │
│         ▼                            ▼                                │
│  ┌─────────────┐              ┌─────────────┐                        │
│  │GlobalAvgPool│              │GlobalAvgPool│                        │
│  │  [B, feat]  │              │  [B, feat]  │                        │
│  └─────────────┘              └─────────────┘                        │
│         │                            │                                │
│         └──────────┬─────────────────┘                                │
│                    ▼                                                   │
│         ┌──────────────────────┐                                       │
│         │  特征拼接与计算        │                                       │
│         │  [f_t, f_e,           │                                       │
│         │   |f_t-f_e|,          │                                       │
│         │   f_t*f_e, scale]     │                                       │
│         └──────────────────────┘                                       │
│                    ▼                                                   │
│         ┌──────────────────────┐                                       │
│         │ MLP Head             │    [512, 128] → 1                     │
│         └──────────────────────┘                                       │
│                    │                                                   │
│                    ▼                                                   │
│              [B, 1] logit  →  sigmoid  →  probability                 │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 模型变体

### 1. ToothMatchNet（原始架构）

| 特性 | 说明 |
|------|------|
| **输入** | 4通道：深度图(1ch) + 法向量图(3ch) |
| **Backbone** | ConvNeXt 系列 / ResNet 系列 |
| **融合方式** | 双向 Cross-Attention |
| **参数量** | ~51M（ConvNeXt Small） |
| **适用场景** | 需要法向量信息的场景 |

**代码位置**：[model.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\model.py#L471-L585)

### 2. SiameseMatchNet（v4 轻量架构）

| 特性 | 说明 |
|------|------|
| **输入** | 1通道：深度图 |
| **Backbone** | ResNet 系列 / ConvNeXt 系列 |
| **融合方式** | 直接特征比较（差值+乘积） |
| **参数量** | ~25M（不共享）/ ~12M（共享） |
| **适用场景** | 小样本匹配任务、计算资源受限 |

**优势**：
- 避免了 Cross-Attention 均值池化坍塌问题
- 直接编码"哪里不同"和"哪里相似"
- GlobalAvgPool 保留更多空间信息

**代码位置**：[kfold_train_only_depth.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\kfold_train_only_depth.py#L250-L327)

---

## 数据输入

### 输入格式

#### ToothMatchNet（4通道）
```
tooth_img:  [B, 4, H, W]   # 深度(1) + 法向量(3)
eden_img:   [B, 4, H, W]   # 深度(1) + 法向量(3)
```

#### SiameseMatchNet（1通道）
```
tooth_img:  [B, 1, H, W]   # 深度图（灰度）
eden_img:   [B, 1, H, W]   # 深度图（灰度）
scale_feature: [B, 6]       # 尺度特征（可选）
```

### Scale Feature（尺度特征）

6维尺度特征编码图像缩放比例信息：

| 索引 | 特征 | 含义 |
|------|------|------|
| 0 | log(tooth_scale) | 牙列图像缩放比例 |
| 1 | log(eden_scale) | 牙颌图像缩放比例 |
| 2 | log(tooth_scale / eden_scale) | 相对缩放比例 |
| 3 | log(tooth_fg_ratio) | 牙列前景占比 |
| 4 | log(eden_fg_ratio) | 牙颌前景占比 |
| 5 | log(tooth_fg_ratio / eden_fg_ratio) | 相对前景占比 |

---

## 数据增强策略

数据增强针对两个分支的不同特性分别设计：

### 牙列（Tooth）分支

| 增强方式 | 参数 | 说明 |
|----------|------|------|
| 水平翻转 | 50% | U形对称，允许水平镜像 |
| 垂直翻转 | 0% | U形开口方向固定，禁止 |
| 旋转 | ±10° | 小角度调整 |
| 尺度抖动 | 15% | 模拟不同牙弓大小 |
| 颜色抖动 | 亮度20%，对比度20% | 模拟不同光照 |

### 牙颌（Eden）分支

| 增强方式 | 参数 | 说明 |
|----------|------|------|
| 水平翻转 | 50% | 任意方向 |
| 垂直翻转 | 50% | 任意方向 |
| 旋转 | ±180° | 全角度旋转 |
| 尺度抖动 | 15% | 模拟不同牙弓大小 |
| 颜色抖动 | 亮度20%，对比度20% | 模拟不同光照 |

**代码位置**：[kfold_train_only_depth.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\kfold_train_only_depth.py#L88-L125)

---

## 训练策略

### 优化器配置

- **算法**：AdamW
- **学习率**：3e-4（head + fusion + adapter）
- **Backbone 学习率**：3e-5（主学习率 × 0.1）
- **权重衰减**：1e-2

### 学习率调度

| 阶段 | 策略 |
|------|------|
| 前 5 个 epoch | Linear warmup |
| 后续 | Cosine annealing |

### K-Fold 交叉验证

- **默认**：5折交叉验证
- **验证指标**：F1 Score（主要选择依据）
- **早停**：patience = 30 epochs

### 冻结策略（可选）

```
前 10 个 epoch：冻结 Backbone，仅训练：
  - InputAdapter (4ch→3ch)
  - Cross-Attention Fusion
  - Classification Head

后续 epoch：解冻 Backbone，微调全部参数
```

---

## 损失函数

### Focal Loss + BCE

```
Loss = -α * (1 - p)^γ * log(p)   (正样本)
       -(1-α) * p^γ * log(1 - p)  (负样本)
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| α (alpha) | 0.25 | 正样本权重 |
| γ (gamma) | 2.0 | 聚焦难样本 |
| label_smoothing | 0.05 | 标签平滑 |

**代码位置**：[losses.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\losses.py)（如存在）

---

## 技术规格

### 支持的 Backbone

| 类别 | 模型 | 特征维度 | 预训练 |
|------|------|----------|--------|
| **ResNet** | resnet18 | 512 | ✓ |
| | resnet34 | 512 | ✓ |
| | resnet50 | 2048 | ✓ |
| | resnet101 | 2048 | ✓ |
| **ConvNeXt** | convnext_tiny | 768 | ✓ |
| | convnext_small | 768 | ✓ |
| | convnext_base | 1024 | ✓ |
| | convnext_large | 1536 | ✓ |

### 参数量对比

| 模型 | Backbone | 融合方式 | 参数量 |
|------|----------|----------|--------|
| ToothMatchNet | ConvNeXt-Small | Cross-Attention | ~51M |
| SiameseMatchNet | ResNet50 | 特征比较 | ~25M |
| SiameseMatchNet | ResNet50 | 特征比较（共享） | ~12M |

### 训练配置

| 配置项 | 默认值 |
|--------|--------|
| 图像尺寸 | 224 × 224 |
| 批次大小 | 16 |
| 最大轮数 | 100（K-Fold）/ 150（标准） |
| 随机种子 | 42 |
| 混合精度 | 启用（AMP） |
| 梯度裁剪 | max_norm = 1.0 |

**配置文件位置**：[config.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\config.py)

---

## 文件结构

```
ToothMatchNet/
├── MatchingModel/
│   ├── model.py                    # ToothMatchNet（Cross-Attention）
│   ├── kfold_train_only_depth.py  # SiameseMatchNet（K-Fold 训练）
│   ├── test_kfold_siamese.py      # 模型测试脚本
│   ├── interactive_test.py         # 交互式测试
│   ├── config.py                   # 全局配置
│   ├── losses.py                   # 损失函数
│   ├── utils.py                    # 工具函数
│   ├── dataset.py                  # 数据集定义
│   ├── preprocessing.py           # 数据预处理
│   └── TRAINING_GUIDE.md           # 训练指南
├── MatchingData/
│   ├── labels.csv                  # 标签文件
│   ├── train/                      # 训练数据
│   ├── val/                        # 验证数据
│   └── test/                       # 测试数据
└── MatchingCheckpoints/
    ├── KFold_Siamese_v1/           # 训练输出
    │   ├── train.log
    │   ├── summary.json
    │   ├── fold_1/
    │   │   ├── best_model.pth
    │   │   └── train.log
    │   └── ...
    └── ...
```

---

## 快速开始

### 训练 SiameseMatchNet

```bash
cd MatchingModel

# 标准训练
python kfold_train_only_depth.py \
    --output-dir ../MatchingCheckpoints/KFold_Siamese_v1 \
    --backbone resnet50 \
    --batch-size 16

# 服务器后台训练
nohup python kfold_train_only_depth.py \
    --output-dir ../MatchingCheckpoints/KFold_Siamese_0507 \
    > ../MatchingCheckpoints/KFold_Siamese_0507/output.log 2>&1 &
```

### 测试模型

```bash
# 列出可用模型
python test_kfold_siamese.py --list

# 集成测试
python test_kfold_siamese.py \
    --kfold-dir KFold_Siamese_v1 \
    --ensemble \
    --split test
```

---

## 参考资料

- **模型实现**：[model.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\model.py)
- **Siamese 实现**：[kfold_train_only_depth.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\kfold_train_only_depth.py)
- **配置文件**：[config.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\config.py)
- **训练指南**：[TRAINING_GUIDE.md](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\TRAINING_GUIDE.md)
