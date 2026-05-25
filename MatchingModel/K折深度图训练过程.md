# ToothMatchNet Siamese 模型训练指南

本指南介绍如何使用 [kfold_train_only_depth.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\kfold_train_only_depth.py) 训练牙列-牙颌匹配模型。

## 模型概述

### 架构特点（v4-Siamese）

本模型采用 **Siamese 孪生网络架构**，放弃了之前的 cross-attention 方案，原因如下：

- **之前的问题**：ResNet50 输出 7×7 feature map → 49 个 token，对 49 个 token 取均值后，所有样本的均值向量几乎相同，导致模型学会输出 logit=0（sigmoid=0.5）使 loss 最小
- **新架构优势**：
  - 参数量从 51M 降到 ~25M
  - 直接比较特征差异，适合小样本匹配任务
  - GlobalAvgPool 避免了 49-token 均值坍塌问题
  - 差值特征 |f_t - f_e| 直接编码"哪里不同"
  - 乘积特征 f_t * f_e 编码"哪里相似"

### 模型结构

```
tooth_img → Backbone → GlobalAvgPool → [B, feat_dim]
                                                     ↓
eden_img  → Backbone → GlobalAvgPool → [B, feat_dim]
                                                     ↓
                        concat [f_t, f_e, |f_t - f_e|, f_t * f_e, scale_feat]
                                                     ↓
                                             MLP → logit
```

## 环境要求

- Python 3.8+
- PyTorch 1.10+
- torchvision
- scikit-learn
- numpy
- PIL (Pillow)

## 数据准备

### 数据目录结构

```
MatchingData/
├── labels.csv           # 标签文件
├── train/               # 训练集
│   ├── sample_001/
│   │   ├── sample_001_eden_depth.png
│   │   └── sample_001_tooth_depth.png
│   └── ...
├── val/                 # 验证集（可选）
└── test/                # 测试集（可选）
```

### labels.csv 格式

| sample_id | label | split (可选) |
|-----------|-------|--------------|
| sample_001 | 1 | train |
| sample_002 | 0 | train |

- `sample_id`: 样本ID
- `label`: 1表示匹配，0表示不匹配
- `split`: 可选，指定train/val/test

### 图片格式

- 深度图：单通道灰度图（.png）
- 命名规范：
  - 牙列图：`{sample_id}_tooth_depth.png`
  - 牙颌图：`{sample_id}_eden_depth.png`

## 快速开始

### 基本训练命令

```bash
# 进入 MatchingModel 目录
cd MatchingModel

# 使用默认参数训练
python kfold_train_only_depth.py
```

### 服务器后台训练

```bash
# 创建输出目录
mkdir -p ../MatchingCheckpoints/KFold_Siamese_0507

# 后台运行并保存日志
nohup python kfold_train_only_depth.py \
    --output-dir MatchingCheckpoints/KFold_Siamese_0507 \
    > ../MatchingCheckpoints/KFold_Siamese_0507/output.log 2>&1 &

# 查看日志
tail -f ../MatchingCheckpoints/KFold_Siamese_0507/output.log
```

## 命令行参数详解

### K-Fold 配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--k-folds` | 5 | K折交叉验证的折数 |
| `--fold` | None | 只训练特定的折（1-indexed），不指定则训练所有折 |

### 模型配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--backbone` | resnet50 | 骨干网络，可选：resnet50, convnext_tiny 等 |
| `--shared-backbone` | False | 两分支是否共享backbone（默认不共享，因为牙列/牙颌非对称） |
| `--no-pretrained` | False | 不使用预训练权重 |
| `--head-hidden` | [512, 128] | MLP head 隐藏层大小 |
| `--head-dropout` | 0.1 | Head dropout 比例 |

### 训练配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 100 | 最大训练轮数 |
| `--batch-size` | 16 | 批次大小（Siamese 网络建议 ≥16） |
| `--accum-steps` | 1 | 梯度累积步数 |
| `--lr` | 3e-4 | Head 学习率 |
| `--backbone-lr-scale` | 0.1 | Backbone 学习率 = lr * scale（建议 0.1） |
| `--weight-decay` | 1e-2 | 权重衰减 |
| `--focal-alpha` | 0.5 | Focal loss alpha 参数 |
| `--warmup-epochs` | 5 | 学习率预热轮数 |

### 数据和路径配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data-dir` | None | 数据根目录，默认使用 `../MatchingData` |
| `--use-all-splits` | False | 使用 train/val/test 所有分割的数据进行训练 |
| `--output-dir` | MatchingCheckpoints/KFold_Siamese | 输出目录 |
| `--seed` | 42 | 随机种子 |
| `--device` | cuda | 设备：cuda/cpu |

## 常用训练命令示例

### 1. 标准训练（推荐）

```bash
python kfold_train_only_depth.py \
    --output-dir MatchingCheckpoints/KFold_Siamese_v1 \
    --batch-size 16 \
    --lr 3e-4 \
    --backbone resnet50
```

### 2. 快速实验（小批次）

```bash
python kfold_train_only_depth.py \
    --output-dir MatchingCheckpoints/KFold_Siamese_fast \
    --k-folds 3 \
    --epochs 50 \
    --batch-size 8
```

### 3. 使用 ConvNeXt 骨干网络

```bash
python kfold_train_only_depth.py \
    --output-dir MatchingCheckpoints/KFold_ConvNeXt \
    --backbone convnext_tiny \
    --batch-size 16 \
    --lr 2e-4
```

### 4. 共享 Backbone 权重

```bash
python kfold_train_only_depth.py \
    --output-dir MatchingCheckpoints/KFold_Shared \
    --shared-backbone \
    --batch-size 32
```

### 5. 只训练单个折（用于调试）

```bash
python kfold_train_only_depth.py \
    --output-dir MatchingCheckpoints/KFold_Single \
    --fold 0 \
    --epochs 20
```

## 训练输出

### 输出目录结构

```
MatchingCheckpoints/KFold_Siamese_0507/
├── train.log                    # 主训练日志
├── summary.json                 # K-Fold 汇总结果
├── fold_1/
│   ├── best_model.pth           # 第1折最佳模型
│   └── train.log                # 第1折训练日志
├── fold_2/
│   ├── best_model.pth
│   └── train.log
├── fold_3/
│   ├── best_model.pth
│   └── train.log
├── fold_4/
│   ├── best_model.pth
│   └── train.log
└── fold_5/
    ├── best_model.pth
    └── train.log
```

### 模型文件内容

`best_model.pth` 包含：

```python
{
    "epoch": ...,                    # 最佳epoch
    "model_state_dict": ...,         # 模型权重
    "optimizer_state_dict": ...,     # 优化器状态
    "best_f1": ...,                  # 最佳F1分数
    "backbone": ...,                 # 骨干网络名称
    "shared": ...,                   # 是否共享backbone
    "head_hidden": ...,              # head隐藏层
    "head_dropout": ...,             # dropout比例
    "scale_dim": ...                 # scale特征维度
}
```

### summary.json 内容

```json
{
    "config": {
        "backbone": "resnet50",
        "shared": false,
        "pretrained": true,
        "head_hidden": [512, 128],
        "head_dropout": 0.1,
        "lr": 0.0003,
        "backbone_lr_scale": 0.1,
        "batch_size": 16,
        "weight_decay": 0.01,
        "focal_alpha": 0.5,
        "k_folds": 5
    },
    "fold_results": [
        {
            "fold": 1,
            "best_f1": 0.85,
            "best_epoch": 23,
            "train_samples": 574,
            "val_samples": 144
        }
    ],
    "mean_f1": 0.84,
    "std_f1": 0.02
}
```

## 训练监控

### 日志解读

训练日志会输出以下指标：

```
Ep 001/100 | LR=3.00e-04 | Tr Loss=0.6931 Acc=0.500 σ=0.000 | Val Loss=0.6931 Acc=0.500 F1=0.5000
          | P=0.5000 R=0.5000 Spec=0.5000 | TP=50 FP=50 TN=50 FN=50
          | val prob μ=0.5000 σ=0.0000
```

- **Tr Loss/Acc**: 训练集损失/准确率
- **Val Loss/Acc**: 验证集损失/准确率
- **P/R/Spec**: 精确率/召回率/特异度
- **F1**: F1 分数（模型选择的主要指标）
- **TP/FP/TN/FN**: 混淆矩阵
- **val prob μ/σ**: 验证集预测概率均值/标准差

### 异常状态提示

日志会自动提示以下异常状态：

- `← 无区分度`: val prob σ < 0.05（模型输出几乎相同）
- `← 全猜正`: TP = 所有正样本，TN = 0（模型总是预测正例）
- `← 全猜负`: TN = 所有负样本，TP = 0（模型总是预测负例）

## 模型测试

训练完成后，使用 [test_kfold_siamese.py](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\test_kfold_siamese.py) 进行测试：

```bash
# 列出可用的训练目录
python test_kfold_siamese.py --list

# 集成所有折进行测试
python test_kfold_siamese.py \
    --kfold-dir KFold_Siamese_0507 \
    --ensemble \
    --split test
```

详细测试指南请参考 [TEST_GUIDE.md](./TEST_GUIDE.md)（如已创建）。

## 常见问题

### Q: 训练时出现 "No samples for split" 错误？

A: 检查数据目录结构和 labels.csv 是否正确，确保样本ID与目录名一致。

### Q: 如何选择最佳模型？

A: 每个折都会保存 `best_model.pth`（基于验证集 F1 分数）。可以选择 F1 最高的折，或使用集成测试（推荐）。

### Q: 显存不足怎么办？

A: 
- 减小 `--batch-size`（如 8 或 4）
- 增加 `--accum-steps`（如 2 或 4）
- 使用较小的 backbone（如 resnet18）

### Q: 如何恢复训练？

A: 当前版本不支持断点续训。如需继续训练，可以使用 `--fold` 参数只训练未完成的折。

## 超参数调优建议

### 学习率

- Head LR: 1e-4 ~ 5e-4
- Backbone LR scale: 0.01 ~ 0.1（让 head 先学会比较）

### 批次大小

- 建议: 16 ~ 32（更大 batch 使特征对比更稳定）

### Dropout

- 数据少时: 0.2 ~ 0.3
- 数据多时: 0.0 ~ 0.1

### Focal Alpha

- 类别不平衡时调整（0.3 ~ 0.7）

## 参考

- [SiameseMatchNet 实现](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\kfold_train_only_depth.py#L250-L327)
- [训练主循环](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\kfold_train_only_depth.py#L468-L620)
- [数据加载](file:///d:\四川大学\大创\ToothMatchNet\MatchingModel\kfold_train_only_depth.py#L135-L211)
