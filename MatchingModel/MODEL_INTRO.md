# ToothMatchNet 模型介绍

## 1. 当前任务与结论

ToothMatchNet 用于判断一对牙列投影图和无牙颌投影图是否满足实验定义下的匹配关系。当前论文实验以正交深度投影作为输入，投影过程保留物理尺度，使较大的模型在图像中仍然表现为较大的前景范围。

截至 `Data_20260527`，最终选中的模型配置是：

| 项目 | 当前选择 |
|------|----------|
| 输入 | 牙列深度图 + 无牙颌深度图，均为单通道 |
| 几何表达 | 保留正交投影中的绝对尺度信息 |
| Backbone | 两个独立的 ImageNet 预训练 ResNet50 |
| 融合 | `[f_t, f_e, |f_t-f_e|, f_t*f_e]` |
| 显式 scale feature | 不输入网络 |
| 训练入口 | [`kfold_train_no_scale_feat.py`](./kfold_train_no_scale_feat.py) |
| 主要结果 | 5-fold F1 = `0.7107 +/- 0.0218` |

这里需要特别区分两个概念：

- **保留绝对尺度**：牙列和无牙颌投影在输入图像中仍保留其相对于固定物理画布的前景大小。这是当前最优模型使用的信息。
- **显式 scale feature**：额外拼接由缩放比例和前景占比计算得到的 6 维向量。最新实验表明，该向量没有提升表现，因此最终模型不使用它。

## 2. 当前主模型

### 2.1 输入与预处理

主模型在 [`kfold_train_no_scale_feat.py`](./kfold_train_no_scale_feat.py) 中实现。每个样本包含：

```text
tooth_img: [B, 1, 224, 224]   # 牙列深度投影
eden_img:  [B, 1, 224, 224]   # 无牙颌深度投影
label:     [B]                 # 0 = non-match, 1 = match
```

两张输入图均采用：

1. 灰度深度图读取；
2. 保持宽高比的缩放；
3. 居中 padding 至 `224 x 224`；
4. 单通道归一化，`mean=0.5`，`std=0.5`。

由于缩放针对完整 metric canvas 而不是单独裁剪前景，牙弓在画布中的相对占用大小被保留下来。模型可以从图像本身学习尺寸相容性，而无需额外输入人工构造的尺度向量。

### 2.2 双分支独立编码器

牙列与无牙颌是两种不同形态的结构，其视觉分布并不对称：

| 分支 | 输入对象 | 主要特点 |
|------|----------|----------|
| Tooth | 有牙牙列投影 | 具有清晰牙弓和牙冠轮廓，方向相对稳定 |
| Eden | 无牙颌投影 | 主要表现为牙槽嵴轮廓，结构更平滑且方向变化更大 |

因此当前模型使用**不共享权重**的两个 ResNet50 编码器：

```text
tooth image --> Tooth ResNet50 --> GAP --> f_t
eden image  --> Eden  ResNet50 --> GAP --> f_e
```

共享编码器的 baseline 明显下降，支持这种异构双分支设计。

### 2.3 特征融合与分类头

每个分支经全局平均池化获得特征向量 `f_t` 和 `f_e`。主模型使用四路融合：

```text
z = concat(f_t, f_e, abs(f_t - f_e), f_t * f_e)
```

其中：

| 分量 | 作用 |
|------|------|
| `f_t`, `f_e` | 保留两个分支各自的形态表征 |
| `abs(f_t - f_e)` | 显式表示跨结构差异 |
| `f_t * f_e` | 表示对应维度上的共同响应 |

融合向量进入 MLP 分类头：

```text
z --> Linear(512) --> LayerNorm --> GELU --> Dropout(0.1)
  --> Linear(128) --> LayerNorm --> GELU --> Dropout(0.1)
  --> Linear(1) --> logit
```

最终通过 sigmoid 将 logit 转换为匹配概率。

### 2.4 架构示意

```text
Metric-preserving depth projections

 Tooth [B,1,224,224]                         Eden [B,1,224,224]
          |                                           |
          v                                           v
 Independent ResNet50                         Independent ResNet50
          |                                           |
          v                                           v
        GAP                                         GAP
          |                                           |
         f_t                                         f_e
           \                                         /
            \---------------------------------------/
                             |
                             v
           [f_t, f_e, |f_t - f_e|, f_t * f_e]
                             |
                             v
                       MLP [512, 128]
                             |
                             v
                      match probability
```

## 3. 模型与消融变体

### 3.1 实际使用的深度图模型

| 配置 | 实现文件 | 目的 |
|------|----------|------|
| **Selected IndepSiamese, no explicit scale feature** | [`kfold_train_no_scale_feat.py`](./kfold_train_no_scale_feat.py) | 当前主模型；保留图像绝对尺度，不输入 6 维尺度向量 |
| IndepSiamese with explicit scale feature | [`kfold_train_scale_feat.py`](./kfold_train_scale_feat.py) | 检验显式尺度向量是否有帮助 |
| No tooth absolute scale | [`kfold_train_no_scale_preserve.py`](./kfold_train_no_scale_preserve.py) | 将牙列前景标准化到画布占比 `0.85`，检验牙列绝对尺度的重要性 |
| 2-way fusion | [`kfold_train_siamese_2way.py`](./kfold_train_siamese_2way.py) | 仅拼接 `[f_t, f_e]`，移除差值与乘积特征 |
| ConcatClassifier / SharedSiamese | [`kfold_train_baselines.py`](./kfold_train_baselines.py) | 结构 baseline |

### 3.2 四通道 Cross-Attention 实现

[`model.py`](./model.py) 与 [`dataset.py`](./dataset.py) 还保留了早期 ToothMatchNet 实现：

```text
depth + normal map (4 channels)
        --> 4-to-3 InputAdapter
        --> branch backbones
        --> Cross-Attention fusion
        --> classification head
```

这套实现不是 `Data_20260527` 比较表中的最终选中模型。与之配套的 [`train.py`](./train.py) 和 [`predict.py`](./predict.py) 应视为四通道架构入口，不应直接用于加载当前深度图 K-fold 模型的 checkpoint。

当前深度图主模型的推理入口是 [`predict_no_scale_feat.py`](./predict_no_scale_feat.py)。它默认使用无显式 scale feature 的 IndependentSiamese 配置，并加载 `kfold_train_no_scale_feat.py` 生成的 `fold_*/best_model.pth`。

## 4. Scale Feature 与绝对尺度消融

### 4.1 显式 Scale Feature 版本

[`kfold_train_scale_feat.py`](./kfold_train_scale_feat.py) 计算并输入 6 维尺度特征：

| 维度 | 定义 |
|------|------|
| 1 | `log(tooth_scale)` |
| 2 | `log(eden_scale)` |
| 3 | `log(tooth_scale / eden_scale)` |
| 4 | `log(tooth_foreground_ratio)` |
| 5 | `log(eden_foreground_ratio)` |
| 6 | `log(tooth_foreground_ratio / eden_foreground_ratio)` |

该变体继续保留图像内的物理尺度，同时向分类头显式提供尺度统计量。

### 4.2 当前主模型为什么没有显式 Scale Feature

[`kfold_train_no_scale_feat.py`](./kfold_train_no_scale_feat.py) 使用完全相同的 metric-preserving 图像输入与四路融合，仅令 `scale_dim=0`。它的 F1 为 `0.7107`，高于显式尺度版本的 `0.6889`。

因此当前结论不是“尺度不重要”，而是：

> 保留在投影图中的绝对尺度有益；额外手工拼接尺度向量没有带来额外收益。

### 4.3 移除牙列绝对尺度的版本

[`kfold_train_no_scale_preserve.py`](./kfold_train_no_scale_preserve.py) 不是简单删除 scale vector，而是改变牙列图像预处理：

```text
tooth foreground crop --> resize to canonical occupancy = 0.85
edentulous projection --> keep metric canvas
```

该操作使牙列分支不再携带原始前景绝对大小线索。其 F1 降至 `0.6629`，相较主模型下降 `0.0477`，为保留牙列绝对尺度提供实验支持。

## 5. 最新实验结果

结果文件位于 [`../Data_20260527/`](../Data_20260527/)；表中数值来自对应的 `summary_*.json`。

| 类型 | 模型配置 | 显式尺度特征 | Mean F1 | Std | 相对主模型 |
|------|----------|--------------|---------|-----|------------|
| Selected model | Independent Siamese, four-way fusion, metric-preserving images | No | **0.7107** | 0.0218 | - |
| Ablation | Independent Siamese, 2-way fusion | No | 0.7105 | 0.0281 | -0.0002 |
| Ablation | Independent Siamese with explicit scale vector | Yes | 0.6889 | 0.0183 | -0.0217 |
| Baseline | ConcatClassifier | No | 0.6850 | 0.0123 | -0.0256 |
| Ablation | Remove tooth absolute scale, occupancy = 0.85 | No | 0.6629 | 0.0360 | -0.0477 |
| Baseline | Shared Siamese | No | 0.6429 | 0.0413 | -0.0677 |

主模型与 2-way fusion 的均值非常接近，因此“差值/乘积融合明显优于二路融合”的论断不应过度扩大；当前更稳妥的表述是，四路融合取得最高平均 F1，并作为最终配置。相比之下，移除牙列绝对尺度和共享编码器都造成了清晰的性能下降。

## 6. 数据与训练设置

### 6.1 数据组织

深度图 K-fold 脚本使用以下结构：

```text
MatchingData/
|-- labels.csv                 # sample_id, split, label
|-- train/
|   |-- sample_xxxx/
|   |   |-- *_tooth_depth.png
|   |   `-- *_eden_depth.png
|   `-- ...
|-- val/
`-- test/
```

默认情况下，实验脚本仅从 `train` split 构建 K-fold 数据集；使用 `--use-all-splits` 才会合并其他 split。最新实验日志显示，在缺失投影图的样本被跳过后，进入 5-fold 评估的有效样本数为 `718`。

### 6.2 数据增强

训练集在两个分支上使用不同增强，验证集不使用增强：

| 分支 | 旋转 | 水平翻转 | 垂直翻转 | 尺度抖动 | 灰度亮度/对比度 |
|------|------|----------|----------|----------|-----------------|
| Tooth | `+/-10` degrees | `0.5` | `0.0` | `+/-15%` | `+/-20%` |
| Eden | `+/-180` degrees | `0.5` | `0.5` | `+/-15%` | `+/-20%` |

### 6.3 训练配置

| 项目 | 最新实验设置 |
|------|--------------|
| Backbone | ResNet50, ImageNet pretrained |
| Branch sharing | False |
| Input size | `224 x 224`, single-channel |
| Folds | 5-fold stratified cross-validation |
| Epochs | 100 |
| Batch size | 16 |
| Optimizer | AdamW |
| Head learning rate | `3e-4` |
| Backbone learning rate | `3e-5` |
| Weight decay | `1e-2` |
| Warmup | 5 epochs |
| Scheduler | Cosine annealing after warmup |
| Early stopping | 30 epochs without improved validation F1 |
| Head hidden layers | `[512, 128]` |
| Head dropout | `0.1` |
| Random seed | 42 |

### 6.4 损失与选择指标

深度图实验通过 [`losses.py`](./losses.py) 使用 `BCEFocalLoss`：

```text
loss = 0.5 * LabelSmoothedBCE + 0.5 * FocalLoss
```

其中训练脚本将 `focal_alpha` 设置为 `0.5`，`gamma=2.0` 与 `label_smoothing=0.05` 沿用配置默认值，并按每个训练 fold 的正负比例设置 `pos_weight`。模型选择依据为验证集 F1。

## 7. 运行入口

以下命令均从项目根目录 `ToothMatchNet/` 执行。

### 7.1 当前主模型

```bash
python MatchingModel/kfold_train_no_scale_feat.py \
  --data-dir MatchingData \
  --output-dir MatchingCheckpoints/KFold_NoScaleFeat \
  --backbone resnet50 \
  --epochs 100 \
  --batch-size 16
```

### 7.2 显式尺度特征对照

```bash
python MatchingModel/kfold_train_scale_feat.py \
  --data-dir MatchingData \
  --output-dir MatchingCheckpoints/KFold_WithScaleFeat \
  --backbone resnet50 \
  --epochs 100 \
  --batch-size 16
```

### 7.3 移除牙列绝对尺度消融

```bash
python MatchingModel/kfold_train_no_scale_preserve.py \
  --data-dir MatchingData \
  --output-dir MatchingCheckpoints/KFold_NoScalePreserve \
  --tooth-canonical-occupancy 0.85 \
  --backbone resnet50 \
  --epochs 100 \
  --batch-size 16
```

### 7.4 Baselines

```bash
python MatchingModel/kfold_train_baselines.py \
  --model concat \
  --data-dir MatchingData \
  --output-dir MatchingCheckpoints/Baseline_Concat

python MatchingModel/kfold_train_baselines.py \
  --model shared_siamese \
  --data-dir MatchingData \
  --output-dir MatchingCheckpoints/Baseline_SharedSiamese
```

### 7.5 二路融合消融

```bash
python MatchingModel/kfold_train_siamese_2way.py \
  --data-dir MatchingData \
  --output-dir MatchingCheckpoints/KFold_Siamese2Way \
  --backbone resnet50
```

每个 K-fold 训练脚本会在指定输出目录下生成：

```text
output_dir/
|-- train.log
|-- summary.json
|-- fold_1/best_model.pth
|-- fold_1/train.log
`-- ...
```

## 8. 代码文件说明

| 文件 | 当前作用 |
|------|----------|
| [`kfold_train_no_scale_feat.py`](./kfold_train_no_scale_feat.py) | 论文选中的深度图主模型训练入口 |
| [`kfold_train_scale_feat.py`](./kfold_train_scale_feat.py) | 显式尺度特征对照 |
| [`kfold_train_no_scale_preserve.py`](./kfold_train_no_scale_preserve.py) | 移除牙列绝对尺度消融 |
| [`kfold_train_siamese_2way.py`](./kfold_train_siamese_2way.py) | 二路融合消融 |
| [`kfold_train_baselines.py`](./kfold_train_baselines.py) | Concat 与 Shared Siamese baselines |
| [`losses.py`](./losses.py) | BCE/Focal 组合损失实现 |
| [`utils.py`](./utils.py) | 日志、调度器、checkpoint 等共用辅助函数 |
| [`predict_no_scale_feat.py`](./predict_no_scale_feat.py) | 当前深度图主模型的预测入口，默认无显式 scale feature |
| [`model.py`](./model.py) | 早期四通道 Cross-Attention 网络实现 |
| [`dataset.py`](./dataset.py) | 与四通道网络对应的数据集实现 |
| [`train.py`](./train.py), [`predict.py`](./predict.py) | 四通道网络的训练与推理入口 |

## 9. 与几何验证的关系

模型输出的是学习得到的匹配概率，不能单独说明预测具有可解释的临床几何合理性。项目根目录的 [`../几何验证方案.md`](../%E5%87%A0%E4%BD%95%E9%AA%8C%E8%AF%81%E6%96%B9%E6%A1%88.md) 设计了独立的投影标记与几何测量流程，用于在匹配预测之后检查牙弓曲线、牙槽嵴曲线、中线和前方参考线的一致性。

因此当前整体流程应理解为：

```text
metric-preserving orthographic projection
        --> depth-image Siamese matching prediction
        --> independent geometry-based reliability verification
```

几何验证是后验可靠性分析，不参与当前网络训练，也不应被表述为提升模型 F1 的训练模块。
