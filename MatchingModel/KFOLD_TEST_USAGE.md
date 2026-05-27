# KFold Siamese 模型测试脚本使用说明

## 脚本位置

`MatchingModel/test_kfold_siamese.py`

## 使用方法

### 1. 列出可用的 KFold 目录

```bash
cd MatchingModel
python test_kfold_siamese.py --list
```

### 2. 测试单个 Fold

```bash
python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --fold 1
```

### 3. Ensemble 所有 Fold（推荐）

```bash
python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --ensemble
```

### 4. 测试不同数据集

```bash
# 测试验证集
python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --ensemble --split val

# 测试训练集
python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --ensemble --split train

# 测试所有数据（train+val+test）
python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --ensemble --split all
```

### 5. 输出结果到 CSV

```bash
python test_kfold_siamese.py --kfold-dir KFold_Siamese_v2 --ensemble --output results.csv
```

### 6. 指定自定义数据目录

```bash
python test_kfold_siamese.py \
    --kfold-dir KFold_Siamese_v2 \
    --ensemble \
    --data-dir /path/to/data \
    --output test_results.csv
```

## 完整参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--list` | 列出所有可用的 KFold 目录 | - |
| `--kfold-dir` | KFold 目录名称 | 必填 |
| `--fold` | 测试特定 fold（1-indexed） | - |
| `--ensemble` | Ensemble 所有 fold 的预测结果 | - |
| `--split` | 数据集划分：train/val/test/all | test |
| `--data-dir` | 数据根目录（含 train/val/test 子目录） | MatchingData |
| `--threshold` | 分类阈值 | 0.5 |
| `--batch-size` | 批次大小 | 16 |
| `--output` | 输出 CSV 路径 | - |
| `--device` | 设备 | cuda |

## 输出指标

- Accuracy（准确率）
- Precision（精确率）
- Recall（召回率）
- Specificity（特异性）
- F1 Score
- TP/FP/TN/FN 混淆矩阵
- Prob 均值和标准差

## Scale Feature 说明

模型使用 6 维 `scale_feature` 编码大小信息：

| 维度 | 特征 | 含义 |
|------|------|------|
| 0 | log(tooth_scale) | tooth 图片缩放比例 |
| 1 | log(eden_scale) | eden 图片缩放比例 |
| 2 | log(tooth_scale / eden_scale) | 两者缩放比例之比 |
| 3 | log(tooth_fg_ratio) | tooth 前景像素占比（反映牙弓物理大小） |
| 4 | log(eden_fg_ratio) | eden 前景像素占比（反映牙颌物理大小） |
| 5 | log(tooth_fg_ratio / eden_fg_ratio) | 前景大小之比 |

**前景像素占比（fg_ratio）**：深度图中非零像素占总像素的比例，直接反映物体在画面中的占比，是绝对物理大小的有效代理特征。

## 数据目录结构

```
MatchingData/
├── train/
│   ├── sample_001/
│   │   ├── *_tooth_depth.png
│   │   └── *_eden_depth.png
│   └── ...
├── val/
│   └── ...
├── test/
│   └── ...
└── labels.csv
```

`labels.csv` 需包含 `sample_id`, `label`, `split` 列

## 向后兼容性

| checkpoint 版本 | scale_dim | 兼容方式 |
|----------------|-----------|---------|
| 旧版（无 scale_dim 字段） | 3 | 自动回退，截断 fg 特征 |
| 新版（有 scale_dim=6） | 6 | 完整使用所有特征 |

旧 checkpoint 仍可测试，但只使用前 3 维特征（缩放比例），不使用前景占比。

## 注意事项

1. Ensemble 模式对所有 fold 的预测概率取平均，通常比单 fold 效果更好
2. `--data-dir` 指向数据根目录（如 MatchingData），而非子目录
3. 新训练的模型（scale_dim=6）包含前景占比特征，需要重新训练才能使用
