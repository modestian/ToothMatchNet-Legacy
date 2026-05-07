# ToothMatchNet 深度图匹配工具使用指南

## 功能概述

本工具利用训练好的 ToothMatchNet Siamese 模型，实现**无牙颌深度图与牙列深度图的匹配**。输入一张无牙颌深度图，系统将从数据库中找出相似度最高的前3个牙列深度图。

## 项目结构

```
KFold_Siamese/
├── fold_1/
│   └── best_model.pth          # 第1折训练模型
├── fold_2/
│   └── best_model.pth          # 第2折训练模型
├── summary.json                # 模型配置和训练结果
├── tooth_matching_inference.py # 匹配推理脚本
└── README_MATCHING.md          # 使用说明
```

## 数据准备

### 深度图数据库结构

请将牙列深度图按照以下结构组织：

```
database/                       # 数据库根目录
├── patient_001/               # 患者1目录
│   ├── upper_depth.png        # 上颌深度图
│   └── lower_depth.png        # 下颌深度图
├── patient_002/
│   ├── upper_depth.png
│   └── lower_depth.png
└── ...
```

### 深度图要求

- 格式：支持 PNG、JPG、JPEG、TIFF
- 尺寸：建议 224x224（程序会自动resize）
- 类型：灰度图像（单通道）

## 使用方法

### 命令行调用

```bash
python tooth_matching_inference.py \
    --input_depth /path/to/edentulous_depth.png \
    --database_dir /path/to/database/ \
    --model_dir ./ \
    --config_path ./summary.json \
    --output_dir ./matching_results \
    --top_k 3 \
    --device cuda
```

### 参数说明

| 参数 | 说明 | 必填 |
|------|------|------|
| --input_depth | 输入无牙颌深度图路径 | 是 |
| --database_dir | 牙列深度图数据库目录 | 是 |
| --model_dir | 训练模型目录（默认当前目录） | 否 |
| --config_path | 配置文件路径（默认 ./summary.json） | 否 |
| --output_dir | 结果输出目录（默认 ./matching_results） | 否 |
| --top_k | 返回前k个匹配结果（默认3） | 否 |
| --device | 运行设备（cuda/cpu，默认自动检测） | 否 |

### 使用示例

```bash
# 示例1：基本用法（自动选择最好的模型）
python tooth_matching_inference.py \
    --input_depth ./test_data/edentulous_001.png \
    --database_dir ./database/tooth_depth_maps/

# 示例2：指定设备和输出目录
python tooth_matching_inference.py \
    --input_depth ./data/input.png \
    --database_dir ./data/database/ \
    --output_dir ./results/ \
    --top_k 5 \
    --device cpu
```

## 输出结果

### 控制台输出示例

```
===== ToothMatchNet 深度图匹配工具 =====
📌 输入深度图: ./test_data/edentulous.png
📌 数据库目录: ./database/
📌 使用设备: cuda

📥 加载模型配置...
✅ 配置加载完成: backbone=resnet50, head=[512, 128]

📥 加载训练模型...
✅ 成功加载模型: best_model.pth (F1=0.8000)

📥 处理输入深度图...
✅ 输入深度图嵌入提取完成

📥 加载牙列数据库...
✅ 数据库加载完成，共 156 个样本

🔍 正在搜索匹配的牙列深度图...
匹配进度: 100%|██████████| 156/156 [00:12<00:00, 12.50it/s]

===== 匹配结果 =====

🏆 第1名匹配:
   文件路径: ./database/patient_042/upper_depth.png
   相似度: 0.9234

🏆 第2名匹配:
   文件路径: ./database/patient_108/lower_depth.png
   相似度: 0.8912

🏆 第3名匹配:
   文件路径: ./database/patient_075/upper_depth.png
   相似度: 0.8765

📥 匹配结果已保存至: ./matching_results/matching_results.json

===== 匹配完成 =====
```

### JSON输出格式

```json
{
  "input_depth": "./test_data/edentulous.png",
  "database_dir": "./database/",
  "model_used": "./fold_5/best_model.pth",
  "top_matches": [
    {
      "rank": 1,
      "file_path": "./database/patient_042/upper_depth.png",
      "similarity": 0.9234,
      "relative_path": "patient_042/upper_depth.png"
    },
    {
      "rank": 2,
      "file_path": "./database/patient_108/lower_depth.png",
      "similarity": 0.8912,
      "relative_path": "patient_108/lower_depth.png"
    },
    {
      "rank": 3,
      "file_path": "./database/patient_075/upper_depth.png",
      "similarity": 0.8765,
      "relative_path": "patient_075/upper_depth.png"
    }
  ],
  "config": {
    "backbone": "resnet50",
    "head_hidden": [512, 128],
    "head_dropout": 0.1
  }
}
```

## 模型选择策略

程序会自动选择**5折交叉验证中F1分数最高的模型**进行推理：

```python
# 自动选择最佳模型
for fold_info in fold_results:
    if f1 > best_f1:
        best_f1 = f1
        best_model_path = model_path
```

当前最佳模型：**fold_5**（F1=0.8000）

## 依赖安装

```bash
# 安装基础依赖
pip install torch torchvision numpy pillow tqdm termcolor

# 检查CUDA是否可用
python -c "import torch; print(torch.cuda.is_available())"
```

## 注意事项

1. **深度图质量**：确保输入深度图和数据库深度图具有相似的光照和视角
2. **模型兼容性**：本工具仅支持 ToothMatchNet Siamese 模型格式
3. **内存占用**：处理大型数据库时建议使用GPU加速
4. **相似度阈值**：相似度范围为 [-1, 1]，值越大表示越相似

## 技术原理

1. **特征提取**：使用 ResNet50 提取深度图特征
2. **嵌入生成**：通过头部网络将特征映射到128维嵌入空间
3. **相似度计算**：使用余弦相似度衡量嵌入向量之间的距离
4. **Top-K匹配**：返回相似度最高的前K个结果

## 故障排除

### 常见错误

| 错误信息 | 解决方案 |
|----------|----------|
| 模型文件不存在 | 检查 fold_x/best_model.pth 是否存在 |
| 输入文件不存在 | 确认 --input_depth 参数路径正确 |
| 数据库为空 | 检查 --database_dir 目录中是否有图像文件 |
| CUDA内存不足 | 使用 --device cpu 或减少 batch_size |

### 性能优化建议

1. 使用GPU加速（--device cuda）
2. 对数据库进行预处理，提前计算并缓存嵌入向量
3. 使用近似最近邻搜索算法（如FAISS）加速匹配

## 扩展功能

未来可扩展的功能：
- [ ] 添加可视化匹配结果
- [ ] 支持批量输入处理
- [ ] 集成FAISS索引加速
- [ ] 添加相似度阈值过滤
- [ ] 支持多种深度图格式自动转换
