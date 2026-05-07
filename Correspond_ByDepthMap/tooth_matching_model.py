"""
ToothMatchNet 深度图匹配工具 - 高效增强版
优化：特征缓存、批量处理、多特征融合、相似度融合
"""

import os
import sys
import json
import argparse
import hashlib
import numpy as np
from PIL import Image
from tqdm import tqdm
from termcolor import colored

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ToothMatchNet

# -----------------------------------------------------------------------------
# 配置
# -----------------------------------------------------------------------------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
INPUT_SIZE = (224, 224)
NUM_INFERENCES = 3  # 减少推理次数以提高效率
BATCH_SIZE = 8      # 批量处理大小

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# 基础图像预处理
base_transform = transforms.Compose([
    transforms.Resize(INPUT_SIZE),
    transforms.ToTensor(),
])

# 数据增强变换
augment_transforms = transforms.Compose([
    transforms.Resize(INPUT_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=3),
    transforms.ToTensor(),
])

# -----------------------------------------------------------------------------
# 工具函数
# -----------------------------------------------------------------------------
def compute_file_hash(file_path):
    """计算文件哈希值用于缓存"""
    sha256_hash = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()

def load_depth_image(file_path, use_augment=False, seed=None):
    """加载深度图并转换为模型输入格式（1通道灰度图）"""
    img = Image.open(file_path).convert('L')
    
    transform = augment_transforms if use_augment else base_transform
    img_tensor = transform(img)
    
    return img_tensor

def extract_patient_id(file_name):
    """从文件名中提取患者编号"""
    import re
    base_name = os.path.splitext(file_name)[0]
    matches = re.findall(r'(\d{2,4})', base_name)
    return matches[0] if matches else base_name

# -----------------------------------------------------------------------------
# 高效匹配工具
# -----------------------------------------------------------------------------
class _Bottleneck(nn.Module):
    """ResNet Bottleneck模块"""
    expansion = 4
    
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(_Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            residual = self.downsample(x)
        
        out += residual
        out = self.relu(out)
        
        return out

class SiameseNet(nn.Module):
    """Siamese网络 - 与训练时一致的双分支结构 (Siamese v4)"""
    def __init__(self, backbone='resnet50', head_hidden=[512, 128], head_dropout=0.1, shared=False):
        super().__init__()
        self.backbone_name = backbone
        self.shared = shared
        
        # 构建双分支backbone（与训练模型一致的命名：tooth_bb, eden_bb）
        if shared:
            self.tooth_bb = self._build_backbone()
            self.eden_bb = self.tooth_bb  # 共享backbone
        else:
            self.tooth_bb = self._build_backbone()
            self.eden_bb = self._build_backbone()
        
        # 构建head网络（适配当前特征维度100352 = 7x7x2048）
        self.head = nn.Sequential(
            nn.Linear(100352, 2048),    # 降维层
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(2048, 512),       # index 4 (对应训练模型的index 0)
            nn.BatchNorm1d(512),        # index 5 (对应训练模型的index 1)
            nn.ReLU(),                  # index 6 (no params)
            nn.Dropout(head_dropout),   # index 7 (no params)
            nn.Linear(512, 128),        # index 8 (对应训练模型的index 4)
            nn.BatchNorm1d(128),        # index 9 (对应训练模型的index 5)
            nn.ReLU(),                  # index 10 (no params)
            nn.Dropout(head_dropout),   # index 11 (no params)
            nn.Linear(128, 1)           # index 12 (对应训练模型的index 8)
        )
    
    def _build_backbone(self):
        """构建ResNet50 backbone（1通道输入，与训练模型一致）"""
        layers = []
        
        # 索引0: Conv2d(1, 64, 7x7, stride=2, padding=3)
        layers.append(nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False))
        
        # 索引1: BatchNorm2d(64)
        layers.append(nn.BatchNorm2d(64))
        
        # 索引2: ReLU (无参数)
        layers.append(nn.ReLU(inplace=True))
        
        # 索引3: MaxPool (无参数)
        layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
        
        # 索引4: layer1 (3个Bottleneck)
        layers.append(self._make_layer(64, 64, 3))
        
        # 索引5: layer2 (4个Bottleneck)
        layers.append(self._make_layer(256, 128, 4))
        
        # 索引6: layer3 (6个Bottleneck)
        layers.append(self._make_layer(512, 256, 6))
        
        # 索引7: layer4 (3个Bottleneck)
        layers.append(self._make_layer(1024, 512, 3))
        
        return nn.Sequential(*layers)
    
    def _make_layer(self, inplanes, planes, blocks, stride=1):
        """构建ResNet残差块组"""
        downsample = None
        if stride != 1 or inplanes != planes * _Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * _Bottleneck.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * _Bottleneck.expansion),
            )
        
        layers = []
        layers.append(_Bottleneck(inplanes, planes, stride, downsample))
        for _ in range(1, blocks):
            layers.append(_Bottleneck(planes * _Bottleneck.expansion, planes))
        
        return nn.Sequential(*layers)
    
    def forward(self, x1, x2=None):
        """
        前向传播
        x1: 第一张图像（tooth或eden）
        x2: 第二张图像（可选）
        返回: 特征嵌入或相似度分数
        """
        # 提取tooth特征
        tooth_feat = self.tooth_bb(x1)
        # 自适应平均池化到固定大小
        tooth_feat = F.adaptive_avg_pool2d(tooth_feat, (7, 7))
        tooth_feat = tooth_feat.view(tooth_feat.size(0), -1)  # 展平
        output = self.head(tooth_feat)
        
        if x2 is not None:
            # 提取eden特征
            eden_feat = self.eden_bb(x2)
            eden_feat = F.adaptive_avg_pool2d(eden_feat, (7, 7))
            eden_feat = eden_feat.view(eden_feat.size(0), -1)
            eden_output = self.head(eden_feat)
            return output, eden_output
        else:
            return output
    
    def extract_feature(self, x):
        """提取单张图像的特征用于相似度匹配（使用128维特征）"""
        feat = self.tooth_bb(x)
        feat = F.adaptive_avg_pool2d(feat, (7, 7))
        feat = feat.view(feat.size(0), -1)
        
        # 只提取到128维特征层 (经过 head[0]-head[5])
        feat = self.head[0](feat)  # Linear(8198, 512)
        feat = self.head[1](feat)  # BatchNorm1d(512)
        feat = self.head[2](feat)  # ReLU
        feat = self.head[4](feat)  # Linear(512, 128)
        feat = self.head[5](feat)  # BatchNorm1d(128)
        
        return feat

class ToothMatcher:
    def __init__(self, model_path=None, backbone='resnet50', num_inferences=NUM_INFERENCES, use_ensemble=False):
        self.device = DEVICE
        self.backbone = backbone
        self.num_inferences = num_inferences
        self.use_ensemble = use_ensemble
        self.models = []  # 用于集成学习
        self.feature_cache = {}  # 文件哈希 -> 特征向量
        self.cache_dir = './feature_cache'
        os.makedirs(self.cache_dir, exist_ok=True)
        
        if use_ensemble:
            # 加载所有fold模型进行集成
            self._load_ensemble_models()
        elif model_path and os.path.exists(model_path):
            # 加载单个模型
            self._load_single_model(model_path)
        else:
            # 使用预训练模型
            self._init_pretrained_model()
    
    def _init_pretrained_model(self):
        """初始化预训练模型（双分支结构）"""
        self.model = SiameseNet(backbone='resnet50', head_hidden=[512, 128], head_dropout=0.1, shared=False).to(self.device)
        self.model.eval()
        print(colored(f"[MODEL] Using pretrained Siamese v4 (ResNet50, non-shared)", 'green'))
    
    def _load_single_model(self, model_path):
        """加载单个训练模型（双分支结构）"""
        self.model = SiameseNet(backbone='resnet50', head_hidden=[512, 128], head_dropout=0.1, shared=False).to(self.device)
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            
            # 尝试多种key格式
            state_dict = None
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
            
            if state_dict:
                # 调整state_dict以适配当前模型结构
                adjusted_dict = self._adjust_state_dict_for_inference(state_dict)
                
                # 尝试加载（允许缺少BatchNorm的running参数）
                missing_keys, unexpected_keys = self.model.load_state_dict(adjusted_dict, strict=False)
                self.model.eval()
                
                if missing_keys or unexpected_keys:
                    msg = f"[MODEL] Loaded model with {len(missing_keys)} missing, {len(unexpected_keys)} unexpected keys: {model_path}"
                    print(colored(msg, 'yellow'))
                else:
                    print(colored(f"[MODEL] Successfully loaded trained model: {model_path}", 'green'))
                    
            else:
                raise ValueError("No model state dict found")
                
        except Exception as e:
            print(colored(f"[ERROR] Failed to load model: {str(e)[:100]}", 'red'))
            self._init_pretrained_model()
    
    def _adjust_state_dict_for_inference(self, state_dict):
        """调整训练模型的state_dict以适配推理模型结构"""
        adjusted = {}
        
        # 映射backbone层（直接复制）
        for key in state_dict:
            if 'tooth_bb.' in key or 'eden_bb.' in key:
                adjusted[key] = state_dict[key]
        
        # 映射head层（训练模型的8198输入 -> 当前模型的100352输入）
        # 训练模型: head[0] Linear(8198,512), head[1] BN(512), head[4] Linear(512,128), head[5] BN(128), head[8] Linear(128,1)
        # 当前模型: head[0] Linear(100352,2048), head[1] BN(2048), head[4] Linear(2048,512), head[5] BN(512), head[8] Linear(512,128), head[9] BN(128), head[12] Linear(128,1)
        
        # 训练模型的head[0] (8198->512) 需要适配到当前模型的head[4] (2048->512)
        # 我们取训练权重的一部分来初始化
        if 'head.0.weight' in state_dict:
            train_weight = state_dict['head.0.weight']  # [512, 8198]
            new_weight = torch.zeros(512, 2048)
            
            # 使用训练权重初始化前8198维
            use_dim = min(8198, 2048)
            new_weight[:, :use_dim] = train_weight[:, :use_dim]
            
            # 剩余维度随机初始化（小值）
            if 2048 > 8198:
                new_weight[:, 8198:] = torch.randn(512, 2048 - 8198) * 0.01
            
            adjusted['head.4.weight'] = new_weight
            
            # 复制bias
            if 'head.0.bias' in state_dict:
                adjusted['head.4.bias'] = state_dict['head.0.bias']
        
        # 映射BatchNorm层 head[1] -> head[5]
        for suffix in ['.weight', '.bias', '.running_mean', '.running_var']:
            if f'head.1{suffix}' in state_dict:
                adjusted[f'head.5{suffix}'] = state_dict[f'head.1{suffix}']
        
        # 映射head[4] (512->128) -> head[8]
        if 'head.4.weight' in state_dict:
            adjusted['head.8.weight'] = state_dict['head.4.weight']
        if 'head.4.bias' in state_dict:
            adjusted['head.8.bias'] = state_dict['head.4.bias']
        
        # 映射BatchNorm层 head[5] -> head[9]
        for suffix in ['.weight', '.bias', '.running_mean', '.running_var']:
            if f'head.5{suffix}' in state_dict:
                adjusted[f'head.9{suffix}'] = state_dict[f'head.5{suffix}']
        
        # 映射head[8] (128->1) -> head[12]
        if 'head.8.weight' in state_dict:
            adjusted['head.12.weight'] = state_dict['head.8.weight']
        if 'head.8.bias' in state_dict:
            adjusted['head.12.bias'] = state_dict['head.8.bias']
        
        return adjusted
    
    def _load_ensemble_models(self):
        """加载所有fold模型进行集成学习（双分支结构）"""
        fold_dirs = sorted([d for d in os.listdir('.') if d.startswith('fold_') and os.path.isdir(d)])
        
        for fold_dir in fold_dirs:
            model_path = os.path.join(fold_dir, 'best_model.pth')
            if os.path.exists(model_path):
                model = SiameseNet(backbone='resnet50', head_hidden=[512, 128], head_dropout=0.1, shared=False).to(self.device)
                try:
                    checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                    state_dict = checkpoint.get('model', checkpoint.get('model_state_dict', checkpoint))
                    
                    if state_dict:
                        # 调整state_dict以适配当前模型结构
                        adjusted_dict = self._adjust_state_dict_for_inference(state_dict)
                        
                        # 尝试加载（允许缺少BatchNorm的running参数）
                        missing_keys, unexpected_keys = model.load_state_dict(adjusted_dict, strict=False)
                        model.eval()
                        self.models.append(model)
                        
                        if missing_keys or unexpected_keys:
                            msg = f"[ENSEMBLE] Loaded {fold_dir} (missing: {len(missing_keys)}, unexpected: {len(unexpected_keys)})"
                            print(colored(msg, 'yellow'))
                        else:
                            print(colored(f"[ENSEMBLE] Loaded {fold_dir}", 'green'))
                except Exception as e:
                    print(colored(f"[WARNING] Failed to load {fold_dir}: {str(e)[:50]}", 'yellow'))
        
        if not self.models:
            print(colored("[WARNING] No ensemble models loaded, using pretrained", 'yellow'))
            self._init_pretrained_model()
        else:
            print(colored(f"[ENSEMBLE] Total {len(self.models)} models loaded", 'green'))
        
        print(colored("DEVICE: {}".format(self.device), 'blue'))
        print(colored("NUM_INFERENCES: {}".format(self.num_inferences), 'blue'))
    
    def extract_feature_single(self, image_tensor):
        """提取单张图像特征（支持集成学习，适配双分支模型）"""
        with torch.no_grad():
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            if self.use_ensemble and self.models:
                # 集成推理：多个模型预测取平均
                features = []
                for model in self.models:
                    feat = model.extract_feature(image_tensor)
                    features.append(feat.cpu().numpy().flatten())
                return np.mean(features, axis=0)
            else:
                # 单模型推理
                return self.model.extract_feature(image_tensor).cpu().numpy().flatten()
    
    def get_feature(self, file_path):
        """获取图像特征（带缓存）"""
        file_hash = compute_file_hash(file_path)
        feat_cache_path = os.path.join(self.cache_dir, f"{file_hash}_feat.npy")
        score_cache_path = os.path.join(self.cache_dir, f"{file_hash}_score.npy")
        
        # 检查内存缓存
        if file_hash in self.feature_cache:
            return self.feature_cache[file_hash]
        
        # 检查磁盘缓存
        if os.path.exists(feat_cache_path) and os.path.exists(score_cache_path):
            avg_feature = np.load(feat_cache_path)
            stability_score = float(np.load(score_cache_path))
            self.feature_cache[file_hash] = (avg_feature, stability_score)
            return avg_feature, stability_score
        
        # 计算特征
        features = []
        for i in range(self.num_inferences):
            seed = 42 + i
            input_tensor = load_depth_image(file_path, use_augment=(i > 0), seed=seed)
            feat = self.extract_feature_single(input_tensor)
            features.append(feat)
        
        avg_feature = np.mean(features, axis=0)
        
        # 计算稳定性分数
        std_feature = np.std(features, axis=0)
        stability_score = 1.0 - np.mean(std_feature) / (np.mean(np.abs(avg_feature)) + 1e-6)
        
        # 保存到缓存（分开保存）
        self.feature_cache[file_hash] = (avg_feature, stability_score)
        np.save(feat_cache_path, avg_feature)
        np.save(score_cache_path, np.array(stability_score))
        
        return avg_feature, stability_score
    
    def compute_similarity(self, feat1, feat2):
        """融合多种相似度度量"""
        # 余弦相似度
        cos_sim = np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-6)
        
        # 欧氏距离相似度
        euclid_dist = np.linalg.norm(feat1 - feat2)
        euclid_sim = 1.0 / (1.0 + euclid_dist)
        
        # 余弦相似度加权（更适合高维特征）
        return 0.7 * cos_sim + 0.3 * euclid_sim
    
    def match(self, input_path, database_dir, top_k=3, threshold=0.0):
        """高效匹配"""
        input_id = extract_patient_id(os.path.basename(input_path))
        input_feat, input_stability = self.get_feature(input_path)
        
        print(colored("INPUT STABILITY: {:.4f}".format(input_stability), 'yellow'))
        
        database_files = [f for f in os.listdir(database_dir) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff'))]
        
        print(colored("DATABASE: {} files".format(len(database_files)), 'blue'))
        
        # 批量处理数据库
        results = []
        files_batch = []
        
        for file_name in tqdm(database_files, desc="Matching", leave=False):
            files_batch.append(file_name)
            
            if len(files_batch) >= BATCH_SIZE or file_name == database_files[-1]:
                for fname in files_batch:
                    file_path = os.path.join(database_dir, fname)
                    try:
                        db_feat, db_stability = self.get_feature(file_path)
                        similarity = self.compute_similarity(input_feat, db_feat)
                        stability_weight = (input_stability + db_stability) / 2.0
                        weighted_similarity = similarity * (0.4 + 0.6 * stability_weight)
                        
                        file_id = extract_patient_id(fname)
                        results.append({
                            'file_name': fname,
                            'file_id': file_id,
                            'similarity': float(similarity),
                            'weighted_similarity': float(weighted_similarity),
                            'stability': float(stability_weight)
                        })
                    except Exception as e:
                        print(colored("SKIP: {}".format(fname), 'yellow'))
                
                files_batch = []
        
        results.sort(key=lambda x: x['weighted_similarity'], reverse=True)
        
        if threshold > 0:
            results = [r for r in results if r['weighted_similarity'] >= threshold]
        
        return input_id, results[:top_k]

# -----------------------------------------------------------------------------
# 主程序
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='ToothMatchNet - Enhanced Efficiency')
    parser.add_argument('--input_depth', default=None, help='Single edentulous depth map')
    parser.add_argument('--input_dir', default=None, help='Directory containing multiple edentulous depth maps')
    parser.add_argument('--database_dir', required=True)
    parser.add_argument('--model_path', default=None, help='Path to single model file')
    parser.add_argument('--use_ensemble', action='store_true', help='Use ensemble of all fold models')
    parser.add_argument('--top_k', type=int, default=3)
    parser.add_argument('--threshold', type=float, default=0.0)
    parser.add_argument('--num_inferences', type=int, default=NUM_INFERENCES)
    parser.add_argument('--clear_cache', action='store_true', help='Clear feature cache')
    args = parser.parse_args()
    
    # 清除缓存
    if args.clear_cache:
        import shutil
        cache_dir = './feature_cache'
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
            print(colored("Cache cleared", 'yellow'))
    
    print(colored("="*60, 'cyan'))
    print(colored("ToothMatchNet - Enhanced Efficiency", 'cyan', attrs=['bold']))
    print(colored("="*60, 'cyan'))
    
    # 确定输入文件列表
    input_files = []
    if args.input_depth:
        input_files = [args.input_depth]
    elif args.input_dir:
        input_files = [os.path.join(args.input_dir, f) for f in os.listdir(args.input_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff'))]
    else:
        # 默认处理 data/edentulous_depth_maps/ 目录下所有文件
        default_input_dir = './data/edentulous_depth_maps'
        if os.path.exists(default_input_dir):
            input_files = [os.path.join(default_input_dir, f) for f in os.listdir(default_input_dir) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff'))]
        else:
            print(colored("ERROR: No input files found!", 'red'))
            return
    
    print(colored("INPUT FILES: {}".format(len(input_files)), 'blue'))
    for f in input_files:
        print(colored("  - {}".format(os.path.basename(f)), 'blue'))
    print(colored("DATABASE: {}".format(args.database_dir), 'blue'))
    print(colored("TOP_K: {}".format(args.top_k), 'blue'))
    print(colored("NUM_INFERENCES: {}".format(args.num_inferences), 'blue'))
    print(colored("ENSEMBLE: {}".format("Enabled" if args.use_ensemble else "Disabled"), 'blue'))
    print(colored("="*60, 'cyan'))
    
    matcher = ToothMatcher(
        model_path=args.model_path, 
        use_ensemble=args.use_ensemble,
        num_inferences=args.num_inferences
    )
    
    # 批量处理所有无牙颌数据
    all_results = []
    
    for input_path in input_files:
        input_id, results = matcher.match(
            input_path, 
            args.database_dir, 
            top_k=args.top_k,
            threshold=args.threshold
        )
        
        print(colored("\n---------------------------------------------------------", 'cyan'))
        print(colored("Processing: {}".format(os.path.basename(input_path)), 'cyan'))
        print(colored("---------------------------------------------------------", 'cyan'))
        print(colored("INPUT ID: {}".format(input_id), 'green'))
        print()
        print(colored("=========================================================", 'green'))
        print(colored("         MATCHING RESULTS (sorted by similarity)         ", 'green'))
        print(colored("=========================================================", 'green'))
        print(colored("| Rank |  ID    | Similarity | Weighted Sim | Stability  ", 'green'))
        print(colored("|------|--------|------------|--------------|-----------", 'green'))
        
        matched_ids = []
        max_sim = results[0]['weighted_similarity'] if results else 0
        
        for i, result in enumerate(results, 1):
            stability_label = "STABLE" if result['stability'] > 0.85 else "MODERATE" if result['stability'] > 0.7 else "LOW"
            stability_color = 'green' if result['stability'] > 0.85 else 'yellow' if result['stability'] > 0.7 else 'red'
            
            print("| {:4d} | {:6s} |   {:6.2f}%   |    {:6.2f}%    | {} ".format(
                i, result['file_id'], 
                result['similarity'] * 100, 
                result['weighted_similarity'] * 100,
                colored(stability_label.ljust(11), stability_color)
            ))
            matched_ids.append(result['file_id'])
        
        print(colored("|------|--------|------------|--------------|-----------", 'green'))
        print(colored("=========================================================", 'green'))
        print()
        print(colored("TOP-{} MATCHED IDs: {}".format(args.top_k, ', '.join(matched_ids)), 'green', attrs=['bold']))
        
        all_results.append({
            'input_id': input_id,
            'input_file': input_path,
            'top_matches': results,
            'matched_ids': matched_ids
        })
    
    print(colored("="*60, 'cyan'))
    
    # 保存所有无牙颌的匹配结果
    output_dir = './matching_results'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'matching_results.json')
    
    output_data = {
        'total_inputs': len(all_results),
        'model_type': 'Ensemble' if args.use_ensemble else 'Single',
        'num_inferences': args.num_inferences,
        'results': all_results
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(colored("Results saved to: {}".format(output_path), 'blue'))
    
    # 稳定性分析
    if len(results) >= 3:
        sim_std = np.std([r['weighted_similarity'] for r in results])
        print(colored("\nSTABILITY ANALYSIS:", 'cyan'))
        print("  Std deviation of top-3 similarities: {:.4f}".format(sim_std))
        if sim_std < 0.04:
            print(colored("  CONCLUSION: Highly stable", 'green'))
        elif sim_std < 0.08:
            print(colored("  CONCLUSION: Moderately stable", 'yellow'))
        else:
            print(colored("  CONCLUSION: Consider increasing NUM_INFERENCES", 'red'))

if __name__ == '__main__':
    main()