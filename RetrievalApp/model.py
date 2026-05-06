"""
model.py — RetrievalApp 独立模型定义

从 MatchingModel.kfold_train_only_depth 和 MatchingModel.model 中提取的
最小依赖代码，使 RetrievalApp 无需依赖父项目即可运行。

包含:
    - _BACKBONE_REGISTRY: 支持的 backbone 注册表
    - _make_backbone:     构建 backbone（1通道输入）
    - SiameseMatchNet:    Siamese 匹配网络
    - Normalize1ch:       单通道归一化
    - SCALE_DIM:          scale_feature 维度常量
"""

import torch
import torch.nn as nn
import torchvision.models as tvm
from typing import Tuple


_CONVNEXT_REGISTRY = {
    "convnext_tiny":  (tvm.convnext_tiny,  tvm.ConvNeXt_Tiny_Weights.DEFAULT,  768),
    "convnext_small": (tvm.convnext_small, tvm.ConvNeXt_Small_Weights.DEFAULT, 768),
    "convnext_base":  (tvm.convnext_base,  tvm.ConvNeXt_Base_Weights.DEFAULT,  1024),
    "convnext_large": (tvm.convnext_large, tvm.ConvNeXt_Large_Weights.DEFAULT, 1536),
}

_RESNET_REGISTRY = {
    "resnet18":  (tvm.resnet18,  tvm.ResNet18_Weights.DEFAULT,  512),
    "resnet34":  (tvm.resnet34,  tvm.ResNet34_Weights.DEFAULT,  512),
    "resnet50":  (tvm.resnet50,  tvm.ResNet50_Weights.DEFAULT,  2048),
    "resnet101": (tvm.resnet101, tvm.ResNet101_Weights.DEFAULT, 2048),
}

_BACKBONE_REGISTRY = {**_CONVNEXT_REGISTRY, **_RESNET_REGISTRY}

SCALE_DIM = 3


def _make_backbone(name: str, pretrained: bool):
    reg = _BACKBONE_REGISTRY
    if name not in reg:
        raise ValueError(f"Unknown backbone '{name}'. Choose from: {list(reg)}")
    factory_fn, weights_enum, feat_dim = reg[name]
    weights = weights_enum if pretrained else None
    full = factory_fn(weights=weights)

    if "resnet" in name:
        layers = [full.conv1, full.bn1, full.relu, full.maxpool,
                  full.layer1, full.layer2, full.layer3, full.layer4]
        bb = nn.Sequential(*layers)
        old = full.conv1
        bb[0] = nn.Conv2d(1, old.out_channels, old.kernel_size,
                          old.stride, old.padding, bias=False)
        nn.init.kaiming_normal_(bb[0].weight, mode="fan_out", nonlinearity="relu")
    else:
        bb = full.features
        stem = bb[0][0]
        new_stem = nn.Conv2d(1, stem.out_channels, stem.kernel_size,
                             stem.stride, stem.padding,
                             bias=stem.bias is not None)
        nn.init.kaiming_normal_(new_stem.weight, mode="fan_out", nonlinearity="relu")
        if new_stem.bias is not None:
            nn.init.zeros_(new_stem.bias)
        bb[0][0] = new_stem

    return bb, feat_dim


class Normalize1ch:
    def __init__(self, mean=(0.5,), std=(0.5,)):
        self.mean = torch.tensor(mean).view(1, 1, 1)
        self.std = torch.tensor(std).view(1, 1, 1)

    def __call__(self, x):
        return (x - self.mean) / self.std


class SiameseMatchNet(nn.Module):
    def __init__(self, backbone_name: str, pretrained: bool = True,
                 shared: bool = False,
                 head_hidden: Tuple[int, ...] = (512, 128),
                 head_dropout: float = 0.1,
                 scale_dim: int = SCALE_DIM):
        super().__init__()
        self.shared = shared

        self.tooth_bb, feat_dim = _make_backbone(backbone_name, pretrained)
        if shared:
            self.eden_bb = self.tooth_bb
        else:
            self.eden_bb, _ = _make_backbone(backbone_name, pretrained)

        self.pool = nn.AdaptiveAvgPool2d(1)

        in_dim = feat_dim * 4 + scale_dim
        layers = []
        prev = in_dim
        for h in head_hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU(),
                       nn.Dropout(head_dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)

        self._init_head()

    def _init_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, backbone, x):
        feat = backbone(x)
        return self.pool(feat).flatten(1)

    def forward(self, tooth, eden, scale_feat=None):
        ft = self.encode(self.tooth_bb, tooth)
        fe = self.encode(self.eden_bb, eden)

        diff = (ft - fe).abs()
        prod = ft * fe
        x = torch.cat([ft, fe, diff, prod], dim=1)

        if scale_feat is None:
            scale_feat = torch.zeros(x.shape[0], SCALE_DIM,
                                     device=x.device, dtype=x.dtype)
        x = torch.cat([x, scale_feat], dim=1)
        return self.head(x).squeeze(-1)
