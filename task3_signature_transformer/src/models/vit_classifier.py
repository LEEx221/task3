"""ViT 单字分类器：3,755 个常用字的 Transformer 分类模型。

与签名识别模型共用 ViT 编码器思路：
PatchEmbed -> Transformer Encoder -> 平均池化 -> 线性分类头。
输入 64x64 灰度单字图（由 prepare_char 预处理），输出各汉字类别的 logits。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import ViTEncoder


class ViTCharClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        img_size: int = 64,
        patch_size: int = 8,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 6,
        dim_ff: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.encoder = ViTEncoder(
            img_size=(img_size, img_size),
            patch_size=patch_size,
            in_chans=1,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_ff=dim_ff,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder(images)          # (B, N, D)
        pooled = tokens.mean(dim=1)            # 平均池化所有 patch token
        return self.head(self.norm(pooled))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_vit_char_model(
    num_classes: int,
    img_size: int = 64,
    patch_size: int = 8,
    d_model: int = 256,
    nhead: int = 4,
    num_layers: int = 6,
    dim_ff: int = 1024,
    dropout: float = 0.1,
) -> ViTCharClassifier:
    return ViTCharClassifier(
        num_classes=num_classes,
        img_size=img_size,
        patch_size=patch_size,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_ff=dim_ff,
        dropout=dropout,
    )
