"""ViT 风格的图像编码器：PatchEmbed + 位置编码 + Transformer Encoder。

输入 (B, 1, H, W) -> 输出 (B, N, D) 的视觉 token 序列，
供 Transformer Decoder 做 cross-attention（即 TrOCR 的结构）。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, img_size=(192, 384), patch_size: int = 16, in_chans: int = 1, d_model: int = 256):
        super().__init__()
        self.img_h, self.img_w = img_size
        self.patch_size = patch_size
        self.grid_h = self.img_h // patch_size
        self.grid_w = self.img_w // patch_size
        self.num_patches = self.grid_h * self.grid_w
        self.proj = nn.Conv2d(in_chans, d_model, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                    # (B, D, gh, gw)
        x = x.flatten(2).transpose(1, 2)    # (B, N, D)
        return self.norm(x)


def build_2d_sincos_pos_embed(embed_dim: int, grid_h: int, grid_w: int) -> torch.Tensor:
    """二维正弦位置编码，便于输入分辨率变化时插值复用。"""
    assert embed_dim % 4 == 0
    dim = embed_dim // 4
    omega = torch.arange(dim, dtype=torch.float32) / dim
    omega = 1.0 / (10000 ** omega)

    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    out_y = torch.einsum("m,d->md", ys, omega)
    out_x = torch.einsum("n,d->nd", xs, omega)
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=1)  # (gh, 2d)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=1)  # (gw, 2d)
    emb_y = emb_y[:, None, :].expand(grid_h, grid_w, 2 * dim)
    emb_x = emb_x[None, :, :].expand(grid_h, grid_w, 2 * dim)
    return torch.cat([emb_y, emb_x], dim=-1).reshape(1, grid_h * grid_w, embed_dim)


class ViTEncoder(nn.Module):
    def __init__(
        self,
        img_size=(192, 384),
        patch_size: int = 16,
        in_chans: int = 1,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_ff: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, d_model)
        pos = build_2d_sincos_pos_embed(d_model, self.patch_embed.grid_h, self.patch_embed.grid_w)
        self.register_buffer("pos_embed", pos, persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    @property
    def num_patches(self) -> int:
        return self.patch_embed.num_patches

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(images) + self.pos_embed.to(images.dtype)
        x = self.encoder(x)
        return self.norm(x)
