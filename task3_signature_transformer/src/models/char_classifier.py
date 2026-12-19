"""常用字（GB2312 一级 3,755 字）单字分类模型与预处理。"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as M
from PIL import Image


def build_char_model(num_classes: int) -> nn.Module:
    net = M.resnet18(weights=None)
    net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    net.fc = nn.Linear(512, num_classes)
    return net


def prepare_char(im: Image.Image, size: int = 64) -> Optional[torch.Tensor]:
    """把单字图（手写板/照片）处理成 64x64、黑字白底、归一化后的张量。"""
    im = im.convert("L")
    a = np.asarray(im)
    # 自适应阈值：照片纸底可能是灰色，不能假设白色
    thr, _ = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = a < thr
    if not ink.any():
        return None
    lo = float(a[ink].min())
    hi = max(float(thr - 1), lo + 1.0)
    norm = np.clip((a.astype(np.float32) - lo) / (hi - lo) * 254.0, 0, 254).astype(np.uint8)
    norm[~ink] = 255
    a = norm
    ink = a < 250
    ys, xs = np.where(ink)
    crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    hh, ww = crop.shape
    side = max(hh, ww)
    canvas = np.full((side, side), 255, np.uint8)
    y0, x0 = (side - hh) // 2, (side - ww) // 2
    canvas[y0:y0 + hh, x0:x0 + ww] = crop
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(canvas).float().unsqueeze(0).unsqueeze(0) / 255.0
    return (x - 0.5) / 0.5


@torch.no_grad()
def predict_topk(model, im: Image.Image, chars: List[str], k: int = 5, size: int = 64):
    x = prepare_char(im, size)
    if x is None:
        return []
    device = next(model.parameters()).device
    logits = model(x.to(device))
    prob = torch.softmax(logits, dim=-1)[0]
    vals, idx = prob.topk(min(k, prob.numel()))
    return [(chars[int(i)], float(v)) for v, i in zip(vals, idx)]
