"""整名字识别：切分 -> 单字分类 -> 名字级解码。

新的通用姓名识别流程不依赖原始签名序列模型：
- 先由 char_segment 把姓名图切成单字；
- 再由 ViT 单字分类器给出每个字的 Top-k；
- 最后可用通用字频先验对 Top-k 重新排序，合成整名。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from src.data.char_segment import (
    NameSegmentation,
    _candidate_cuts,
    _estimate_chars,
    _extract_line,
    segment_name_image,
)
from src.models.char_classifier import build_char_model, predict_topk
from src.models.vit_classifier import build_vit_char_model


@dataclass
class CharPrediction:
    raw_char: str
    raw_prob: float
    chosen_char: str
    freq: float
    topk: List[tuple[str, float]]


@dataclass
class NamePrediction:
    text: str
    raw_text: str
    chars: List[CharPrediction]
    segmentation: NameSegmentation
    prior_weight: float


def load_char_checkpoint(checkpoint: str, device: str = "cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    chars = payload["chars"]
    if payload.get("arch") == "vit_char":
        cfg = payload.get("config", {})
        model = build_vit_char_model(
            num_classes=len(chars),
            img_size=int(payload.get("img_size", 64)),
            patch_size=int(cfg.get("patch_size", 8)),
            d_model=int(cfg.get("d_model", 256)),
            nhead=int(cfg.get("nhead", 4)),
            num_layers=int(cfg.get("layers", 6)),
            dim_ff=int(cfg.get("dim_ff", 1024)),
            dropout=float(cfg.get("dropout", 0.1)),
        )
    else:
        model = build_char_model(len(chars))
    model.load_state_dict(payload["model"])
    model.eval().to(device)
    return model, chars, payload


def _make_segmentation(line_gray: np.ndarray, bounds: List[int], est: int) -> NameSegmentation:
    line = Image.fromarray(line_gray)
    chars, boxes = [], []
    for x0, x1 in zip(bounds[:-1], bounds[1:]):
        xa, xb = max(0, x0 - 3), min(line.width - 1, x1 - 1 + 3)
        crop = line.crop((xa, 0, xb + 1, line.height))
        chars.append(crop)
        boxes.append((xa, 0, xb, line.height - 1))
    return NameSegmentation(line=line, chars=chars, boxes=boxes,
                            estimated_chars=est, used_chars=len(chars))


def _model_segmentation(
    image,
    model,
    chars: List[str],
    num_chars: Optional[int] = None,
    char_freq: Optional[Dict[str, float]] = None,
    prior_weight: float = 1.0,
    topk: int = 10,
):
    """当间隙较小时，用单字分类置信度在候选切点中找更合理的 k 段切分。

    投影法只按“最大间隙”切字；字间间隙比字内结构间隙还小时就会被切坏。
    这里把列投影的局部极小值/连通块间隙都作为候选切点，再用 ViT 对每个候选
    单字的 Top-1 置信度做动态规划，选平均置信度最高的 k 段切分。
    """
    line_gray, line_mask = _extract_line(image)
    if line_gray is None or line_mask is None:
        return None
    H, W = line_mask.shape
    est = _estimate_chars(line_mask)
    k = max(1, int(num_chars)) if num_chars else est
    k = min(k, 6)
    if k <= 1 or W < 4:
        return None

    # 单字宽度约束：过窄通常是笔画碎片，过宽通常是两个字被合并。
    min_w = max(8, int(0.18 * H))
    max_w = max(min_w + 1, int(1.5 * H))
    cuts = [p for p in _candidate_cuts(line_mask, max_positions=24)
            if min_w <= p <= W - min_w]
    bounds = [0] + sorted(set(cuts)) + [W]
    n = len(bounds)
    if n < k + 1:
        return None

    # 先缓存所有合法区间的单字 Top-1 置信度。
    prob = [[None] * n for _ in range(n)]
    for i in range(n - 1):
        x0 = bounds[i]
        for j in range(i + 1, n):
            x1 = bounds[j]
            if not (min_w <= x1 - x0 <= max_w):
                continue
            crop = Image.fromarray(line_gray[:, x0:x1])
            ranked = predict_topk(model, crop, chars, k=topk)
            if ranked:
                best = None
                for c, p in ranked:
                    f = float(char_freq.get(c, 0.0)) if char_freq else 0.0
                    value = math.log(max(p, 1e-12)) + prior_weight * f
                    if best is None or value > best:
                        best = value
                prob[i][j] = best

    # 动态规划：恰好切 k 段，最大化各段 Top-1 置信度之和。
    neg = -1e9
    dp = [[neg] * n for _ in range(k + 1)]
    prev = [[-1] * n for _ in range(k + 1)]
    for j in range(1, n):
        if prob[0][j] is not None:
            dp[1][j] = prob[0][j]
            prev[1][j] = 0
    for groups in range(2, k + 1):
        for j in range(1, n):
            best, best_i = neg, -1
            for i in range(1, j):
                if dp[groups - 1][i] <= neg or prob[i][j] is None:
                    continue
                value = dp[groups - 1][i] + prob[i][j]
                if value > best:
                    best, best_i = value, i
            dp[groups][j] = best
            prev[groups][j] = best_i

    if dp[k][n - 1] <= neg:
        return None
    path = [n - 1]
    j = n - 1
    for groups in range(k, 1, -1):
        j = prev[groups][j]
        if j < 0:
            return None
        path.append(j)
    path.append(0)
    path.reverse()
    return _make_segmentation(line_gray, [bounds[i] for i in path], est)


def _segmentation_plausible(seg: NameSegmentation, k: int) -> bool:
    """投影切分结果是否几何上像 k 个正常大小的字。"""
    if seg.used_chars != k or len(seg.boxes) != k or not seg.chars:
        return False
    h = max(1, int(seg.line.height))
    widths = [int(b[2] - b[0] + 1) for b in seg.boxes]
    if not widths:
        return False
    if min(widths) < 0.4 * h or max(widths) > 1.45 * h:
        return False
    if max(widths) / max(1, min(widths)) > 2.0:
        return False
    return True


def _predict_segmentation(seg, model, chars, char_freq, prior_weight, topk):
    preds: List[CharPrediction] = []
    for seg_img in seg.chars:
        ranked = predict_topk(model, seg_img, chars, k=topk)
        if not ranked:
            continue
        raw_char, raw_prob = ranked[0]
        rated = []
        for c, p in ranked:
            f = float(char_freq.get(c, 0.0)) if char_freq else 0.0
            score = math.log(max(p, 1e-12)) + prior_weight * f
            rated.append((c, p, f, score))
        chosen = max(rated, key=lambda x: x[3])
        preds.append(CharPrediction(
            raw_char=raw_char, raw_prob=raw_prob,
            chosen_char=chosen[0], freq=chosen[2], topk=ranked,
        ))
    return preds


def _segmentation_for_k(image, model, chars, k, char_freq, prior_weight, topk):
    seg = segment_name_image(image, num_chars=k)
    if not _segmentation_plausible(seg, k):
        alt = _model_segmentation(
            image, model, chars, num_chars=k,
            char_freq=char_freq, prior_weight=prior_weight, topk=topk,
        )
        if alt is not None:
            seg = alt
    return seg


def recognize_name(
    image,
    model,
    chars: List[str],
    char_freq: Optional[Dict[str, float]] = None,
    num_chars: Optional[int] = None,
    prior_weight: float = 1.0,
    topk: int = 10,
) -> NamePrediction:
    # 先按原投影法切。间隙充足、各组宽度正常时直接使用；
    # 只有切分明显异常（如极小碎片/超宽合并）才用 ViT 置信度重新选切点，
    # 这样既改善小间隙，又避免在正常图上被模型“过度切分”。
    auto = num_chars is None
    seg = segment_name_image(image, num_chars=num_chars)
    k = max(1, int(num_chars)) if num_chars else seg.estimated_chars
    k = min(k, 6)
    if not _segmentation_plausible(seg, k):
        alt = _model_segmentation(
            image, model, chars, num_chars=num_chars,
            char_freq=char_freq, prior_weight=prior_weight, topk=topk,
        )
        if alt is not None:
            seg = alt
    preds = _predict_segmentation(seg, model, chars, char_freq, prior_weight, topk)

    # 字距很小时，行宽/字高估计容易少数一个字（例如“王昌龄”会被估成 2）。
    # 自动模式下再试 k+1；只有平均 Top-1 置信度明显更高才采用，避免把正常图切碎。
    if auto and k < 6 and preds:
        cand_seg = _segmentation_for_k(
            image, model, chars, k + 1, char_freq, prior_weight, topk,
        )
        cand_preds = _predict_segmentation(
            cand_seg, model, chars, char_freq, prior_weight, topk,
        )
        if len(cand_preds) == k + 1:
            current = sum(p.raw_prob for p in preds) / len(preds)
            candidate = sum(p.raw_prob for p in cand_preds) / len(cand_preds)
            if candidate > current + 0.12:
                seg, preds = cand_seg, cand_preds

    return NamePrediction(
        text="".join(p.chosen_char for p in preds),
        raw_text="".join(p.raw_char for p in preds),
        chars=preds,
        segmentation=seg,
        prior_weight=prior_weight,
    )
