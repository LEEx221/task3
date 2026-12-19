"""把整张姓名图切成单字，供“单字检测 + 常用字分类”流程使用。

针对字间有空隙的工整手写姓名：
1. 二值化并过滤纸面噪点；
2. 用行投影找到文字行（排除照片水印、页边）；
3. 根据行宽/字高自动估计字数，也可由调用方指定；
4. 用列投影的 k-1 个最大间隔切出 k 个字。

对连笔严重、字符互相粘连的签名，纯投影切分会失效；这种情况需要字符检测模型，
本模块把字数作为可选输入，至少可以处理常见的工整姓名。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class NameSegmentation:
    line: Image.Image                 # 裁到整行文字后的图像
    chars: List[Image.Image]          # 单字图像列表
    boxes: List[Tuple[int, int, int, int]]  # 每个字在 line 中的 (x0, y0, x1, y1)
    estimated_chars: int
    used_chars: int


def _to_gray_array(im: Image.Image) -> np.ndarray:
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    return np.asarray(im.convert("L"))


def _runs(mask: np.ndarray, gap: int = 0):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    out, start, prev = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        if i - prev > gap:
            out.append((start, prev))
            start = int(i)
        prev = int(i)
    out.append((start, prev))
    return out


def _ink_mask(gray: np.ndarray, min_area: int = 18) -> np.ndarray:
    """去掉纸面光照/纹理后二值化，再删掉小噪点，返回 bool 墨迹掩码。

    直接对拍照图做 Otsu 会被大面积的浅灰纸面误导（阈值偏高，整张纸都算墨迹），
    所以先用大尺度高斯估计纸面背景，再用 原图/背景 做归一化，突出深色笔画。
    """
    H, W = gray.shape
    g = gray.astype(np.float32)
    bg = cv2.GaussianBlur(g, (0, 0), max(10.0, min(H, W) / 30.0))
    norm = np.clip(g / np.maximum(bg, 1.0) * 255.0, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Otsu 会把纸面折痕也算进来；取略低于 Otsu 的阈值，只保留真正的深色墨迹
    bw = (norm < max(40.0, thr * 0.9)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((bw > 0).astype(np.uint8), 8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def _text_line(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    H, W = mask.shape
    row = mask.sum(axis=1) > 0
    # 把同一字中被分开的笔画（例如“天”的上横）合并为同一行
    max_gap = max(20, int(0.12 * H))
    bands = []
    for y0, y1 in _runs(row):
        if bands and y0 - bands[-1][1] - 1 <= max_gap:
            bands[-1][1] = y1
        else:
            bands.append([y0, y1])
    if not bands:
        return None
    # 选墨迹最多的一行；水印、页边小字通常墨迹远少于正文
    y0, y1 = max(bands, key=lambda b: int(mask[b[0]:b[1] + 1].sum()))
    cols = np.where(mask[y0:y1 + 1].sum(axis=0) > 0)[0]
    if len(cols) == 0:
        return None
    return int(cols[0]), int(y0), int(cols[-1]), int(y1)


def _estimate_chars(line_mask: np.ndarray) -> int:
    ys, xs = np.where(line_mask)
    if len(xs) == 0:
        return 1
    h = int(ys.max() - ys.min() + 1)
    w = int(xs.max() - xs.min() + 1)
    # 中文姓名整体宽高比近似等于字数；限制在 1~6
    return max(1, min(6, int(round(w / max(h, 1)))))


def _extract_line(im: Image.Image) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """提取主文字行，返回 (灰度行图, 墨迹掩码)。"""
    gray = _to_gray_array(im)
    mask = _ink_mask(gray)
    box = _text_line(mask)
    if box is None:
        return None, None
    x0, y0, x1, y1 = box
    line_mask = mask[y0:y1 + 1, x0:x1 + 1]
    line_gray = gray[y0:y1 + 1, x0:x1 + 1]

    # 这一行里可能混入页边/折痕等孤立墨迹；先按列间隔聚成若干簇，取墨迹最多的一簇。
    # 字符内部的左右结构间距通常小于 0.4 个行高；照片边缘噪声通常相隔很远。
    col0 = line_mask.sum(axis=0) > 0
    runs0 = _runs(col0)
    if runs0:
        max_cluster_gap = max(8, int(0.4 * line_mask.shape[0]))
        clusters, cur = [], [runs0[0]]
        for r in runs0[1:]:
            if r[0] - cur[-1][1] - 1 > max_cluster_gap:
                clusters.append(cur)
                cur = [r]
            else:
                cur.append(r)
        clusters.append(cur)

        def cluster_weight(cl):
            return int(line_mask[:, cl[0][0]:cl[-1][1] + 1].sum())

        best_cl = max(clusters, key=cluster_weight)
        cx0, cx1 = best_cl[0][0], best_cl[-1][1]
        line_mask = line_mask[:, cx0:cx1 + 1]
        line_gray = line_gray[:, cx0:cx1 + 1]
    return line_gray, line_mask


def _candidate_cuts(line_mask: np.ndarray, max_positions: int = 24) -> List[int]:
    """候选字间切点：列投影局部极小值 + 连通列块之间的间隙中点。"""
    col = line_mask.sum(axis=0).astype(np.float32)
    if col.size == 0:
        return []
    # 轻微平滑，避免把单个像素的抖动当成切点
    sm = cv2.GaussianBlur(col.reshape(1, -1), (0, 0), 1.2).ravel()
    positions: List[int] = []
    for i in range(1, len(sm) - 1):
        if sm[i] <= sm[i - 1] and sm[i] <= sm[i + 1]:
            positions.append(i)
    # 连通列块之间的间隙中点通常是真正的字间；即使投影谷值不够低也保留
    runs = _runs(col > 0)
    for i in range(len(runs) - 1):
        positions.append((runs[i][1] + runs[i + 1][0]) // 2)
    positions = sorted(set(p for p in positions if 0 < p < len(sm)))
    if len(positions) > max_positions:
        # 先保留所有连通块间隙，再按列墨迹从少到多补充局部极小值
        gaps = {(runs[i][1] + runs[i + 1][0]) // 2 for i in range(len(runs) - 1)}
        ordered = sorted(positions, key=lambda p: (p not in gaps, sm[p]))
        positions = sorted(ordered[:max_positions])
    return positions


def segment_name_image(im: Image.Image, num_chars: Optional[int] = None) -> NameSegmentation:
    line_gray, line_mask = _extract_line(im)
    if line_gray is None or line_mask is None:
        return NameSegmentation(im, [], [], 0, 0)
    line = Image.fromarray(line_gray)

    est = _estimate_chars(line_mask)
    k = max(1, int(num_chars)) if num_chars else est
    k = min(k, 6)

    col = line_mask.sum(axis=0) > 0
    runs = _runs(col)
    if not runs:
        return NameSegmentation(line, [], [], est, 0)

    if len(runs) < k:
        # 字符粘连或墨迹太少：按宽度均分兜底
        xmin, xmax = runs[0][0], runs[-1][1]
        bounds = np.linspace(xmin, xmax, k + 1)
        runs = [(int(bounds[i]), int(bounds[i + 1] - 1)) for i in range(k)]
        groups = runs
    elif len(runs) == k:
        groups = runs
    else:
        gaps = [(runs[i + 1][0] - runs[i][1], i) for i in range(len(runs) - 1)]
        cuts = sorted(i for _, i in sorted(gaps, reverse=True)[: k - 1])
        groups, start = [], 0
        for ci in cuts:
            groups.append((runs[start][0], runs[ci][1]))
            start = ci + 1
        groups.append((runs[start][0], runs[-1][1]))

    chars, boxes = [], []
    for gx0, gx1 in groups:
        # 给邻接笔画留一点余量
        xa, xb = max(0, gx0 - 3), min(line.width - 1, gx1 + 3)
        crop = line.crop((xa, 0, xb + 1, line.height))
        chars.append(crop)
        boxes.append((xa, 0, xb, line.height - 1))
    return NameSegmentation(line=line, chars=chars, boxes=boxes,
                            estimated_chars=est, used_chars=len(chars))
