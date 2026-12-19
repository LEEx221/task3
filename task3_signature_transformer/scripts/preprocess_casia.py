"""把 CASIA-HWDB1.1 的 GNT 文件转成 64x64 灰度单字数据集（3,755 类）。

GNT 格式（官方说明）：
  uint32 样本字节数（含这 4 字节本身）
  uint16 GB 码（小端，例如 啊 = 0xb0a1 存为 a1 b0）
  uint16 宽, uint16 高
  宽*高 个字节的灰度图（0-254 为墨迹，255 为背景）

输出：
  images.u8    原始 uint8 数组 (N,64,64)
  labels.npy   int16，类别 0..3754
  chars.json   3,755 个汉字（类别顺序）
  meta.json    形状信息
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np


def level1_chars():
    chars = []
    for hi in range(0xB0, 0xD8):
        for lo in range(0xA1, 0xFF):
            if hi == 0xD7 and lo > 0xF9:
                break
            try:
                chars.append(bytes([hi, lo]).decode("gb2312"))
            except UnicodeDecodeError:
                pass
    return chars


def prep(bmp: np.ndarray, size: int) -> np.ndarray:
    ink = bmp < 250
    if not ink.any():
        return np.full((size, size), 255, np.uint8)
    ys, xs = np.where(ink)
    crop = bmp[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    hh, ww = crop.shape
    side = max(hh, ww)
    canvas = np.full((side, side), 255, np.uint8)
    y0, x0 = (side - hh) // 2, (side - ww) // 2
    canvas[y0:y0 + hh, x0:x0 + ww] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def iter_samples(gnt_path: Path):
    with open(gnt_path, "rb") as f:
        while True:
            head = f.read(4)
            if len(head) < 4:
                break
            size = struct.unpack("<I", head)[0]
            payload = f.read(size - 4)
            if len(payload) < 6:
                break
            tag = struct.unpack("<H", payload[:2])[0]
            w, h = struct.unpack("<HH", payload[2:6])
            bmp = np.frombuffer(payload[6:6 + w * h], dtype=np.uint8)
            if bmp.size != w * h:
                continue
            yield tag, w, h, bmp.reshape(h, w)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--max-writers", type=int, default=999)
    args = ap.parse_args()

    zpath = Path(args.zip)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"
    if not raw.exists() or not any(raw.rglob("*.gnt")):
        print("unzip...", flush=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw)
    gnts = sorted(raw.rglob("*.gnt"))[: args.max_writers]
    print("gnt files", len(gnts), "size", args.img_size, flush=True)

    chars = level1_chars()
    ch2idx = {c: i for i, c in enumerate(chars)}
    print("classes", len(chars), flush=True)

    idx_file = open(out / "images.u8", "wb")
    labels = []
    writers = []
    total = 0
    bad = 0
    for wi, g in enumerate(gnts):
        n = 0
        for tag, w, h, bmp in iter_samples(g):
            try:
                ch = bytes([tag & 0xFF, tag >> 8]).decode("gb2312")
            except UnicodeDecodeError:
                bad += 1
                continue
            ci = ch2idx.get(ch)
            if ci is None:
                bad += 1
                continue
            img = prep(bmp, args.img_size)
            idx_file.write(img.tobytes())
            labels.append(ci)
            writers.append(wi)
            n += 1
            total += 1
        print(f"writer {wi + 1}/{len(gnts)} {g.name}: {n} samples (total {total})", flush=True)
    idx_file.close()

    np.save(out / "labels.npy", np.asarray(labels, dtype=np.int16))
    np.save(out / "writers.npy", np.asarray(writers, dtype=np.int16))
    (out / "chars.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
    meta = dict(n=total, img_size=args.img_size, classes=len(chars),
                readers=len(gnts), bad=bad, source=str(zpath))
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", meta, flush=True)


if __name__ == "__main__":
    main()
