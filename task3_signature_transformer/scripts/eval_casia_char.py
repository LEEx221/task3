"""评估 CASIA 单字分类器：CASIA test 全量。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.name_recognizer import load_char_checkpoint  # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/run_casia_char/best.pt")
    ap.add_argument("--test-dir", default="data/casia_gnt/test")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, chars, payload = load_char_checkpoint(args.checkpoint, str(device))

    test = Path(args.test_dir)
    meta = __import__("json").loads((test / "meta.json").read_text(encoding="utf-8"))
    labels = np.load(test / "labels.npy")
    n = meta["n"]
    ok = ok5 = 0
    import json

    images = np.memmap(test / "images.u8", dtype=np.uint8, mode="r", shape=(n, 64, 64))
    ok = ok5 = 0
    for i in range(0, n, 512):
        x = torch.from_numpy(np.array(images[i:i + 512])).float().unsqueeze(1) / 255.0
        x = (x - 0.5) / 0.5
        logits = model(x.to(device))
        ranks = logits.topk(5, dim=1).indices
        y = torch.from_numpy(labels[i:i + 512].astype(np.int64))
        ok += int((ranks[:, 0].cpu() == y).sum())
        ok5 += int((ranks.cpu() == y[:, None]).any(dim=1).sum())
    print(f"CASIA test {n}: top1={ok / n:.4f} top5={ok5 / n:.4f}")


if __name__ == "__main__":
    main()
