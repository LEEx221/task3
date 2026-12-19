"""通用姓名推理：切分图片 -> ViT 单字分类 -> 字频先验整名解码。

示例：
    python scripts/predict_name.py --image demo/examples/li_tianshun_full.jpg
    python scripts/predict_name.py --image 你的名字.jpg --num-chars 3 --prior-weight 1.0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.name_recognizer import load_char_checkpoint, recognize_name  # noqa: E402
from src.utils.config import setup_console  # noqa: E402


def main() -> None:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/run_casia_vit/best.pt")
    ap.add_argument("--image", required=True)
    ap.add_argument("--num-chars", type=int, default=None)
    ap.add_argument("--prior-weight", type=float, default=1.0)
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, chars, _ = load_char_checkpoint(args.checkpoint, device)
    freq = json.loads((ROOT / "data/char_freq_3755.json").read_text(encoding="utf-8"))
    pred = recognize_name(
        Image.open(args.image), model, chars, freq,
        num_chars=args.num_chars, prior_weight=args.prior_weight,
    )
    print("raw top1 :", pred.raw_text)
    print("prior    :", pred.text)
    for i, p in enumerate(pred.chars, 1):
        print(f"  {i}: {p.raw_char} ({p.raw_prob:.1%}) -> {p.chosen_char}")
        print("     " + "，".join(f"{c} {v:.1%}" for c, v in p.topk[:5]))


if __name__ == "__main__":
    main()
