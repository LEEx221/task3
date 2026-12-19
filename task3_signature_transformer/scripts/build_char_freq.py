"""生成 3,755 个常用字的通用字频先验（供整名解码使用）。

依赖 wordfreq（仅生成时使用）；运行时只读取生成的 JSON。
字频先验不是模型参数，只是一个通用的“常见字优先”先验，用于在 Top-k 候选中
纠正单字模型在陌生书写风格上的少量排序错误。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from wordfreq import zipf_frequency

ROOT = Path(__file__).resolve().parents[1]
chars = json.loads((ROOT / "data/casia_gnt/train1/chars.json").read_text(encoding="utf-8"))
out = {c: zipf_frequency(c, "zh") for c in chars}
(ROOT / "data/char_freq_3755.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
missing = sum(v <= 0 for v in out.values())
print(f"wrote {len(out)} chars, missing={missing}")
