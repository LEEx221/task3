"""通用工具：配置读取、随机种子、控制台编码。"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def setup_console() -> None:
    """Windows 下重定向输出时避免中文编码报错。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def load_config(path: str | os.PathLike) -> Dict[str, Any]:
    """读取 JSON 配置，并补全默认字段。"""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    cfg.setdefault("seed", 42)
    cfg.setdefault("data", {})
    cfg.setdefault("model", {})
    cfg.setdefault("train", {})

    data = cfg["data"]
    data.setdefault("root", "data/processed")
    data.setdefault("image_root", "data/raw")
    data.setdefault("train", "train.txt")
    data.setdefault("val", "val.txt")
    data.setdefault("test", "test.txt")
    data.setdefault("charset", "charset.json")
    data.setdefault("img_h", 192)
    data.setdefault("img_w", 384)
    data.setdefault("max_len", 24)
    data.setdefault("num_workers", 0)
    data.setdefault("min_char_count", 1)
    data.setdefault("max_chars", 4000)

    model = cfg["model"]
    model.setdefault("d_model", 256)
    model.setdefault("nhead", 4)
    model.setdefault("enc_layers", 4)
    model.setdefault("dec_layers", 4)
    model.setdefault("dim_ff", 1024)
    model.setdefault("dropout", 0.1)
    model.setdefault("patch_size", 16)
    model.setdefault("in_chans", 3)
    model.setdefault("max_len", data["max_len"])

    train = cfg["train"]
    train.setdefault("epochs", 60)
    train.setdefault("batch_size", 32)
    train.setdefault("lr", 3e-4)
    train.setdefault("weight_decay", 0.01)
    train.setdefault("warmup_ratio", 0.1)
    train.setdefault("label_smoothing", 0.1)
    train.setdefault("grad_clip", 1.0)
    train.setdefault("amp", True)
    train.setdefault("early_stop_patience", 12)
    train.setdefault("eval_every", 1)
    train.setdefault("eval_beam", 1)
    train.setdefault("output_dir", "outputs/run_default")

    cfg["_config_path"] = str(cfg_path)
    return cfg


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
