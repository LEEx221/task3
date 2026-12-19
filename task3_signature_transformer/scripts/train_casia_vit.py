"""在 CASIA-HWDB1.1 上训练 ViT 单字分类器（3,755 类）。

与 ResNet18 版本使用同一份单字数据，但主干改为纯 Transformer（ViT），
用于验证“单字检测 + 通用常用字识别”的新方案。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.char_classifier import build_char_model  # noqa: E402
from src.models.vit_classifier import build_vit_char_model  # noqa: E402


class CharDataset(Dataset):
    def __init__(self, root: Path, n: int, labels: np.ndarray, img_size: int, train: bool,
                 aug: str = "full"):
        self.root = root
        self.n = n
        self.labels = labels
        self.img_size = img_size
        self.train = train
        self.aug = aug
        self.images = np.memmap(root / "images.u8", dtype=np.uint8, mode="r",
                                shape=(n, img_size, img_size))

    def __len__(self):
        return self.n

    def _augment(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape
        ang = np.random.uniform(-7, 7)
        sc = np.random.uniform(0.9, 1.1)
        tx, ty = np.random.uniform(-0.06, 0.06, 2) * np.array([w, h])
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        m[0, 2] += tx
        m[1, 2] += ty
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
        if self.aug != "full":
            return img

        # 模拟不同笔压：轻微加粗/变细（对手写照片和不同笔迹更稳）
        r = np.random.rand()
        if r < 0.15:
            img = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
        elif r < 0.30:
            img = cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)

        # 轻度随机擦除，避免只依赖某个局部笔画
        if np.random.rand() < 0.12:
            eh = np.random.randint(max(1, h // 12), max(2, h // 5))
            ew = np.random.randint(max(1, w // 12), max(2, w // 5))
            y0 = np.random.randint(0, max(1, h - eh + 1))
            x0 = np.random.randint(0, max(1, w - ew + 1))
            img[y0:y0 + eh, x0:x0 + ew] = 255
        return img

    def __getitem__(self, i):
        img = np.array(self.images[i])
        if self.train and self.aug != "none":
            img = self._augment(img)
        x = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        x = (x - 0.5) / 0.5
        return x, int(self.labels[i])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    top1 = top5 = n = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        k = min(5, logits.size(1))
        ranks = logits.topk(k, dim=1).indices
        top1 += int((ranks[:, 0] == y).sum())
        top5 += int((ranks == y[:, None]).any(dim=1).sum())
        n += y.numel()
    return top1 / max(n, 1), top5 / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/casia_gnt/train1")
    ap.add_argument("--out", default="outputs/run_casia_vit")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--patch-size", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--dim-ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--aug", choices=["full", "affine", "none"], default="full")
    ap.add_argument("--resume", default="")
    ap.add_argument("--teacher", default="")
    ap.add_argument("--kd-weight", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.data)
    think = root.parent / "test"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    chars = json.loads((root / "chars.json").read_text(encoding="utf-8"))
    labels = np.load(root / "labels.npy")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    n = min(meta["n"], args.max_train) if args.max_train else meta["n"]
    tchars = json.loads((think / "chars.json").read_text(encoding="utf-8"))
    assert tchars == chars, "train/test 字表不一致"
    tlabels = np.load(think / "labels.npy")
    tmeta = json.loads((think / "meta.json").read_text(encoding="utf-8"))
    tn = min(tmeta["n"], args.max_test) if args.max_test else tmeta["n"]

    train_ds = CharDataset(root, n, labels, args.img_size, train=True, aug=args.aug)
    test_ds = CharDataset(think, tn, tlabels, args.img_size, train=False, aug="none")
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True, pin_memory=True)
    test_ld = DataLoader(test_ds, batch_size=512, shuffle=False,
                         num_workers=args.workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_vit_char_model(
        num_classes=len(chars), img_size=args.img_size, patch_size=args.patch_size,
        d_model=args.d_model, nhead=args.nhead, num_layers=args.layers,
        dim_ff=args.dim_ff, dropout=args.dropout,
    ).to(device)
    best = 0.0
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        best = float(payload.get("top1", 0.0))
        print(f"resumed {args.resume}: epoch={payload.get('epoch')} top1={best:.4f}", flush=True)

    teacher = None
    if args.teacher:
        tp = torch.load(args.teacher, map_location="cpu", weights_only=False)
        assert tp["chars"] == chars, "teacher chars 不一致"
        teacher = build_char_model(len(chars)).to(device)
        teacher.load_state_dict(tp["model"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"teacher loaded {args.teacher}: top1={tp.get('top1', 0):.4f}", flush=True)

    print(f"params={model.num_parameters():,} train={n} test={tn} classes={len(chars)} "
          f"batch={args.batch} device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep: int) -> float:
        if ep < args.warmup_epochs:
            return (ep + 1) / max(1, args.warmup_epochs)
        progress = (ep - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    log = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = seen = 0
        for step, (x, y) in enumerate(train_ld, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                ce = loss_fn(logits, y)
                loss = ce
                if teacher is not None:
                    with torch.no_grad():
                        tlogits = teacher(x)
                    T = args.kd_temp
                    kd = F.kl_div(
                        F.log_softmax(logits / T, dim=1),
                        F.softmax(tlogits / T, dim=1),
                        reduction="batchmean",
                    ) * (T * T)
                    loss = ce + args.kd_weight * kd
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * y.numel()
            seen += y.numel()
            if step % 200 == 0:
                print(f"  ep {ep} step {step}/{len(train_ld)} loss={running / max(seen,1):.4f}",
                      flush=True)
        sched.step()
        t1, t5 = evaluate(model, test_ld, device)
        dt = time.time() - t0
        print(f"epoch {ep}: loss={running / max(seen,1):.4f} top1={t1:.4f} top5={t5:.4f} "
              f"time={dt:.0f}s", flush=True)
        log.append(dict(epoch=ep, loss=running / max(seen, 1), top1=t1, top5=t5, time=dt))
        if t1 > best:
            best = t1
            payload = {
                "arch": "vit_char",
                "model": model.state_dict(),
                "chars": chars,
                "img_size": args.img_size,
                "top1": t1,
                "top5": t5,
                "epoch": ep,
                "config": vars(args),
            }
            torch.save(payload, out / "best.pt")
            print(f"  saved best {t1:.4f}", flush=True)
        (out / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print("best top1", best, flush=True)


if __name__ == "__main__":
    main()
