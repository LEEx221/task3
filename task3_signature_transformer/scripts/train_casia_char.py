"""在 CASIA-HWDB1.1 上训练 3,755 类常用汉字分类器（ResNet18，64x64）。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as M
from torch.utils.data import DataLoader, Dataset


class CharDataset(Dataset):
    def __init__(self, root: Path, n: int, labels: np.ndarray, img_size: int, train: bool):
        self.root = root
        self.n = n
        self.labels = labels
        self.img_size = img_size
        self.train = train
        self.images = np.memmap(root / "images.u8", dtype=np.uint8, mode="r", shape=(n, img_size, img_size))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        img = np.array(self.images[i])
        if self.train:
            h, w = img.shape
            ang = np.random.uniform(-7, 7)
            sc = np.random.uniform(0.9, 1.1)
            tx, ty = np.random.uniform(-0.06, 0.06, 2) * np.array([w, h])
            m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
            m[0, 2] += tx
            m[1, 2] += ty
            img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
        x = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        x = (x - 0.5) / 0.5
        return x, int(self.labels[i])


def build_model(num_classes: int, pretrained: bool = True):
    if pretrained:
        net = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1)
        w = net.conv1.weight.data.mean(dim=1, keepdim=True)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        net.conv1.weight.data.copy_(w)
    else:
        net = M.resnet18(weights=None)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    net.fc = nn.Linear(512, num_classes)
    return net


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    top1 = 0
    top5 = 0
    n = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        k = min(5, logits.size(1))
        ranks = logits.topk(k, dim=1).indices
        top1 += (ranks[:, 0] == y).sum().item()
        top5 += (ranks == y[:, None]).any(dim=1).sum().item()
        n += y.numel()
    return top1 / max(n, 1), top5 / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/run_casia_char")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--img-size", type=int, default=64)
    args = ap.parse_args()

    root = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chars = json.loads((root / "chars.json").read_text(encoding="utf-8"))
    labels = np.load(root / "labels.npy")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    n = meta["n"]
    if args.max_train:
        n = min(n, args.max_train)

    test_root = root.parent / "test"
    tchars = json.loads((test_root / "chars.json").read_text(encoding="utf-8"))
    assert tchars == chars, "train/test 字表不一致"
    tlabels = np.load(test_root / "labels.npy")
    tmeta = json.loads((test_root / "meta.json").read_text(encoding="utf-8"))
    tn = min(tmeta["n"], args.max_test) if args.max_test else tmeta["n"]

    train_ds = CharDataset(root, n, labels, args.img_size, train=True)
    test_ds = CharDataset(test_root, tn, tlabels, args.img_size, train=False)
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    test_ld = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(chars)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best = 0.0
    print(f"train={n} test={tn} classes={len(chars)} batch={args.batch}", flush=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running, seen = 0.0, 0
        for step, (x, y) in enumerate(train_ld):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * y.numel()
            seen += y.numel()
        sched.step()
        t1, t5 = evaluate(model, test_ld, device)
        print(f"epoch {ep}: loss={running / max(seen, 1):.4f} top1={t1:.4f} top5={t5:.4f} "
              f"time={time.time() - t0:.0f}s", flush=True)
        if t1 > best:
            best = t1
            torch.save({"model": model.state_dict(), "chars": chars,
                        "img_size": args.img_size, "top1": t1, "top5": t5, "epoch": ep},
                       out / "best.pt")
    print("best top1", best, flush=True)


if __name__ == "__main__":
    main()
