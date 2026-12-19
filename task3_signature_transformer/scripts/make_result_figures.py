"""从最终模型、训练日志和 CASIA 数据生成 results/ 下的可视化图。

说明：现有训练日志只记录每轮训练损失与官方 CASIA Test Top-1/Top-5；
没有单独的验证集，也没有逐轮训练集准确率。因此：
- 逐轮准确度曲线使用官方 Test（本实验同时作为验证/测试监控集）；
- 末行补充最终模型在训练集上的准确率，作为训练集参考。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.name_recognizer import load_char_checkpoint, recognize_name

OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FINAL_CKPT = ROOT / "outputs/run_casia_vit/best.pt"
TEST_DIR = ROOT / "data/casia_gnt/test"
TRAIN_DIR = ROOT / "data/casia_gnt/train1"


def _load_split(root: Path):
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    labels = np.load(root / "labels.npy")
    n = meta["n"]
    images = np.memmap(root / "images.u8", dtype=np.uint8, mode="r", shape=(n, 64, 64))
    writers = np.load(root / "writers.npy")
    return images, labels, writers, n


@torch.no_grad()
def evaluate(model, device, root: Path, collect: bool = False):
    images, labels, writers, n = _load_split(root)
    correct = top5 = 0
    class_total = np.zeros(3755, dtype=np.int64)
    class_correct = np.zeros(3755, dtype=np.int64)
    confusions: Counter[tuple[int, int]] = Counter()
    conf_correct = []
    conf_wrong = []
    writer_total = np.zeros(int(writers.max()) + 1, dtype=np.int64)
    writer_correct = np.zeros(int(writers.max()) + 1, dtype=np.int64)

    for start in range(0, n, 512):
        idx = slice(start, min(start + 512, n))
        x = torch.from_numpy(np.array(images[idx])).float().unsqueeze(1) / 255.0
        x = (x - 0.5) / 0.5
        logits = model(x.to(device))
        probs = logits.softmax(dim=1)
        conf, pred = probs.topk(5, dim=1)
        y = torch.from_numpy(labels[idx].astype(np.int64))
        pred_np = pred[:, 0].cpu().numpy()
        y_np = labels[idx]
        correct += int((pred[:, 0].cpu() == y).sum())
        top5 += int((pred.cpu() == y[:, None]).any(dim=1).sum())

        if collect:
            class_total += np.bincount(y_np, minlength=3755)
            class_correct += np.bincount(y_np[pred_np == y_np], minlength=3755)
            correct_mask = pred_np == y_np
            conf_cpu = conf[:, 0].cpu().numpy()
            conf_correct.extend(conf_cpu[correct_mask])
            conf_wrong.extend(conf_cpu[~correct_mask])
            for yy, pp in zip(y_np[~correct_mask], pred_np[~correct_mask]):
                confusions[(int(yy), int(pp))] += 1
            writer_total += np.bincount(writers[idx].astype(int), minlength=len(writer_total))
            writer_correct += np.bincount(
                writers[idx].astype(int)[correct_mask], minlength=len(writer_correct)
            )

    out = {
        "n": n,
        "top1": correct / max(n, 1),
        "top5": top5 / max(n, 1),
    }
    if collect:
        out.update(
            class_total=class_total,
            class_correct=class_correct,
            confusions=confusions,
            conf_correct=np.asarray(conf_correct),
            conf_wrong=np.asarray(conf_wrong),
            writer_total=writer_total,
            writer_correct=writer_correct,
        )
    return out


def epoch_data():
    kd = json.loads((ROOT / "outputs/run_casia_vit_kd/log.json").read_text(encoding="utf-8"))
    full = json.loads((ROOT / "outputs/run_casia_vit/log.json").read_text(encoding="utf-8"))
    rows = [
        # CE 阶段只保留了报告里的 Top-1/Top-5；loss 未落盘。
        dict(stage="CE", epoch=1, train_loss=None, test_top1=0.0335, test_top5=0.1126),
    ]
    for i, r in enumerate(kd, 1):
        rows.append(dict(stage="KD", epoch=1 + i, train_loss=r["loss"],
                         test_top1=r["top1"], test_top5=r["top5"]))
    for i, r in enumerate(full, 1):
        rows.append(dict(stage="Full", epoch=4 + i, train_loss=r["loss"],
                         test_top1=r["top1"], test_top5=r["top5"]))
    return rows


def plot_epochs(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    x = [r["epoch"] for r in rows]
    ax = axes[0]
    ax.plot(x, [r["test_top1"] * 100 for r in rows], marker="o", lw=1.8,
            color="#1F4E79", label="Top-1")
    ax.plot(x, [r["test_top5"] * 100 for r in rows], marker="s", lw=1.6,
            color="#2E8B57", label="Top-5")
    for r in rows:
        ax.annotate(f"{r['test_top1'] * 100:.2f}", (r["epoch"], r["test_top1"] * 100),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["CE", "KD1", "KD2", "KD3", "Full1", "Full2"], fontsize=9)
    ax.set_xlabel("训练阶段 / 全局 epoch")
    ax.set_ylim(0, 105)
    ax.set_ylabel("准确率（%）")
    ax.set_title("CASIA Test 准确度（本实验无独立验证集）", fontsize=11.5)
    ax.grid(ls=":", color="#DDDDDD")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    loss_rows = [r for r in rows if r["train_loss"] is not None]
    ax.plot([r["epoch"] for r in loss_rows], [r["train_loss"] for r in loss_rows],
            marker="o", lw=1.6, color="#C0504D")
    for r in loss_rows:
        ax.annotate(f"{r['train_loss']:.2f}", (r["epoch"], r["train_loss"]),
                    xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["CE", "KD1", "KD2", "KD3", "Full1", "Full2"], fontsize=9)
    ax.set_ylabel("训练损失（CE+KD / CE）")
    ax.set_title("训练损失（CE 阶段未落盘）", fontsize=11.5)
    ax.grid(ls=":", color="#DDDDDD")
    fig.suptitle("ViT 单字分类器训练过程", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "training_epochs.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_final(train, test):
    labels = ["Top-1", "Top-5"]
    train_vals = [train["top1"] * 100, train["top5"] * 100]
    test_vals = [test["top1"] * 100, test["top5"] * 100]
    x = np.arange(2)
    w = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    b1 = ax.bar(x - w / 2, train_vals, w, label="训练集（448,959）", color="#1F4E79")
    b2 = ax.bar(x + w / 2, test_vals, w, label="测试集（223,991）", color="#2E8B57")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.2f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("准确率（%）")
    ax.set_title("最终 ViT：训练集 vs 测试集", fontsize=12, pad=10)
    ax.legend(frameon=False)
    ax.grid(axis="y", ls=":", color="#DDDDDD")
    fig.tight_layout()
    fig.savefig(OUT / "final_train_test_accuracy.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_models(test):
    names = ["ViT（学生）", "ResNet18（教师）"]
    top1 = [test["top1"] * 100, 94.90]
    top5 = [test["top5"] * 100, 98.99]
    x = np.arange(2)
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    b1 = ax.bar(x - w / 2, top1, w, label="Top-1", color="#1F4E79")
    b2 = ax.bar(x + w / 2, top5, w, label="Top-5", color="#8EA9DB")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.2f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 108)
    ax.set_ylabel("准确率（%）")
    ax.set_title("CASIA Test：学生 vs 教师", fontsize=12, pad=10)
    ax.legend(frameon=False)
    ax.grid(axis="y", ls=":", color="#DDDDDD")
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_class_accuracy(test):
    total = test["class_total"]
    correct = test["class_correct"]
    mask = total > 0
    acc = correct[mask] / total[mask]
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.hist(acc * 100, bins=30, color="#70AD47", edgecolor="white")
    ax.axvline(acc.mean() * 100, color="#C0504D", ls="--", lw=1.3,
               label=f"均值 {acc.mean() * 100:.2f}%")
    ax.set_xlabel("单类 Top-1 准确率（%）")
    ax.set_ylabel("类别数")
    ax.set_title("CASIA Test：3,755 个类别各自的 Top-1 分布", fontsize=12, pad=10)
    ax.legend(frameon=False)
    ax.grid(axis="y", ls=":", color="#DDDDDD")
    fig.tight_layout()
    fig.savefig(OUT / "class_accuracy_distribution.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusions(test, chars):
    pairs = test["confusions"].most_common(20)
    labels = [f"{chars[a]} → {chars[b]}" for (a, b), _ in pairs]
    vals = [v for _, v in pairs]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.barh(range(len(labels)), vals[::-1], color="#C0504D")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1], fontsize=9)
    ax.set_xlabel("误判次数")
    ax.set_title("CASIA Test：最常见的 20 个混淆对", fontsize=12, pad=10)
    ax.grid(axis="x", ls=":", color="#DDDDDD")
    fig.tight_layout()
    fig.savefig(OUT / "top_confusions.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confidence(test):
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    bins = np.linspace(0, 100, 41)
    ax.hist(test["conf_correct"] * 100, bins=bins, alpha=0.75, label="预测正确", color="#2E8B57")
    ax.hist(test["conf_wrong"] * 100, bins=bins, alpha=0.65, label="预测错误", color="#C0504D")
    ax.set_xlabel("Top-1 置信度（%）")
    ax.set_ylabel("样本数")
    ax.set_title("CASIA Test：Top-1 置信度分布", fontsize=12, pad=10)
    ax.legend(frameon=False)
    ax.grid(axis="y", ls=":", color="#DDDDDD")
    fig.tight_layout()
    fig.savefig(OUT / "confidence_distribution.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_writer(test):
    total = test["writer_total"]
    correct = test["writer_correct"]
    mask = total > 0
    acc = correct[mask] / total[mask]
    order = np.argsort(acc)
    fig, ax = plt.subplots(figsize=(10.2, 4.1))
    ax.bar(range(len(acc)), acc[order] * 100, color="#4472C4")
    ax.set_xlabel("测试书写人（按准确率排序）")
    ax.set_ylabel("Top-1 准确率（%）")
    ax.set_title("CASIA Test：60 位未见书写人的单字 Top-1", fontsize=12, pad=10)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", ls=":", color="#DDDDDD")
    fig.tight_layout()
    fig.savefig(OUT / "writer_accuracy.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_cases(model, chars, freq):
    items = [
        (ROOT / "demo/examples/li_tianshun_full.jpg", "李天顺：原始 李灭顺 → 先验 李天顺"),
        (ROOT / "demo/examples/wang_changling.jpg", "王昌龄：自动估 2 字 → 校验 3 字"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    for ax, (path, caption) in zip(axes, items):
        pred = recognize_name(Image.open(path), model, chars, freq)
        ax.imshow(pred.segmentation.line, cmap="gray", vmin=0, vmax=255)
        ax.set_axis_off()
        ax.set_title(caption, fontsize=9.6, color="#1F3864", pad=6)
    fig.suptitle("用户样例：切分与识别结果", fontsize=12, color="#1F3864",
                 fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "user_cases.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_segmentation(model, chars, freq):
    items = [
        (ROOT / "demo/examples/li_tianshun_full.jpg", "李天顺：3 个字"),
        (ROOT / "demo/examples/wang_changling.jpg", "王昌龄：自动 2 → 3 字"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.3))
    for ax, (path, title) in zip(axes, items):
        seg = recognize_name(Image.open(path), model, chars, freq).segmentation
        ax.imshow(seg.line, cmap="gray", vmin=0, vmax=255)
        for i, (x0, y0, x1, y1) in enumerate(seg.boxes):
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                       fill=False, edgecolor="#C83E3E", lw=1.0))
            ax.text(x0 + 4, y0 + 18, str(i + 1), color="#C83E3E", fontsize=9, fontweight="bold")
        ax.set_axis_off()
        ax.set_title(title, fontsize=9.6, color="#1F3864", pad=6)
    fig.suptitle("自动切分示例（红框为切出的单字）", fontsize=12, color="#1F3864",
                 fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "segmentation_examples.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def performance_table(train, test):
    rows = [
        ["最终 ViT", "训练集", "448,959", f"{train['top1'] * 100:.2f}%", f"{train['top5'] * 100:.2f}%"],
        ["最终 ViT", "CASIA Test", "223,991", f"{test['top1'] * 100:.2f}%", f"{test['top5'] * 100:.2f}%"],
        ["ResNet18 教师", "CASIA Test", "223,991", "94.90%", "98.99%"],
        ["李天顺", "用户样例", "1 张", "李灭顺 → 李天顺", "—"],
        ["王昌龄", "用户样例", "1 张", "王昌龄", "—"],
    ]
    fig, ax = plt.subplots(figsize=(8.8, 2.7))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["模型 / 样例", "数据", "样本", "Top-1", "Top-5"],
                     cellLoc="center", loc="center", colWidths=[0.25, 0.18, 0.13, 0.25, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(9.2)
    table.scale(1, 1.55)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1F4E79")
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#EEF3FA")
    fig.tight_layout()
    fig.savefig(OUT / "performance_table.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, chars, _ = load_char_checkpoint(str(FINAL_CKPT), device)
    print("evaluating train...", flush=True)
    train = evaluate(model, device, TRAIN_DIR, collect=False)
    print("evaluating test...", flush=True)
    test = evaluate(model, device, TEST_DIR, collect=True)
    print(f"train {train['top1']:.4f}/{train['top5']:.4f}; test {test['top1']:.4f}/{test['top5']:.4f}", flush=True)

    rows = epoch_data()
    for r in rows:
        if r["train_loss"] is None:
            print(f"{r['stage']} epoch {r['epoch']} loss not logged")

    # CSV
    with (OUT / "epoch_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["stage", "global_epoch", "train_loss", "test_top1", "test_top5"])
        for r in rows:
            w.writerow([r["stage"], r["epoch"],
                        "" if r["train_loss"] is None else f"{r['train_loss']:.6f}",
                        f"{r['test_top1']:.6f}", f"{r['test_top5']:.6f}"])

    class_total = test["class_total"]
    class_correct = test["class_correct"]
    with (OUT / "class_accuracy.csv").open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["char", "support", "top1_accuracy"])
        for i, (tot, cor) in enumerate(zip(class_total, class_correct)):
            if tot:
                w.writerow([chars[i], int(tot), f"{cor / tot:.6f}"])
    with (OUT / "confusions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["true", "pred", "count"])
        for (a, b), v in test["confusions"].most_common(100):
            w.writerow([chars[a], chars[b], v])

    plot_epochs(rows)
    plot_final(train, test)
    plot_models(test)
    plot_class_accuracy(test)
    plot_confusions(test, chars)
    plot_confidence(test)
    plot_writer(test)
    freq = json.loads((ROOT / "data/char_freq_3755.json").read_text(encoding="utf-8"))
    plot_cases(model, chars, freq)
    plot_segmentation(model, chars, freq)
    performance_table(train, test)
    print("results figures done", flush=True)


if __name__ == "__main__":
    main()
