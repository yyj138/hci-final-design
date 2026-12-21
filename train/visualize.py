"""生成实验可视化图表：训练曲线、每类指标、混淆矩阵。"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = RESULTS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

ZHU = "#3056d3"
LV = "#0f9d76"
JU = "#d97706"
HUI = "#8a94a6"


def plot_curves(name: str, title: str, out: str):
    h = json.loads((RESULTS / f"history_{name}.json").read_text(encoding="utf-8"))
    ep = np.arange(1, len(h["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)

    ax = axes[0]
    ax.plot(ep, h["train_loss"], color=ZHU, marker="o", ms=3.5, lw=1.8, label="训练集 Loss")
    ax.plot(ep, h["test_loss"], color=JU, marker="s", ms=3.5, lw=1.8, label="测试集 Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("交叉熵损失")
    ax.set_title("损失曲线")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    ax.set_xticks(ep)

    ax = axes[1]
    tr = np.array(h["train_acc"]) * 100
    te = np.array(h["test_acc"]) * 100
    ax.plot(ep, tr, color=ZHU, marker="o", ms=3.5, lw=1.8, label="训练集准确率")
    ax.plot(ep, te, color=LV, marker="s", ms=3.5, lw=1.8, label="测试集准确率")
    best_i = int(np.argmax(te))
    ax.scatter([ep[best_i]], [te[best_i]], s=70, color=LV, zorder=5, edgecolor="white")
    ax.annotate(f"最佳 {te[best_i]:.2f}%", (ep[best_i], te[best_i]), textcoords="offset points", xytext=(-10, 12), fontsize=9, color=LV)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("准确率 (%)")
    ax.set_title("准确率曲线")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    ax.set_xticks(ep)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / out, bbox_inches="tight")
    plt.close(fig)


def read_metrics(name: str):
    with open(RESULTS / f"metrics_{name}.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot_digit_metrics(rows):
    names = [r["class_name"] for r in rows]
    p = [float(r["precision"]) for r in rows]
    r = [float(r["recall"]) for r in rows]
    f1 = [float(r["f1"]) for r in rows]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=160)
    ax.bar(x - w, p, w, label="Precision", color=ZHU)
    ax.bar(x, r, w, label="Recall", color=LV)
    ax.bar(x + w, f1, w, label="F1", color=JU)
    lo = max(0.9, min(p + r + f1) - 0.03)
    ax.set_ylim(lo, 1.005)
    for i in range(len(names)):
        ax.text(x[i] + w, f1[i] + 0.0015, f"{f1[i]:.3f}", ha="center", fontsize=7.5, color="#555")
    ax.set_xticks(x)
    ax.set_xticklabels([f"数字 {n}" for n in names])
    ax.set_ylabel("指标值")
    ax.set_title("手写数字全连接网络 · 各类别 Precision / Recall / F1（测试集）", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    fig.savefig(FIGS / "per_class_digit_fc.png", bbox_inches="tight")
    plt.close(fig)


def plot_cifar_metrics(rows, summary):
    s = sorted(rows, key=lambda r: float(r["recall"]))
    names = [f"{int(r['class_id']):02d} {r['class_name']}" for r in s]
    p = np.array([float(r["precision"]) for r in s])
    r = np.array([float(r["recall"]) for r in s])
    y = np.arange(len(s))

    fig, ax = plt.subplots(figsize=(10, 19), dpi=150)
    ax.barh(y - 0.2, p, 0.4, label="Precision", color=ZHU)
    ax.barh(y + 0.2, r, 0.4, label="Recall", color=LV)
    ax.axvline(summary["macro_precision"], color=ZHU, ls="--", lw=1.2, alpha=0.8)
    ax.axvline(summary["macro_recall"], color=LV, ls="--", lw=1.2, alpha=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.2)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("指标值")
    ax.set_title("CIFAR-100 LeNet-5 · 100 个类别 Precision / Recall（按 Recall 升序，虚线为宏平均）", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "per_class_lenet_cifar100.png", bbox_inches="tight")
    plt.close(fig)

    # Top-10 / Bottom-10 F1 对比图，便于放进报告正文
    by_f1 = sorted(rows, key=lambda r: float(r["f1"]), reverse=True)
    sel = by_f1[:10] + by_f1[-10:]
    labels = [f"{r['class_name']} ({float(r['f1']):.2f})" for r in sel]
    vals = [float(r["f1"]) for r in sel]
    colors = [LV] * 10 + ["#dc2626"] * 10
    fig, ax = plt.subplots(figsize=(9, 6.8), dpi=160)
    yy = np.arange(len(sel))
    ax.barh(yy, vals, color=colors, alpha=0.9)
    ax.set_yticks(yy)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("F1 分数")
    ax.set_title("CIFAR-100 LeNet-5 · F1 最高的 10 类（绿）与最低的 10 类（红）", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "cifar100_top_bottom.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion(name, classes, out, title, figsize, annot, fontsize=8):
    data = np.load(RESULTS / f"pred_{name}.npz", allow_pickle=True)
    y, p = data["y"], data["p"]
    cm = confusion_matrix(y, p, labels=list(range(len(classes))), normalize="true")
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90 if len(classes) <= 10 else 90, fontsize=fontsize)
    ax.set_yticklabels(classes, fontsize=fontsize)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title, fontsize=12, fontweight="bold")
    if annot:
        for i in range(len(classes)):
            for j in range(len(classes)):
                v = cm[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else "#333")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="行归一化比例")
    fig.tight_layout()
    fig.savefig(FIGS / out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_curves("digit_fc", "手写数字全连接网络 · 训练过程", "curve_digit_fc.png")
    digit_rows = read_metrics("digit_fc")
    plot_digit_metrics(digit_rows)
    plot_confusion("digit_fc", [str(i) for i in range(10)], "confusion_digit_fc.png",
                   "手写数字全连接网络 · 混淆矩阵（行归一化）", (8.2, 6.8), True)

    if (RESULTS / "history_lenet_cifar100.json").exists():
        plot_curves("lenet_cifar100", "CIFAR-100 LeNet-5 · 训练过程", "curve_lenet_cifar100.png")
        cifar_rows = read_metrics("lenet_cifar100")
        summary = json.loads((RESULTS / "summary_lenet_cifar100.json").read_text(encoding="utf-8"))
        plot_cifar_metrics(cifar_rows, summary)
        names = [r["class_name"] for r in cifar_rows]
        plot_confusion("lenet_cifar100", names, "confusion_lenet_cifar100.png",
                       "CIFAR-100 LeNet-5 · 混淆矩阵（100×100，行归一化）", (12, 10.5), False, fontsize=5.5)
    print("figures saved to", FIGS)