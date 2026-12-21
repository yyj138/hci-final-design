"""绘制两个网络的详细结构图，并生成逐层文字描述表（Markdown）。"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.digit_fc import DigitFCNet  # noqa: E402
from models.lenet_cifar100 import LeNet5  # noqa: E402

RESULTS = ROOT / "results"
FIGS = RESULTS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ZHU = "#3056d3"
LV = "#0f9d76"
JU = "#d97706"
ZI = "#7c3aed"
HUI = "#64748b"
BG = {"input": "#f1f5f9", "conv": "#e8f1ff", "pool": "#e7f7f1", "fc": "#fff4e5", "act": "#f3e8ff", "out": "#fdeaea"}


def box(ax, cx, cy, w, h, fc, ec, r=1.2, lw=1.6, z=2):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, x0, x1, y, color="#94a3b8", lw=1.8, label=None, above=True):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, zorder=1))
    if label:
        ax.text((x0 + x1) / 2, y + (1.3 if above else -1.8), label, ha="center", va="bottom" if above else "top", fontsize=7.6, color=HUI)


def stack_glyph(ax, cx, cy, size, n, edge, fill="#ffffff", step=1.1):
    """叠放的方块表示特征图通道。"""
    n = max(1, min(n, 6))
    total = (n - 1) * step
    for i in range(n - 1, -1, -1):
        ox, oy = cx + total / 2 - i * step, cy - total / 2 + i * step
        ax.add_patch(Rectangle((ox - size / 2, oy - size / 2), size, size, facecolor=fill,
                               edgecolor=edge, linewidth=1.15, zorder=3))


def fc_glyph(ax, cx, cy, color):
    left = [(cx - 3.0, cy + 1.5), (cx - 3.0, cy), (cx - 3.0, cy - 1.5)]
    right = [(cx + 1.4, cy + 2.2), (cx + 1.4, cy + 0.75), (cx + 1.4, cy - 0.75), (cx + 1.4, cy - 2.2)]
    for a in left:
        for b in right:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#cbd5e1", lw=0.55, zorder=2)
    for x, y in left:
        ax.add_patch(Circle((x, y), 0.42, facecolor="white", edgecolor=color, lw=1.1, zorder=3))
    for x, y in right:
        ax.add_patch(Circle((x, y), 0.42, facecolor="white", edgecolor=color, lw=1.1, zorder=3))


def draw_fc_net():
    model = DigitFCNet()
    lin = [m for m in model.net if isinstance(m, __import__("torch").nn.Linear)]
    params = [sum(p.numel() for p in m.parameters()) for m in lin]

    fig, ax = plt.subplots(figsize=(17, 5.6), dpi=170)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    blocks = [
        ("输入图像", "28 × 28 × 1", "灰度图 · 784 像素", BG["input"], HUI, "input", 1),
        ("Flatten 展平", "1 × 784", "0 参数", BG["input"], HUI, "flat", 0),
        ("FC1 + ReLU", "784 → 512", f"{params[0]:,} 参数 · Dropout 0.25", BG["fc"], JU, "fc", 0),
        ("FC2 + ReLU", "512 → 256", f"{params[1]:,} 参数 · Dropout 0.25", BG["fc"], JU, "fc", 0),
        ("FC3 + ReLU", "256 → 128", f"{params[2]:,} 参数", BG["fc"], JU, "fc", 0),
        ("FC4 输出层", "128 → 10", f"{params[3]:,} 参数", BG["fc"], JU, "fc", 0),
        ("Softmax", "10", "输出 0~9 概率分布", BG["out"], "#dc2626", "out", 0),
    ]
    n = len(blocks)
    w, gap = 10.6, 4.35
    x0 = (100 - (n * w + (n - 1) * gap)) / 2 + w / 2
    cy = 21
    for i, (name, shape, desc, fc, ec, kind, _) in enumerate(blocks):
        cx = x0 + i * (w + gap)
        box(ax, cx, cy, w, 26, fc, ec, r=1.6, lw=1.7)
        ax.text(cx, cy + 9.6, name, ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1e293b")
        ax.text(cx, cy + 5.6, shape, ha="center", va="center", fontsize=10.5, color=ec, fontweight="bold", family="Consolas")
        ax.text(cx, cy - 10.2, desc, ha="center", va="center", fontsize=8, color=HUI)
        if kind in ("input",):
            stack_glyph(ax, cx, cy - 2.6, 3.0, 1, ec, fill="#e2e8f0")
        elif kind == "flat":
            for r in range(4):
                ax.add_patch(Rectangle((cx - 3.4, cy - 6.4 + r * 1.75), 6.8, 0.9, facecolor="#e2e8f0", edgecolor=HUI, lw=0.7, zorder=3))
        elif kind == "fc":
            fc_glyph(ax, cx, cy - 2.6, ec)
        elif kind == "out":
            xs = [cx - 3.2, cx - 1.6, cx, cx + 1.6, cx + 3.2]
            for j, xx in enumerate(xs):
                ax.add_patch(Rectangle((xx - 0.55, cy - 4.6), 1.1, 1.2 + j * 0.9, facecolor="#fecaca", edgecolor="#dc2626", lw=0.8, zorder=3))
        if i < n - 1:
            nx = x0 + (i + 1) * (w + gap)
            arrow(ax, cx + w / 2 + 0.25, nx - w / 2 - 0.25, cy)
            if 2 <= i <= 5:
                ax.text((cx + nx) / 2, cy + 1.3, "Linear", ha="center", va="bottom", fontsize=7.2, color=HUI)

    total = sum(params)
    ax.text(50, 4.0, f"全连接网络 DigitFCNet · 可训练参数合计 {total:,}（约 {total / 1e4:.1f} 万）· 输入 784 维，两层 Dropout(0.25) 抑制过拟合",
            ha="center", va="center", fontsize=10, color="#334155",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#dbe3ef"))
    ax.set_title("手写数字识别 · 全连接网络结构图", fontsize=15, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(FIGS / "network_digit_fc.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return params, total


def draw_lenet():
    model = LeNet5(100)
    conv = [m for m in model.features if isinstance(m, __import__("torch").nn.Conv2d)]
    fc = [m for m in model.classifier if isinstance(m, __import__("torch").nn.Linear)]
    p_conv = [sum(p.numel() for p in m.parameters()) for m in conv]
    p_fc = [sum(p.numel() for p in m.parameters()) for m in fc]

    fig, ax = plt.subplots(figsize=(18.5, 6.0), dpi=170)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    blocks = [
        ("输入层", "3 × 32 × 32", "RGB 图像", BG["input"], HUI, ("stack", 3, 3.0), 0),
        ("Conv1 + ReLU", "6 × 28 × 28", "5×5 卷积 · 步长 1 · 无填充", BG["conv"], ZHU, ("stack", 6, 2.5), p_conv[0]),
        ("AvgPool1", "6 × 14 × 14", "2×2 平均池化 · 步长 2", BG["pool"], LV, ("stack", 6, 2.1), 0),
        ("Conv2 + ReLU", "16 × 10 × 10", "5×5 卷积 · 步长 1 · 无填充", BG["conv"], ZHU, ("stack", 6, 1.8), p_conv[1]),
        ("AvgPool2", "16 × 5 × 5", "2×2 平均池化 · 步长 2", BG["pool"], LV, ("stack", 6, 1.5), 0),
        ("Flatten + FC1", "400 → 120", f"{p_fc[0]:,} 参数 · ReLU", BG["fc"], JU, ("fc", 0, 0), p_fc[0]),
        ("FC2", "120 → 84", f"{p_fc[1]:,} 参数 · ReLU", BG["fc"], JU, ("fc", 0, 0), p_fc[1]),
        ("FC3 + Softmax", "84 → 100", f"{p_fc[2]:,} 参数 · 100 类概率", BG["out"], "#dc2626", ("fc", 0, 0), p_fc[2]),
    ]
    n = len(blocks)
    w, gap = 9.8, 3.1
    x0 = (100 - (n * w + (n - 1) * gap)) / 2 + w / 2
    cy = 22.5
    for i, (name, shape, desc, fc, ec, glyph, np_) in enumerate(blocks):
        cx = x0 + i * (w + gap)
        box(ax, cx, cy, w, 28, fc, ec, r=1.6, lw=1.7)
        ax.text(cx, cy + 10.5, name, ha="center", va="center", fontsize=11, fontweight="bold", color="#1e293b")
        ax.text(cx, cy + 6.5, shape, ha="center", va="center", fontsize=10, color=ec, fontweight="bold", family="Consolas")
        ax.text(cx, cy - 11.6, desc, ha="center", va="center", fontsize=7.4, color=HUI)
        if glyph[0] == "stack":
            stack_glyph(ax, cx, cy - 2.2, glyph[2], glyph[1], ec)
        else:
            fc_glyph(ax, cx, cy - 2.2, ec)
        if i < n - 1:
            nx = x0 + (i + 1) * (w + gap)
            labels = ["", "6×5×5", "2×2", "16×5×5", "2×2", "", "", ""]
            arrow(ax, cx + w / 2 + 0.2, nx - w / 2 - 0.2, cy, label=labels[i] or None)

    total = sum(p_conv) + sum(p_fc)
    ax.text(50, 4.2, f"LeNet-5（适配 3 通道输入与 100 类输出）· 可训练参数合计 {total:,}（约 {total / 1e4:.1f} 万）· "
                     f"卷积层 {p_conv[0] + p_conv[1]:,} 参数，全连接层 {sum(p_fc):,} 参数",
            ha="center", va="center", fontsize=10, color="#334155",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#dbe3ef"))
    ax.set_title("CIFAR-100 图像分类 · LeNet-5 网络结构图", fontsize=15, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(FIGS / "network_lenet_cifar100.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p_conv, p_fc, total


def write_layer_tables(p_digit, total_digit, p_conv, p_fc, total_lenet):
    md = []
    md.append("# 网络逐层结构与文字描述\n")
    md.append("## 1. 手写数字全连接网络（DigitFCNet）\n")
    md.append(f"可训练参数合计：{total_digit:,}\n")
    md.append("| 层 | 类型 | 配置 | 输出形状 | 参数量 | 文字描述 |")
    md.append("|---|---|---|---|---|---|")
    rows = [
        ("Input", "输入层", "单通道灰度图，像素归一化 (x-0.1307)/0.3081", "1×28×28", 0, "手写数字图像经预处理为 MNsit 风格 28×28 灰度图"),
        ("Flatten", "展平层", "将二维图像拉直为一维向量", "784", 0, "把 28×28=784 个像素按行展开为一维特征向量，供全连接层处理"),
        ("FC1 + ReLU", "全连接层", "Linear(784, 512)，后接 ReLU", "512", p_digit[0], "第一层隐藏层，将 784 维像素映射到 512 维高阶特征，ReLU 引入非线性"),
        ("Dropout1", "正则化", "p = 0.25", "512", 0, "训练时随机丢弃 25% 神经元，缓解过拟合"),
        ("FC2 + ReLU", "全连接层", "Linear(512, 256)，后接 ReLU", "256", p_digit[1], "第二层隐藏层，进一步压缩并组合特征到 256 维"),
        ("Dropout2", "正则化", "p = 0.25", "256", 0, "再次随机丢弃 25% 神经元"),
        ("FC3 + ReLU", "全连接层", "Linear(256, 128)，后接 ReLU", "128", p_digit[2], "第三层隐藏层，提取 128 维判别特征"),
        ("FC4", "输出层", "Linear(128, 10)", "10", p_digit[3], "输出 10 个数字类别的未归一化得分（logits）"),
        ("Softmax", "激活", "沿类别维归一化", "10 类概率", 0, "将 logits 转为 0~9 的概率分布，取最大概率类别作为预测结果"),
    ]
    for r in rows:
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:,} | {r[5]} |")

    md.append("\n## 2. CIFAR-100 图像分类 LeNet-5\n")
    md.append(f"可训练参数合计：{total_lenet:,}\n")
    md.append("| 层 | 类型 | 配置 | 输出形状 | 参数量 | 文字描述 |")
    md.append("|---|---|---|---|---|---|")
    rows2 = [
        ("Input", "输入层", "RGB 三通道 32×32 图像，按通道减均值除标准差", "3×32×32", 0, "CIFAR-100 原始图像，归一化后送入网络"),
        ("Conv1 + ReLU", "卷积层", "Conv2d(3, 6, kernel_size=5, stride=1, padding=0)", "6×28×28", p_conv[0], "6 个 5×5 卷积核提取边缘、颜色等低级特征，输出 6 张 28×28 特征图"),
        ("AvgPool1", "池化层", "AvgPool2d(2, 2)", "6×14×14", 0, "2×2 平均池化，特征图尺寸减半，增强平移不变性"),
        ("Conv2 + ReLU", "卷积层", "Conv2d(6, 16, kernel_size=5, stride=1, padding=0)", "16×10×10", p_conv[1], "16 个 5×5 卷积核在 6 张特征图上组合出更高级的局部模式"),
        ("AvgPool2", "池化层", "AvgPool2d(2, 2)", "16×5×5", 0, "再次 2×2 平均池化，得到 16 张 5×5 特征图"),
        ("Flatten", "展平层", "展平为 16×5×5=400 维向量", "400", 0, "把全部特征图展开成一维向量，接入全连接分类器"),
        ("FC1 + ReLU", "全连接层", "Linear(400, 120)", "120", p_fc[0], "将 400 维卷积特征映射到 120 维隐层表示"),
        ("FC2 + ReLU", "全连接层", "Linear(120, 84)", "84", p_fc[1], "第二层全连接，压缩到 84 维"),
        ("FC3", "输出层", "Linear(84, 100)", "100", p_fc[2], "输出 CIFAR-100 的 100 个类别得分"),
        ("Softmax", "激活", "沿类别维归一化", "100 类概率", 0, "得到 100 类概率分布，用于 Top-5 展示与评估"),
    ]
    for r in rows2:
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:,} | {r[5]} |")
    (RESULTS / "network_layers.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RESULTS / "network_params.json").write_text(json.dumps({
        "digit_fc": {"per_layer": p_digit, "total": total_digit},
        "lenet_cifar100": {"conv": p_conv, "fc": p_fc, "total": total_lenet},
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p_digit, total_digit = draw_fc_net()
    p_conv, p_fc, total_lenet = draw_lenet()
    write_layer_tables(p_digit[:4], total_digit, p_conv, p_fc, total_lenet)
    print("network diagrams + layer tables saved")
    print("digit params:", p_digit, total_digit)
    print("lenet params:", p_conv, p_fc, total_lenet)