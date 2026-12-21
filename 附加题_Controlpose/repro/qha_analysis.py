"""QHA Block 机制分析：
1. 复刻 cldm.py 中 ControlLDM.quality_predictor 的真实结构并统计参数量；
2. 检查官方 train_rho_predictor.py 导出的权重能否加载进 cldm.py 版本（结构一致性验证）；
3. 测试集评估独立 rho 回归器，并输出退化等级-预测值分布；
4. 计算 13 层自适应控制尺度 s_l = tau * rho^(12-i)，对比论文公式与仓库推理实现；
5. 验证控制尺度对 rho 的可微性（梯度回传）。
"""
import json
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPRO = Path(__file__).resolve().parent
REPO = REPRO.parent / "Controlpose"
RESULTS = REPRO / "results"
CKPT = REPO / "checkpoints" / "rho_predictor"


# ----------------------------------------------------------------------------
# 1) cldm.py ControlLDM.quality_predictor（逐层复刻，见 cldm/cldm.py:318-334）
# ----------------------------------------------------------------------------
class CldmQualityPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------------
# 2) train_rho_predictor.py 中的独立回归器（含 128->512->128 残差 FFN）
# ----------------------------------------------------------------------------
class StandaloneQualityPredictor(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.ffn_up = nn.Linear(128, 512)
        self.ffn_down = nn.Linear(512, 128)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        feat = self.cnn(x)
        h = F.relu(self.ffn_up(feat), inplace=True)
        h = self.ffn_down(h)
        h = self.dropout(h)
        h = F.relu(h + feat, inplace=True)
        return self.head(h)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def layerwise_params(m):
    rows = []
    for name, mod in m.named_modules():
        if len(list(mod.children())) > 0:
            continue
        if any(isinstance(mod, t) for t in (nn.Conv2d, nn.Linear, nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.Sigmoid, nn.ReLU, nn.Dropout, nn.Flatten)):
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                n = sum(p.numel() for p in mod.parameters())
            else:
                n = 0
            rows.append((name, mod.__class__.__name__, n))
    return rows


@torch.no_grad()
def load_standalone():
    m = StandaloneQualityPredictor()
    raw = torch.load(CKPT / "rho_predictor_best.pth", map_location="cpu", weights_only=False)
    sd = raw.get("model_state_dict", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
    m.load_state_dict(sd)
    m.eval()
    return m, sd


def imread_u(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


@torch.no_grad()
def predict(model, images_rgb):
    """images_rgb: [N,H,W,3] uint8 -> rho [N]"""
    x = torch.from_numpy(images_rgb.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
    return model(x).squeeze(-1).numpy()


def collect_tb_curves(logdir):
    curves = {}
    if not Path(logdir).exists():
        return curves
    for sub in sorted(Path(logdir).iterdir()):
        if not sub.is_dir():
            continue
        ea = EventAccumulator(str(sub))
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        for tag in tags:
            ev = ea.Scalars(tag)
            curves.setdefault(tag, []).append([(e.step, e.value) for e in ev])
    return curves


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model, sd = load_standalone()
    cldm_q = CldmQualityPredictor()
    summary = {
        "params_cldm_quality_predictor": count_params(cldm_q),
        "params_standalone_quality_predictor": count_params(model),
        "cldm_layers": layerwise_params(cldm_q),
        "standalone_layers": [(n, m.__class__.__name__, count_params(m) if isinstance(m, (nn.Conv2d, nn.Linear)) else 0) for n, m in model.named_modules() if not list(m.children())],
    }

    # 权重兼容性
    ckpt_keys = list(sd.keys())
    target_keys = list(cldm_q.state_dict().keys())
    summary["ckpt_keys_sample"] = ckpt_keys[:8]
    summary["cldm_keys_sample"] = target_keys[:8]
    summary["ckpt_key_count"] = len(ckpt_keys)
    summary["cldm_key_count"] = len(target_keys)
    res = cldm_q.load_state_dict(sd, strict=False)
    summary["strict_false_missing_keys"] = list(res.missing_keys)
    summary["strict_false_unexpected_keys"] = list(res.unexpected_keys)
    try:
        cldm_q.load_state_dict(sd, strict=True)
        summary["strict_load_ok"] = True
    except Exception as e:
        summary["strict_load_ok"] = False
        summary["strict_error"] = str(e).splitlines()[0]

    # 测试集评估
    meta = json.loads((RESULTS / "dataset_meta.json").read_text(encoding="utf-8"))
    test = [r for r in meta if r["split"] == "test"]
    base = REPO / "training" / "sketch"
    imgs, targets, levels = [], [], []
    for r in test:
        im = imread_u(base / r["source"])
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        imgs.append(im); targets.append(r["ssim"]); levels.append(r["level"])
    imgs = np.stack(imgs, 0); targets = np.array(targets, np.float32); levels = np.array(levels)
    preds = predict(model, imgs)
    mse = float(np.mean((preds - targets) ** 2))
    mae = float(np.mean(np.abs(preds - targets)))
    ss_res = float(np.sum((targets - preds) ** 2))
    ss_tot = float(np.sum((targets - targets.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot
    pearson = float(np.corrcoef(preds, targets)[0, 1])
    summary["test"] = {"n": len(test), "mse": mse, "mae": mae, "r2": r2, "pearson": pearson,
                       "pred_mean": float(preds.mean()), "pred_std": float(preds.std()),
                       "target_mean": float(targets.mean()), "target_std": float(targets.std())}
    per_level = []
    for lv in range(5):
        mask = levels == lv
        per_level.append({"level": lv, "n": int(mask.sum()), "pred_mean": float(preds[mask].mean()),
                          "pred_std": float(preds[mask].std()), "target_mean": float(targets[mask].mean())})
    summary["per_level"] = per_level

    # 如果直接把独立回归器导出的权重塞进 cldm.py 路径，会发生什么：
    # cldm.py 先过 quality_predictor 再映射 0.7+0.2*x -> [0.7, 0.9]
    cldm_mapped_pred = 0.7 + 0.2 * preds
    summary["cldm_mapping_on_standalone_pred"] = {"mean": float(cldm_mapped_pred.mean()), "mae_vs_ssim": float(np.mean(np.abs(cldm_mapped_pred - targets)))}

    # 控制尺度
    tau = 1.4
    layers = np.arange(13)
    exps = 12 - layers
    rhos = [0.70, 0.75, 0.80, 0.85, 0.90]
    scales_tbl = {}
    for rho in rhos:
        scales_tbl[f"{rho:.2f}"] = [float(tau * rho ** e) for e in exps]
    # 取测试集中预测最高、最低的两个样本
    hi = int(np.argmax(preds)); lo = int(np.argmin(preds))
    ra = max(0.7, min(0.9, float(preds[hi]))); rb = max(0.7, min(0.9, float(preds[lo])))
    summary["scales"] = {"tau": tau, "exponents": exps.tolist(), "fixed_table": scales_tbl,
                         "adaptive_high_quality": {"idx": test[hi]["id"], "ssim": test[hi]["ssim"], "rho_pred": float(preds[hi]), "rho_clamped": ra,
                                                   "scales": [float(tau * ra ** e) for e in exps]},
                         "adaptive_low_quality": {"idx": test[lo]["id"], "ssim": test[lo]["ssim"], "rho_pred": float(preds[lo]), "rho_clamped": rb,
                                                  "scales": [float(tau * rb ** e) for e in exps]},
                         "repo_fixed_baseline_0825": [float(tau * 0.825 ** e) for e in exps]}

    # 梯度回传验证
    torch.manual_seed(1)
    x = torch.rand(2, 3, 128, 128)
    norm = cldm_q(x)
    rho = 0.7 + 0.2 * norm
    exps_t = torch.arange(12, -1, -1, dtype=torch.float32).unsqueeze(0)
    sc = tau * torch.pow(rho, exps_t)
    loss = sc.sum()
    loss.backward()
    grad_norms = [float(p.grad.norm()) for p in cldm_q.parameters() if p.grad is not None]
    summary["grad_check"] = {"rho_shape": list(rho.shape), "scales_shape": list(sc.shape),
                             "num_params_with_grad": len(grad_norms),
                             "grad_norm_sum": float(np.sum(grad_norms)),
                             "grad_nonzero": bool(np.sum(grad_norms) > 0)}

    # 训练曲线：优先解析官方训练日志（Epoch 行），tensorboard 作为补充
    curves = collect_tb_curves(REPO / "rho_predictor_runs")
    import re
    hist = []
    log_path = RESULTS / "train_rho_predictor.log"
    if log_path.exists():
        pat = re.compile(r"Epoch\s+(\d+)\s+\|\s+train_mse=([\d.]+)\s+val_mse=([\d.]+)\s+val_mae=([\d.]+)\s+val_r2=([-\d.]+)\s+lr=([\d.eE+-]+)")
        for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = pat.search(line)
            if m:
                hist.append({"epoch": int(m.group(1)), "train_mse": float(m.group(2)), "val_mse": float(m.group(3)),
                             "val_mae": float(m.group(4)), "val_r2": float(m.group(5)), "lr": float(m.group(6))})
    summary["history"] = hist
    summary["tb_tags"] = list(curves.keys())
    summary_path = RESULTS / "qha_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["params_cldm_quality_predictor", "params_standalone_quality_predictor",
                                                "strict_load_ok", "strict_error", "test", "grad_check"]}, ensure_ascii=False, indent=2))
    print("per_level:", json.dumps(per_level, ensure_ascii=False))

    # ---------------- 图 1：控制尺度曲线 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
    ax = axes[0]
    cmap = plt.get_cmap("viridis")
    for k, rho in enumerate(rhos):
        sc = [tau * rho ** e for e in exps]
        ax.plot(layers + 1, sc, marker="o", ms=3.5, lw=1.8, color=cmap(k / 4), label=f"ρ={rho:.2f}")
    ax.plot(layers + 1, summary["scales"]["repo_fixed_baseline_0825"], "k--", lw=1.6, label="仓库固定基线 ρ=0.825")
    ax.set_xlabel("解码器层 l（1 浅 → 13 深）"); ax.set_ylabel("控制强度 s_l")
    ax.set_title("(a) 不同质量因子 ρ 下的逐层控制强度 s_l=τ·ρ^(13-l)", fontsize=11)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)

    ax = axes[1]
    w = 0.38
    ax.bar(layers + 1 - w / 2, summary["scales"]["adaptive_high_quality"]["scales"], width=w, color="#2e7d6f",
           label=f"高质量草图 ρ={ra:.3f}")
    ax.bar(layers + 1 + w / 2, summary["scales"]["adaptive_low_quality"]["scales"], width=w, color="#c0504d",
           label=f"低质量草图 ρ={rb:.3f}")
    ax.set_xlabel("解码器层 l"); ax.set_ylabel("控制强度 s_l")
    ax.set_title("(b) 测试样本预测 ρ 对应的逐层控制强度", fontsize=11)
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(RESULTS / "fig_control_scales.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------- 图 2：rho 预测评估 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=180)
    ax = axes[0]
    ax.scatter(targets, preds, s=14, alpha=0.6, color="#2b6cb0", edgecolors="none")
    lim = [0.55, 1.0]
    ax.plot(lim, lim, "r--", lw=1.2, label="y = x")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("目标 ρ = SSIM(X_h, X_s)"); ax.set_ylabel("预测 ρ")
    ax.set_title(f"(a) 测试集回归结果 (R²={r2:.3f}, MAE={mae:.4f})", fontsize=10.5)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1]
    bp = ax.boxplot([preds[levels == lv] for lv in range(5)], patch_artist=True, widths=0.55)
    for patch, c in zip(bp["boxes"], ["#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c"]):
        patch.set_facecolor(c)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([f"L{l}" for l in range(5)])
    ax.set_xlabel("合成退化等级（0 轻微 → 4 严重）"); ax.set_ylabel("预测 ρ")
    ax.set_title("(b) 预测 ρ 随退化等级单调下降", fontsize=10.5)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    # 训练曲线（来自官方训练日志）
    if hist:
        ep = [h["epoch"] for h in hist]
        ax.plot(ep, [h["train_mse"] for h in hist], lw=1.7, label="训练 MSE", color="#2e7d6f")
        ax.plot(ep, [h["val_mse"] for h in hist], lw=1.7, label="验证 MSE", color="#c0504d")
        ax.set_yscale("log")
        ax2 = ax.twinx()
        ax2.plot(ep, [h["val_r2"] for h in hist], lw=1.4, ls="--", color="#805ad5", label="验证 R²")
        ax2.set_ylabel("R²", color="#805ad5"); ax2.tick_params(axis="y", colors="#805ad5")
        ax2.set_ylim(0, 1.0)
        lines1, labels1 = ax.get_legend_handles_labels(); lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="lower left")
    else:
        ax.text(0.5, 0.5, "未解析到训练日志", ha="center", va="center")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (log)")
    ax.set_title(f"(c) 官方 train_rho_predictor.py 训练曲线（最优 R²={max(h['val_r2'] for h in hist):.3f}）" if hist else "(c) 训练曲线", fontsize=10.0)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(RESULTS / "fig_rho_eval.png", bbox_inches="tight")
    plt.close(fig)
    print("saved figures")


if __name__ == "__main__":
    main()