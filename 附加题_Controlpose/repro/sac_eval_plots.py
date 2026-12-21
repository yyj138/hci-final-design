"""轻量扩散模型采样结果评估与作图（常规 Python：cv2 / skimage / matplotlib）。

读取 sac_preds.npz 与 sac_train_meta.json，计算 SSIM / PSNR、分等级统计，
输出 results/sac_results.json 与 fig_sac_training.png、fig_sac_compare.png、fig_sac_per_level.png。
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity as ssim

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPRO = Path(__file__).resolve().parent
RESULTS = REPRO / "results"


def eval_metrics(preds_u8, targets_u8):
    ss, ps = [], []
    for p, t in zip(preds_u8, targets_u8):
        pg = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
        tg = cv2.cvtColor(t, cv2.COLOR_RGB2GRAY)
        ss.append(ssim(pg, tg, data_range=255))
        mse = np.mean((pg.astype(np.float32) - tg.astype(np.float32)) ** 2)
        ps.append(10 * np.log10(255 ** 2 / max(mse, 1e-8)))
    return np.array(ss), np.array(ps)


def main():
    meta = json.loads((RESULTS / "sac_train_meta.json").read_text(encoding="utf-8"))
    config, history, sample_times = meta["config"], meta["history"], meta["sample_times"]
    d = np.load(RESULTS / "sac_preds.npz")
    deg_u8, target_u8 = d["deg_u8"], d["target_u8"]
    levels, rho_all, rho_target = d["levels"], d["rho_all"], d["rho_target"]
    preds = {"none": d["none_u8"], "fixed": d["fixed_u8"], "adaptive": d["adaptive_u8"]}

    out = {}
    ss_deg, ps_deg = eval_metrics(deg_u8, target_u8)
    out["degraded_input"] = {"ssim_mean": float(ss_deg.mean()), "psnr_mean": float(ps_deg.mean())}
    for mode in ("none", "fixed", "adaptive"):
        ss, ps = eval_metrics(preds[mode], target_u8)
        out[mode] = {"ssim_mean": float(ss.mean()), "ssim_std": float(ss.std()), "psnr_mean": float(ps.mean()),
                     "sample_time": sample_times[mode]}
    out["rho_test"] = {"mae_vs_target": float(np.mean(np.abs(rho_all - rho_target))),
                       "corr": float(np.corrcoef(rho_all, rho_target)[0, 1])}
    per_level = []
    for lv in range(5):
        m = levels == lv
        per_level.append({"level": lv, "degraded": float(ss_deg[m].mean()),
                          "none": float(eval_metrics(preds["none"][m], target_u8[m])[0].mean()),
                          "fixed": float(eval_metrics(preds["fixed"][m], target_u8[m])[0].mean()),
                          "adaptive": float(eval_metrics(preds["adaptive"][m], target_u8[m])[0].mean())})
    out["per_level"] = per_level
    result = {"config": config, "metrics": out, "history": history}
    (RESULTS / "sac_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 图：训练曲线 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=180)
    ep = [h["epoch"] for h in history]
    axes[0].plot(ep, [h["l_diff"] for h in history], label="重建损失 L_diff", color="#2b6cb0", lw=1.8)
    axes[0].plot(ep, [h["loss"] for h in history], label="总损失 L_SAC", color="#c0504d", lw=1.8, ls="--")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].set_title("(a) 扩散重建损失收敛曲线", fontsize=10.5)
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].plot(ep, [h["l_rho"] for h in history], label="SSIM 监督损失 L_rho", color="#2e7d6f", lw=1.8)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MSE"); axes[1].set_title("(b) QHA 质量因子损失（权重 0.1）", fontsize=10.5)
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    axes[2].plot(ep, [h["test_rho_mae"] for h in history], label="测试集 MAE", color="#805ad5", lw=1.8)
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("MAE"); axes[2].set_title("(c) QHA 预测 rho 误差", fontsize=10.5)
    axes[2].grid(alpha=0.3); axes[2].legend(fontsize=8)
    plt.tight_layout(); fig.savefig(RESULTS / "fig_sac_training.png", bbox_inches="tight"); plt.close(fig)

    # ---------------- 图：精修对比网格 ----------------
    cols = ["退化草图 X_h", "无控制分支", "固定 ρ=0.825", "自适应 QHA ρ", "高质量参考 X_s"]
    order = [int(np.where(levels == lv)[0][0]) for lv in range(5)]
    order.append(int(np.argmax(rho_all)))
    nrow = len(order)
    cell, pad = 128, 6
    grid = np.full((nrow * (cell + 28) + 30, 5 * (cell + pad) + pad, 3), 255, np.uint8)
    for r_i, idx in enumerate(order):
        pair = [deg_u8[idx], preds["none"][idx], preds["fixed"][idx], preds["adaptive"][idx], target_u8[idx]]
        for c_i, im in enumerate(pair):
            imr = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_NEAREST)
            y0 = 30 + r_i * (cell + 28)
            x0 = pad + c_i * (cell + pad)
            grid[y0:y0 + cell, x0:x0 + cell] = imr
    cv2.imencode(".png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))[1].tofile(str(RESULTS / "sac_compare_raw.png"))
    fig, ax = plt.subplots(figsize=(10.2, 9.6), dpi=160)
    ax.imshow(grid); ax.set_axis_off()
    for c_i, name in enumerate(cols):
        xc = pad + c_i * (cell + pad) + cell / 2
        ax.text(xc, 15, name, ha="center", va="center", fontsize=10.5,
                color="#b22222" if c_i == 3 else "#222222", fontweight="bold" if c_i == 3 else "normal")
    for r_i, idx in enumerate(order):
        yc = 30 + r_i * (cell + 28) + cell / 2
        ax.text(-6, yc, f"L{levels[idx]}\nρ={rho_all[idx]:.2f}", ha="right", va="center", fontsize=9, color="#444444")
    plt.subplots_adjust(left=0.09, right=0.995, top=0.985, bottom=0.01)
    fig.savefig(RESULTS / "fig_sac_compare.png", bbox_inches="tight"); plt.close(fig)

    # ---------------- 图：分等级柱状 ----------------
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=180)
    x = np.arange(5); w = 0.2
    ax.bar(x - 1.5 * w, [p["degraded"] for p in per_level], w, label="退化输入", color="#a0aec0")
    ax.bar(x - 0.5 * w, [p["none"] for p in per_level], w, label="无控制分支", color="#f6ad55")
    ax.bar(x + 0.5 * w, [p["fixed"] for p in per_level], w, label="固定 ρ=0.825", color="#63b3ed")
    ax.bar(x + 1.5 * w, [p["adaptive"] for p in per_level], w, label="自适应 QHA ρ", color="#2e7d6f")
    ax.set_xticks(x); ax.set_xticklabels([f"L{l}" for l in range(5)])
    ax.set_xlabel("合成退化等级（0 轻微 → 4 严重）"); ax.set_ylabel("SSIM(输出, 高质量参考)")
    ax.set_title("不同退化等级下三种采样策略的草图精修质量", fontsize=11)
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8, ncol=2)
    plt.tight_layout(); fig.savefig(RESULTS / "fig_sac_per_level.png", bbox_inches="tight"); plt.close(fig)
    print(json.dumps({k: out[k] for k in ("degraded_input", "none", "fixed", "adaptive", "rho_test")}, ensure_ascii=False, indent=1))
    print("per_level", json.dumps(per_level))


if __name__ == "__main__":
    main()