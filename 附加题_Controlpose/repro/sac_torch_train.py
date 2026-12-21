"""轻量级 SAC-Diffusion 训练与采样（仅依赖 torch / numpy）。

说明：本机 D:\\python 的 torch 为 free-threaded(cp313t) 构建，需用 python3.13t.exe 运行，
且不能在同一进程加载 cv2 / matplotlib / skimage（常规编译扩展会崩溃），因此训练阶段
用桩模块屏蔽这三者，只复用 lightweight_sac.py 中的模型定义与 ddim_sample，
数据由 sac_data_prep.py 预生成为 sac_data64.npz，评估与作图由 sac_eval_plots.py 完成。

运行：
    $env:PYTHONPATH='D:\\pyt313t_site'; $env:SAC_EPOCHS='32'
    D:\\python\\python3.13t.exe sac_torch_train.py
产物：results/sac_preds.npz、lite_sac_model.pth、sac_train.log
"""
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 屏蔽训练进程不需要的编译扩展（避免 free-threaded 解释器加载 GIL 版扩展崩溃）
for name in ("cv2", "skimage", "skimage.metrics", "matplotlib", "matplotlib.pyplot"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["matplotlib"].use = lambda *a, **k: None
sys.modules["matplotlib.pyplot"].rcParams = {}
sys.modules["skimage.metrics"].structural_similarity = lambda *a, **k: 0.0

import lightweight_sac as L  # noqa: E402

RESULTS = L.RESULTS
IMG, T, TAU, LAMBDA_RHO, RHOS_FIXED = L.IMG, L.T, L.TAU, L.LAMBDA_RHO, L.RHOS_FIXED
EPOCHS, BATCH, LR = L.EPOCHS, L.BATCH, L.LR
TORCH_SEED = L.TORCH_SEED


def main():
    torch.manual_seed(TORCH_SEED)
    np.random.seed(TORCH_SEED)
    d = np.load(RESULTS / "sac_data64.npz")

    def ds(prefix):
        clean = torch.from_numpy(d[f"clean_{prefix}"]).permute(0, 3, 1, 2).contiguous()
        hint = torch.from_numpy(d[f"hint_{prefix}"]).permute(0, 3, 1, 2).contiguous()
        rho = torch.from_numpy(d[f"rho_{prefix}"]).float().view(-1, 1)
        level = torch.from_numpy(d[f"level_{prefix}"])
        return torch.utils.data.TensorDataset(clean, hint, rho, level)

    train_set = ds("train")
    test_set = ds("test")
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
    n_tr, n_te = len(train_set), len(test_set)
    print(f"train={n_tr} test={n_te} epochs={EPOCHS} batch={BATCH}", flush=True)

    model = L.LiteSACDiffusion()
    n_params = sum(p.numel() for p in model.parameters())
    n_qha = sum(p.numel() for p in model.qha.parameters())
    n_ctrl = sum(p.numel() for p in model.control.parameters())
    n_unet = sum(p.numel() for p in model.unet.parameters())
    print(f"params total={n_params/1e6:.3f}M unet={n_unet/1e6:.3f}M control={n_ctrl/1e6:.3f}M qha={n_qha/1e3:.1f}K", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.05)
    history = []
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_diff = tot_rho = tot = 0.0
        for clean, hint, rho_t, _ in train_loader:
            clean = clean.float(); hint = hint.float(); rho_t = rho_t.float().view(-1, 1)
            bs = clean.shape[0]
            t = torch.randint(0, T, (bs,))
            noise = torch.randn_like(clean)
            x0_hat, rho_pred = model.forward_train(clean, hint, t, noise)
            l_diff = torch.nn.functional.mse_loss(x0_hat, clean)   # x0 参数化重建损失
            l_rho = torch.nn.functional.mse_loss(rho_pred, rho_t)
            loss = l_diff + LAMBDA_RHO * l_rho
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_diff += l_diff.item(); tot_rho += l_rho.item(); tot += loss.item()
        sched.step()
        if ep % 4 == 0:
            torch.save({"model": model.state_dict(), "epoch": ep}, RESULTS / "lite_sac_latest.pth")
        n = len(train_loader)
        model.eval()
        with torch.no_grad():
            hint_te = torch.from_numpy(d["hint_test"]).permute(0, 3, 1, 2).contiguous()
            rho_te = model.qha.predict_rho(hint_te).squeeze(-1).numpy()
            rho_tgt = d["rho_test"]
            mae_te = float(np.mean(np.abs(rho_te - rho_tgt)))
            corr_te = float(np.corrcoef(rho_te, rho_tgt)[0, 1])
        row = dict(epoch=ep, l_diff=tot_diff / n, l_rho=tot_rho / n, loss=tot / n, test_rho_mae=mae_te,
                   test_rho_corr=corr_te, elapsed=time.time() - t0)
        history.append(row)
        if ep == 1 or ep % 3 == 0 or ep == EPOCHS:
            print(f"ep {ep:02d}/{EPOCHS} diff={row['l_diff']:.4f} rho={row['l_rho']:.5f} loss={row['loss']:.4f} "
                  f"test_rho_mae={mae_te:.4f} corr={corr_te:.3f} time={row['elapsed']:.0f}s", flush=True)
    train_time = time.time() - t0
    torch.save({"model": model.state_dict(), "epoch": EPOCHS}, RESULTS / "lite_sac_model.pth")
    (RESULTS / "lite_sac_latest.pth").unlink(missing_ok=True)

    # ---------------- DDIM 采样对比 ----------------
    torch.manual_seed(TORCH_SEED)
    model.eval()
    n_eval = min(100, n_te)
    hint_all = torch.from_numpy(d["hint_test"][:n_eval]).permute(0, 3, 1, 2).contiguous()
    clean_all = torch.from_numpy(d["clean_test"][:n_eval]).permute(0, 3, 1, 2).contiguous()
    target_u8 = L.to_uint8(clean_all)
    deg_u8 = L.to_uint8(hint_all)
    levels = d["level_test"][:n_eval]
    preds = {}
    sample_times = {}
    for mode in ("none", "fixed", "adaptive"):
        t1 = time.time()
        xs = []
        for s in range(0, n_eval, 50):
            xs.append(L.ddim_sample(model, hint_all[s:s + 50], mode=mode, steps=25, seed=1234))
        x = torch.cat(xs, 0)
        preds[mode] = L.to_uint8(x)
        sample_times[mode] = time.time() - t1
        print(f"mode={mode} sampled {n_eval} in {sample_times[mode]:.1f}s", flush=True)
    with torch.no_grad():
        rho_all = model.qha.predict_rho(hint_all).squeeze(-1).numpy()

    config = {"img": IMG, "T": T, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "tau": TAU,
              "lambda_rho": LAMBDA_RHO, "fixed_rho": RHOS_FIXED, "params_total": n_params,
              "params_unet": n_unet, "params_control": n_ctrl, "params_qha": n_qha,
              "train_time": train_time, "loss_param": "x0-prediction",
              "note": "轻量级机制复现：64x64 像素空间小型 U-Net（x0 参数化），非 SD1.5 官方权重推理"}
    np.savez(RESULTS / "sac_preds.npz", deg_u8=deg_u8, target_u8=target_u8,
             none_u8=preds["none"], fixed_u8=preds["fixed"], adaptive_u8=preds["adaptive"],
             rho_all=rho_all.astype(np.float32), rho_target=d["rho_test"][:n_eval], levels=levels)
    (RESULTS / "sac_train_meta.json").write_text(json.dumps(
        {"config": config, "history": history, "sample_times": sample_times}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done -> sac_preds.npz", flush=True)


if __name__ == "__main__":
    main()