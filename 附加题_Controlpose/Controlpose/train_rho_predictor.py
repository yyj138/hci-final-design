"""
独立训练 Quality Decay Factor (ρ) 回归器
============================================

脱离扩散模型的纯监督回归脚本：
    输入: source 草图 [B, 3, H, W]  (归一化到 [0, 1])
    标签: target_rho = SSIM(source, target)   # 直接以 SSIM 为目标，不再钳制到 [0.7, 0.9]
    目标: 学习 source -> ρ 的映射

设计要点
--------
1. 不加载任何扩散模型权重，只训练轻量 CNN，几分钟即可收敛。
2. CNN 结构与 cldm.py 中 ControlLDM.quality_predictor 完全一致，
   因此训练出的权重可直接加载回主模型（见文末说明 / --export_for_cldm）。
3. target_rho 直接复用 AdaptiveQualityDataset 的 SSIM 计算，保证与端到端管线一致。
4. 实时可视化用 TensorBoard：记录 train/val loss、val R²、val MAE、学习率、
   预测 ρ 分布直方图。训练结束额外输出 pred-vs-target 散点图（论文可用）。

用法
----
    # 1) 启动训练（自动写 TensorBoard 日志到 ./rho_predictor_runs/）
    python train_rho_predictor.py --subset_size 10000 --epochs 60

    # 2) 另开一个终端实时看曲线
    tensorboard --logdir ./rho_predictor_runs

判断何时终止
------------
盯 TensorBoard 里的 val/loss 和 val/r2：
    - val/loss 连续 N 个 epoch 不再下降 -> 已收敛（脚本自带 early stopping）。
    - val/r2 如果趋于平台且 << 1 -> 说明 source 本身信息不足以预测 ρ，

"""

import os
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

import cv2
import matplotlib
matplotlib.use("Agg")  # 无显示环境也能出图
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

from tutorial_dataset_adaptive_quality import AdaptiveQualityDataset


# --------------------------------------------------------------------------- #
# 1. 回归器结构 —— 必须与 cldm.py ControlLDM.quality_predictor 逐层一致
#    直接预测 ρ ∈ [0, 1]（等价于 SSIM 尺度），不再线性钳制到 [0.7, 0.9]。
#    Linear head 采用 128 → 512 → 128（残差） → 64 → 1 的瓶颈结构，
#    两个 128 维度之间通过 skip connection 相加，与论文架构图一致。
# --------------------------------------------------------------------------- #
class QualityPredictor(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()

        # ---- CNN backbone (channels 3 -> 32 -> 64 -> 128, pooled to 1x1) ----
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

        # ---- Bottleneck FFN with residual (128 -> 512 -> 128) ----
        self.ffn_up = nn.Linear(128, 512)
        self.ffn_down = nn.Linear(512, 128)
        self.dropout = nn.Dropout(dropout)

        # ---- Regression head (128 -> 64 -> 1) ----
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid(),  # 输出 [0, 1]，直接作为 ρ；与 target = SSIM 保持一致
        )

    def forward(self, x):
        feat = self.cnn(x)                                  # [B, 128]
        residual = feat
        h = F.relu(self.ffn_up(feat), inplace=True)         # [B, 512]
        h = self.ffn_down(h)                                # [B, 128]
        h = self.dropout(h)
        h = F.relu(h + residual, inplace=True)              # residual add
        return self.head(h)                                 # [B, 1]


def build_quality_predictor():
    """与 cldm.py ControlLDM.quality_predictor 结构一致，权重可互相加载。"""
    return QualityPredictor()


def to_rho(normalized_output):
    """ρ 直接等于网络输出（[0, 1]），保留此函数以便未来切换映射时统一入口。"""
    return normalized_output


# --------------------------------------------------------------------------- #
# 2. 瘦身数据集 —— 复用 SSIM/target_rho 逻辑，但 __getitem__ 只读 source
# --------------------------------------------------------------------------- #
class RhoRegressionDataset(AdaptiveQualityDataset):
    """
    继承 AdaptiveQualityDataset 以复用完全一致的 SSIM 预计算和 target_rho 映射，
    但回归只需要 source 图与 target_rho，因此重写 __getitem__ 跳过 target 图读取，
    磁盘 I/O 减半、训练更快。
    """

    def __getitem__(self, idx):
        item = self.data[idx]
        source_filename = item['source']
        base_path = './training/sketch/'

        source = cv2.imread(os.path.join(base_path, source_filename))
        if source is None:
            print(f"警告: 无法读取图像 {os.path.join(base_path, source_filename)}")
            source = np.zeros((512, 512, 3), dtype=np.uint8)

        source_rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)

        # 取缓存的 SSIM（与端到端管线同源），直接作为 target_rho
        if self.cache_ssim and idx in self.ssim_cache:
            ssim_value = self.ssim_cache[idx]
        else:
            # 极少数未缓存的情况：现算（需要 target），退回父类逻辑
            target = cv2.imread(os.path.join(base_path, item['target']))
            if target is None:
                target = source.copy()
            ssim_value = self.compute_ssim(source_rgb, cv2.cvtColor(target, cv2.COLOR_BGR2RGB))

        # 直接用 SSIM 作为 ρ 目标，不再线性钳制到 [0.7, 0.9]
        target_rho = float(np.clip(ssim_value, 0.0, 1.0))

        source_normalized = source_rgb.astype(np.float32) / 255.0  # [0, 1], HWC

        return dict(
            hint=source_normalized,
            ssim=np.array([ssim_value], dtype=np.float32),
            target_rho=np.array([target_rho], dtype=np.float32),
        )


# --------------------------------------------------------------------------- #
# 3. 评估
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    total_loss, n = 0.0, 0
    for batch in loader:
        hint = batch['hint'].to(device)                      # [B, H, W, C]
        hint = hint.permute(0, 3, 1, 2).contiguous()         # [B, C, H, W]
        target_rho = batch['target_rho'].to(device).float()  # [B, 1]

        rho = to_rho(model(hint))                            # [B, 1]
        loss = F.mse_loss(rho, target_rho)

        bs = hint.size(0)
        total_loss += loss.item() * bs
        n += bs
        preds.append(rho.cpu().numpy())
        targets.append(target_rho.cpu().numpy())

    preds = np.concatenate(preds).ravel()
    targets = np.concatenate(targets).ravel()
    mse = total_loss / max(n, 1)
    mae = float(np.mean(np.abs(preds - targets)))
    # target 方差过小时 r2 无意义，做个保护
    r2 = float(r2_score(targets, preds)) if np.var(targets) > 1e-8 else float('nan')
    return mse, mae, r2, preds, targets


def save_scatter(preds, targets, path):
    plt.figure(figsize=(6, 6))
    plt.scatter(targets, preds, s=6, alpha=0.4, edgecolors='none')
    lo = float(min(targets.min(), preds.min())) - 0.02
    hi = float(max(targets.max(), preds.max())) + 0.02
    plt.plot([lo, hi], [lo, hi], 'r--', linewidth=1, label='y = x (ideal)')
    plt.xlim(lo, hi)
    plt.ylim(lo, hi)
    plt.xlabel('Target ρ  (= SSIM)')
    plt.ylabel('Predicted ρ')
    plt.title('ρ Predictor: Prediction vs Target')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# --------------------------------------------------------------------------- #
# 4. 训练主流程
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="独立训练 ρ 回归器")
    parser.add_argument('--subset_size', type=int, default=10000, help='使用的数据条数')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--num_workers', type=int, default=0, help='Windows 建议 0')
    parser.add_argument('--patience', type=int, default=10, help='early stopping 容忍 epoch 数')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out_dir', type=str, default='./checkpoints/rho_predictor')
    parser.add_argument('--log_dir', type=str, default='./rho_predictor_runs')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # ---- 数据 ----
    print("=" * 60)
    print("加载数据并预计算 SSIM ...")
    full_ds = RhoRegressionDataset(subset_size=args.subset_size, cache_ssim=True)

    val_len = max(1, int(len(full_ds) * args.val_ratio))
    train_len = len(full_ds) - val_len
    train_ds, val_ds = random_split(
        full_ds, [train_len, val_len],
        generator=torch.Generator().manual_seed(args.seed)
    )
    print(f"训练集: {train_len}  验证集: {val_len}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # ---- 模型 / 优化器 ----
    model = build_quality_predictor().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"回归器参数量: {n_params/1e3:.1f}K")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=max(3, args.patience // 2)
    )

    writer = SummaryWriter(log_dir=args.log_dir)

    # target_rho 分布参考（写进日志方便判断 R² 是否有意义）
    all_targets = np.array([full_ds[i]['target_rho'][0] for i in range(min(len(full_ds), 2000))])
    print(f"target_rho 统计(前2000): 均值={all_targets.mean():.4f} "
          f"标准差={all_targets.std():.4f} min={all_targets.min():.4f} max={all_targets.max():.4f}")
    writer.add_histogram('data/target_rho', all_targets, 0)

    best_val = float('inf')
    best_epoch = -1
    epochs_no_improve = 0
    best_path = os.path.join(args.out_dir, 'rho_predictor_best.pth')

    print("=" * 60)
    print("开始训练  (另开终端运行: tensorboard --logdir %s )" % args.log_dir)
    print("=" * 60)

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for batch in train_loader:
            hint = batch['hint'].to(device).permute(0, 3, 1, 2).contiguous()
            target_rho = batch['target_rho'].to(device).float()

            rho = to_rho(model(hint))
            loss = F.mse_loss(rho, target_rho)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = hint.size(0)
            running += loss.item() * bs
            seen += bs
            global_step += 1
            writer.add_scalar('train/loss_step', loss.item(), global_step)

        train_loss = running / max(seen, 1)
        val_mse, val_mae, val_r2, preds, targets = evaluate(model, val_loader, device)
        scheduler.step(val_mse)
        cur_lr = optimizer.param_groups[0]['lr']

        # ---- TensorBoard ----
        writer.add_scalar('train/loss_epoch', train_loss, epoch)
        writer.add_scalar('val/loss', val_mse, epoch)
        writer.add_scalar('val/mae', val_mae, epoch)
        writer.add_scalar('val/r2', val_r2, epoch)
        writer.add_scalar('lr', cur_lr, epoch)
        writer.add_histogram('val/predicted_rho', preds, epoch)

        print(f"Epoch {epoch:03d} | train_mse={train_loss:.6f} "
              f"val_mse={val_mse:.6f} val_mae={val_mae:.4f} val_r2={val_r2:.4f} lr={cur_lr:.2e}")

        # ---- early stopping / 保存最优 ----
        if val_mse < best_val - 1e-7:
            best_val = val_mse
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"\n⏹ val_loss 连续 {args.patience} 个 epoch 未改善，提前终止。")
                break

    writer.close()

    # ---- 用最优权重出散点图 + 导出 ----
    model.load_state_dict(torch.load(best_path, map_location=device))
    val_mse, val_mae, val_r2, preds, targets = evaluate(model, val_loader, device)

    scatter_path = os.path.join(args.out_dir, 'rho_pred_vs_target.png')
    save_scatter(preds, targets, scatter_path)

    # 导出一份可直接加载进 ControlLDM 的权重（键加前缀 quality_predictor.）
    cldm_ready = {f'quality_predictor.{k}': v for k, v in model.state_dict().items()}
    cldm_ready_path = os.path.join(args.out_dir, 'rho_predictor_for_cldm.pth')
    torch.save(cldm_ready, cldm_ready_path)

    summary = {
        'best_epoch': best_epoch,
        'best_val_mse': best_val,
        'final_val_mae': val_mae,
        'final_val_r2': val_r2,
        'num_params': n_params,
        'rho_range': [0.0, 1.0],
        'checkpoints': {
            'raw_predictor': best_path,
            'for_cldm': cldm_ready_path,
        },
    }
    with open(os.path.join(args.out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("训练完成")
    print(f"  最优 epoch : {best_epoch}  (val_mse={best_val:.6f}, val_r2={val_r2:.4f})")
    print(f"  纯回归权重 : {best_path}")
    print(f"  可加载进CLDM: {cldm_ready_path}")
    print(f"  散点图     : {scatter_path}")
    print("=" * 60)
    print("\n加载进主模型的方法:")
    print("  raw = torch.load('%s')" % best_path)
    print("  model.quality_predictor.load_state_dict(raw)")
    print("或整包合并:")
    print("  sd = model.state_dict(); sd.update(torch.load('%s')); model.load_state_dict(sd)" % cldm_ready_path)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
