"""轻量级 SAC-Diffusion 模型定义库（供 sac_torch_train.py 导入）。

包含：
- QHABlock：与 cldm/cldm.py:318-334 一致的 QHA Block，输出 rho=0.7+0.2*sigmoid(.) 与逐层尺度 s_l=tau*rho^(L-l)
- BaseUNet / LiteControlNet / LiteSACDiffusion：64x64 像素空间的小型去噪 U-Net 与 ControlNet 风格控制分支
- ddim_sample：确定性 DDIM 采样（x0 参数化换算 eps）
完整训练入口见 sac_torch_train.py；数据预处理见 sac_data_prep.py；评估作图见 sac_eval_plots.py。
"""

import json
import math
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import Dataset, DataLoader

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPRO = Path(__file__).resolve().parent
REPO = REPRO.parent / "Controlpose"
RESULTS = REPRO / "results"
BASE = REPO / "training" / "sketch"
TORCH_SEED = 2026
IMG = 64
T = 200
TAU = 1.4
RHOS_FIXED = 0.825
LAMBDA_RHO = 0.1
EPOCHS = int(__import__("os").environ.get("SAC_EPOCHS", 36))
BATCH = 64
LR = 8e-4
DEVICE = "cpu"
torch.set_num_threads(min(10, __import__("os").cpu_count() or 8))


# ----------------------------------------------------------------------------
# QHA Block：与 cldm/cldm.py:318-334 + 353-366 一致
# ----------------------------------------------------------------------------
class QHABlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.quality_predictor = nn.Sequential(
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

    def predict_rho(self, hint):
        normalized = self.quality_predictor(hint)      # [B,1] in [0,1]
        return 0.7 + normalized * 0.2                   # 映射到 [0.7, 0.9]

    @staticmethod
    def adaptive_scales(rho, num_layers=3, strength=TAU):
        # s_l = tau * rho^(L-l), l=1..L（浅层指数大，深层指数 0）
        exps = torch.arange(num_layers - 1, -1, -1, device=rho.device, dtype=rho.dtype).unsqueeze(0)
        return strength * torch.pow(rho, exps)          # [B, L]


# ----------------------------------------------------------------------------
# 小型 U-Net + ControlNet 风格控制分支
# ----------------------------------------------------------------------------
def sinusoidal_embedding(t, dim=64):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb_dim=64, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(temb_dim, cout)
        self.norm2 = nn.GroupNorm(groups, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class BaseUNet(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.inc = nn.Conv2d(3, ch, 3, padding=1)
        # encoder
        self.d1 = ResBlock(ch, ch)
        self.down1 = nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1)      # 32
        self.d2 = ResBlock(ch * 2, ch * 2)
        self.down2 = nn.Conv2d(ch * 2, ch * 3, 3, stride=2, padding=1)  # 16
        self.mid = ResBlock(ch * 3, ch * 3)
        # decoder: 输入通道为 [上采样特征 + skip + 控制特征]
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")          # ->32
        self.u1 = ResBlock(ch * 3 + ch * 2, ch * 2)            # 上采样 96 + 跳连 64（控制特征按通道直接相加，不拼接）-> 64
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")          # ->64
        self.u2 = ResBlock(ch * 2 + ch, ch)                    # 上采样 64 + 跳连 32 -> 32
        self.out_norm = nn.GroupNorm(8, ch)
        self.out = nn.Conv2d(ch, 3, 3, padding=1)
        self.ctrl_channels = (ch * 3, ch * 2, ch * 2)                   # 16/32/64 分辨率

    def forward(self, x, t, ctrl=None, scales=None):
        # ctrl: list [f64, f32, f16]（已按通道数对齐、尚未乘尺度）
        temb = self.time_mlp(sinusoidal_embedding(t))
        h0 = self.inc(x)                    # 64, ch
        h1 = self.d1(h0, temb)              # 64, ch
        h2 = self.d2(self.down1(h1), temb)  # 32, 2ch
        h3 = self.mid(self.down2(h2), temb) # 16, 3ch
        if ctrl is not None:
            h3 = h3 + scales[:, 2, None, None, None] * ctrl[2]
        u1 = self.up1(h3)
        cat1 = torch.cat([u1, h2], dim=1)
        if ctrl is not None:
            cat1 = cat1 + scales[:, 1, None, None, None] * ctrl[1]
        h = self.u1(cat1, temb)
        u2 = self.up2(h)
        cat2 = torch.cat([u2, h1], dim=1)
        if ctrl is not None:
            cat2 = cat2 + scales[:, 0, None, None, None] * ctrl[0]
        h = self.u2(cat2, temb)
        return self.out(F.silu(self.out_norm(h)))


class LiteControlNet(nn.Module):
    """ControlNet 风格草图分支：输入退化草图，输出 3 个尺度控制特征，零初始化输出层。"""

    def __init__(self, ch=32):
        super().__init__()
        self.inc = nn.Conv2d(3, 16, 3, padding=1)
        self.b1 = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 16, 3, padding=1))
        self.down1 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.b2 = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1))
        self.down2 = nn.Conv2d(32, 48, 3, stride=2, padding=1)
        self.b3 = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(), nn.Conv2d(48, 48, 3, padding=1))
        self.zero64 = nn.Conv2d(16, ch * 3, 1)           # -> 注入 u2 前 64x64 特征（上采样 64 + 跳连 32 = 96 通道）
        self.zero32 = nn.Conv2d(32, ch * 5, 1)           # -> 注入 u1 前 32x32 特征（上采样 96 + 跳连 64 = 160 通道）
        self.zero16 = nn.Conv2d(48, ch * 3, 1)           # -> 注入 mid 的 16x16 特征（96 通道）
        for z in (self.zero64, self.zero32, self.zero16):
            nn.init.zeros_(z.weight); nn.init.zeros_(z.bias)

    def forward(self, hint):
        f = self.inc(hint)                    # 64
        l1 = self.b1(f)                       # 64, 16
        l2 = self.b2(self.down1(l1))          # 32, 32
        l3 = self.b3(self.down2(l2))          # 16, 48
        return [self.zero64(l1), self.zero32(l2), self.zero16(l3)]


class LiteSACDiffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = BaseUNet(ch=32)
        self.control = LiteControlNet(ch=32)
        self.qha = QHABlock()
        betas, alphas, alpha_bar = make_schedule()
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("qsqrt_bar", torch.sqrt(alpha_bar))
        self.register_buffer("qsqrt_1m_bar", torch.sqrt(1 - alpha_bar))

    def forward_train(self, x0, hint, t, noise):
        x_t = self.qsqrt_bar[t][:, None, None, None] * x0 + self.qsqrt_1m_bar[t][:, None, None, None] * noise
        rho = self.qha.predict_rho(hint)                         # [B,1] in [0.7,0.9]
        scales = self.qha.adaptive_scales(rho, num_layers=3)     # [B,3]
        ctrl = self.control(hint)
        x0_hat = self.unet(x_t, t, ctrl, scales)                 # x0 参数化：直接预测干净草图
        return x0_hat, rho

    def forward_sample(self, x_t, t, hint, mode="adaptive", rho_fixed=RHOS_FIXED):
        """x0 参数化采样：网络预测 x0_hat，换算为 eps 供 DDIM 更新。"""
        b = x_t.shape[0]
        if mode == "none":
            x0_hat = self.unet(x_t, t, None, None)
            rho = None
        else:
            ctrl = self.control(hint)
            if mode == "fixed":
                rho = torch.full((b, 1), rho_fixed, device=x_t.device)
            else:
                rho = self.qha.predict_rho(hint)
            scales = self.qha.adaptive_scales(rho, num_layers=3)
            x0_hat = self.unet(x_t, t, ctrl, scales)
        x0_hat = x0_hat.clamp(-1, 1)
        a_bar = self.alpha_bar[t].view(-1, 1, 1, 1)
        eps = (x_t - torch.sqrt(a_bar) * x0_hat) / torch.sqrt(1 - a_bar)
        return eps, rho


# ----------------------------------------------------------------------------
# 数据集
# ----------------------------------------------------------------------------
def imread_u(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


class SketchPairDataset(Dataset):
    def __init__(self, records, train=True):
        self.records = records
        self.train = train
        self.clean, self.deg, self.rho, self.level = [], [], [], []
        for r in records:
            c = imread_u(BASE / r["target"])
            h = imread_u(BASE / r["source"])
            c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            h = cv2.cvtColor(h, cv2.COLOR_BGR2RGB)
            c = cv2.resize(c, (IMG, IMG), interpolation=cv2.INTER_AREA)
            h = cv2.resize(h, (IMG, IMG), interpolation=cv2.INTER_AREA)
            self.clean.append(c); self.deg.append(h)
            self.rho.append(np.clip(0.7 + (r["ssim"] - 0.5) * 0.4, 0.7, 0.9))
            self.level.append(r["level"])
        self.clean = np.stack(self.clean).astype(np.float32) / 127.5 - 1.0
        self.deg = np.stack(self.deg).astype(np.float32) / 127.5 - 1.0
        self.rho = np.array(self.rho, np.float32)
        self.level = np.array(self.level)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return torch.from_numpy(self.clean[i]).permute(2, 0, 1), torch.from_numpy(self.deg[i]).permute(2, 0, 1), float(self.rho[i])


def make_schedule():
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float32)
    alphas = 1 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bar


@torch.no_grad()
def ddim_sample(model, hint, mode, steps=25, seed=1234, eta=0.0):
    """DDIM 采样；同一 seed 保证三种模式初始噪声一致。"""
    b = hint.shape[0]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, 3, IMG, IMG, generator=g)
    betas, alphas, alpha_bar = model.betas, model.alphas, model.alpha_bar
    times = torch.linspace(T - 1, 0, steps).long().tolist()
    for i, t_now in enumerate(times):
        t_prev = times[i + 1] if i + 1 < len(times) else -1
        t_batch = torch.full((b,), t_now, dtype=torch.long)
        eps, _ = model.forward_sample(x, t_batch, hint, mode=mode)
        a_bar = alpha_bar[t_now]
        a_bar_prev = alpha_bar[t_prev] if t_prev >= 0 else torch.tensor(1.0)
        x0 = (x - torch.sqrt(1 - a_bar) * eps) / torch.sqrt(a_bar)
        x0 = x0.clamp(-1, 1)
        if eta == 0.0 or t_prev < 0:
            x = torch.sqrt(a_bar_prev) * x0 + torch.sqrt(1 - a_bar_prev) * eps
        else:
            # 简单保留确定性 DDIM（eta=0）
            x = torch.sqrt(a_bar_prev) * x0 + torch.sqrt(1 - a_bar_prev) * eps
    return x.clamp(-1, 1)


def to_uint8(x):
    return ((x.permute(0, 2, 3, 1).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)


def eval_metrics(preds_u8, targets_u8):
    ss, ps = [], []
    for p, t in zip(preds_u8, targets_u8):
        pg = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY); tg = cv2.cvtColor(t, cv2.COLOR_RGB2GRAY)
        ss.append(ssim(pg, tg, data_range=255))
        mse = np.mean((pg.astype(np.float32) - tg.astype(np.float32)) ** 2)
        ps.append(10 * np.log10(255 ** 2 / max(mse, 1e-8)))
    return np.array(ss), np.array(ps)
