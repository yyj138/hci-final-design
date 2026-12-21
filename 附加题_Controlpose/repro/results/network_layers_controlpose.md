# ControlPose 网络层与参数量清单

## 表 A  QHA Block 逐层参数（cldm/cldm.py:318-334）

| 序号 | 层 | 配置 | 输出形状（H=W=512 时） | 参数量 |
|---|---|---|---|---|
| 1 | Conv2d | 3→32, k7, s2, p3 | 32×256×256 | 4,736 |
| 2 | ReLU | - | 32×256×256 | 0 |
| 3 | MaxPool2d | k3, s2, p1 | 32×128×128 | 0 |
| 4 | Conv2d | 32→64, k5, s2, p2 | 64×64×64 | 51,264 |
| 5 | ReLU | - | 64×64×64 | 0 |
| 6 | MaxPool2d | k3, s2, p1 | 64×32×32 | 0 |
| 7 | Conv2d | 64→128, k3, s2, p1 | 128×16×16 | 73,856 |
| 8 | ReLU | - | 128×16×16 | 0 |
| 9 | AdaptiveAvgPool2d | 1×1 | 128×1×1 | 0 |
| 10 | Flatten | - | 128 | 0 |
| 11 | Linear | 128→64 | 64 | 8,256 |
| 12 | ReLU + Dropout(0.3) | - | 64 | 0 |
| 13 | Linear | 64→1 | 1 | 65 |
| 14 | Sigmoid + 线性映射 | ρ=0.7+0.2σ | [B,1] | 0 |
|  | 合计 |  |  | 138,177 |

## 表 B  独立质量回归器 QualityPredictor（train_rho_predictor.py:61-104）

| 模块 | 结构 | 参数量 |
|---|---|---|
| cnn | Conv 3→32(k7,s2) → Conv 32→64(k5,s2) → Conv 64→128(k3,s2) → GAP → Flatten | 129,856 |
| ffn_up | Linear 128→512 | 66,048 |
| ffn_down | Linear 512→128 + Dropout(0.3) + 残差相加 | 65,664 |
| head | Linear 128→64 → ReLU → Linear 64→1 → Sigmoid | 8,256 + 65 |
| 合计 | | 269,889 |

## 表 C  Stage 1 SAC-Diffusion 主要模块

| 模块 | 来源 | 参数规模 | 训练状态 |
|---|---|---|---|
| SD1.5 U-Net（ControlledUnetModel） | models/cldm_v15.yaml | 约 860M | 冻结（sd_locked=True，仅输出块与 out 可选） |
| ControlNet 控制分支 | cldm/cldm.py:ControlNet | 约 361M | 可训练 |
| QHA Block（quality_predictor） | cldm/cldm.py:318-334 | 138,177（138.2K） | 可训练 |
| 文本编码器 CLIP ViT-L/14 | cond_stage FrozenCLIPEmbedder | 约 123M | 冻结 |
| VAE（AutoencoderKL） | first_stage_config | 约 84M | 冻结 |
| 采样器 | cldm/ddim_hacked.py | - | 推理用 DDIM |

## 表 D  Stage 2 HPM Head（论文描述，仓库未开源）

| 模块 | 说明 | 输出 |
|---|---|---|
| 共享 ViT 草图编码器 | 微调，分别编码 X_h 与精修草图 X_hat_s | E_h, E_s |
| 双草图互自注意力 | 融合原始草图与精修草图特征 | F_fused |
| 冻结 CLIP 文本编码器 | 编码姿态描述 T_p | E_pose |
| 交叉注意力 | 草图特征作 Query，姿态文本作 Key/Value | F_attn |
| 文本路由器 | g=Softmax(W_r·MeanPool(E_pose))，取 Top-2 | 路由权重 w |
| 共享专家 M_0 | 处理草图融合特征，始终激活 | M_0(F) |
| 专用专家 M_1..M_K | 仅 Top-2 激活，按 w 加权求和 | 加权输出 |
| SMPL 回归头 | 输出 θ(72)、β(10)、C(3) | SMPL 参数 Θ |
| SMPL 网格 | 6890 顶点、13776 面片 | 3D 人体网格 |
