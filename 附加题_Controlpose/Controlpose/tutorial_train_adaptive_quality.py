from share import *

import pytorch_lightning as pl
from torch.utils.data import DataLoader
from tutorial_dataset_adaptive_quality import AdaptiveQualityDataset
from cldm.logger import ImageLogger
from cldm.model import create_model, load_state_dict
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
import torch.nn.functional as F
import numpy as np
import multiprocessing
import os

# 解决Windows下多进程问题
if __name__ == "__main__":
    multiprocessing.freeze_support()
    multiprocessing.set_start_method('spawn', force=True)

    # 显存优化设置
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Configs
    original_model = './models/control_sd15_scribble.pth'
    resume_path = './models/control_sd15_scribble_compatible.pth'
    
    # 检查是否需要转换模型
    if not os.path.exists(resume_path) and os.path.exists(original_model):
        print(f"未找到兼容模型，正在从原始模型转换...")
        from convert_original_controlnet import convert_controlnet_weights
        convert_controlnet_weights(original_model, resume_path)
    
    batch_size = 2
    logger_freq = 1000
    learning_rate = 6e-6
    sd_locked = True
    only_mid_control = False
    save_dir = './checkpoints/adaptive_quality_controlnet'
    
    # SSIM损失权重
    ssim_loss_weight = 0.1  # SSIM损失的权重

    os.makedirs(save_dir, exist_ok=True)

    # 创建模型
    model = create_model('./models/cldm_v15.yaml').cpu()
    
    # 加载预训练权重
    state_dict = load_state_dict(resume_path, location='cpu')
    if "cond_stage_model.transformer.text_model.embeddings.position_ids" in state_dict:
        print("移除不匹配的键: cond_stage_model.transformer.text_model.embeddings.position_ids")
        del state_dict["cond_stage_model.transformer.text_model.embeddings.position_ids"]
    
    # 加载权重（quality_predictor会被自动初始化为随机权重）
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    print(f"模型加载完成")
    print(f"缺失的键 ({len(missing_keys)}): {missing_keys[:5]}...")  # 只显示前5个
    print(f"未预期的键 ({len(unexpected_keys)}): {unexpected_keys[:5] if unexpected_keys else []}")
    
    model.learning_rate = learning_rate
    model.sd_locked = sd_locked
    model.only_mid_control = only_mid_control
    
    # 启用自适应质量控制
    model.use_adaptive_quality = True
    print(f"✅ 自适应Quality Decay Factor已启用")

    # 数据集配置
    subset_size = 10000
    dataset = AdaptiveQualityDataset(subset_size=subset_size, cache_ssim=True)
    
    dataloader = DataLoader(dataset, num_workers=0, batch_size=batch_size, shuffle=True, pin_memory=True)
    logger = ImageLogger(batch_frequency=logger_freq)

    # 模型保存回调
    checkpoint_callback = ModelCheckpoint(
        dirpath=save_dir,
        filename='adaptive-quality-{epoch:02d}',
        save_top_k=-1,
        every_n_epochs=1,
        save_on_train_epoch_end=True
    )
    
    # 自定义训练步骤以包含SSIM损失
    original_training_step = model.training_step
    
    def custom_training_step(batch, batch_idx):
        """
        自定义训练步骤，添加SSIM指导的Quality Decay Factor损失
        
        关键改进：
        - apply_model中已经自动预测rho并参与梯度计算
        - 这里从model.last_predicted_rho获取预测值
        - rho预测器的梯度来自两个源：
          1. 扩散损失（通过control_scales影响control）
          2. SSIM监督损失（直接监督）
        """
        # 调用shared_step获取loss和loss_dict
        # shared_step会调用apply_model，此时rho已经被预测并保存在model.last_predicted_rho
        diffusion_loss, loss_dict = model.shared_step(batch)
        
        # 提取目标rho值
        target_rho = batch['target_rho']  # [B, 1]
        # DataLoader已经将numpy转为tensor，直接使用
        if isinstance(target_rho, np.ndarray):
            target_rho_tensor = torch.from_numpy(target_rho).float().to(model.device)
        else:
            target_rho_tensor = target_rho.float().to(model.device)
        
        # 获取在apply_model中预测的rho值（已经参与了扩散损失的梯度计算）
        predicted_rho = model.last_predicted_rho  # [B, 1], requires_grad=True
        
        if predicted_rho is not None:
            # 计算SSIM指导的rho监督损失（MSE损失）
            # 这个损失提供额外的监督信号，帮助rho预测器学习正确的映射
            rho_loss = F.mse_loss(predicted_rho, target_rho_tensor)
            
            # 总损失 = 扩散损失 + SSIM监督损失
            # 注意：扩散损失已经包含了rho对control的影响
            total_loss = diffusion_loss + ssim_loss_weight * rho_loss
            
            # 记录损失到日志
            model.log("diffusion_loss", diffusion_loss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            model.log("rho_loss", rho_loss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            model.log("predicted_rho_mean", predicted_rho.mean(), prog_bar=True, logger=True, on_step=True, on_epoch=True)
            model.log("target_rho_mean", target_rho_tensor.mean(), prog_bar=False, logger=True, on_step=True, on_epoch=True)
        else:
            # 如果没有预测rho（不应该发生），只使用扩散损失
            print("警告: model.last_predicted_rho为None，SSIM监督未生效")
            total_loss = diffusion_loss
            rho_loss = torch.tensor(0.0, device=model.device)
            model.log("rho_loss", rho_loss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        
        # 记录原始的loss_dict（包含扩散模型的各种损失）
        model.log_dict(loss_dict, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        
        # 记录global_step
        model.log("global_step", model.global_step, prog_bar=True, logger=True, on_step=True, on_epoch=False)
        
        # 如果使用scheduler，记录学习率
        if model.use_scheduler:
            lr = model.optimizers().param_groups[0]['lr']
            model.log('lr_abs', lr, prog_bar=True, logger=True, on_step=True, on_epoch=False)
        
        return total_loss
    
    # 替换训练步骤
    model.training_step = custom_training_step
    
    # 在每个训练步骤前更新control_scales
    original_on_train_batch_start = getattr(model, 'on_train_batch_start', None)
    
    def custom_on_train_batch_start(batch, batch_idx):
        """
        保留原始的batch开始逻辑
        
        注意：不再需要手动设置control_scales
        因为在训练模式下，apply_model会自动：
        1. 预测rho值
        2. 动态计算control_scales（tensor运算）
        3. 应用到control上（保持梯度）
        
        这样rho预测器的梯度可以通过control_scales传播到扩散损失
        """
        if original_on_train_batch_start is not None:
            original_on_train_batch_start(batch, batch_idx)
        
        # 训练时不需要手动设置control_scales
        # apply_model会自动处理
        pass
    
    model.on_train_batch_start = custom_on_train_batch_start

    # 训练器设置
    trainer = pl.Trainer(
        accelerator='gpu',
        devices=1,
        precision=16,
        callbacks=[logger, checkpoint_callback],
        max_epochs=12,
        gradient_clip_val=1.0,
        accumulate_grad_batches=2
    )

    # 训练
    print(f"\n{'='*60}")
    print(f"开始训练自适应Quality Decay Factor ControlNet模型")
    print(f"{'='*60}")
    print(f"数据集大小: {len(dataset)}")
    print(f"批次大小: {batch_size}")
    print(f"等效批次大小: {batch_size * 2}")
    print(f"学习率: {learning_rate}")
    print(f"SSIM损失权重: {ssim_loss_weight}")
    print(f"最大epoch数: 12")
    print(f"{'='*60}\n")
    
    trainer.fit(model, dataloader)

    # 保存最终模型
    final_model_path = f'{save_dir}/adaptive_quality_model.pth'
    torch.save(model.state_dict(), final_model_path)
    print(f'\n✅ 训练完成！最终模型权重已保存至: {final_model_path}')
    
    # 保存训练配置
    config_info = {
        'model_type': 'Adaptive Quality Decay Factor ControlNet',
        'dataset_size': len(dataset),
        'batch_size': batch_size,
        'effective_batch_size': batch_size * 2,
        'learning_rate': learning_rate,
        'ssim_loss_weight': ssim_loss_weight,
        'epochs': 12,
        'description': '使用SSIM指导训练的自适应Quality Decay Factor模型',
        'features': [
            '自动预测Quality Decay Factor (ρ)',
            '基于source和target的SSIM值作为训练目标',
            'ρ值范围: [0.7, 0.9]',
            '轻量级CNN预测器',
            '端到端训练'
        ],
        'quality_predictor': {
            'architecture': 'Lightweight CNN',
            'input': 'Sketch image [B, 3, H, W]',
            'output': 'Quality Decay Factor ρ ∈ [0.7, 0.9]',
            'parameters': '~100K'
        }
    }
    
    import json
    with open(f'{save_dir}/training_config.json', 'w', encoding='utf-8') as f:
        json.dump(config_info, f, ensure_ascii=False, indent=2)
    
    print(f'训练配置已保存至: {save_dir}/training_config.json')
    print(f'\n🎉 自适应Quality Decay Factor训练完成！')
    print(f'✅ 模型现在可以自动预测最优的ρ值')
    print(f'✅ 不再需要硬编码ρ=0.8')
    print(f'✅ 根据草图质量自适应调整层级控制强度')
