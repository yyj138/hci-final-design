"""
自适应Quality Decay Factor推理脚本
支持自动预测每张草图的最优ρ值
"""
from share import *
import config

import cv2
import einops
import numpy as np
import torch
import random
import os
import gc
import json
from tqdm import tqdm
from pytorch_lightning import seed_everything
from annotator.util import resize_image, HWC3
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler

# 默认模型路径
default_model_path = './checkpoints/adaptive_quality_controlnet/adaptive-quality-epoch=03.ckpt'

# 全局模型和采样器变量
global_model = None
global_ddim_sampler = None

def clear_gpu_memory():
    global global_model, global_ddim_sampler
    
    if global_model is not None:
        global_model.cpu()
        del global_model
        global_model = None
    
    if global_ddim_sampler is not None:
        del global_ddim_sampler
        global_ddim_sampler = None
    
    torch.cuda.empty_cache()
    gc.collect()
    
    if torch.cuda.is_available():
        print(f"显存使用: {torch.cuda.memory_allocated() / 1024**2:.1f}MB / {torch.cuda.get_device_properties(0).total_memory / 1024**2:.1f}MB")

def load_model(model_path):
    global global_model, global_ddim_sampler
    
    clear_gpu_memory()
    
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        return False
    
    try:
        print(f"开始加载模型: {model_path}")
        
        model = create_model('./models/cldm_v15.yaml').cpu()
        print("模型结构创建完成")
        
        state_dict = load_state_dict(model_path, location='cpu')
        print("权重加载完成")
        
        if "cond_stage_model.transformer.text_model.embeddings.position_ids" in state_dict:
            del state_dict["cond_stage_model.transformer.text_model.embeddings.position_ids"]
        
        model.load_state_dict(state_dict, strict=False)
        print("状态字典加载完成")
        
        del state_dict
        torch.cuda.empty_cache()
        gc.collect()
        
        model = model.cuda()
        print("模型转移到GPU")
        
        # 启用自适应质量控制（推理模式）
        model.use_adaptive_quality = True
        model.eval()  # 设置为评估模式
        
        ddim_sampler = DDIMSampler(model)
        
        global_model = model
        global_ddim_sampler = ddim_sampler
        
        if torch.cuda.is_available():
            print(f"模型加载后显存使用: {torch.cuda.memory_allocated() / 1024**2:.1f}MB")
        
        print(f"✅ 模型 '{os.path.basename(model_path)}' 加载成功!")
        print(f"✅ 自适应Quality Decay Factor已启用")
        return True
    except Exception as e:
        clear_gpu_memory()
        print(f"模型加载失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def process_single_image(input_image, prompt, model_path, a_prompt, n_prompt, num_samples, 
                        image_resolution, ddim_steps, guess_mode, strength, scale, seed, eta, 
                        coarse_level=True, disable_control_percent=50, invert_colors=False,
                        use_adaptive_rho=True):
    """
    处理单张图像，支持自适应Quality Decay Factor
    
    Args:
        use_adaptive_rho: 是否使用自适应预测的rho值（默认True）
    """
    global global_model, global_ddim_sampler
    
    # 检查是否需要切换模型
    if model_path != getattr(process_single_image, 'last_model_path', ''):
        print(f"切换模型: {model_path}")
        if not load_model(model_path):
            return None, f"模型加载失败: {model_path}"
        process_single_image.last_model_path = model_path
        print("模型切换完成")
        
        if global_model is None:
            return None, "模型加载失败"
    
    model = global_model
    ddim_sampler = global_ddim_sampler
    
    with torch.no_grad():
        img = resize_image(HWC3(input_image), image_resolution)
        H, W, C = img.shape

        detected_map = np.zeros_like(img, dtype=np.uint8)
        
        if invert_colors:
            detected_map[np.min(img, axis=2) > 127] = 255
        else:
            detected_map[np.min(img, axis=2) < 127] = 255

        control = torch.from_numpy(detected_map.copy()).float().cuda() / 255.0
        control = torch.stack([control for _ in range(num_samples)], dim=0)
        control = einops.rearrange(control, 'b h w c -> b c h w').clone()

        if seed == -1:
            seed = random.randint(0, 65535)
        seed_everything(seed)

        if config.save_memory:
            model.low_vram_shift(is_diffusing=False)

        cond = {"c_concat": [control], "c_crossattn": [model.get_learned_conditioning([prompt + ', ' + a_prompt] * num_samples)]}
        un_cond = {"c_concat": None if guess_mode else [control], "c_crossattn": [model.get_learned_conditioning([n_prompt] * num_samples)]}
        shape = (4, H // 8, W // 8)

        if config.save_memory:
            model.low_vram_shift(is_diffusing=True)

        # 保存原始control_scales
        original_control_scales = model.control_scales.copy() if hasattr(model, 'control_scales') else None
        
        # 使用自适应Quality Decay Factor
        if use_adaptive_rho and guess_mode:
            # 预测rho值
            predicted_rho = model.predict_quality_decay_factor(control)  # [B, 1]
            rho_value = predicted_rho.mean().item()
            
            # 保存预测的rho值到模型属性
            model.predicted_rho = rho_value
            
            # 计算自适应控制尺度
            control_scales, _ = model.compute_adaptive_control_scales(
                control, 
                strength=strength, 
                use_guess_mode=True
            )
            
            print(f"  🎯 自适应预测: ρ={rho_value:.4f}")
            print(f"  📊 控制尺度范围: [{min(control_scales):.4f}, {max(control_scales):.4f}]")
        else:
            # 使用固定的control_scales（原始方法）
            control_scales = [strength * (0.825 ** float(12 - i)) for i in range(13)] if guess_mode else ([strength] * 13)
            rho_value = 0.825
            print(f"  📌 使用固定ρ值: {rho_value}")
        
        model.control_scales = control_scales
        
        # 粗粒度控制
        if coarse_level:
            original_step = ddim_sampler.p_sample_ddim
            disable_step = int(ddim_steps * (100 - disable_control_percent) / 100)

            def modified_step(x, c, t, index, repeat_noise=False, use_original_steps=False, 
                            quantize_denoised=False, temperature=1., noise_dropout=0., 
                            score_corrector=None, corrector_kwargs=None, 
                            unconditional_guidance_scale=1., unconditional_conditioning=None,
                            dynamic_threshold=None):
                if index >= disable_step:
                    temp_scales = model.control_scales.copy() if hasattr(model, 'control_scales') else None
                    model.control_scales = [0.0] * 13

                    result = original_step(x, c, t, index, repeat_noise, use_original_steps,
                                        quantize_denoised, temperature, noise_dropout,
                                        score_corrector, corrector_kwargs,
                                        unconditional_guidance_scale, unconditional_conditioning,
                                        dynamic_threshold=dynamic_threshold)
                    
                    if temp_scales is not None:
                        model.control_scales = temp_scales
                    
                    return result
                else:
                    return original_step(x, c, t, index, repeat_noise, use_original_steps,
                                    quantize_denoised, temperature, noise_dropout,
                                    score_corrector, corrector_kwargs,
                                    unconditional_guidance_scale, unconditional_conditioning,
                                    dynamic_threshold=dynamic_threshold)
            
            ddim_sampler.p_sample_ddim = modified_step
        
        # 采样
        try:
            samples, intermediates = ddim_sampler.sample(ddim_steps, num_samples,
                                                        shape, cond, verbose=False, eta=eta,
                                                        unconditional_guidance_scale=scale,
                                                        unconditional_conditioning=un_cond)
        except Exception as e:
            print(f"采样过程发生错误: {str(e)}")
            return None, f"生成失败: {str(e)}"
        
        # 恢复
        if coarse_level:
            ddim_sampler.p_sample_ddim = original_step
        
        if original_control_scales is not None:
            model.control_scales = original_control_scales

        if config.save_memory:
            model.low_vram_shift(is_diffusing=False)

        x_samples = model.decode_first_stage(samples)
        x_samples = (einops.rearrange(x_samples, 'b c h w -> b h w c') * 127.5 + 127.5).cpu().numpy().clip(0, 255).astype(np.uint8)

        results = [x_samples[i] for i in range(num_samples)]
    
    return results, "成功", rho_value

def batch_process():
    # 配置参数
    config_params = {
        'model_path': "./checkpoints/adaptive_quality_controlnet/adaptive-quality-epoch=03.ckpt",
        'a_prompt': ', human figure, high quality sketch, white background, best quality, extremely detailed,',
        'n_prompt': 'longbody, lowres, bad anatomy, bad hands, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality',
        'num_samples': 1,
        'image_resolution': 512,
        'ddim_steps': 31,
        'guess_mode': True,
        'strength': 1.41,
        'scale': 7.0,
        'seed': 928159783,
        'eta': 0.0,
        'coarse_level': False,
        'disable_control_percent': 50,
        'invert_colors': False,
        'use_adaptive_rho': True  # 启用自适应rho预测
    }
    
    resume_from_file = None
    json_file_path = "D:/Downloads/code/ControlNet/training/sketch/display.json"
    output_dir = "D:/Downloads/code/ControlNet/output/adaptive-quality-sample"
    base_path = './training/sketch/'
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取JSON文件
    print(f"正在读取JSON文件: {json_file_path}")
    data_list = []
    
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        data_list.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"警告: 第{line_num}行JSON解析失败: {e}")
    except FileNotFoundError:
        print(f"错误: 找不到JSON文件 {json_file_path}")
        return
    
    print(f"成功读取 {len(data_list)} 条数据")
    
    # 初始加载模型
    if not load_model(config_params['model_path']):
        print("初始模型加载失败，退出")
        return
    
    # 批量处理
    success_count = 0
    failed_count = 0
    rho_values = []  # 记录所有预测的rho值
    
    print(f"\n{'='*60}")
    print(f"开始批量处理 - 自适应Quality Decay Factor模式")
    print(f"{'='*60}\n")
    
    for idx, item in enumerate(tqdm(data_list, desc="批量处理图像")):
        try:
            source_filename = item['source']
            prompt = item['prompt']
            
            image_path = os.path.join(base_path, source_filename)
            
            if not os.path.exists(image_path):
                print(f"警告: 图像文件不存在 {image_path}")
                failed_count += 1
                continue
            
            input_image = cv2.imread(image_path)
            if input_image is None:
                print(f"警告: 无法读取图像 {image_path}")
                failed_count += 1
                continue
            
            input_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
            
            # 处理图像
            results, status, rho_value = process_single_image(
                input_image=input_image,
                prompt=prompt,
                **config_params
            )
            
            if results is None:
                print(f"处理失败 {source_filename}: {status}")
                failed_count += 1
                continue
            
            # 记录rho值
            rho_values.append(rho_value)
            
            # 保存结果
            for sample_idx, result in enumerate(results):
                source_base_name = os.path.basename(source_filename)
                if len(results) > 1:
                    name, ext = os.path.splitext(source_base_name)
                    output_filename = f"{name}_sample_{sample_idx}{ext}"
                else:
                    output_filename = source_base_name
                
                output_path = os.path.join(output_dir, output_filename)
                result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
                cv2.imwrite(output_path, result_bgr)
            
            success_count += 1
            
            if (idx + 1) % 100 == 0:
                torch.cuda.empty_cache()
                gc.collect()
        
        except Exception as e:
            print(f"处理图像 {idx} 时发生错误: {e}")
            failed_count += 1
            continue
    
    # 统计信息
    print(f"\n{'='*60}")
    print(f"批量处理完成!")
    print(f"{'='*60}")
    print(f"成功处理: {success_count} 张图像")
    print(f"处理失败: {failed_count} 张图像")
    print(f"输出目录: {output_dir}")
    
    if rho_values:
        print(f"\n📊 Quality Decay Factor (ρ) 统计:")
        print(f"  均值: {np.mean(rho_values):.4f}")
        print(f"  标准差: {np.std(rho_values):.4f}")
        print(f"  最小值: {np.min(rho_values):.4f}")
        print(f"  最大值: {np.max(rho_values):.4f}")
        
        # 保存rho统计
        rho_stats = {
            'mean': float(np.mean(rho_values)),
            'std': float(np.std(rho_values)),
            'min': float(np.min(rho_values)),
            'max': float(np.max(rho_values)),
            'values': [float(v) for v in rho_values]
        }
        
        with open(os.path.join(output_dir, 'rho_statistics.json'), 'w') as f:
            json.dump(rho_stats, f, indent=2)
        
        print(f"  统计数据已保存至: {output_dir}/rho_statistics.json")
    
    print(f"{'='*60}\n")
    
    clear_gpu_memory()

if __name__ == "__main__":
    batch_process()
