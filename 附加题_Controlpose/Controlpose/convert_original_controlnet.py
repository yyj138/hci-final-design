"""
这个脚本用于转换官方ControlNet权重为适合当前代码使用的格式
使用方法: 
d:/Downloads/Stable_difussion/sd-webui-aki-v4.9.1/python/python.exe convert_original_controlnet.py
"""

import torch
import os
from collections import OrderedDict
from cldm.model import create_model, load_state_dict

def convert_controlnet_weights(input_path, output_path):
    print(f"正在加载原始ControlNet权重: {input_path}")
    # 加载原始权重
    original_state_dict = load_state_dict(input_path, location='cpu')
    
    # 创建目标模型
    model = create_model('./models/cldm_v15.yaml').cpu()
    
    # 获取目标模型的状态字典
    target_state_dict = model.state_dict()
    
    # 创建一个新的状态字典，只包含目标模型中存在的键
    compatible_state_dict = OrderedDict()
    missing_keys = []
    unexpected_keys = []
    
    for key in target_state_dict.keys():
        if key in original_state_dict:
            # 确保形状匹配
            if original_state_dict[key].shape == target_state_dict[key].shape:
                compatible_state_dict[key] = original_state_dict[key]
            else:
                print(f"形状不匹配的键: {key}")
                print(f"  原始形状: {original_state_dict[key].shape}")
                print(f"  目标形状: {target_state_dict[key].shape}")
                missing_keys.append(key)
        else:
            missing_keys.append(key)
    
    for key in original_state_dict.keys():
        if key not in target_state_dict:
            unexpected_keys.append(key)
    
    # 显示统计信息
    print(f"共有 {len(missing_keys)} 个缺失键，{len(unexpected_keys)} 个多余键")
    print(f"转换后的权重将包含 {len(compatible_state_dict)} 个键")
    
    # 保存转换后的权重
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(compatible_state_dict, output_path)
    print(f"转换后的权重已保存到: {output_path}")
    
    return compatible_state_dict

if __name__ == "__main__":
    input_path = "./models/control_sd15_scribble.pth"
    output_path = "./models/control_sd15_scribble_compatible.pth"
    
    # 转换权重
    converted_weights = convert_controlnet_weights(input_path, output_path)
    
    # 验证转换后的权重是否可以加载
    model = create_model('./models/cldm_v15.yaml').cpu()
    try:
        model.load_state_dict(converted_weights, strict=False)
        print("验证成功: 转换后的权重可以加载到当前模型中")
    except Exception as e:
        print(f"验证失败: {e}") 