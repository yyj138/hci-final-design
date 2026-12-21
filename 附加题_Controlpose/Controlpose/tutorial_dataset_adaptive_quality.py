import json
import cv2
import numpy as np
import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from skimage.metrics import structural_similarity as ssim


class AdaptiveQualityDataset(Dataset):
    """
    支持自适应Quality Decay Factor的数据集
    计算source和target之间的SSIM作为质量指标
    """
    def __init__(self, subset_size=None, cache_ssim=True):
        self.data = []
        self.ssim_cache = {}  # 缓存SSIM计算结果
        self.cache_ssim = cache_ssim
        
        # 使用智能清理后的描述文件
        json_path = './training/sketch/smart_descriptions_simple_wb.json'
        
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"找不到数据文件: {json_path}")
            
        with open(json_path, 'rt', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        self.data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"警告: 无法解析JSON行: {line[:30]}... 错误: {e}")
        
        # 如果指定了子集大小，则只使用前N个样本
        if subset_size is not None and subset_size < len(self.data):
            self.data = self.data[:subset_size]
            print(f"使用数据集子集: {len(self.data)} 条数据")
        else:
            print(f"已加载完整数据集: {len(self.data)} 条训练数据")
        
        # 预计算SSIM值（可选，加速训练）
        if self.cache_ssim:
            print("预计算SSIM值...")
            self._precompute_ssim()

    def _compute_ssim_gpu_batch(self, images1, images2, device='cuda'):
        """
        GPU加速的批量SSIM计算
        
        Args:
            images1: [B, H, W] numpy arrays
            images2: [B, H, W] numpy arrays
            device: 'cuda' or 'cpu'
        
        Returns:
            ssim_values: [B] numpy array
        """
        # 转换为tensor并移到GPU
        img1_tensor = torch.from_numpy(np.stack(images1)).float().unsqueeze(1).to(device) / 255.0  # [B, 1, H, W]
        img2_tensor = torch.from_numpy(np.stack(images2)).float().unsqueeze(1).to(device) / 255.0  # [B, 1, H, W]
        
        # 使用pytorch_msssim或简化的SSIM计算
        # 这里使用简化版本（基于均值和方差）
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        # 计算均值
        mu1 = F.avg_pool2d(img1_tensor, 11, 1, 5)
        mu2 = F.avg_pool2d(img2_tensor, 11, 1, 5)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        # 计算方差和协方差
        sigma1_sq = F.avg_pool2d(img1_tensor * img1_tensor, 11, 1, 5) - mu1_sq
        sigma2_sq = F.avg_pool2d(img2_tensor * img2_tensor, 11, 1, 5) - mu2_sq
        sigma12 = F.avg_pool2d(img1_tensor * img2_tensor, 11, 1, 5) - mu1_mu2
        
        # SSIM公式
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        # 返回平均SSIM值
        ssim_values = ssim_map.mean(dim=[1, 2, 3]).cpu().numpy()
        
        return ssim_values
    
    def _precompute_ssim(self):
        """预计算所有样本的SSIM值（GPU加速）"""
        base_path = './training/sketch/'
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        batch_size = 128  # GPU批处理大小
        
        print(f"使用设备: {device}")
        
        # 批量处理
        batch_sources = []
        batch_targets = []
        batch_indices = []
        
        for idx, item in enumerate(self.data):
            if idx % 1000 == 0:
                print(f"  处理进度: {idx}/{len(self.data)}")
            
            source_filename = item['source']
            target_filename = item['target']
            
            # 读取图像
            source_path = os.path.join(base_path, source_filename)
            target_path = os.path.join(base_path, target_filename)
            
            if not os.path.exists(source_path) or not os.path.exists(target_path):
                self.ssim_cache[idx] = 0.8
                continue
            
            source = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)
            target = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE)
            
            if source is None or target is None:
                self.ssim_cache[idx] = 0.8
                continue
            
            # 确保尺寸一致
            if source.shape != target.shape:
                target = cv2.resize(target, (source.shape[1], source.shape[0]))
            
            batch_sources.append(source)
            batch_targets.append(target)
            batch_indices.append(idx)
            
            # 当批次满了或者是最后一个样本时，进行GPU计算
            if len(batch_sources) == batch_size or idx == len(self.data) - 1:
                if device == 'cuda' and len(batch_sources) > 0:
                    try:
                        ssim_values = self._compute_ssim_gpu_batch(batch_sources, batch_targets, device)
                        for i, batch_idx in enumerate(batch_indices):
                            self.ssim_cache[batch_idx] = float(ssim_values[i])
                    except Exception as e:
                        # GPU失败，回退到CPU
                        print(f"GPU计算失败，使用CPU: {e}")
                        for i, batch_idx in enumerate(batch_indices):
                            try:
                                ssim_value = ssim(batch_sources[i], batch_targets[i], data_range=255)
                                self.ssim_cache[batch_idx] = float(ssim_value)
                            except:
                                self.ssim_cache[batch_idx] = 0.8
                else:
                    # CPU计算
                    for i, batch_idx in enumerate(batch_indices):
                        try:
                            ssim_value = ssim(batch_sources[i], batch_targets[i], data_range=255)
                            self.ssim_cache[batch_idx] = float(ssim_value)
                        except:
                            self.ssim_cache[batch_idx] = 0.8
                
                # 清空批次
                batch_sources = []
                batch_targets = []
                batch_indices = []
        
        print(f"SSIM预计算完成，缓存了 {len(self.ssim_cache)} 个值")
        
        # 打印统计信息
        if self.ssim_cache:
            ssim_values = list(self.ssim_cache.values())
            print(f"SSIM统计: 均值={np.mean(ssim_values):.4f}, "
                  f"标准差={np.std(ssim_values):.4f}, "
                  f"最小值={np.min(ssim_values):.4f}, "
                  f"最大值={np.max(ssim_values):.4f}")

    def compute_ssim(self, source_img, target_img):
        """
        计算两张图像的SSIM
        
        Args:
            source_img: 源图像 (numpy array)
            target_img: 目标图像 (numpy array)
        
        Returns:
            ssim_value: SSIM值，范围[0, 1]
        """
        # 转换为灰度图
        if len(source_img.shape) == 3:
            source_gray = cv2.cvtColor(source_img, cv2.COLOR_RGB2GRAY)
        else:
            source_gray = source_img
        
        if len(target_img.shape) == 3:
            target_gray = cv2.cvtColor(target_img, cv2.COLOR_RGB2GRAY)
        else:
            target_gray = target_img
        
        # 确保尺寸一致
        if source_gray.shape != target_gray.shape:
            target_gray = cv2.resize(target_gray, (source_gray.shape[1], source_gray.shape[0]))
        
        # 计算SSIM
        try:
            ssim_value = ssim(source_gray, target_gray, data_range=255)
        except Exception as e:
            print(f"警告: SSIM计算失败: {e}")
            ssim_value = 0.8  # 默认值
        
        return float(ssim_value)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        source_filename = item['source']
        target_filename = item['target']
        prompt = item['prompt']
        
        # 添加固定后缀
        fixed_suffix = ", human figure, high quality sketch,"
        prompt = prompt + fixed_suffix
        
        base_path = './training/sketch/'
        
        # 读取草图输入（source）和目标高质量轮廓图（target）
        source = cv2.imread(os.path.join(base_path, source_filename))
        target = cv2.imread(os.path.join(base_path, target_filename))
        
        if source is None:
            print(f"警告: 无法读取图像 {os.path.join(base_path, source_filename)}")
            source = np.zeros((512, 512, 3), dtype=np.uint8)
        
        if target is None:
            print(f"警告: 无法读取图像 {os.path.join(base_path, target_filename)}")
            target = source.copy() if source is not None else np.zeros((512, 512, 3), dtype=np.uint8)

        # 转换为RGB
        source_rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        target_rgb = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
        
        # 获取或计算SSIM
        if self.cache_ssim and idx in self.ssim_cache:
            ssim_value = self.ssim_cache[idx]
        else:
            ssim_value = self.compute_ssim(source, target)
        
        # 将SSIM映射到Quality Decay Factor范围[0.7, 0.9]
        # SSIM越高，说明source和target越相似，需要的修正越少，rho应该越大
        # 这里使用线性映射: rho = 0.7 + (ssim - 0.5) * 0.4 / 0.5
        # 当ssim=0.5时，rho=0.7; 当ssim=1.0时，rho=0.9
        target_rho = np.clip(0.7 + (ssim_value - 0.5) * 0.4, 0.7, 0.9)

        # 标准化
        source_normalized = source_rgb.astype(np.float32) / 255.0  # [0, 1]
        target_normalized = (target_rgb.astype(np.float32) / 127.5) - 1.0  # [-1, 1]

        return dict(
            jpg=target_normalized,
            txt=prompt,
            hint=source_normalized,
            ssim=np.array([ssim_value], dtype=np.float32),  # SSIM值
            target_rho=np.array([target_rho], dtype=np.float32)  # 目标rho值
        )


# 测试数据集
if __name__ == "__main__":
    print("测试AdaptiveQualityDataset数据集...")
    
    try:
        # 创建数据集实例（不缓存SSIM以快速测试）
        dataset = AdaptiveQualityDataset(subset_size=10, cache_ssim=False)
        
        print(f"\n数据集大小: {len(dataset)}")
        
        # 测试前几个样本
        for i in range(min(5, len(dataset))):
            sample = dataset[i]
            print(f"\n样本 {i+1}:")
            print(f"  提示词: {sample['txt'][:50]}...")
            print(f"  输入图像形状: {sample['hint'].shape}")
            print(f"  目标图像形状: {sample['jpg'].shape}")
            print(f"  SSIM值: {sample['ssim'][0]:.4f}")
            print(f"  目标rho值: {sample['target_rho'][0]:.4f}")
            
        print("\n✅ 自适应质量数据集测试完成！")
            
    except Exception as e:
        import traceback
        print(f"测试失败: {e}")
        traceback.print_exc()
