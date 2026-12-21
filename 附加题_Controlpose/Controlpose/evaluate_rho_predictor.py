"""
评估和可视化ρ预测器的性能
在训练集随机抽样，对比实际SSIM值和预测的ρ值
"""
import torch
import torch.nn as nn
import cv2
import numpy as np
import os
import json
import random
import matplotlib.pyplot as plt
import matplotlib
from skimage.metrics import structural_similarity as ssim
from train_rho_predictor_standalone import QualityDecayPredictor

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


class RhoEvaluator:
    """ρ预测器评估器"""
    
    def __init__(self, checkpoint_path, device='cuda'):
        self.device = device
        self.model = QualityDecayPredictor().to(device)
        
        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✅ 加载模型: {checkpoint_path}")
        print(f"   验证Loss: {checkpoint.get('val_loss', 'N/A'):.6f}")
        print(f"   验证MAE: {checkpoint.get('val_mae', 'N/A'):.6f}\n")
    
    @torch.no_grad()
    def predict(self, image):
        """预测单张图像的ρ值"""
        # 预处理
        image = cv2.resize(image, (512, 512))
        image = image.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)
        
        # 预测
        rho = self.model(image_tensor)
        return rho.item()
    
    def compute_ssim(self, source_img, target_img):
        """计算两张图像的SSIM"""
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
            ssim_value = 0.8
        
        return float(ssim_value)
    
    def ssim_to_target_rho(self, ssim_value):
        """将SSIM值映射为目标ρ值"""
        return np.clip(0.7 + (ssim_value - 0.5) * 0.4, 0.7, 0.9)
    
    def evaluate_samples(self, json_path, base_path, num_samples=16, output_path='./rho_evaluation.png'):
        """
        随机抽样评估
        
        Args:
            json_path: 数据集JSON路径
            base_path: 图像基础路径
            num_samples: 抽样数量
            output_path: 输出图像路径
        """
        # 读取数据集
        print(f"读取数据集: {json_path}")
        data_list = []
        with open(json_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data_list.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        
        print(f"数据集大小: {len(data_list)}")
        
        # 随机抽样
        sampled_data = random.sample(data_list, min(num_samples, len(data_list)))
        print(f"随机抽样: {len(sampled_data)} 个样本\n")
        
        # 评估每个样本
        results = []
        for idx, item in enumerate(sampled_data):
            source_path = os.path.join(base_path, item['source'])
            target_path = os.path.join(base_path, item['target'])
            
            # 检查文件是否存在
            if not os.path.exists(source_path) or not os.path.exists(target_path):
                print(f"跳过 {idx+1}: 文件不存在")
                continue
            
            # 读取图像
            source = cv2.imread(source_path)
            target = cv2.imread(target_path)
            
            if source is None or target is None:
                print(f"跳过 {idx+1}: 无法读取图像")
                continue
            
            # 转换为RGB
            source_rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
            target_rgb = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
            
            # 计算SSIM
            ssim_value = self.compute_ssim(source, target)
            
            # 计算目标ρ值
            target_rho = self.ssim_to_target_rho(ssim_value)
            
            # 预测ρ值
            pred_rho = self.predict(source_rgb)
            
            # 计算误差
            error = abs(pred_rho - target_rho)
            
            results.append({
                'source': source_rgb,
                'target': target_rgb,
                'ssim': ssim_value,
                'target_rho': target_rho,
                'pred_rho': pred_rho,
                'error': error,
                'filename': os.path.basename(item['source'])
            })
            
            print(f"样本 {idx+1}: SSIM={ssim_value:.4f}, "
                  f"目标ρ={target_rho:.4f}, 预测ρ={pred_rho:.4f}, "
                  f"误差={error:.4f}")
        
        # 统计信息
        if results:
            errors = [r['error'] for r in results]
            ssim_values = [r['ssim'] for r in results]
            target_rhos = [r['target_rho'] for r in results]
            pred_rhos = [r['pred_rho'] for r in results]
            
            print(f"\n{'='*60}")
            print(f"评估统计")
            print(f"{'='*60}")
            print(f"样本数量: {len(results)}")
            print(f"SSIM范围: [{min(ssim_values):.4f}, {max(ssim_values):.4f}]")
            print(f"目标ρ范围: [{min(target_rhos):.4f}, {max(target_rhos):.4f}]")
            print(f"预测ρ范围: [{min(pred_rhos):.4f}, {max(pred_rhos):.4f}]")
            print(f"平均误差(MAE): {np.mean(errors):.4f}")
            print(f"标准差: {np.std(errors):.4f}")
            print(f"最大误差: {max(errors):.4f}")
            print(f"最小误差: {min(errors):.4f}")
            print(f"{'='*60}\n")
        
        # 可视化
        self.visualize_results(results, output_path)
        
        return results
    
    def visualize_results(self, results, output_path):
        """
        可视化评估结果
        
        每行显示一组：source图 | target图 | 信息文本
        """
        if not results:
            print("没有结果可视化")
            return
        
        num_samples = len(results)
        
        # 计算网格大小（每行3列：source, target, info）
        fig = plt.figure(figsize=(18, 4 * num_samples))
        
        for idx, result in enumerate(results):
            row = idx
            
            # Source图像
            ax1 = plt.subplot(num_samples, 3, row * 3 + 1)
            ax1.imshow(result['source'])
            ax1.set_title(f"Source\n{result['filename']}", fontsize=10)
            ax1.axis('off')
            
            # Target图像
            ax2 = plt.subplot(num_samples, 3, row * 3 + 2)
            ax2.imshow(result['target'])
            ax2.set_title(f"Target (Refined)", fontsize=10)
            ax2.axis('off')
            
            # 信息文本
            ax3 = plt.subplot(num_samples, 3, row * 3 + 3)
            ax3.axis('off')
            
            # 构建信息文本
            info_text = (
                f"SSIM: {result['ssim']:.4f}\n\n"
                f"目标 ρ: {result['target_rho']:.4f}\n"
                f"预测 ρ: {result['pred_rho']:.4f}\n\n"
                f"误差: {result['error']:.4f}\n\n"
            )
            
            # 根据误差设置颜色
            if result['error'] < 0.01:
                color = 'green'
                quality = '✅ 优秀'
            elif result['error'] < 0.02:
                color = 'blue'
                quality = '✓ 良好'
            elif result['error'] < 0.03:
                color = 'orange'
                quality = '⚠ 一般'
            else:
                color = 'red'
                quality = '❌ 较差'
            
            info_text += f"评价: {quality}"
            
            ax3.text(0.1, 0.5, info_text, 
                    fontsize=12, 
                    verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3),
                    color=color,
                    weight='bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ 可视化结果已保存至: {output_path}")
        
        # 也保存一个散点图
        self.plot_scatter(results, output_path.replace('.png', '_scatter.png'))
    
    def plot_scatter(self, results, output_path):
        """绘制预测值vs目标值的散点图"""
        target_rhos = [r['target_rho'] for r in results]
        pred_rhos = [r['pred_rho'] for r in results]
        errors = [r['error'] for r in results]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 散点图1: 预测值 vs 目标值
        ax1.scatter(target_rhos, pred_rhos, c=errors, cmap='RdYlGn_r', 
                   s=100, alpha=0.6, edgecolors='black')
        ax1.plot([0.7, 0.9], [0.7, 0.9], 'r--', label='理想预测线')
        ax1.set_xlabel('目标 ρ 值', fontsize=12)
        ax1.set_ylabel('预测 ρ 值', fontsize=12)
        ax1.set_title('预测值 vs 目标值', fontsize=14, weight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0.68, 0.92)
        ax1.set_ylim(0.68, 0.92)
        
        # 添加颜色条
        sm = plt.cm.ScalarMappable(cmap='RdYlGn_r', 
                                   norm=plt.Normalize(vmin=min(errors), vmax=max(errors)))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax1)
        cbar.set_label('预测误差', fontsize=10)
        
        # 散点图2: SSIM vs 预测误差
        ssim_values = [r['ssim'] for r in results]
        ax2.scatter(ssim_values, errors, c=errors, cmap='RdYlGn_r',
                   s=100, alpha=0.6, edgecolors='black')
        ax2.set_xlabel('SSIM 值', fontsize=12)
        ax2.set_ylabel('预测误差 |ρ_pred - ρ_target|', fontsize=12)
        ax2.set_title('SSIM vs 预测误差', fontsize=14, weight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0.01, color='g', linestyle='--', label='优秀阈值 (0.01)')
        ax2.axhline(y=0.02, color='orange', linestyle='--', label='良好阈值 (0.02)')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ 散点图已保存至: {output_path}")


def main():
    """主函数"""
    print("="*60)
    print("ρ预测器评估与可视化")
    print("="*60 + "\n")
    
    # 配置
    config = {
        'checkpoint_path': './checkpoints/rho_predictor/best_rho_predictor.pth',
        'json_path': './training/sketch/smart_descriptions_simple_wb.json',
        'base_path': './training/sketch/',
        'num_samples': 32,  # 抽样数量
        'output_path': './evaluation_results/rho_evaluation.png',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    # 创建输出目录
    os.makedirs(os.path.dirname(config['output_path']), exist_ok=True)
    
    # 创建评估器
    evaluator = RhoEvaluator(
        checkpoint_path=config['checkpoint_path'],
        device=config['device']
    )
    
    # 评估
    results = evaluator.evaluate_samples(
        json_path=config['json_path'],
        base_path=config['base_path'],
        num_samples=config['num_samples'],
        output_path=config['output_path']
    )
    
    # 保存详细结果
    if results:
        detailed_results = []
        for r in results:
            detailed_results.append({
                'filename': r['filename'],
                'ssim': float(r['ssim']),
                'target_rho': float(r['target_rho']),
                'pred_rho': float(r['pred_rho']),
                'error': float(r['error'])
            })
        
        json_output = config['output_path'].replace('.png', '_details.json')
        with open(json_output, 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, indent=2, ensure_ascii=False)
        print(f"✅ 详细结果已保存至: {json_output}")
    
    print(f"\n{'='*60}")
    print("评估完成！")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
