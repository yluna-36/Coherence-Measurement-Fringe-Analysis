# -*- coding: utf-8 -*-
"""
TIF到CSV转换器
功能：从TIF图像中提取强度剖面并保存为CSV格式，供双缝干涉分析使用
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tifffile import imread
from scipy.ndimage import rotate
import os

plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def extract_intensity_profile(image_path, roi=None, pixel_size=6.5e-6, save_csv=True, show_plots=True, centerline_width=5):
    """
    从TIF图像中提取强度剖面
    
    参数:
    image_path: TIF文件路径
    roi: 感兴趣区域 (r0, r1, c0, c1)，None表示使用整个图像
    pixel_size: 像素尺寸 (m)
    save_csv: 是否保存CSV文件
    show_plots: 是否显示图像
    centerline_width: 展示与计算的中心线加粗像素宽度（奇数更佳）
    
    返回:
    pixels: 像素位置数组
    norm_intensity: 归一化强度数组
    csv_filename: 保存的CSV文件名
    """
    
    print(f"正在处理TIF文件: {image_path}")
    
    # 读取图像
    image = imread(image_path)
    if image.ndim > 2:
        image = image[0]
        print(f"多帧图像，使用第一帧")
    
    # ROI裁剪
    if roi is not None:
        r0, r1, c0, c1 = roi
        image = image[r0:r1, c0:c1]
        print(f"ROI裁剪: {roi}")
    
    H, W = image.shape
    print(f"图像尺寸: {H} x {W}")
    
    if show_plots:
        # 显示原始图像
        plt.figure(figsize=(8, 6))
        plt.imshow(image, cmap='gray')
        plt.title('原始TIF图像')
        plt.colorbar()
        plt.show()
    
    # 跳过自动旋转矫正（图像比较特殊）
    print("跳过自动旋转矫正...")
    
    # 直接提取竖直中心线（不旋转）
    center_x = np.argmax(image, axis=1)  # 每一行最大值的横坐标
    centerline_image = np.zeros_like(image)
    half_w = max(0, int(centerline_width // 2))
    
    # 将原本的1像素中心线加粗为给定宽度，提升可见性
    for y, x in enumerate(center_x):
        if 0 <= x < W:
            x0 = max(0, x - half_w)
            x1 = min(W, x + half_w + 1)
            # 用该行峰值的强度填充一个小条带，形成更粗的可视中心线
            peak_val = image[y, x]
            centerline_image[y, x0:x1] = peak_val
    
    if show_plots:
        # 显示处理过程
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].imshow(image, cmap='gray')
        axes[0].set_title('原始图像')
        axes[0].axis('off')
        
        # 自适应对比度：只要有非零像素，按分位数拉伸显示范围
        nonzero = centerline_image[centerline_image > 0]
        if nonzero.size > 0:
            vmin, vmax = np.percentile(nonzero, [5, 99.5])
            axes[1].imshow(centerline_image, cmap='gray', vmin=vmin, vmax=vmax)
        else:
            axes[1].imshow(centerline_image, cmap='gray')
        axes[1].set_title(f'中心线提取（加粗: {max(1, 2*half_w+1)} 像素）')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    # 提取强度剖面
    print("提取强度剖面...")
    intensity_profile = np.sum(centerline_image, axis=1)  # 沿Y方向求和
    
    # 创建像素位置数组
    pixels = np.arange(len(intensity_profile))
    
    # 归一化强度
    norm_intensity = intensity_profile / np.linalg.norm(intensity_profile)
    
    if show_plots:
        # 显示强度剖面
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 1, 1)
        plt.plot(pixels, intensity_profile, 'b-', linewidth=1, alpha=0.7)
        plt.xlabel('像素位置')
        plt.ylabel('原始强度')
        plt.title('原始强度剖面')
        plt.grid(True)
        
        plt.subplot(2, 1, 2)
        plt.plot(pixels, norm_intensity, 'r-', linewidth=2)
        plt.xlabel('像素位置')
        plt.ylabel('归一化强度')
        plt.title('归一化强度剖面')
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    # 保存为CSV文件
    csv_filename = None
    if save_csv:
        # 创建DataFrame
        df = pd.DataFrame({
            'Distance_(_)': pixels,
            'Gray_Value': norm_intensity * 1000  # 放大以便观察
        })
        
        # 生成CSV文件名
        base_name = os.path.splitext(image_path)[0]
        csv_filename = f"{base_name}_profile.csv"
        
        # 保存文件
        df.to_csv(csv_filename, index=False)
        print(f"强度剖面已保存到: {csv_filename}")
        
        # 显示CSV文件的前几行
        print("\nCSV文件内容预览:")
        print(df.head())
        print(f"数据点数量: {len(df)}")
    
    return pixels, norm_intensity, csv_filename

def batch_process_tif_files(folder_path, roi=None, pixel_size=6.5e-6):
    """
    批量处理文件夹中的TIF文件
    
    参数:
    folder_path: 包含TIF文件的文件夹路径
    roi: 感兴趣区域
    pixel_size: 像素尺寸
    """
    
    print(f"批量处理文件夹: {folder_path}")
    
    # 查找所有TIF文件
    tif_files = []
    for file in os.listdir(folder_path):
        if file.lower().endswith('.tif') or file.lower().endswith('.tiff'):
            tif_files.append(os.path.join(folder_path, file))
    
    print(f"找到 {len(tif_files)} 个TIF文件")
    
    results = []
    for i, tif_file in enumerate(tif_files):
        print(f"\n处理文件 {i+1}/{len(tif_files)}: {os.path.basename(tif_file)}")
        
        try:
            pixels, norm_intensity, csv_filename = extract_intensity_profile(
                tif_file, roi, pixel_size, save_csv=True, show_plots=False
            )
            
            results.append({
                'tif_file': tif_file,
                'csv_file': csv_filename,
                'data_points': len(pixels)
            })
            
        except Exception as e:
            print(f"处理文件 {tif_file} 时出错: {e}")
    
    print(f"\n批量处理完成，成功处理 {len(results)} 个文件")
    return results

def main():
    """主程序"""
    
    # 设置参数
    # 获取当前脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, "75um_-500_1.5s_0degree.ome.tiff")  # 您的TIF文件路径
    roi = None  # 使用整个图像，您可以根据需要调整ROI
    pixel_size = 6.5e-6  # 像素尺寸 (m)
    
    print("=== TIF到CSV转换器 ===")
    print(f"图像文件: {image_path}")
    print(f"ROI设置: {roi}")
    print(f"像素尺寸: {pixel_size*1e6:.2f} μm")
    
    # 处理单个文件
    try:
        pixels, norm_intensity, csv_filename = extract_intensity_profile(
            image_path, roi, pixel_size, save_csv=True, show_plots=True
        )
        
        print(f"\n=== 处理完成 ===")
        print(f"提取的数据点数量: {len(pixels)}")
        print(f"CSV文件: {csv_filename}")
        print(f"强度范围: {np.min(norm_intensity):.4f} - {np.max(norm_intensity):.4f}")
        
        # 显示统计信息
        print(f"\n=== 统计信息 ===")
        print(f"平均强度: {np.mean(norm_intensity):.4f}")
        print(f"标准差: {np.std(norm_intensity):.4f}")
        print(f"峰值位置: {np.argmax(norm_intensity)}")
        
    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        print("请检查文件路径和参数设置")

if __name__ == "__main__":
    main()