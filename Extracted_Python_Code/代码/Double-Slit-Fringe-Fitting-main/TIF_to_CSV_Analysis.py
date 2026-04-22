# -*- coding: utf-8 -*-
"""
TIF文件处理与双缝干涉分析结合程序
功能：从TIF图像中提取强度剖面，然后进行相干性分析
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from tifffile import imread
from scipy.optimize import curve_fit
from scipy.ndimage import rotate
import os

plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

##################################################################################
# TIF文件处理部分 - 提取强度剖面
##################################################################################

def process_tif_image(image_path, roi=None, pixel_size=6.5e-6):
    """
    处理TIF图像，提取强度剖面
    
    参数:
    image_path: TIF文件路径
    roi: 感兴趣区域 (r0, r1, c0, c1)
    pixel_size: 像素尺寸 (m)
    
    返回:
    pixels: 像素位置数组
    norm_intensity: 归一化强度数组
    """
    
    print(f"正在处理TIF文件: {image_path}")
    
    # 读取图像
    image = imread(image_path)
    if image.ndim > 2:
        image = image[0]
    
    # ROI裁剪
    if roi is not None:
        r0, r1, c0, c1 = roi
        image = image[r0:r1, c0:c1]
        print(f"ROI裁剪: {roi}")
    
    H, W = image.shape
    print(f"图像尺寸: {H} x {W}")
    
    # 自动旋转矫正
    row_indices = np.arange(H)
    center_x = np.argmax(image, axis=1)  # 每一行最大值的横坐标
    fit = np.polyfit(row_indices, center_x, 1)  # 拟合直线 x = k*y + b
    k, b = fit
    angle = -np.degrees(np.arctan(k))  # 负号表示逆时针旋转
    print(f"自动旋转矫正角度: {angle:.2f} 度")
    
    rotated_image = rotate(image, angle, reshape=False, order=1)
    
    # 重新提取竖直中心线
    center_x_rot = np.argmax(rotated_image, axis=1)
    centerline_image = np.zeros_like(rotated_image)
    for y, x in zip(row_indices, center_x_rot):
        if 0 <= x < W:
            centerline_image[y, x] = rotated_image[y, x]
    
    # 显示旋转矫正结果
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(image, cmap='gray')
    plt.title('原始图像')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(rotated_image, cmap='gray')
    plt.title('旋转矫正后')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(centerline_image, cmap='gray')
    plt.title('中心线提取')
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    # 提取强度剖面
    intensity_profile = np.sum(centerline_image, axis=1)  # 沿Y方向求和
    
    # 创建像素位置数组
    pixels = np.arange(len(intensity_profile))
    
    # 归一化强度
    norm_intensity = intensity_profile / np.linalg.norm(intensity_profile)
    
    # 显示强度剖面
    plt.figure(figsize=(10, 6))
    plt.plot(pixels, norm_intensity, 'b-', linewidth=1)
    plt.xlabel('像素位置')
    plt.ylabel('归一化强度')
    plt.title('提取的强度剖面')
    plt.grid(True)
    plt.show()
    
    return pixels, norm_intensity

##################################################################################
# 双缝干涉分析部分（基于原CSV分析代码）
##################################################################################

def keV2m(keV):
    """Converts Photon Energy [keV] to wavelength [m]."""
    wl = 1./(keV*1000)*4.1356*(10**(-7))*2.9998
    return wl

def coh_inter_patt(x, ener, a, d, L, detec_pixel_size):
    """计算理想双缝干涉模式"""
    lam = keV2m(ener)
    sinq_part = ((np.sin((np.pi*x*a)/(lam*L))/((np.pi*x*a)/(lam*L)))**2)
    sinq_part = np.nan_to_num(sinq_part, nan=1)
    inter_pat = 1*(np.cos((np.pi*x*d)/(lam*L))**2)*sinq_part
    return inter_pat

def coh_inter_patt_sft(x, detec_pixel_size, sft, ener, a, d, L):
    """计算带偏移的干涉模式"""
    lam = keV2m(ener)
    sinq_part = ((np.sin((np.pi*(x+(sft*detec_pixel_size))*a)/(lam*L))/((np.pi*(x+(sft*detec_pixel_size))*a)/(lam*L)))**2)
    sinq_part = np.nan_to_num(sinq_part, nan=1)
    inter_pat = 1*(np.cos((np.pi*(x+(sft*detec_pixel_size))*d)/(lam*L))**2)*sinq_part
    return inter_pat

def Blurred_fringes(N, x, detec_pixel_size, ener, a, d, L):
    """计算模糊化条纹"""
    extension = N
    blur_patt = np.zeros_like(x)
    
    for i in np.arange(0, extension, 0.1):
        blur_patt += coh_inter_patt_sft(x, detec_pixel_size, i, ener, a, d, L)
        blur_patt += coh_inter_patt_sft(x, detec_pixel_size, -i, ener, a, d, L)
    
    blur_patt = blur_patt/np.linalg.norm(blur_patt)
    return blur_patt

def R_squared(N, norm_intensity, x, detec_pixel_size, ener, a, d, L):
    """计算拟合优度R²"""
    fit = Blurred_fringes(N, x, detec_pixel_size, ener, a, d, L)
    
    # 选择中心区域进行拟合
    center_start = len(norm_intensity) // 4
    center_end = 3 * len(norm_intensity) // 4
    
    ss_res = np.sum(np.square(norm_intensity[center_start:center_end] - fit[center_start:center_end]))
    data_mean = np.mean(norm_intensity[center_start:center_end])
    ss_tot = np.sum(np.square(norm_intensity[center_start:center_end] - data_mean))
    
    R2 = 1 - (ss_res / ss_tot)
    return R2

def calculate_visibility(norm_intensity):
    """计算可见度"""
    minima = np.sort(argrelextrema(norm_intensity, np.less, order=6)[0])
    maxima = np.sort(argrelextrema(norm_intensity, np.greater, order=6)[0])
    
    central_index = len(norm_intensity) // 2
    
    if len(maxima) > 0 and len(minima) > 0:
        closest_max_idx = maxima[np.argmin(np.abs(maxima - central_index))]
        closest_min_idx = minima[np.argmin(np.abs(minima - central_index))]
        
        if abs(closest_max_idx - central_index) < abs(closest_min_idx - central_index):
            max_intensity = norm_intensity[closest_max_idx]
            min_intensity = norm_intensity[minima[np.argmin(np.abs(minima - closest_max_idx))]]
        else:
            min_intensity = norm_intensity[closest_min_idx]
            max_intensity = norm_intensity[maxima[np.argmin(np.abs(maxima - closest_min_idx))]]
        
        visibility = (max_intensity - min_intensity) / (max_intensity + min_intensity)
        return visibility
    else:
        return 0

def analyze_coherence(pixels, norm_intensity, ener=6.9, a=3.2e-6, d=101e-6, L=6.0, detec_pixel_size=0.72e-6):
    """
    进行相干性分析
    
    参数:
    pixels: 像素位置数组
    norm_intensity: 归一化强度数组
    ener: 光子能量 (keV)
    a: 缝宽 (m)
    d: 缝间距 (m)
    L: 缝到探测器距离 (m)
    detec_pixel_size: 探测器像素尺寸 (m)
    """
    
    print("开始相干性分析...")
    
    # 创建理论计算用的x坐标
    x = np.arange(-len(pixels)//2, len(pixels)//2) * detec_pixel_size + 1e-9
    
    # 计算理想干涉模式
    inter_pat = coh_inter_patt(x, ener, a, d, L, detec_pixel_size)
    
    # 寻找极值点
    max_vals = np.sort(argrelextrema(inter_pat, np.greater)[0])
    min_vals = np.sort(argrelextrema(inter_pat, np.less)[0])
    
    # 绘制理想干涉模式
    plt.figure(figsize=(10, 6))
    plt.plot(x, inter_pat, label='理想干涉模式')
    plt.plot(x[max_vals], inter_pat[max_vals], 'ro', label='极大值')
    plt.plot(x[min_vals], inter_pat[min_vals], 'go', label='极小值')
    plt.xlabel('位置 (m)')
    plt.ylabel('强度 (a.u.)')
    plt.title('理想双缝干涉模式')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # 拟合优度分析
    print("进行拟合优度分析...")
    r2_scan = []
    N_range = np.arange(1, 30, 0.1)
    
    for N in N_range:
        r2 = R_squared(N, norm_intensity, x, detec_pixel_size, ener, a, d, L)
        r2_scan.append(r2)
    
    r2_arr = np.array(r2_scan)
    r2_max = np.max(r2_arr)
    best_N = N_range[np.argmax(r2_arr)]
    
    print(f"最佳拟合发生在 N = {best_N:.1f}")
    print(f"最佳拟合的 R² = {r2_max:.4f}")
    
    # 绘制R²曲线
    plt.figure(figsize=(10, 6))
    plt.plot(N_range, r2_scan)
    plt.xlabel('扩展参数 N')
    plt.ylabel('R²')
    plt.title('拟合优度分析')
    plt.grid(True)
    plt.show()
    
    # 计算最佳拟合的模糊化模式
    best_blur_patt = Blurred_fringes(best_N, x, detec_pixel_size, ener, a, d, L)
    
    # 绘制对比图
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(pixels, norm_intensity, 'r-', label='实验数据', linewidth=2)
    plt.plot(pixels, best_blur_patt, 'k--', label=f'理论拟合 (N={best_N:.1f})', linewidth=2)
    plt.xlabel('像素位置')
    plt.ylabel('归一化强度')
    plt.title('实验数据与理论拟合对比')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(2, 1, 2)
    plt.plot(pixels, norm_intensity - best_blur_patt, 'b-', label='残差')
    plt.xlabel('像素位置')
    plt.ylabel('残差')
    plt.title('拟合残差')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 计算可见度
    V = calculate_visibility(norm_intensity)
    print(f"干涉条纹可见度 V = {V:.4f}")
    
    return {
        'best_N': best_N,
        'R2_max': r2_max,
        'visibility': V,
        'best_fit_curve': best_blur_patt
    }

##################################################################################
# 主程序
##################################################################################

def main():
    """主程序"""
    
    # 设置参数
    image_path = "test2.tif"  # 请修改为您的TIF文件路径
    roi = (0, 2046, 1100, 1200)  # 请根据您的图像调整ROI
    pixel_size = 6.5e-6  # 像素尺寸 (m)
    
    # 实验参数（请根据您的实验调整）
    ener = 6.9  # keV
    a = 3.2e-6  # 缝宽 (m)
    d = 101e-6  # 缝间距 (m)
    L = 6.0  # 缝到探测器距离 (m)
    detec_pixel_size = 0.72e-6  # 探测器像素尺寸 (m)
    
    print("=== TIF文件处理与双缝干涉分析 ===")
    print(f"图像文件: {image_path}")
    print(f"实验参数:")
    print(f"  光子能量: {ener} keV")
    print(f"  缝宽: {a*1e6:.2f} μm")
    print(f"  缝间距: {d*1e6:.2f} μm")
    print(f"  距离: {L} m")
    print(f"  像素尺寸: {detec_pixel_size*1e6:.2f} μm")
    
    # 处理TIF文件
    try:
        pixels, norm_intensity = process_tif_image(image_path, roi, pixel_size)
        
        # 保存为CSV文件（可选）
        df = pd.DataFrame({
            'Distance_(_)': pixels,
            'Gray_Value': norm_intensity * 1000  # 放大以便观察
        })
        csv_filename = image_path.replace('.tif', '_profile.csv')
        df.to_csv(csv_filename, index=False)
        print(f"强度剖面已保存到: {csv_filename}")
        
        # 进行相干性分析
        results = analyze_coherence(pixels, norm_intensity, ener, a, d, L, detec_pixel_size)
        
        # 输出结果
        print("\n=== 分析结果 ===")
        print(f"最佳扩展参数 N: {results['best_N']:.2f}")
        print(f"拟合优度 R²: {results['R2_max']:.4f}")
        print(f"干涉条纹可见度 V: {results['visibility']:.4f}")
        
    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        print("请检查文件路径和参数设置")

if __name__ == "__main__":
    main()
