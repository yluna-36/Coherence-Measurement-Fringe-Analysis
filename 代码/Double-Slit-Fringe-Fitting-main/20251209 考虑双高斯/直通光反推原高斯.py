import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
import os
import tkinter as tk
from tkinter import filedialog

# ================= 配置区域 (物理参数) =================
# 用于反推双缝干涉图
pixel_size = 6.5e-6 # m
a = 1.1e-6          # 单缝宽
d = 5.0e-6          # 双缝间距
lambda_m = 1.35e-8  # 波长 (135 Angstrom)
L = 1.0             # 距离
# ======================================================

def select_file_gui():
    """弹出窗口选择图片文件"""
    root = tk.Tk()
    root.withdraw()
    print("正在弹出窗口，请选择直射光束图片 (Undiffracted beam.tif)...")
    file_path = filedialog.askopenfilename(
        title="请选择直射光束图片 (过曝的那张)",
        filetypes=[("Image files", "*.tif *.tiff *.png *.jpg"), ("All files", "*.*")]
    )
    return file_path

def read_image_safe(path):
    """安全读取图片 (支持中文路径)"""
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
        return img
    except Exception as e:
        print(f"读取异常: {e}")
        return None

def gaussian_model(x, A, w, x0, B):
    """高斯模型: A * exp(-2*(x-x0)^2/w^2) + B"""
    return A * np.exp(-2 * ((x - x0) ** 2) / (w ** 2)) + B

def main():
    # 1. 选择文件
    file_path = select_file_gui()
    if not file_path:
        print("未选择文件，程序退出。")
        return

    print(f"正在分析: {file_path}")

    # 2. 读取图片
    img = read_image_safe(file_path)
    if img is None: return
    
    print(f"图片位深: {img.dtype}")
    
    # 自动判断饱和阈值
    if img.dtype == 'uint16':
        saturation_level = 65500 # 16位图的饱和线
        max_possible = 65535
    else:
        saturation_level = 254   # 8位图的饱和线
        max_possible = 255

    # 3. 提取最亮处的截面
    img_float = img.astype(float)
    # 模糊找中心
    blurred = cv2.GaussianBlur(img_float, (15, 15), 0)
    (minVal, maxVal, minLoc, maxLoc) = cv2.minMaxLoc(blurred)
    center_x, center_y = maxLoc
    
    print(f"光斑中心: x={center_x}, y={center_y}")
    
    # 提取横向截面 (取中心上下 5 行平均)
    y_start = max(0, center_y - 5)
    y_end = min(img.shape[0], center_y + 5)
    strip = img_float[y_start:y_end, :]
    y_data = np.mean(strip, axis=0)
    
    # 构建物理坐标 (mm)
    x_pixels = np.arange(len(y_data))
    x_mm = (x_pixels - center_x) * pixel_size * 1000

    # 4. 准备拟合数据 (剔除过曝点!)
    # 逻辑：只用没饱和的数据去拟合
    mask = y_data < saturation_level
    
    # 如果饱和点太多，可能需要放宽一点条件，但通常不用
    if np.sum(mask) < 10:
        print("警告：有效数据点太少，可能全都过曝了！")
    
    x_fit = x_mm[mask]
    y_fit = y_data[mask]
    
    # 初始猜测 [A, w, x0, B]
    # A 猜大一点，因为现在看到的顶是被削平的
    guess_A = max(y_data) * 2.0 
    guess_w = 4.0 # 猜 4mm
    p0 = [guess_A, guess_w, 0, 330] 
    
    try:
        popt, pcov = curve_fit(gaussian_model, x_fit, y_fit, p0=p0, maxfev=10000)
        A_rec, w_rec, x0_rec, B_rec = popt
        
        # 取绝对值，防止拟合出负宽
        w_rec = abs(w_rec)
        
        print(f"\n=== 重建结果 ===")
        print(f"重建后的真实峰值 A: {A_rec:.1f} (当前最大值: {max(y_data):.1f})")
        print(f"重建后的真实宽度 w: {w_rec:.3f} mm")
        print(f"拟合底噪 B: {B_rec:.1f}")
        
        # 5. 绘图：修复前 vs 修复后 + 预测
        plt.figure(figsize=(14, 6))
        
        # 左图: 光束截面重建
        plt.subplot(1, 2, 1)
        plt.plot(x_mm, y_data, 'r.', label='Observed (Saturated)', alpha=0.3, markersize=2)
        
        # 画出重建的完整高斯曲线
        x_plot = np.linspace(min(x_mm), max(x_mm), 1000)
        y_reconstructed = gaussian_model(x_plot, *popt)
        plt.plot(x_plot, y_reconstructed, 'g-', linewidth=2, label=f'Reconstructed Gaussian\n(w={w_rec:.2f}mm)')
        
        # 画饱和线
        plt.axhline(saturation_level, color='k', linestyle='--', label='Saturation Limit')
        
        plt.title("Step 1: Recovering the Beam Profile")
        plt.xlabel("Position (mm)")
        plt.ylabel("Intensity")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(bottom=0)
        
        # 右图: 基于此光束的反向预测
        plt.subplot(1, 2, 2)
        
        # 物理计算
        x_m = x_plot / 1000 # 换算回 m
        
        # 干涉项
        k_inter = (2 * np.pi * d) / (lambda_m * L)
        interference = 1 + 1.0 * np.cos(k_inter * x_m) 
        
        # 衍射项
        k_diff = (np.pi * a) / (lambda_m * L)
        diffraction = (np.sinc(k_diff * x_m / np.pi))**2
        
        # 刚才算出来的真实光束包络 (归一化到1以便观察)
        beam_profile = gaussian_model(x_plot, 1.0, w_rec, 0, 0)
        
        # 预测总光强
        I_predicted = beam_profile * diffraction * interference
        
        plt.plot(x_plot, I_predicted, 'b-', label='Predicted Double-Slit Pattern')
        plt.plot(x_plot, beam_profile, 'g--', alpha=0.5, label=f'Beam Envelope (w={w_rec:.2f}mm)')
        
        plt.title(f"Step 2: Prediction (If we put double slits in front)")
        plt.xlabel("Position (mm)")
        plt.ylabel("Normalized Intensity")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"拟合失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()