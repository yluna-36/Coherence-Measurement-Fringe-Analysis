import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os
import tkinter as tk
from tkinter import filedialog

# ================= 配置区域 (关键修正) =================
# 1. 实验物理参数
a = 1.1e-6      # 单缝宽度 (1.1 um)
d = 5.0e-6      # 双缝间距 (5.0 um)

# 【重要修正】: 135 Angstrom = 1.35e-8 m (之前写成了e-10)
lambda_m = 1.35e-8 

pixel_size = 6.5e-6 # 像素尺寸

# 2. 电子底噪 (Bias Level)
bias_level = 1224.0 

# 3. L (样品到探测器距离) 
# 如果您有标定过的精确值，可以在这里微调，目前设为 1.0
L_fixed = 0.998 
# ==============================================================

def select_csv_gui():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="请选择 profile_Y_corrected.csv",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    return file_path

def read_data(filename):
    df = pd.read_csv(filename)
    y_raw = df['Intensity'].values
    y_corrected = y_raw - bias_level
    y_max = np.max(y_corrected)
    y_norm = y_corrected / y_max
    
    pixels = df['Pixel'].values
    center_idx = pixels[np.argmax(y_norm)]
    x_meters = (pixels - center_idx) * pixel_size
    
    return x_meters, y_norm

def strict_physical_model(x, A, mu, w_beam, x_off):
    """
    严格物理模型：频率由 lambda, L, d 固定，不乱动
    """
    x_shift = x - x_off
    
    # 1. 干涉项 (Interference)
    # 周期 Delta_x = lambda * L / d
    # Delta_x = 1.35e-8 * 1.0 / 5e-6 = 0.0027 m = 2.7 mm
    # 这与您图上的 ~2.5mm 非常吻合！
    k_interference = (2 * np.pi * d) / (lambda_m * L_fixed)
    interference = 1 + mu * np.cos(k_interference * x_shift)
    
    # 2. 单缝衍射包络 (Diffraction)
    k_diffraction = (np.pi * a) / (lambda_m * L_fixed)
    # 这里的参数是 sinc(beta) 而不是 sinc(beta/pi)，numpy的sinc自带/pi
    # 物理公式: beta = k * x. Numpy: sinc(x) = sin(pi*x)/(pi*x)
    # 所以传入 numpy.sinc 的参数应该是 beta / pi
    diffraction = (np.sinc(k_diffraction * x_shift / np.pi))**2
    
    # 3. 高斯光束包络 (Gaussian Beam)
    beam_profile = np.exp(-2 * (x_shift**2) / (w_beam**2))
    
    return A * interference * diffraction * beam_profile

def main():
    csv_path = select_csv_gui()
    if not csv_path: return

    x_data, y_data = read_data(csv_path)
    
    # 初始猜测
    p0 = [1.0, 0.8, 4e-3, 0.0] 
    
    # 边界
    bounds = ([0, 0, 1e-5, -1e-3], [np.inf, 1.0, 50e-3, 1e-3])

    print(f"正在拟合... (波长已修正为 {lambda_m} m)")
    
    try:
        popt, pcov = curve_fit(strict_physical_model, x_data, y_data, p0=p0, bounds=bounds)
        A_fit, mu_fit, w_fit, x_off_fit = popt
        
        # R^2
        residuals = y_data - strict_physical_model(x_data, *popt)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y_data - np.mean(y_data))**2)
        r2 = 1 - (ss_res / ss_tot)
        
        # Lc 计算
        if 0 < mu_fit < 1:
            Lc = np.sqrt(-d**2 / (2 * np.log(mu_fit)))
        else:
            Lc = 0

        print(f"\n======== 拟合成功 ========")
        print(f"R^2: {r2:.5f}")
        print(f"可见度: {mu_fit:.4f}")
        print(f"相干长度 Lc: {Lc*1e6:.2f} um")
        print(f"高斯光束宽度: {w_fit*1000:.3f} mm")
        
        plt.figure(figsize=(12, 7))
        plt.plot(x_data*1000, y_data, 'r-', alpha=0.3, label='Observed')
        plt.plot(x_data*1000, strict_physical_model(x_data, *popt), 'k-', lw=1.5, label='Physical Fit')
        
        # 画包络
        y_beam = A_fit * np.exp(-2 * ((x_data-x_off_fit)**2) / (w_fit**2))
        plt.plot(x_data*1000, y_beam, 'g--', label='Beam Profile')
        
        plt.title(f"Strict Physical Fit (Corrected Lambda)\nVis={mu_fit:.3f}, w={w_fit*1000:.2f}mm")
        plt.xlabel("Position (mm)")
        plt.ylabel("Intensity")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

    except Exception as e:
        print(f"拟合失败: {e}")

if __name__ == "__main__":
    main()