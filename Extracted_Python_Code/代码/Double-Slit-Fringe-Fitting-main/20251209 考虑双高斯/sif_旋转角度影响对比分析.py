import os
import numpy as np
import pandas as pd
import sif_parser
import tifffile
import cv2
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit

# ==============================================================================
# 🎛️ 【对比配置区域】
# ==============================================================================
# ==============================================================================
# 🎛️ 【对比配置区域】
# ==============================================================================

# 1. 角度对比设置
OPTIMAL_ANGLE = 90        # 你认为的最优旋转角度
DEVIATION_DEG = 3         # 模拟偏转的角度 (例如偏了 3 度或 5 度)

# 👇 这里已经改为动态计算：对比角度 = 最优角度 + 偏离角度
COMPARE_ANGLE = OPTIMAL_ANGLE + DEVIATION_DEG

INTEGRATION_WIDTH = 2     # 积分半宽

# 2. 物理参数
ENER = 0.0918             # 光子能量 [keV] (13.5nm)
FIXED_L = 1.046           # 探测器距离 [m] 
PIXEL_SIZE = 6.5e-6         # 像素大小 [m] (已修正为光束线相机的 9µm)
DEFAULT_SLIT_WIDTH_A = 1.2e-6
DEFAULT_SLIT_DIST_D = 10e-6

# ==============================================================================
# 🛠️ 核心计算函数
# ==============================================================================

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def rotate_image(image, angle):
    if abs(angle) < 0.01: return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)

def single_slit_interference_model(x_data, A, mu, B, x_off, d, a):
    lam = keV2m(ENER)
    x = x_data - x_off
    # 干涉 + 衍射包络
    fringe = 1.0 + mu * np.cos((2 * np.pi * x * d) / (lam * FIXED_L))
    envelope = (np.sinc((x * a) / (lam * FIXED_L)))**2
    return A * fringe * envelope + B

def analyze_at_angle(img_data, angle, label):
    """在指定角度下提取曲线并拟合"""
    # 旋转图像
    rotated = rotate_image(img_data.astype(np.float32), angle)
    
    # 找中心并提取水平积分曲线 (假设水平条纹)
    blurred = cv2.GaussianBlur(rotated, (5, 5), 0)
    _, _, _, maxLoc = cv2.minMaxLoc(blurred)
    cx, cy = maxLoc
    
    y_s, y_e = max(0, int(cy-INTEGRATION_WIDTH)), min(rotated.shape[0], int(cy+INTEGRATION_WIDTH+1))
    profile = np.mean(rotated[y_s:y_e, :], axis=0)
    norm_profile = profile / np.max(profile)
    
    # 粗略找中心
    center_idx = np.argmax(norm_profile)
    x_meters = (np.arange(len(norm_profile)) - center_idx) * PIXEL_SIZE
    
    # 拟合范围 (截取中心部分)
    s, e = max(0, center_idx-350), min(len(norm_profile), center_idx+350)
    x_fit = x_meters[s:e]
    y_fit = norm_profile[s:e]
    
    # 初始猜测与拟合 (p0: A, mu, B, x_off, d, a)
    p0 = [0.8, 0.4, 0.05, 0.0, DEFAULT_SLIT_DIST_D, DEFAULT_SLIT_WIDTH_A]
    bounds = (
        [0, 0, 0, -1e-4, 1e-6, 0.1e-6],
        [np.inf, 1.0, np.inf, 1e-4, 100e-6, 50e-6]
    )
    
    try:
        popt, _ = curve_fit(single_slit_interference_model, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=10000)
        y_pred = single_slit_interference_model(x_fit, *popt)
        
        # 计算回归优度 R2
        ss_res = np.sum((y_fit - y_pred)**2)
        ss_tot = np.sum((y_fit - np.mean(y_fit))**2)
        r2 = 1 - (ss_res / ss_tot)
        
        return {
            'x': x_fit * 1e3, 'y': y_fit, 'y_pred': y_pred, 
            'r2': r2, 'mu': popt[1], 'angle': angle, 'label': label,
            'd_fit': popt[4], 'a_fit': popt[5]
        }
    except Exception as ex:
        print(f"拟合错误 ({label}): {ex}")
        return None

# ==============================================================================
# 🚀 执行对比分析
# ==============================================================================

def run_comparison():
    root = tk.Tk(); root.withdraw()
    file_path = filedialog.askopenfilename(title="选择一个 SIF 文件进行角度对比分析")
    root.destroy()
    if not file_path: return

    print(f"正在读取文件: {os.path.basename(file_path)}")
    data, info = sif_parser.np_open(file_path)
    if data.ndim == 3: data = np.squeeze(data)

    # 1. 分析最优角度
    res_opt = analyze_at_angle(data, OPTIMAL_ANGLE, f"最优旋转 {OPTIMAL_ANGLE}°")
    # 2. 分析对比角度
    res_dev = analyze_at_angle(data, COMPARE_ANGLE, f"偏离最优 {DEVIATION_DEG}° ({COMPARE_ANGLE}°)")

    if not res_opt or not res_dev:
        print("❌ 拟合失败，请检查参数或数据质量")
        return

   # 3. 绘图对比
    plt.figure(figsize=(15, 7))
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 左图：最优角度 (90度)
    ax1 = plt.subplot(1, 2, 1)
    plt.plot(res_opt['x'], res_opt['y'], 'k.', ms=2, alpha=0.3, label='实验数据')
    plt.plot(res_opt['x'], res_opt['y_pred'], 'r-', lw=1.5, label='拟合曲线')
    # 👇 只改了这里的标题
    plt.title(f"最优旋转 (正确校准)", fontsize=14) 
    plt.xlabel("位置 (mm)"); plt.ylabel("归一化强度")
    info_opt = (f"可见度 μ: {res_opt['mu']:.4f}\n"
                f"拟合优度 $R^2$: {res_opt['r2']:.4f}\n"
                f"拟合缝距 d: {res_opt['d_fit']*1e6:.2f} μm")
    plt.text(0.05, 0.95, info_opt, transform=ax1.transAxes, va='top', 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), fontsize=11)
    plt.legend(loc='upper right')

    # 右图：对比角度
    ax2 = plt.subplot(1, 2, 2)
    plt.plot(res_dev['x'], res_dev['y'], 'k.', ms=2, alpha=0.3, label='实验数据')
    plt.plot(res_dev['x'], res_dev['y_pred'], 'b-', lw=1.5, label='拟合曲线')
    # 👇 自动根据偏离角度生成标题
    plt.title(f"偏离最优 {DEVIATION_DEG}°", fontsize=14) 
    plt.xlabel("位置 (mm)")
    
    mu_drop = (res_opt['mu'] - res_dev['mu']) / res_opt['mu'] * 100
    info_dev = (f"可见度 μ: {res_dev['mu']:.4f}\n"
                f"拟合优度 $R^2$: {res_dev['r2']:.4f}\n"
                f"拟合缝距 d: {res_dev['d_fit']*1e6:.2f} μm\n\n"
                f"参数对比:\n"
                f"可见度下降: {mu_drop:.2f}%")
    plt.text(0.05, 0.95, info_dev, transform=ax2.transAxes, va='top', 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), fontsize=11)
    plt.legend(loc='upper right')

    plt.suptitle(f"旋转校准对相干性测量精度的影响分析\n文件: {os.path.basename(file_path)}", 
                 fontsize=15, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # 保存结果
    save_dir = os.path.dirname(file_path)
    save_name = os.path.splitext(os.path.basename(file_path))[0] + "_角度对比报告.png"
    save_path = os.path.join(save_dir, save_name)
    plt.savefig(save_path, dpi=200)
    print(f"✅ 对比分析完成！报告图已保存至: {save_path}")
    plt.show()

if __name__ == "__main__":
    run_comparison()
