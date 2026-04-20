import os
import numpy as np
import pandas as pd
import sif_parser
import tifffile
import cv2
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
from PIL import Image
import re

# 引入拟合需要的科学计算库
from scipy.signal import savgol_filter, argrelextrema
from scipy.optimize import curve_fit

# ==============================================================================
# 🎛️ 【配置区域】
# ==============================================================================
IS_VERTICAL = True      # True=竖直方向, False=水平方向
ROTATION_ANGLE = 0
INTEGRATION_WIDTH = 2    # 对比实验中的“有积分”宽度
ENER = 0.0918
PIXEL_SIZE = 6.5e-6
FIXED_L = 1.05
DEFAULT_SLIT_WIDTH_A = 1e-6
DEFAULT_SLIT_DIST_D = 10e-6
AUTO_DETECT_SLIT_DIST = True
ENABLE_MASK_CENTER = True
MASK_RADIUS_PX = 200

plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False   

# ==============================================================================
# 🛠️ 工具函数
# ==============================================================================
def normalize_to_8bit(data):
    data = data.astype(np.float32)
    p_min, p_max = np.min(data), np.max(data)
    if p_max == p_min: return np.zeros(data.shape, dtype=np.uint8)
    norm = (data - p_min) / (p_max - p_min) * 255.0
    return norm.astype(np.uint8)

def rotate_image(image, angle):
    if abs(angle) < 0.01: return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def calculate_r_squared(y_true, y_pred):
    residuals = y_true - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return 1 - (ss_res / ss_tot)

def gaussian_model_fixed_L_dynamic_slit(x_data, A, mu, B, x_offset_m, slit_width_fit, d_fit):
    lam = keV2m(ENER)
    x_shifted = x_data - x_offset_m
    cos_term = np.cos((2 * np.pi * x_shifted * d_fit) / (lam * FIXED_L))
    fringe_term = 1.0 + mu * cos_term
    sinc_val = np.sinc((x_shifted * slit_width_fit) / (lam * FIXED_L)) 
    envelope_term = sinc_val**2
    return A * fringe_term * envelope_term + B

def guess_slit_dist_from_filename(filename, default_d):
    if not AUTO_DETECT_SLIT_DIST: return default_d
    match = re.search(r'(?<!\d)(15|10|5)\s*(?:um|µm|微米|间距)', filename, re.IGNORECASE)
    if match: return int(match.group(1)) * 1e-6
    return default_d

# ==============================================================================
# 🚀 核心处理函数 (修改版：进行积分效果对比)
# ==============================================================================
def process_comparison(file_path, output_root):
    filename = os.path.basename(file_path)
    name_no_ext = os.path.splitext(filename)[0]
    print(f"\n🧪 正在进行对比测试: {filename}")

    try:
        current_d = guess_slit_dist_from_filename(filename, DEFAULT_SLIT_DIST_D)
        
        # 支持 SIF 和 TIF
        if filename.lower().endswith('.sif'):
            data, info = sif_parser.np_open(file_path)
        else:
            data = tifffile.imread(file_path)
            info = {}

        if data.ndim == 3 and data.shape[0] == 1: data = np.squeeze(data, axis=0)
        data = np.clip(data, 0, 65535).astype(np.uint16)
        if ROTATION_ANGLE != 0: data = rotate_image(data, ROTATION_ANGLE)
        
        img_float = data.astype(float)
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        cx, cy = cv2.minMaxLoc(blurred)[3]

        # --- 1. 提取两条曲线 ---
        # A. 有积分 (Original)
        if not IS_VERTICAL:
            y_s, y_e = max(0, cy-INTEGRATION_WIDTH), min(data.shape[0], cy+INTEGRATION_WIDTH+1)
            profile_int = np.mean(img_float[y_s:y_e, :], axis=0)
            # B. 无积分 (仅中心行)
            profile_raw = img_float[cy, :]
        else:
            x_s, x_e = max(0, cx-INTEGRATION_WIDTH), min(data.shape[1], cx+INTEGRATION_WIDTH+1)
            profile_int = np.mean(img_float[:, x_s:x_e], axis=1)
            # B. 无积分 (仅中心列)
            profile_raw = img_float[:, cx]

        # --- 2. 拟合对比 ---
        results = []
        for label, profile in [("未积分 (单行像素)", profile_raw), (f"已积分 (多行平均)", profile_int)]:
            norm_intensity = profile / np.max(profile)
            pixels = np.arange(len(norm_intensity))
            
            # 定位中心
            smooth_for_center = savgol_filter(norm_intensity, 51, 2)
            fit_center_idx = int(np.argmax(smooth_for_center))
            x_meters = (pixels - fit_center_idx) * PIXEL_SIZE
            
            # 智能估算条纹间距 d_guess
            maxs = argrelextrema(smooth_for_center, np.greater, order=20)[0]
            if len(maxs) >= 2:
                avg_period_px = np.median(np.diff(maxs))
                d_guess = (keV2m(ENER) * FIXED_L) / (avg_period_px * PIXEL_SIZE)
            else:
                d_guess = current_d

            period_px = (keV2m(ENER) * FIXED_L / d_guess) / PIXEL_SIZE
            half_w = int(period_px * 10)
            s_idx, e_idx = max(0, fit_center_idx-half_w), min(len(norm_intensity), fit_center_idx+half_w)
            
            x_fit_block = x_meters[s_idx:e_idx]
            y_fit_block = norm_intensity[s_idx:e_idx]
            
            # Masking
            fit_mask = np.ones(len(x_fit_block), dtype=bool)
            if ENABLE_MASK_CENTER:
                m_c = np.argmin(np.abs(x_fit_block))
                mask_s = max(0, m_c - MASK_RADIUS_PX)
                mask_e = min(len(x_fit_block), m_c + MASK_RADIUS_PX)
                fit_mask[mask_s:mask_e] = False
            
            x_final = x_fit_block[fit_mask]
            y_final = y_fit_block[fit_mask]
            
            # 优化初值和边界
            p0 = [0.95, 0.4, 0.02, 0.0, DEFAULT_SLIT_WIDTH_A, d_guess]
            bounds = (
                [0.1,  0.0,  0.0,  -5e-4, 1e-7, d_guess*0.5], 
                [1.5,  1.0,  0.5,   5e-4, 1e-5, d_guess*1.5]
            )
            
            try:
                popt, _ = curve_fit(gaussian_model_fixed_L_dynamic_slit, x_final, y_final, p0=p0, bounds=bounds, maxfev=5000)
                y_pred = gaussian_model_fixed_L_dynamic_slit(x_final, *popt)
                r2 = calculate_r_squared(y_final, y_pred)
                results.append({"label": label, "profile": norm_intensity, "x_fit": x_fit_block, "y_fit": y_fit_block, "popt": popt, "r2": r2, "mask": fit_mask})
            except Exception as e:
                print(f"  拟合失败 ({label}): {e}")
                results.append({"label": label, "profile": norm_intensity, "r2": 0, "failed": True})

        # --- 3. 绘图对比 ---
        plt.figure(figsize=(12, 12))
        
        # 子图 1: 原始 Profile 对比
        plt.subplot(3, 1, 1)
        plt.plot(profile_raw/np.max(profile_raw), color='silver', alpha=0.6, label='未积分 (单行像素 - 噪声大)')
        plt.plot(profile_int/np.max(profile_int), color='red', lw=1.2, label=f'已积分 ({2*INTEGRATION_WIDTH+1}行平均 - 平滑)')
        plt.title(f"【证明】空间积分抑制噪声效果: {filename}", fontsize=14, fontweight='bold')
        plt.xlabel("像素坐标")
        plt.ylabel("归一化强度")
        plt.xlim(fit_center_idx-400, fit_center_idx+400)
        plt.legend()

        # 子图 2: 拟合优度对比
        plt.subplot(3, 1, 2)
        colors = ['#1f77b4', '#d62728']
        for i, res in enumerate(results):
            if "failed" in res: continue
            lbl = f"{res['label']} (R^2 = {res['r2']:.4f})"
            plt.plot(res['x_fit']*1e3, res['y_fit'], '.', color=colors[i], alpha=0.1, markersize=2)
            y_curve = gaussian_model_fixed_L_dynamic_slit(res['x_fit'], *res['popt'])
            plt.plot(res['x_fit']*1e3, y_curve, '-', color=colors[i], lw=2, label=lbl)
        plt.title("理论模型拟合对比 (实线代表物理期望, 点代表实测)", fontsize=13)
        plt.xlabel("位置 (mm)")
        plt.ylabel("拟合强度")
        plt.legend()

        # 子图 3: 残差对比
        plt.subplot(3, 1, 3)
        for i, res in enumerate(results):
            if "failed" in res: continue
            y_pred_all = gaussian_model_fixed_L_dynamic_slit(res['x_fit'], *res['popt'])
            residual = res['y_fit'] - y_pred_all
            plt.plot(res['x_fit']*1e3, residual, color=colors[i], alpha=0.5, label=f"{res['label']} 残差")
        plt.title("残差 (Noise Level Comparison) 对比", fontsize=13)
        plt.xlabel("位置 (mm)")
        plt.axhline(0, color='black', lw=1, ls='--')
        plt.ylim(-0.2, 0.2)
        plt.legend()


        plt.tight_layout()
        save_path = os.path.join(output_root, f"{name_no_ext}_积分效果对比.png")
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"  ✅ 对比图已保存: {save_path}")

    except Exception as e:
        print(f"  ❌ 处理出错: {e}")

if __name__ == "__main__":
    import sys
    
    # 如果有命令行参数，就不弹出窗口
    if len(sys.argv) > 1:
        files = sys.argv[1:]
    else:
        root = tk.Tk(); root.withdraw()
        files = filedialog.askopenfilenames(title="选择 SIF 文件进行‘积分对比’测试", filetypes=[("Data Files", "*.sif;*.tif")])
        root.destroy()
    
    if files:
        output_dir = os.path.join(os.path.dirname(files[0]), "Integration_Comparison_Results")
        os.makedirs(output_dir, exist_ok=True)
        for f in files:
            process_comparison(f, output_dir)
        # 仅在非命令行模式下打开文件夹
        if len(sys.argv) == 1:
            os.startfile(output_dir)

