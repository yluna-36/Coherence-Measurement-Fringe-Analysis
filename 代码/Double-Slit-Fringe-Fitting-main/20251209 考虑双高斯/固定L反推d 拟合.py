import os
import numpy as np
import pandas as pd
import sif_parser
import tifffile
import cv2
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, argrelextrema
from scipy.optimize import curve_fit
from scipy.fft import fft, fftfreq  # <--- 新增 FFT 库
import tkinter as tk
from tkinter import filedialog
from PIL import Image

# ==============================================================================
# 🎛️ 【用户配置区域】
# ==============================================================================

# --- 1. 物理参数 ---
ENER = 0.0918          # 能量 [keV]
SLIT_WIDTH_A_GUESS = 4e-6   # 单缝宽度猜测值 a [m]
SLIT_DIST_D_GUESS  = 30e-6  # 双缝间距猜测值 d [m] (仅作为备用)
FIXED_L_METERS     = 1.046  # 🔥 固定相机距离 L [m]
PIXEL_SIZE         = 6.5e-6 # 相机像素尺寸 [m]

# --- 2. 图像处理参数 ---
CUT_DIRECTION = 'Y'     # 'X' 或 'Y'
INTEGRATION_WIDTH = 2   # 切片积分半宽

# --- 3. 绘图设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# 🛠️ 核心功能函数库
# ==============================================================================

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def normalize_to_8bit(data):
    data = data.astype(np.float32)
    p_min, p_max = np.min(data), np.max(data)
    if p_max == p_min: return np.zeros(data.shape, dtype=np.uint8)
    norm = (data - p_min) / (p_max - p_min) * 255.0
    return norm.astype(np.uint8)

def calculate_r_squared(y_true, y_pred):
    residuals = y_true - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return 1 - (ss_res / ss_tot)

# 🔥 新增功能: 通过 FFT 自动估算双缝间距 d
def estimate_d_via_fft(profile, pixel_size, L, lam):
    try:
        N = len(profile)
        # 去掉直流分量 (减去均值)，防止零频干扰
        profile_ac = profile - np.mean(profile)
        
        # 加窗 (Hanning window) 减少频谱泄漏
        window = np.hanning(N)
        yf = fft(profile_ac * window)
        xf = fftfreq(N, pixel_size) # 空间频率 (1/m)
        
        # 取正半轴
        xf = xf[:N//2]
        amplitude = np.abs(yf[:N//2])
        
        # 忽略极低频 (可能是包络或背景引起的)
        # 假设 d 至少是 5um，计算对应的最小频率索引
        # f = d / (lambda * L)
        min_d = 5e-6
        min_freq = min_d / (lam * L)
        mask = xf > min_freq
        
        if np.sum(mask) == 0: return SLIT_DIST_D_GUESS # 失败回退

        xf_masked = xf[mask]
        amp_masked = amplitude[mask]
        
        # 找最大峰值频率
        peak_idx = np.argmax(amp_masked)
        dominant_freq = xf_masked[peak_idx]
        
        # 反推 d: f = d / (lambda * L)  =>  d = f * lambda * L
        d_est = dominant_freq * lam * L
        
        # 简单的合理性检查 (如果在 1um 到 100um 之间算合理)
        if 1e-6 < d_est < 100e-6:
            return d_est
        else:
            return SLIT_DIST_D_GUESS
            
    except Exception as e:
        print(f"  ⚠️ FFT 估算失败: {e}, 使用默认猜测值。")
        return SLIT_DIST_D_GUESS

def gaussian_model_fixed_L_fit_d_and_a(x_data, A, mu, B, x_offset_m, d_fit, a_fit):
    """固定 L, 拟合 d 和 a"""
    lam = keV2m(ENER)
    x_shifted = x_data - x_offset_m
    L_val = FIXED_L_METERS
    
    # 1. 干涉项
    cos_term = np.cos((2 * np.pi * x_shifted * d_fit) / (lam * L_val))
    fringe_term = 1.0 + mu * cos_term
    
    # 2. 衍射包络
    sinc_val = np.sinc((x_shifted * a_fit) / (lam * L_val)) 
    envelope_term = sinc_val**2
    
    return A * fringe_term * envelope_term + B

# ==============================================================================
# 🚀 单个文件全流程处理
# ==============================================================================
def process_pipeline(file_path, output_root):
    filename = os.path.basename(file_path)
    name_no_ext = os.path.splitext(filename)[0]
    print(f"\n🔵 正在处理: {filename}")

    # 定义文件夹
    dir_res = os.path.join(output_root, "04_Fitting_Result")
    dir_tif = os.path.join(output_root, "01_Converted_TIF")
    dir_png = os.path.join(output_root, "02_Preview_PNG")
    dir_csv = os.path.join(output_root, "03_Extracted_Data")

    try:
        # 1. SIF -> TIF
        data, info = sif_parser.np_open(file_path)
        if data.ndim == 3 and data.shape[0] == 1: data = np.squeeze(data, axis=0)
        data = np.clip(data, 0, 65535).astype(np.uint16)
        tifffile.imwrite(os.path.join(dir_tif, name_no_ext + ".tif"), data)

        # 2. Preview PNG
        Image.fromarray(normalize_to_8bit(data)).save(os.path.join(dir_png, name_no_ext + "_preview.png"))

        # 3. Extract Profile
        img_float = data.astype(float)
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        minVal, maxVal, minLoc, maxLoc = cv2.minMaxLoc(blurred)
        cx, cy = maxLoc

        if CUT_DIRECTION == 'X':
            y_s, y_e = max(0, cy - INTEGRATION_WIDTH), min(data.shape[0], cy + INTEGRATION_WIDTH + 1)
            profile = np.mean(img_float[y_s:y_e, :], axis=0)
        else:
            x_s, x_e = max(0, cx - INTEGRATION_WIDTH), min(data.shape[1], cx + INTEGRATION_WIDTH + 1)
            profile = np.mean(img_float[:, x_s:x_e], axis=1)

        pd.DataFrame({'Pixel': np.arange(len(profile)), 'Intensity': profile}).to_csv(
            os.path.join(dir_csv, name_no_ext + ".csv"), index=False)

        # 4. Fitting
        counts = profile
        pixels = np.arange(len(counts))
        norm_intensity = counts / np.max(counts)

        # 找拟合中心
        win_len = int(len(norm_intensity) * 0.05) | 1
        smoothed = savgol_filter(norm_intensity, max(5, win_len), 2)
        fit_center_idx = int(np.argmax(smoothed))
        x_meters = (pixels - fit_center_idx) * PIXEL_SIZE

        # 计算波长
        lam = keV2m(ENER)

        # 🔥 步骤 4.1: 使用 FFT 预估真实的 d
        print("  🔍 正在使用 FFT 分析频谱寻找 d...")
        d_fft_estimated = estimate_d_via_fft(norm_intensity, PIXEL_SIZE, FIXED_L_METERS, lam)
        print(f"     -> FFT 预估 d = {d_fft_estimated*1e6:.2f} um")

        # 拟合范围 (根据预估的 d 决定截取多宽)
        period_est_px = (lam * FIXED_L_METERS / d_fft_estimated) / PIXEL_SIZE
        half_w = int(period_est_px * 12) # 截取12个周期
        s, e = max(0, fit_center_idx - half_w), min(len(norm_intensity), fit_center_idx + half_w)
        x_fit, y_fit = x_meters[s:e], norm_intensity[s:e]

        # 🔥 步骤 4.2: 设置初始值和边界
        # 这里的关键是使用 d_fft_estimated 作为 d 的初始猜测
        p0 = [0.5, 0.5, 0, 0, d_fft_estimated, SLIT_WIDTH_A_GUESS] 
        
        # 边界: 
        # 强行约束 d 在 FFT 结果的 ±20% 范围内，防止跑偏
        d_min = d_fft_estimated * 0.8
        d_max = d_fft_estimated * 1.2
        
        # 如果 FFT 失败(返回了默认值)，则放宽边界
        if d_fft_estimated == SLIT_DIST_D_GUESS:
             d_min = SLIT_DIST_D_GUESS * 0.5
             d_max = SLIT_DIST_D_GUESS * 1.5

        bounds = (
            [0,      0,   0,      -1e-3, d_min, 0.1e-6], 
            [np.inf, 1.0, np.inf,  1e-3, d_max, 50e-6]
        )
        
        try:
            popt, _ = curve_fit(gaussian_model_fixed_L_fit_d_and_a, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=10000)
            A_fit, V_fit, B_fit, off_fit, d_final, a_final = popt
            
            Lc_m = np.sqrt(-d_final**2 / (2 * np.log(V_fit))) if 0 < V_fit < 1 else 0
            y_pred = gaussian_model_fixed_L_fit_d_and_a(x_fit, *popt)
            r2 = calculate_r_squared(y_fit, y_pred)

            # --- Plot ---
            plt.figure(figsize=(10, 6))
            plt.plot(x_meters*1e3, norm_intensity, 'k.', ms=2, alpha=0.3, label='原始数据')
            plt.plot(x_meters*1e3, gaussian_model_fixed_L_fit_d_and_a(x_meters, *popt), 'r-', lw=1.5, label='拟合曲线')
            
            info_txt = (
                f"文件: {name_no_ext}\n"
                f"----------------------\n"
                f"可见度 (μ)  = {V_fit:.4f}\n"
                f"拟合优度 $R^2$ = {r2:.4f}\n"
                f"固定距离 L  = {FIXED_L_METERS:.3f} m\n"
                f"反推双缝 d  = {d_final*1e6:.2f} μm\n"
                f"反推单缝 a  = {a_final*1e6:.2f} μm\n"
                f"相干长度 Lc = {Lc_m*1e6:.2f} μm"
            )
            bg_color = 'wheat' if r2 > 0.8 else 'lightpink'
            plt.text(0.02, 0.95, info_txt, transform=plt.gca().transAxes,
                     fontsize=11, va='top', bbox=dict(boxstyle='round', facecolor=bg_color, alpha=0.6))
            
            plt.title(f"FFT增强分析: {name_no_ext}")
            plt.xlabel("位置 (mm)")
            plt.ylabel("归一化光强")
            plt.legend()
            
            plt.savefig(os.path.join(dir_res, name_no_ext + "_RESULT.png"), dpi=150)
            plt.close()
            
            print(f"  ✅ 成功! V={V_fit:.3f}, d={d_final*1e6:.2f}um")
            return True

        except Exception as e:
            print(f"  ⚠️ 拟合出错: {e}")
            return False

    except Exception as e:
        print(f"❌ 错误: {e}")
        return False

if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"🚀 SIF 分析流水线 (FFT 自动锁频版)")
    print(f"   功能: 针对低对比度数据，使用 FFT 自动寻找正确的 d")
    print(f"{'='*60}\n")

    root = tk.Tk()
    root.withdraw()
    files = filedialog.askopenfilenames(title="选择 SIF 文件", filetypes=[("Andor SIF", "*.sif"), ("All", "*.*")])
    root.destroy()

    if files:
        base_dir = os.path.dirname(files[0])
        result_root = os.path.join(base_dir, "Pipeline_Results_FFT")
        for sd in ["01_Converted_TIF", "02_Preview_PNG", "03_Extracted_Data", "04_Fitting_Result"]:
            os.makedirs(os.path.join(result_root, sd), exist_ok=True)
            
        success = sum(process_pipeline(f, result_root) for f in files)
        print(f"\n🎉 完成: {success}/{len(files)}")