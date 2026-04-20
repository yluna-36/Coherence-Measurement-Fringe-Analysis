import os
import numpy as np
import pandas as pd
import sif_parser
import tifffile
import cv2
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit
from scipy.fft import fft, fftfreq
import tkinter as tk
from tkinter import filedialog
from PIL import Image

# ==============================================================================
# 🎛️ 【用户配置区域】
# ==============================================================================

# --- 1. 物理参数 ---
ENER = 0.0918          # 能量 [keV]
SLIT_WIDTH_A_GUESS = 4e-6   # 单缝宽度猜测值 a [m]
SLIT_DIST_D_GUESS  = 30e-6  # 双缝间距猜测值 d [m]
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

def estimate_d_via_fft(profile, pixel_size, L, lam):
    """FFT 自动估算双缝间距"""
    try:
        N = len(profile)
        profile_ac = profile - np.mean(profile)
        window = np.hanning(N)
        yf = fft(profile_ac * window)
        xf = fftfreq(N, pixel_size)[:N//2]
        amplitude = np.abs(yf[:N//2])
        
        # 忽略低频 (包络部分)
        min_freq = 5e-6 / (lam * L)
        mask = xf > min_freq
        if np.sum(mask) == 0: return SLIT_DIST_D_GUESS

        peak_idx = np.argmax(amplitude[mask])
        dominant_freq = xf[mask][peak_idx]
        d_est = dominant_freq * lam * L
        
        if 1e-6 < d_est < 100e-6: return d_est
        else: return SLIT_DIST_D_GUESS
    except:
        return SLIT_DIST_D_GUESS

def gaussian_model_fixed_L_fit_d_and_a(x_data, A, mu, B, x_offset_m, d_fit, a_fit):
    """固定 L, 拟合 d 和 a"""
    lam = keV2m(ENER)
    x_shifted = x_data - x_offset_m # 使用传入的偏移量进行微调
    L_val = FIXED_L_METERS
    
    # 干涉项
    cos_term = np.cos((2 * np.pi * x_shifted * d_fit) / (lam * L_val))
    fringe_term = 1.0 + mu * cos_term
    
    # 衍射包络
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
        # 1. 读取与转换
        data, info = sif_parser.np_open(file_path)
        if data.ndim == 3 and data.shape[0] == 1: data = np.squeeze(data, axis=0)
        data = np.clip(data, 0, 65535).astype(np.uint16)
        tifffile.imwrite(os.path.join(dir_tif, name_no_ext + ".tif"), data)
        Image.fromarray(normalize_to_8bit(data)).save(os.path.join(dir_png, name_no_ext + "_preview.png"))

        # 2. 提取曲线
        img_float = data.astype(float)
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        _, _, _, maxLoc = cv2.minMaxLoc(blurred)
        cx, cy = maxLoc

        if CUT_DIRECTION == 'X':
            y_s, y_e = max(0, cy - INTEGRATION_WIDTH), min(data.shape[0], cy + INTEGRATION_WIDTH + 1)
            profile = np.mean(img_float[y_s:y_e, :], axis=0)
        else:
            x_s, x_e = max(0, cx - INTEGRATION_WIDTH), min(data.shape[1], cx + INTEGRATION_WIDTH + 1)
            profile = np.mean(img_float[:, x_s:x_e], axis=1)
        
        pd.DataFrame({'Pixel': np.arange(len(profile)), 'Intensity': profile}).to_csv(
            os.path.join(dir_csv, name_no_ext + ".csv"), index=False)

        # 3. 准备拟合数据
        counts = profile
        pixels = np.arange(len(counts))
        norm_intensity = counts / np.max(counts)

        # 🔥🔥🔥 修改核心：方法三 (包络重心法) 🔥🔥🔥
        # 使用超大窗口进行平滑，抹去干涉条纹，只留 Sinc 包络
        total_len = len(norm_intensity)
        huge_window = int(total_len / 5) # 窗口设为总长的 20%
        if huge_window % 2 == 0: huge_window += 1 # 必须是奇数
        if huge_window < 5: huge_window = 5       # 最小安全值

        print(f"  🔍 使用包络定心法 (窗口大小: {huge_window})")
        
        # 得到包络曲线
        envelope_curve = savgol_filter(norm_intensity, huge_window, 2)
        # 找包络的最高点，而不是原始数据的最高点
        fit_center_idx = int(np.argmax(envelope_curve))
        
        print(f"     -> 找到物理中心 Pixel: {fit_center_idx}")

        # 构建物理坐标
        x_meters = (pixels - fit_center_idx) * PIXEL_SIZE

        # 4. FFT 估算 d
        lam = keV2m(ENER)
        d_fft = estimate_d_via_fft(norm_intensity, PIXEL_SIZE, FIXED_L_METERS, lam)
        print(f"     -> FFT 预估 d = {d_fft*1e6:.2f} um")

        # 5. 设置拟合范围 (截取中心数据)
        period_est_px = (lam * FIXED_L_METERS / d_fft) / PIXEL_SIZE
        half_w = int(period_est_px * 12)
        s, e = max(0, fit_center_idx - half_w), min(len(norm_intensity), fit_center_idx + half_w)
        x_fit, y_fit = x_meters[s:e], norm_intensity[s:e]

        # 6. 拟合配置
        # p0: [A, mu, B, offset, d, a]
        # 注意：这里 offset 初始设为 0，因为我们已经通过 x_meters 减去了中心
        # 但允许 offset 在 ±半个周期 内微调，以对齐相位
        p0 = [0.5, 0.5, 0, 0, d_fft, SLIT_WIDTH_A_GUESS] 
        
        d_min, d_max = d_fft * 0.8, d_fft * 1.2
        if d_fft == SLIT_DIST_D_GUESS: d_min, d_max = SLIT_DIST_D_GUESS*0.5, SLIT_DIST_D_GUESS*1.5

        # 限制 offset 微调范围 (比如说 ±20um)
        bounds = (
            [0,      0,   0,      -20e-6, d_min, 0.1e-6], 
            [np.inf, 1.0, np.inf,  20e-6, d_max, 50e-6]
        )
        
        try:
            popt, _ = curve_fit(gaussian_model_fixed_L_fit_d_and_a, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=10000)
            A_fit, V_fit, B_fit, off_fit, d_final, a_final = popt
            
            Lc_m = np.sqrt(-d_final**2 / (2 * np.log(V_fit))) if 0 < V_fit < 1 else 0
            y_pred = gaussian_model_fixed_L_fit_d_and_a(x_fit, *popt)
            r2 = calculate_r_squared(y_fit, y_pred)

            # 绘图
            plt.figure(figsize=(10, 6))
            plt.plot(x_meters*1e3, norm_intensity, 'k.', ms=2, alpha=0.3, label='原始数据')
            # 绘制包络线供参考 (虚线)
            plt.plot(x_meters*1e3, envelope_curve, 'g--', lw=1, alpha=0.5, label='Sinc包络(参考)')
            plt.plot(x_meters*1e3, gaussian_model_fixed_L_fit_d_and_a(x_meters, *popt), 'r-', lw=1.5, label='拟合曲线')
            
            info_txt = (
                f"文件: {name_no_ext}\n"
                f"----------------------\n"
                f"可见度 (μ)  = {V_fit:.4f}\n"
                f"拟合优度 $R^2$ = {r2:.4f}\n"
                f"反推双缝 d  = {d_final*1e6:.2f} μm\n"
                f"反推单缝 a  = {a_final*1e6:.2f} μm\n"
                f"相干长度 Lc = {Lc_m*1e6:.2f} μm"
            )
            bg_color = 'wheat' if r2 > 0.8 else 'lightpink'
            plt.text(0.02, 0.95, info_txt, transform=plt.gca().transAxes,
                     fontsize=11, va='top', bbox=dict(boxstyle='round', facecolor=bg_color, alpha=0.6))
            
            plt.title(f"Method 3 包络定心法: {name_no_ext}")
            plt.xlabel("位置 (mm) [相对包络中心]")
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
    print(f"🚀 SIF 分析流水线 (包络定心 + FFT 锁频)")
    print(f"   策略: 1. 大窗口平滑找包络中心 (抵抗杂光)")
    print(f"         2. FFT 找条纹周期 (抵抗低对比度)")
    print(f"{'='*60}\n")

    root = tk.Tk()
    root.withdraw()
    files = filedialog.askopenfilenames(title="选择 SIF 文件", filetypes=[("Andor SIF", "*.sif"), ("All", "*.*")])
    root.destroy()

    if files:
        base_dir = os.path.dirname(files[0])
        result_root = os.path.join(base_dir, "Pipeline_Results_EnvCenter")
        for sd in ["01_Converted_TIF", "02_Preview_PNG", "03_Extracted_Data", "04_Fitting_Result"]:
            os.makedirs(os.path.join(result_root, sd), exist_ok=True)
            
        success = sum(process_pipeline(f, result_root) for f in files)
        print(f"\n🎉 完成: {success}/{len(files)}")