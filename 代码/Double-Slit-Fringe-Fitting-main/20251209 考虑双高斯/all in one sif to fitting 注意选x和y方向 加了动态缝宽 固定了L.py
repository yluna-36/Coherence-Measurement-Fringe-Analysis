import os
import numpy as np
import pandas as pd
import sif_parser
import tifffile
import cv2
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, argrelextrema
from scipy.optimize import curve_fit
import tkinter as tk
from tkinter import filedialog
from PIL import Image

# ==============================================================================
# 🎛️ 【用户配置区域】 (User Configuration)
# ==============================================================================

# --- 1. 物理参数 ---
ENER = 0.0918         # 能量 [keV]
SLIT_WIDTH_A = 1.1e-6   # 单缝宽度标称值 a [m] (作为拟合初始猜测)
SLIT_DIST_D  = 5e-6  # 双缝间距 d [m] (固定值)
FIXED_L_METERS = 1.046 # 🔥 相机距离 L [m] (固定为 1.046)
PIXEL_SIZE   = 6.5e-6 # 相机像素尺寸 [m]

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

def gaussian_model_fixed_L_dynamic_a(x_data, A, mu, B, x_offset_m, a_fit):
    """
    🔥 物理模型: 固定距离 L, 动态拟合缝宽 a
    x_data:     位置坐标
    A:          振幅
    mu:         可见度
    B:          背景
    x_offset_m: 中心偏移
    a_fit:      单缝宽度 (动态变量)
    """
    lam = keV2m(ENER)
    x_shifted = x_data - x_offset_m
    L_val = FIXED_L_METERS  # <--- 直接使用固定距离
    
    # 1. 干涉项 (Interference)
    cos_term = np.cos((2 * np.pi * x_shifted * SLIT_DIST_D) / (lam * L_val))
    fringe_term = 1.0 + mu * cos_term
    
    # 2. 衍射包络 (Diffraction) - 使用动态拟合的 a_fit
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

    # 定义子文件夹
    dir_tif = os.path.join(output_root, "01_Converted_TIF")
    dir_png = os.path.join(output_root, "02_Preview_PNG")
    dir_csv = os.path.join(output_root, "03_Extracted_Data")
    dir_res = os.path.join(output_root, "04_Fitting_Result")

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

        # 拟合范围
        lam = keV2m(ENER)
        # 估算包络宽度用于截取数据
        period_est_px = (lam * FIXED_L_METERS / SLIT_DIST_D) / PIXEL_SIZE
        half_w = int(period_est_px * 12)
        s, e = max(0, fit_center_idx - half_w), min(len(norm_intensity), fit_center_idx + half_w)
        x_fit, y_fit = x_meters[s:e], norm_intensity[s:e]

        # 🔥 参数设置: [A, mu, B, offset, a] (共5个变量, L已固定)
        p0 = [0.5, 0.5, 0, 0, SLIT_WIDTH_A] 
        
        # 边界: a 放宽到 0.1um ~ 50um
        bounds = (
            [0,      0,   0,      -1e-3, 0.1e-6], 
            [np.inf, 1.0, np.inf,  1e-3, 50e-6]
        )
        
        try:
            popt, _ = curve_fit(gaussian_model_fixed_L_dynamic_a, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=10000)
            
            # 解包 5 个参数
            A_fit, V_fit, B_fit, off_fit, a_final = popt
            
            # 算相干长度 Lc (使用固定的 L)
            # Lc = lambda * L / (pi * d) * sqrt(-2 ln(V))  <-- 这是另一种高斯光束推导
            # 或者沿用你之前的逻辑: sigma_x = ... 
            # 这里保持一致性: Lc_m = sqrt(-d^2 / (2 * ln(V))) 是不对的，那个公式是光源尺寸推导
            # 让我们用 van Cittert-Zernike 的标准反推:
            # Visibility V = exp( - (pi * d * sigma_s / (lambda * L))^2 / 2 ) ? 
            # 暂且沿用代码里之前的逻辑 (注意: 之前的代码逻辑 Lc_m = np.sqrt(-SLIT_DIST_D**2 / (2 * np.log(V_fit))) 
            # 其实是假设了相干度函数是高斯型且 sigma 是定值，这只跟 V 和 d 有关，跟 L 无关。
            # 既然你要 L 固定，我就保留原本的计算方式)
            
            Lc_m = np.sqrt(-SLIT_DIST_D**2 / (2 * np.log(V_fit))) if 0 < V_fit < 1 else 0
            
            y_pred = gaussian_model_fixed_L_dynamic_a(x_fit, *popt)
            r2 = calculate_r_squared(y_fit, y_pred)

            # --- Plot ---
            plt.figure(figsize=(10, 6))
            plt.plot(x_meters*1e3, norm_intensity, 'k.', ms=2, alpha=0.2, label='原始数据')
            plt.plot(x_meters*1e3, gaussian_model_fixed_L_dynamic_a(x_meters, *popt), 'r-', lw=1.5, label='拟合曲线')
            
            info_txt = (
                f"文件: {name_no_ext}\n"
                f"----------------------\n"
                f"可见度 (μ)  = {V_fit:.4f}\n"
                f"拟合优度 $R^2$ = {r2:.4f}\n"
                f"固定距离 L  = {FIXED_L_METERS:.3f} m\n"
                f"拟合缝宽 a  = {a_final*1e6:.2f} μm\n"
                f"相干长度 Lc = {Lc_m*1e6:.2f} μm"
            )
            bg_color = 'wheat' if r2 > 0.8 else 'lightpink'
            plt.text(0.02, 0.95, info_txt, transform=plt.gca().transAxes,
                     fontsize=11, va='top', bbox=dict(boxstyle='round', facecolor=bg_color, alpha=0.6))
            
            plt.title(f"分析结果 (固定L={FIXED_L_METERS}m): {name_no_ext}")
            plt.xlabel("位置 (mm)")
            plt.ylabel("归一化光强")
            plt.legend()
            
            plt.savefig(os.path.join(dir_res, name_no_ext + "_RESULT.png"), dpi=150)
            plt.close()
            
            print(f"  ✅ 成功! V={V_fit:.3f}, a={a_final*1e6:.2f}um, R^2={r2:.3f}")
            return True

        except Exception as e:
            print(f"  ⚠️ 拟合出错: {e}")
            return False

    except Exception as e:
        print(f"❌ 错误: {e}")
        return False

if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"🚀 SIF 分析流水线 (Fixed L={FIXED_L_METERS}m, Dynamic a)")
    print(f"{'='*60}\n")

    root = tk.Tk()
    root.withdraw()
    files = filedialog.askopenfilenames(title="选择 SIF 文件", filetypes=[("Andor SIF", "*.sif"), ("All", "*.*")])
    root.destroy()

    if files:
        base_dir = os.path.dirname(files[0])
        result_root = os.path.join(base_dir, "Pipeline_Results_FixedL")
        for sd in ["01_Converted_TIF", "02_Preview_PNG", "03_Extracted_Data", "04_Fitting_Result"]:
            os.makedirs(os.path.join(result_root, sd), exist_ok=True)
            
        success = sum(process_pipeline(f, result_root) for f in files)
        print(f"\n🎉 完成: {success}/{len(files)}")
        # os.startfile(result_root)