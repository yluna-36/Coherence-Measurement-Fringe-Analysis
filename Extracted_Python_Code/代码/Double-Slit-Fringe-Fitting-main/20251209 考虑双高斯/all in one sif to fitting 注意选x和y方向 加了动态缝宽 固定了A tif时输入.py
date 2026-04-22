import os
import numpy as np
import pandas as pd
import tifffile
import cv2
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit
import tkinter as tk
from tkinter import filedialog
from PIL import Image

# ==============================================================================
# 🎛️ 【用户配置区域】 (User Configuration)
# ==============================================================================

# --- 1. 物理参数 ---
ENER = 0.0918          # 能量 [keV]
FIXED_SLIT_WIDTH_A = 1.1e-6  # 🔥 固定单缝宽度 a [m] (值为 1.1 um)
SLIT_DIST_D  = 15e-6    # 双缝间距 d [m] (固定值)
L_GUESS      = 1.046   # 相机距离 L [m] (作为拟合的初始猜测值)
PIXEL_SIZE   = 6.5e-6  # 相机像素尺寸 [m]

# --- 2. 图像处理参数 ---
CUT_DIRECTION = 'Y'     # 'X' 或 'Y' (X: 横向切, Y: 纵向切)
INTEGRATION_WIDTH = 2   # 切片积分半宽

# --- 3. 绘图设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei'] # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False   # 用来正常显示负号

# ==============================================================================
# 🛠️ 核心功能函数库
# ==============================================================================

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def normalize_to_8bit(data):
    """将数据归一化到 0-255 用于预览"""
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

def gaussian_model_fixed_a_dynamic_L(x_data, A, mu, B, x_offset_m, L_fit):
    """
    🔥 物理模型: 固定缝宽 a, 动态拟合距离 L
    x_data:     位置坐标
    A:          振幅
    mu:         可见度
    B:          背景
    x_offset_m: 中心偏移
    L_fit:      相机距离 (动态变量)
    """
    lam = keV2m(ENER)
    x_shifted = x_data - x_offset_m
    a_val = FIXED_SLIT_WIDTH_A  # <--- 使用固定缝宽
    
    # 1. 干涉项 (Interference) - 周期取决于 L_fit
    cos_term = np.cos((2 * np.pi * x_shifted * SLIT_DIST_D) / (lam * L_fit))
    fringe_term = 1.0 + mu * cos_term
    
    # 2. 衍射包络 (Diffraction) - 包络宽度也取决于 L_fit (和固定的 a)
    sinc_val = np.sinc((x_shifted * a_val) / (lam * L_fit)) 
    envelope_term = sinc_val**2
    
    return A * fringe_term * envelope_term + B

# ==============================================================================
# 🚀 单个文件全流程处理
# ==============================================================================
def process_pipeline(file_path, output_root):
    filename = os.path.basename(file_path)
    name_no_ext = os.path.splitext(filename)[0]
    print(f"\n🔵 正在处理: {filename}")

    dir_png = os.path.join(output_root, "01_Preview_PNG")
    dir_csv = os.path.join(output_root, "02_Extracted_Data")
    dir_res = os.path.join(output_root, "03_Fitting_Result")

    try:
        # 1. Load TIF Data
        try:
            data = tifffile.imread(file_path)
        except Exception as e:
            print(f"  ⚠️ 读取TIF失败，尝试使用PIL: {e}")
            data = np.array(Image.open(file_path))

        if data.ndim == 3:
            if data.shape[0] < data.shape[2]: 
                data = data[0, :, :]
            else: 
                data = data[:, :, 0]
        
        data_float = data.astype(np.float64)
        data_u16 = np.clip(data_float, 0, 65535).astype(np.uint16)

        # 2. Preview PNG
        Image.fromarray(normalize_to_8bit(data_u16)).save(os.path.join(dir_png, name_no_ext + "_preview.png"))

        # 3. Extract Profile
        blurred = cv2.GaussianBlur(data_float, (5, 5), 0)
        minVal, maxVal, minLoc, maxLoc = cv2.minMaxLoc(blurred)
        cx, cy = maxLoc

        if CUT_DIRECTION == 'X':
            y_s, y_e = max(0, cy - INTEGRATION_WIDTH), min(data.shape[0], cy + INTEGRATION_WIDTH + 1)
            profile = np.mean(data_float[y_s:y_e, :], axis=0)
        else:
            x_s, x_e = max(0, cx - INTEGRATION_WIDTH), min(data.shape[1], cx + INTEGRATION_WIDTH + 1)
            profile = np.mean(data_float[:, x_s:x_e], axis=1)

        pd.DataFrame({'Pixel': np.arange(len(profile)), 'Intensity': profile}).to_csv(
            os.path.join(dir_csv, name_no_ext + ".csv"), index=False)

        # 4. Fitting
        counts = profile
        pixels = np.arange(len(counts))
        if np.max(counts) == 0: return False
            
        norm_intensity = counts / np.max(counts)

        # A. 找拟合中心
        win_len = int(len(norm_intensity) * 0.05) | 1
        smoothed = savgol_filter(norm_intensity, max(5, win_len), 2)
        fit_center_idx = int(np.argmax(smoothed))
        x_meters = (pixels - fit_center_idx) * PIXEL_SIZE

        # B. 确定拟合范围 (使用猜测的 L 来估算周期)
        lam = keV2m(ENER)
        period_est_px = (lam * L_GUESS / SLIT_DIST_D) / PIXEL_SIZE
        half_w = int(period_est_px * 12) 
        
        # 🔥 不再挖孔，直接使用连续的 ROI
        s = max(0, fit_center_idx - half_w)
        e = min(len(norm_intensity), fit_center_idx + half_w)
        
        x_fit = x_meters[s:e]
        y_fit = norm_intensity[s:e]

        if len(x_fit) < 10:
            print("  ⚠️ 有效数据点过少，跳过拟合。")
            return False

        # 5. Fitting Process
        # 参数: [A, mu, B, offset, L_fit]
        p0 = [0.5, 0.5, 0, 0, L_GUESS] 
        
        # 边界: L 放宽到 0.1m ~ 5m (根据实际情况调整)
        bounds = (
            [0,      0,   0,      -1e-3, 0.1], 
            [np.inf, 1.0, np.inf,  1e-3, 5.0]
        )
        
        try:
            # 拟合
            popt, _ = curve_fit(gaussian_model_fixed_a_dynamic_L, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=10000)
            
            # 解包参数
            A_fit, V_fit, B_fit, off_fit, L_final = popt
            
            # 计算相干长度 Lc (注意: 这里 Lc 公式里用的是 拟合出来的 L_final 还是理论值？通常 V 是核心)
            # Lc = lambda * L / (pi * d) * sqrt(-2 ln(V))  <-- 高斯光束推导
            # 这里沿用之前的逻辑，只通过 V 计算等效的横向相干长度参数
            # 如果用简单的 Van Cittert-Zernike: V = |gamma|. 
            Lc_m = np.sqrt(-SLIT_DIST_D**2 / (2 * np.log(V_fit))) if 0 < V_fit < 1 else 0
            
            y_pred = gaussian_model_fixed_a_dynamic_L(x_fit, *popt)
            r2 = calculate_r_squared(y_fit, y_pred)

            # --- Plotting ---
            plt.figure(figsize=(10, 6))
            
            # 画原始数据
            plt.plot(x_fit*1e3, y_fit, 'k.', ms=3, alpha=0.3, label='原始数据 (Raw)')
            
            # 画拟合曲线 (更密集的点)
            x_dense = np.linspace(x_fit[0], x_fit[-1], 1000)
            y_dense = gaussian_model_fixed_a_dynamic_L(x_dense, *popt)
            plt.plot(x_dense*1e3, y_dense, 'r-', lw=1.5, label='拟合曲线 (Fit)')
            
            info_txt = (
                f"文件: {name_no_ext}\n"
                f"----------------------\n"
                f"可见度 (μ)  = {V_fit:.4f}\n"
                f"拟合优度 $R^2$ = {r2:.4f}\n"
                f"固定缝宽 a  = {FIXED_SLIT_WIDTH_A*1e6:.2f} μm\n"
                f"拟合距离 L  = {L_final:.4f} m\n"
                f"相干长度 Lc = {Lc_m*1e6:.2f} μm"
            )
            bg_color = 'wheat' if r2 > 0.8 else 'lightpink'
            plt.text(0.02, 0.95, info_txt, transform=plt.gca().transAxes,
                     fontsize=11, va='top', bbox=dict(boxstyle='round', facecolor=bg_color, alpha=0.6))
            
            plt.title(f"分析结果 (Fixed a={FIXED_SLIT_WIDTH_A*1e6}um): {name_no_ext}")
            plt.xlabel("位置 (mm)")
            plt.ylabel("归一化光强")
            plt.legend()
            
            plt.savefig(os.path.join(dir_res, name_no_ext + "_RESULT.png"), dpi=150)
            plt.close()
            
            print(f"  ✅ 成功! V={V_fit:.3f}, L={L_final:.4f}m, R^2={r2:.3f}")
            return True

        except Exception as e:
            print(f"  ⚠️ 拟合运算出错: {e}")
            return False

    except Exception as e:
        print(f"❌ 读取或处理文件错误: {e}")
        return False

if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"🚀 TIF 分析流水线 (Fixed a=1.1um, Dynamic L, No Hole)")
    print(f"{'='*60}\n")

    root = tk.Tk()
    root.withdraw()
    files = filedialog.askopenfilenames(
        title="选择 TIF 图像文件", 
        filetypes=[("TIFF Images", "*.tif *.tiff"), ("All Files", "*.*")]
    )
    root.destroy()

    if files:
        base_dir = os.path.dirname(files[0])
        result_root = os.path.join(base_dir, "Pipeline_Results_Fixed_a_1.1um")
        
        for sd in ["01_Preview_PNG", "02_Extracted_Data", "03_Fitting_Result"]:
            os.makedirs(os.path.join(result_root, sd), exist_ok=True)
            
        success_count = sum(process_pipeline(f, result_root) for f in files)
        print(f"\n🎉 处理完成: 成功 {success_count} / 总计 {len(files)}")
        
        try:
            os.startfile(result_root)
        except:
            pass