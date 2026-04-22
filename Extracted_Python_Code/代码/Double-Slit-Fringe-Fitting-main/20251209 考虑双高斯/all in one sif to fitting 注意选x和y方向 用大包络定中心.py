import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
from scipy.optimize import curve_fit
import tkinter as tk
from tkinter import filedialog

# ================= 配置 =================
ENER = 0.0918       
SLIT_WIDTH_A = 2e-6   
SLIT_DIST_D  = 30e-6    
PIXEL_SIZE   = 6.5e-6   

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
# =======================================

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def double_slit_model(x_data, A, mu, B, x_offset_m, L_fit):
    lam = keV2m(ENER)
    x_shifted = x_data - x_offset_m
    cos_term = np.cos((2 * np.pi * x_shifted * SLIT_DIST_D) / (lam * L_fit))
    fringe_term = 1.0 + mu * cos_term
    with np.errstate(divide='ignore', invalid='ignore'):
        sinc_val = np.sinc((x_shifted * SLIT_WIDTH_A) / (lam * L_fit))
    envelope_term = sinc_val**2
    return A * fringe_term * envelope_term + B

def find_symmetric_center(y_vals):
    """
    【核心逻辑】
    不找最高点，而是找所有显著波峰的'中间那个峰'。
    """
    # 1. 找峰：高度至少是最大值的 40%
    threshold = np.max(y_vals) * 0.4
    peaks, _ = find_peaks(y_vals, height=threshold, distance=10)
    
    if len(peaks) == 0:
        return np.argmax(y_vals) # 没峰，回退到最大值
    
    # 2. 按位置排序
    peaks = np.sort(peaks)
    
    # 3. 选最中间的那个 (Median Peak)
    # 比如找到 5 个峰，取第 3 个；找到 4 个峰，取第 2 个
    mid_index = len(peaks) // 2
    center_idx = peaks[mid_index]
    
    return center_idx

def fit_from_csv():
    root = tk.Tk(); root.withdraw()
    files = filedialog.askopenfilenames(title="选择 CSV 文件进行拟合", filetypes=[("CSV", "*.csv")])
    root.destroy()
    if not files: return

    base_dir = os.path.dirname(files[0])
    res_dir = os.path.join(base_dir, "00_Symmetric_Fitting_Results")
    if not os.path.exists(res_dir): os.makedirs(res_dir)

    for f in files:
        try:
            name = os.path.splitext(os.path.basename(f))[0]
            df = pd.read_csv(f)
            if 'Intensity' not in df.columns: continue
            
            y_data = df['Intensity'].values
            y_norm = y_data / np.max(y_data)
            pixels = np.arange(len(y_norm))

            # --- 1. 对称选峰定中心 ---
            # 平滑一下再找峰，防止噪点
            y_smooth = savgol_filter(y_norm, 11, 2)
            center_idx = find_symmetric_center(y_smooth)
            
            # 构建物理坐标
            x_meters = (pixels - center_idx) * PIXEL_SIZE

            # --- 2. 估算 L ---
            lam = keV2m(ENER)
            peaks, _ = find_peaks(y_smooth, height=0.4, distance=10)
            if len(peaks) > 1:
                # 算平均峰间距
                avg_px_dist = np.mean(np.diff(peaks))
                L_rough = (avg_px_dist * PIXEL_SIZE * SLIT_DIST_D) / lam
            else:
                L_rough = 1.0

            # --- 3. 拟合 ---
            # 严格限制 x_offset，不让它乱跑 (只允许偏移 ±0.5 个周期)
            fringe_period = (lam * L_rough) / SLIT_DIST_D
            p0 = [0.9, 0.5, 0, 0, L_rough]
            bounds = (
                [0, 0, 0, -fringe_period*0.5, L_rough*0.8],
                [np.inf, 1.0, 0.5, fringe_period*0.5, L_rough*1.2]
            )

            # 截取中心段拟合，提高速度和准确度
            roi_radius = int(len(y_norm)/4) # 只取中间一半的数据来算
            s, e = max(0, center_idx - roi_radius), min(len(y_norm), center_idx + roi_radius)
            
            popt, _ = curve_fit(double_slit_model, x_meters[s:e], y_norm[s:e], p0=p0, bounds=bounds, maxfev=8000)
            
            A_f, V_f, B_f, off_f, L_f = popt
            Lc_m = np.sqrt(-SLIT_DIST_D**2 / (2 * np.log(V_f))) if 0 < V_f < 1 else 0
            
            # 计算全图 R^2
            y_pred = double_slit_model(x_meters, *popt)
            ss_res = np.sum((y_norm - y_pred)**2)
            ss_tot = np.sum((y_norm - np.mean(y_norm))**2)
            r2 = 1 - (ss_res / ss_tot)

            # --- 4. 绘图 ---
            plt.figure(figsize=(10, 6))
            plt.plot(x_meters*1e3, y_norm, 'k.', ms=3, alpha=0.3, label='原始数据')
            plt.plot(x_meters*1e3, y_pred, 'r-', lw=1.5, label='拟合曲线')
            
            # 标记中心
            plt.axvline(0, color='blue', ls='--', alpha=0.5, label='定位中心')

            info = (f"文件: {name}\n"
                    f"可见度: {V_f:.4f}\n"
                    f"拟合优度: {r2:.4f}\n"
                    f"反推 L: {L_f:.4f} m\n"
                    f"相干长度: {Lc_m*1e6:.2f} um")
            
            plt.text(0.02, 0.95, info, transform=plt.gca().transAxes, va='top', 
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.title(f"对称选峰拟合: {name}")
            plt.legend()
            plt.savefig(os.path.join(res_dir, name + "_FIT.png"), dpi=120)
            plt.close()
            print(f"✅ 拟合成功: {name} (V={V_f:.3f})")

        except Exception as e:
            print(f"❌ 失败 {f}: {e}")

if __name__ == "__main__":
    fit_from_csv()