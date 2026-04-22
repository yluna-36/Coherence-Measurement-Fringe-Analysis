import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, argrelextrema
from scipy.optimize import curve_fit
import tkinter as tk
from tkinter import filedialog
import os

# ==============================================================================
# 1. 物理参数设置
# ==============================================================================
ener = 0.0918      # [keV]
a = 1.1e-6         # 单缝宽度 [m]
d = 5e-6           # 双缝间距 [m]
L_initial_guess = 1.0  # 初始猜测距离 [m]
detec_pixel_size = 6.5e-6  # 像素尺寸 [m]

print(f"{'='*40}")
print(f"动态周期调整模式 (Dynamic L Fit)")
print(f"  d: {d*1e6} um, a: {a*1e6} um")
print(f"{'='*40}")

# ==============================================================================
# 工具函数
# ==============================================================================
def select_file_gui():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(title="选择 CSV 文件", filetypes=[("CSV Files", "*.csv")])
    root.destroy()
    return file_path

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

# ==============================================================================
# 主逻辑
# ==============================================================================
csv_file_path = select_file_gui()
if not csv_file_path: raise SystemExit(0)

print(f"读取: {os.path.basename(csv_file_path)}")
img_data = pd.read_csv(csv_file_path)

# 读取强度数据
if 'Gray_Value' in img_data.columns: counts = np.array(img_data['Gray_Value'])
elif 'Intensity' in img_data.columns: counts = np.array(img_data['Intensity'])
else: counts = np.array(img_data.iloc[:, -1])

pixels = np.arange(len(counts))
norm_intensity = counts / np.max(counts)

# --- 1. 找中心 (抗噪) ---
print("正在定位中心...")
window_len = int(len(norm_intensity) * 0.05)
if window_len % 2 == 0: window_len += 1
smoothed_for_center = savgol_filter(norm_intensity, max(5, window_len), polyorder=2)
central_idx = int(np.argmax(smoothed_for_center))
print(f"  > 中心位置: {central_idx}")

# --- 2. 粗略估算 L (作为拟合的初值) ---
maxs = argrelextrema(smoothed_for_center, np.greater, order=10)[0]
if len(maxs) >= 2:
    diffs = np.diff(maxs)
    px_period = np.median(diffs)
    lam = keV2m(ener)
    # 粗算一下 L，给拟合程序一个起跑线
    L_rough = (px_period * detec_pixel_size * d) / lam
    print(f"  > 粗算 L ≈ {L_rough:.4f} m (将在拟合中精修)")
else:
    L_rough = 1.0
    print("  > [警告] 无法估算周期，使用默认 L=1.0")

# --- 3. 构造物理坐标 ---
# 此时 x 只是基于像素和像素大小的“相对物理尺寸”，真正的 L 还没定
x = (pixels - central_idx) * detec_pixel_size

# --- 4. 定义拟合函数 (注意：L 现在是一个变量！) ---
def gaussian_model_dynamic_L(x_data, A, mu, B, x_offset_m, L_fit):
    """
    现在的输入参数里多了 L_fit，允许算法调整距离(即调整周期)
    """
    lam = keV2m(ener)
    x_shifted = x_data - x_offset_m
    
    # 干涉项: 周期由 L_fit 决定
    # cos(2*pi*x*d / (lambda * L))
    cos_term = np.cos((2 * np.pi * x_shifted * d) / (lam * L_fit))
    fringe_term = 1.0 + mu * cos_term
    
    # 衍射包络: 宽度也由 L_fit 决定
    sinc_val = np.sinc((x_shifted * a) / (lam * L_fit)) 
    envelope_term = sinc_val**2
    
    return A * fringe_term * envelope_term + B

# --- 5. 准备拟合 ---
# 选取拟合范围 (左右各取一段)
period_px_est = (keV2m(ener) * L_rough / d) / detec_pixel_size
window_half = int(period_px_est * 12) # 范围大一点，让周期效应更明显
s = max(0, central_idx - window_half)
e = min(len(norm_intensity), central_idx + window_half)

x_fit = x[s:e]
y_fit = norm_intensity[s:e]

print("\n--- 开始动态拟合 (同时优化 A, V, Offset, L) ---")

# 初始猜测 [A, mu, B, x_offset, L]
p0 = [np.max(y_fit)/2, 0.5, 0, 0, L_rough] 

# 限制范围
# L 允许在粗算值的基础上波动 +/- 20%
L_min = L_rough * 0.8
L_max = L_rough * 1.2
bounds = (
    [0,       0,   0,   -1e-3, L_min], 
    [np.inf, 1.0, np.inf, 1e-3, L_max]
)

try:
    popt, pcov = curve_fit(gaussian_model_dynamic_L, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=10000)
    
    A_fit, V_fit, B_fit, x_off_fit, L_final = popt
    
    # 计算相干长度
    if 0 < V_fit < 1:
        Lc_m = np.sqrt(-d**2 / (2 * np.log(V_fit)))
        Lc_str = f"{Lc_m*1e6:.3f} um"
    else:
        Lc_str = "N/A"

    print(f"{'='*30}")
    print(f"最终结果 (Final Results):")
    print(f"  可见度 V (mu) : {V_fit:.4f}")
    print(f"  相干长度 Lc   : {Lc_str}")
    print(f"  精修后的 L    : {L_final:.4f} m (原粗算: {L_rough:.4f})")
    print(f"  中心偏移      : {x_off_fit*1e6:.2f} um")
    print(f"{'='*30}")

    # --- 6. 绘图 ---
    plt.figure(figsize=(12, 7))
    
    # 原始数据
    plt.plot(x*1e3, norm_intensity, 'k-', alpha=0.3, label='Observed Data') 
    
    # 拟合曲线 (使用精修后的 L_final)
    y_final_curve = gaussian_model_dynamic_L(x, *popt)
    
    plt.plot(x*1e3, y_final_curve, 'r-', linewidth=1.5, 
             label=f'Dynamic Fit\nV={V_fit:.3f}, L={L_final:.3f}m')
    
    plt.title(f"Dynamic L Fitting (d={d*1e6}um)\nNotice how peaks align at edges now")
    plt.xlabel("Position (mm)")
    plt.ylabel("Intensity")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"拟合失败: {e}")