import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema, savgol_filter
from scipy.interpolate import UnivariateSpline
import os
import sys
from scipy.optimize import curve_fit

# 【修改说明】
# 由于 macOS 系统自带 Python 的 tkinter 库存在严重兼容性 Bug (导致 zsh abort)，
# 此处移除了 tkinter 相关的导入，改为使用 input() 让用户拖拽文件。

##################################################################################
# 读取观测强度分布（改为终端拖拽方式）

print("\n" + "="*60)
print("【macOS 兼容模式】")
print("由于系统 Python 的图形界面库存在已知 Bug，已自动切换为拖拽模式。")
print("请将你要分析的 CSV 文件直接【拖拽】到这个终端窗口里，然后按回车。")
print("="*60 + "\n")

# 获取用户输入
csv_file_path = input("请拖入文件并回车: ").strip()

# 【关键处理】处理终端拖入文件路径时可能带有的引号和转义符
# 1. 去除首尾的引号（单引号或双引号）
if len(csv_file_path) > 1 and (
    (csv_file_path.startswith('"') and csv_file_path.endswith('"')) or 
    (csv_file_path.startswith("'") and csv_file_path.endswith("'"))
):
    csv_file_path = csv_file_path[1:-1]

# 2. 去除 macOS 终端路径中常见的反斜杠转义（例如 "My\ Folder" 变成 "My Folder"）
#    注意：Python 的 open() 函数通常不需要反斜杠转义空格
csv_file_path = csv_file_path.replace(r'\ ', ' ')

# 检查文件是否存在
if not csv_file_path or not os.path.exists(csv_file_path):
    print(f"\n[错误] 找不到文件: {csv_file_path}")
    print("请确保你拖入的是有效的文件路径。程序已退出。")
    raise SystemExit(1)

print(f"成功加载文件: {csv_file_path}")

img_data = pd.read_csv(csv_file_path)

pixels = np.array(img_data['Distance_(_)'])
counts = np.array(img_data['Gray_Value'])

norm_intensity = counts / np.linalg.norm(counts)
central_idx = int(np.argmax(norm_intensity))  # 以观测曲线全局最大值为中心索引

# 图1：观测强度曲线（来自CSV）
plt.figure(figsize=(10, 6))
plt.plot(pixels, norm_intensity, c='k', label=f'Observed: {os.path.basename(csv_file_path)}')
plt.xlabel('Pixel Number')
plt.ylabel('Intensity (a.u.)')
plt.title(f'Observed intensity profile\n{os.path.basename(csv_file_path)}')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

#################################################################################
# 初始化系统参数
def keV2m(keV):
    """Converts Photon Energy [keV] to wavelength [m]."""
    wl = 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998
    return wl

ener = 0.0918  # keV
I_0 = 1
a = 1.1e-6  # slit width in m

# -----------------------------------------------------------------
# 【【【*** 自动判断 d 参数 ***】】】
filename_lower = os.path.basename(csv_file_path).lower()

if "5um" in filename_lower:
    d = 5e-6
    print(f"[参数自动设置] 检测到文件名包含 '5um'，已设置 d = {d*1e6:.1f} um。")
elif "10um" in filename_lower:
    d = 10e-6
    print(f"[参数自动设置] 检测到文件名包含 '10um'，已设置 d = {d*1e6:.1f} um。")
else:
    d = 5e-6 
    print(f"[注意] 文件名未包含明确的 5um/10um 标识。默认使用 d = {d*1e6:.1f} um。请确认！")
# -----------------------------------------------------------------

L = 1  # slit to detector distance in m (initial guess)
detec_pixel_size = 6.5e-6  # pixel size in m (fixed)

# --- 辅助函数：周期估算 ---
def _estimate_pixel_period_px(series, smooth=True, order=6):
    if smooth:
        window_length = max(11, (len(series) // 50) * 2 + 1)
        if window_length % 2 == 0: window_length += 1
        sm = savgol_filter(series, window_length, polyorder=3)
    else:
        sm = series
    mins = np.sort(argrelextrema(sm, np.less, order=order)[0])
    if len(mins) == 0: return None
    c = int(np.argmax(sm))
    left = mins[mins < c]
    right = mins[mins > c]
    if len(left) == 0 or len(right) == 0: return None
    return int(right[0] - left[-1])

def _estimate_peripheral_period_px(series, smooth=True, order=6, exclude_margin_px=250):
    if smooth:
        window_length = max(11, (len(series) // 50) * 2 + 1)
        if window_length % 2 == 0: window_length += 1
        sm = savgol_filter(series, window_length, polyorder=3)
    else:
        sm = series
    c = int(np.argmax(sm))
    mins_all = np.sort(argrelextrema(sm, np.less, order=order)[0])
    left = mins_all[mins_all < c - exclude_margin_px]
    right = mins_all[mins_all > c + exclude_margin_px]
    candidates = []
    if left.size >= 2: candidates.append(np.median(np.diff(left)))
    if right.size >= 2: candidates.append(np.median(np.diff(right)))
    if len(candidates) == 0: return None 
    return int(float(np.mean(candidates)))

# --- L标定流程 ---
USE_PERIPHERAL_FOR_L = True

_px_period_center = _estimate_pixel_period_px(norm_intensity) 
_px_period_periph = _estimate_peripheral_period_px(norm_intensity, exclude_margin_px=250)

_px_period = _px_period_periph if (USE_PERIPHERAL_FOR_L and _px_period_periph) else _px_period_center

if _px_period and _px_period > 0:
    lam = keV2m(ener)
    observed_period_m = _px_period * detec_pixel_size
    L_calibrated = observed_period_m * d / lam
    print(f"--- L Calibration ---")
    print(f"Estimated pixel period = {_px_period} px")
    print(f"Observed physical period Δx = {observed_period_m*1e6:.3f} μm")
    print(f"Calibrated L = {L_calibrated:.6f} m (initial guess was {L:.1f} m)")
    L = float(L_calibrated)
else:
    print("[Warning] Failed to estimate pixel period automatically. Keeping initial L.")

# 采用“数据驱动”的x：与CSV等长、以观测中心峰为零点
x = (np.arange(len(pixels)) - central_idx) * detec_pixel_size + 1e-9

def coh_inter_patt(x):
    lam = keV2m(ener)
    sinq_part = ((np.sin((np.pi * x * a) / (lam * L)) / ((np.pi * x * a) / (lam * L))))** 2
    sinq_part = np.nan_to_num(sinq_part, nan=1)
    inter_pat = I_0 * (np.cos((np.pi * x * d) / (lam * L)) ** 2) * sinq_part
    return inter_pat

inter_pat = coh_inter_patt(x)
max_vals = np.sort(argrelextrema(inter_pat, np.greater)[0])
min_vals = np.sort(argrelextrema(inter_pat, np.less)[0])

# 图2：理想双缝干涉
plt.figure(figsize=(10, 6))
plt.plot(x, inter_pat, color='tab:blue', label='Ideal interference (coherent)')
plt.plot(x[max_vals], inter_pat[max_vals], 'o', color='tab:orange', linestyle='none', label='Maxima')
plt.plot(x[min_vals], inter_pat[min_vals], 'o', color='tab:green', linestyle='none', label='Minima')
plt.xlabel('Position (m)')
plt.ylabel('Intensity (a.u.)')
plt.title(f'Ideal double-slit interference (d={d*1e6:.1f}um)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

##############################################################################
# 【【【*** 高斯模型 (NSRL) 拟合 - 不再挖去中心 ***】】】
##############################################################################

def gaussian_model_fit_func(x_data, A, mu, B, x_offset_m):
    lam = keV2m(ener)
    x_shifted = x_data - x_offset_m
    cos_term_arg = (2 * np.pi * x_shifted * d) / (lam * L)
    fringe_term = 1.0 + mu * np.cos(cos_term_arg)
    env_arg = (np.pi * x_shifted * a) / (lam * L)
    envelope_term = (np.sinc(env_arg / np.pi))**2
    return A * fringe_term * envelope_term + B

def _compute_window_for_fit():
    """只计算拟合窗口范围，不排除中心"""
    period_px = (keV2m(ener) * L / d) / detec_pixel_size
    K = 8 # 拟合范围：左右各 K 个周期
    half = int(max(10, K * period_px))
    s = max(0, central_idx - half)
    e = min(len(norm_intensity), central_idx + half)
    
    idx = np.arange(len(norm_intensity))
    # 【修改点】现在 valid 仅仅是窗口内的点，包含中心
    in_window = (idx >= s) & (idx < e)
    return s, e, in_window

s, e, valid_mask = _compute_window_for_fit()
x_data_fit = x[valid_mask]
y_data_fit = norm_intensity[valid_mask]

print("\n--- 正在执行高斯模型 (NSRL) 拟合 (包含中心区域) ---")

# 初始猜测
A_guess = np.max(y_data_fit) / 2.0
mu_guess = 0.5
B_guess = np.min(y_data_fit)
x_offset_guess = 0.0

initial_guesses = [A_guess, mu_guess, B_guess, x_offset_guess]
bounds = (
    [0, 0, 0, -detec_pixel_size*L],
    [np.inf, 1.0, np.inf, detec_pixel_size*L]
)

try:
    popt, pcov = curve_fit(
        gaussian_model_fit_func, 
        x_data_fit, 
        y_data_fit, 
        p0=initial_guesses, 
        bounds=bounds,
        maxfev=10000
    )
    
    A_fit, mu_fit, B_fit, x_offset_fit = popt
    V_fit = mu_fit
    
    if V_fit <= 0 or V_fit >= 1:
        print(f"  [错误] 拟合的可见度 V = {V_fit:.6f} 超出 (0, 1) 范围。")
        Lc_gauss_m = np.nan
    else:
        Lc_gauss_m = np.sqrt( -d**2 / (2 * np.log(V_fit)) )

    print("--- 高斯模型 (NSRL) 拟合与计算结果 ---")
    print(f"  拟合可见度 V (μ):  {V_fit:.6f}")
    print(f"  高斯模型相干长度 Lc = {Lc_gauss_m * 1e6:.4f} μm")

    # 生成拟合曲线用于绘图
    y_fit_full_gauss = gaussian_model_fit_func(x, A_fit, mu_fit, B_fit, x_offset_fit)
    
    ss_res = np.sum((y_data_fit - gaussian_model_fit_func(x_data_fit, *popt)) ** 2)
    ss_tot = np.sum((y_data_fit - np.mean(y_data_fit)) ** 2)
    R2_fit = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    plt.figure(figsize=(12, 7))
    plt.plot(pixels, norm_intensity, color='red', label='Observed (CSV)', alpha=0.7)
    plt.plot(pixels, y_fit_full_gauss, color='k', 
             label=f'Gaussian Model Fit (Full Range)\n'
                   f'V(μ) = {V_fit:.4f}, Lc = {Lc_gauss_m * 1e6:.3f} μm\n'
                   f'R² = {R2_fit:.4f}')
    
    plt.ylabel('Intensity (a.u.)')
    plt.xlabel('Pixel Number')
    plt.title(f'Gaussian Model Fit (NSRL) - Full Range (d={d*1e6:.1f} um)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

except RuntimeError as e:
    print(f"\n[!!!] 高斯模型拟合失败: {e}")


###############################################################################
# 原始数据诊断图
print("\n--- 正在生成原始数据的诊断图 ---")
def calculate_visibility(norm_intensity, use_smoothing=True):
    if use_smoothing:
        window_length = max(11, (len(norm_intensity) // 50) * 2 + 1)
        if window_length % 2 == 0: window_length += 1
        smooth_intensity = savgol_filter(norm_intensity, window_length, polyorder=3)
    else:
        smooth_intensity = norm_intensity

    minima = np.sort(argrelextrema(smooth_intensity, np.less, order=6)[0])
    maxima = np.sort(argrelextrema(smooth_intensity, np.greater, order=6)[0])

    if len(maxima) == 0 or len(minima) == 0: return 0

    central_peak_idx = int(np.argmax(smooth_intensity))
    left_min_candidates = minima[minima < central_peak_idx]
    right_min_candidates = minima[minima > central_peak_idx]
    
    left_min_idx = left_min_candidates[-1] if len(left_min_candidates) > 0 else None
    right_min_idx = right_min_candidates[0] if len(right_min_candidates) > 0 else None

    Imax = float(norm_intensity[central_peak_idx])
    if left_min_idx is not None and right_min_idx is not None:
        Imin = float((norm_intensity[left_min_idx] + norm_intensity[right_min_idx]) / 2.0)
    elif left_min_idx is not None:
        Imin = float(norm_intensity[left_min_idx])
    elif right_min_idx is not None:
        Imin = float(norm_intensity[right_min_idx])
    else:
        Imin = 0 # fall back

    visibility = (Imax - Imin) / (Imax + Imin)

    plt.figure(figsize=(10, 6))
    plt.plot(pixels, norm_intensity, color='tab:blue', label='Observed')
    plt.plot(pixels, smooth_intensity, '--', color='orange', alpha=0.7, label='Smoothed')
    plt.plot(pixels[central_peak_idx], norm_intensity[central_peak_idx], 'ro', ms=7)
    if left_min_idx: plt.plot(pixels[left_min_idx], norm_intensity[left_min_idx], 'go', ms=7)
    if right_min_idx: plt.plot(pixels[right_min_idx], norm_intensity[right_min_idx], 'mo', ms=7)
    
    # 标注周期
    if left_min_idx and right_min_idx:
        p_px = int(abs(right_min_idx - left_min_idx))
        p_um = p_px * detec_pixel_size * 1e6
        plt.plot([], [], ' ', label=f'Peak-to-Peak: {p_px} px (~{p_um:.2f} um)')

    plt.title(f'Raw Data Visibility Check (V={visibility:.3f})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    return float(visibility)

V_obs_raw = calculate_visibility(norm_intensity)
print(f'Raw Data Visibility: {V_obs_raw}')