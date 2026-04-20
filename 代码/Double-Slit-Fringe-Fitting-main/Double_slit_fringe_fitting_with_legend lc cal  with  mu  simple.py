import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema, savgol_filter
from scipy.interpolate import UnivariateSpline
import os
from scipy.optimize import curve_fit  # <--- 【新增】导入 curve_fit 用于高斯拟合

##################################################################################
# 读取观测强度分布（从 CSV）

# 构造与脚本同目录下的 CSV 路径（由 tif_to_csv_converter.py 生成）
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_file_path = os.path.join(script_dir, 'roll-rock 5um_profile.csv')

if not os.path.exists(csv_file_path):
    print(f"错误：找不到文件 {csv_file_path}")
    print("请先运行 tif_to_csv_converter.py 生成 roll-rock 5um_profile.csv")
    raise SystemExit(1)

img_data = pd.read_csv(csv_file_path)

pixels = np.array(img_data['Distance_(_)'])
counts = np.array(img_data['Gray_Value'])

norm_intensity = counts / np.linalg.norm(counts)
central_idx = int(np.argmax(norm_intensity))  # 以观测曲线全局最大值为中心索引

# 图1：观测强度曲线（来自CSV）
plt.figure(figsize=(10, 6))
plt.plot(pixels, norm_intensity, c='k', label='Observed (from CSV)')
plt.xlabel('Pixel Number')
plt.ylabel('Intensity (a.u.)')
plt.title('Observed intensity profile (CSV)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

#################################################################################
# 初始化系统参数并输出理想情况图
def keV2m(keV):
    """Converts Photon Energy [keV] to wavelength [m].
    .. note:: Calculation in Vacuum.
    """
    wl = 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998
    return wl

ener = 0.0918  # keV
I_0 = 1
a = 1.1e-6  # slit width in m

# -----------------------------------------------------------------
# 【【【*** 关键修改警告 ***】】】
# 您的 CSV 文件名是 "5um_profile.csv"
# 但您原始代码中设置的是 d = 10e-6 (10 um)
# Lc 的计算对 d^2 敏感，这两个值必须一致。
#
# 我在这里假设您的 *文件名* 是正确的，并使用 5 um。
# 如果您实际使用的是 10 um，请将下一行改回 d = 10e-6
d = 5e-6  # slit separation in m (已从 10e-6 修改为 5e-6)
print(f"[参数警告] CSV 文件名为 '5um'。已设置 d = {d*1e6:.1f} um。请确保此值正确。")
# -----------------------------------------------------------------

L = 1  # slit to detector distance in m (initial guess; will be calibrated)
detec_pixel_size = 6.5e-6  # pixel size in m (fixed)

# --- 【修复】原有的中心周期估算方法 ---
def _estimate_pixel_period_px(series, smooth=True, order=6):
    if smooth:
        window_length = max(11, (len(series) // 50) * 2 + 1)
        window_length = min(window_length, len(series) - (1 - len(series) % 2))
        if window_length <= 3:
            window_length = 5
        if window_length % 2 == 0:
            window_length += 1
        sm = savgol_filter(series, window_length, polyorder=3)
    else:
        sm = series
    mins = np.sort(argrelextrema(sm, np.less, order=order)[0])
    if len(mins) == 0:
        return None
    c = int(np.argmax(sm))
    left = mins[mins < c]
    right = mins[mins > c]
    if len(left) == 0 or len(right) == 0:
        return None
    return int(right[0] - left[-1])

# --- 基于边缘区域的周期估算方法 ---
def _estimate_peripheral_period_px(series, smooth=True, order=6, exclude_margin_px=250):
    """
    通过分析中心区域以外的条纹来估算周期，更稳健。
    """
    # 平滑
    if smooth:
        window_length = max(11, (len(series) // 50) * 2 + 1)
        window_length = min(window_length, len(series) - (1 - len(series) % 2))
        if window_length <= 3:
            window_length = 5
        if window_length % 2 == 0:
            window_length += 1
        sm = savgol_filter(series, window_length, polyorder=3)
    else:
        sm = series
    
    c = int(np.argmax(sm))
    # 找到所有极小值
    mins_all = np.sort(argrelextrema(sm, np.less, order=order)[0])
    
    # 筛选出在中心 ±exclude_margin_px 之外的极小值
    left = mins_all[mins_all < c - exclude_margin_px]
    right = mins_all[mins_all > c + exclude_margin_px]
    
    candidates = []
    # 如果左侧至少有两个极小值，计算它们之间距离的中位数
    if left.size >= 2:
        candidates.append(np.median(np.diff(left)))
    # 如果右侧至少有两个极小值，计算它们之间距离的中位数
    if right.size >= 2:
        candidates.append(np.median(np.diff(right)))
        
    if len(candidates) == 0:
        return None # 如果两侧都没有足够的点，则返回失败
        
    # 返回两侧周期的平均值
    return int(float(np.mean(candidates)))


# --- L标定流程 ---
USE_PERIPHERAL_FOR_L = True

_px_period_center = _estimate_pixel_period_px(norm_intensity) 
_px_period_periph = _estimate_peripheral_period_px(norm_intensity, exclude_margin_px=250)

# 如果开关打开且新方法成功，则使用新方法的结果；否则使用旧方法的结果
_px_period = _px_period_periph if (USE_PERIPHERAL_FOR_L and _px_period_periph) else _px_period_center

if _px_period and _px_period > 0:
    lam = keV2m(ener)
    observed_period_m = _px_period * detec_pixel_size
    L_calibrated = observed_period_m * d / lam
    print(f"--- L Calibration ---")
    print(f"Method used: {'Peripheral Regions' if (USE_PERIPHERAL_FOR_L and _px_period_periph) else 'Central Fringe'}")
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
    sinq_part = (
        (
            np.sin((np.pi * x * a) / (lam * L)) / ((np.pi * x * a) / (lam * L))
        )
        ** 2
    )
    sinq_part = np.nan_to_num(sinq_part, nan=1)
    inter_pat = I_0 * (np.cos((np.pi * x * d) / (lam * L)) ** 2) * sinq_part
    return inter_pat


def coh_inter_patt_sft(x, detec_pixel_size, sft=10):
    lam = keV2m(ener)
    shift_x = x + (sft * detec_pixel_size)
    sinq_part = (
        (
            np.sin((np.pi * shift_x * a) / (lam * L))
            / ((np.pi * shift_x * a) / (lam * L))
        )
        ** 2
    )
    sinq_part = np.nan_to_num(sinq_part, nan=1)
    inter_pat = I_0 * (np.cos((np.pi * shift_x * d) / (lam * L)) ** 2) * sinq_part
    return inter_pat


inter_pat = coh_inter_patt(x)
inter_pat_sft = coh_inter_patt_sft(x, detec_pixel_size, sft=10)

max_vals = np.sort(argrelextrema(inter_pat, np.greater)[0])
min_vals = np.sort(argrelextrema(inter_pat, np.less)[0])

# 图2：理想双缝干涉（完全相干）+ 极大/极小
fig = plt.figure(figsize=(10, 6))
ax1 = fig.add_subplot(111)
ax1.plot(x, inter_pat, color='tab:blue', label='Ideal interference (coherent)')
ax1.plot(x[max_vals], inter_pat[max_vals], 'o', color='tab:orange', linestyle='none', label='Maxima')
ax1.plot(x[min_vals], inter_pat[min_vals], 'o', color='tab:green', linestyle='none', label='Minima')
# ax1.plot(x, inter_pat_sft, '--', label='Shifted example')
ax1.set_xlabel('Position (m)')
ax1.set_ylabel('Intensity (a.u.)')
ax1.set_title('Ideal double-slit interference and its extrema')
ax1.grid(True, alpha=0.3)
ax1.legend()
plt.show()

##############################################################################
# 【【【*** 此处为全新逻辑：高斯模型 (NSRL) 拟合 ***】】】
##############################################################################

def gaussian_model_fit_func(x_data, A, mu, B, x_offset_m):
    """
    高斯模型 (NSRL) 的拟合函数。
    对应于 NSRL 论文中的 Eq. [cite_start]10 [cite: 124-137]。
    I_sim = A * [1 + μ * cos(2π*d*x'/(λL))] * sinc²(π*a*x'/(λL)) + B
    
    参数:
    x_data: 物理坐标数组 (m)
    A: 振幅
    mu: 可见度 V (我们最关心的参数)
    B: 背景偏移
    x_offset_m: 物理中心偏移 (m)
    """
    lam = keV2m(ener)
    
    # 考虑中心偏移
    x_shifted = x_data - x_offset_m
    
    # 1. 干涉项 [1 + μ * cos(...)]
    #    [cite_start]注意：NSRL Eq. 10 [cite: 124-137] 使用 cos(k*x)，而不是 cos^2(k*x/2)。两者等价。
    cos_term_arg = (2 * np.pi * x_shifted * d) / (lam * L)
    fringe_term = 1.0 + mu * np.cos(cos_term_arg)
    
    # 2. 衍射包络项 sinc²(...)
    env_arg = (np.pi * x_shifted * a) / (lam * L)
    # 使用 np.sinc(x) = sin(pi*x)/(pi*x)
    envelope_term = (np.sinc(env_arg / np.pi))**2
    
    return A * fringe_term * envelope_term + B

# --- 准备拟合数据 (关键：排除中心伪影) ---

# 将 exclude_margin_px 定义在函数外部，使其成为全局可访问的配置参数
exclude_margin_px = 250  # <-- 【修复】定义在这里

# 复用您脚本中原有的“排除中心”逻辑
def _compute_window_and_mask_for_fit():
    """返回用于拟合的窗口 [s:e) 与排除中心区的有效掩码。"""
    period_px = (keV2m(ener) * L / d) / detec_pixel_size
    K = 8
    half = int(max(10, K * period_px))
    s = max(0, central_idx - half)
    e = min(len(norm_intensity), central_idx + half)
    
    # 【重要】排除中心伪影区域
    # (注意：这里现在使用的是在函数外部定义的 exclude_margin_px)
    
    left_end = max(s, central_idx - exclude_margin_px)
    right_start = min(e, central_idx + exclude_margin_px)
    idx = np.arange(len(norm_intensity))
    in_window = (idx >= s) & (idx < e)
    exclude_center = (idx >= left_end) & (idx < right_start)
    valid = in_window & (~exclude_center)
    return s, e, valid

s, e, valid_mask = _compute_window_and_mask_for_fit()
x_data_fit = x[valid_mask]  # 物理坐标 (m)
y_data_fit = norm_intensity[valid_mask] # 观测强度

# --- 运行高斯拟合 ---
print("\n--- 正在执行高斯模型 (NSRL) 拟合 ---")

# 拟合的初始猜测值
A_guess = np.max(y_data_fit) / 2.0  # 振幅大约是旁瓣峰值的一半
mu_guess = 0.5  # 可见度猜测 0.5
B_guess = np.min(y_data_fit)  # 背景
x_offset_guess = 0.0 # x 坐标已经中心化，偏移量应接近 0

initial_guesses = [A_guess, mu_guess, B_guess, x_offset_guess]
bounds = (
    [0, 0, 0, -detec_pixel_size*L],  # 最小值 (A, mu, B, x_offset)
    [np.inf, 1.0, np.inf, detec_pixel_size*L] # 最大值 (mu 不能超过 1.0)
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
    V_fit = mu_fit  # 拟合得到的 mu 就是可见度 V
    
    # --- 计算高斯模型的 Lc ---
    # 使用 NSRL 论文 Eq. [cite_start]9 [cite: 71, 137-139]
    if V_fit <= 0 or V_fit >= 1:
        print(f"  [错误] 拟合的可见度 V = {V_fit:.6f} 超出 (0, 1) 范围。")
        print("  无法计算 Lc。请检查拟合结果或数据。")
        Lc_gauss_m = np.nan
    else:
        Lc_gauss_m = np.sqrt( -d**2 / (2 * np.log(V_fit)) )

    # --- 打印拟合结果 ---
    print("--- 高斯模型 (NSRL) 拟合与计算结果 ---")
    print("  [拟合参数 (NSRL Eq. 10)]")
    print(f"  拟合振幅 A:        {A_fit:.6f}")
    print(f"  拟合可见度 V (μ):  {V_fit:.6f}")
    print(f"  拟合背景 B:        {B_fit:.6f}")
    print(f"  拟合中心偏移 x_off:  {x_offset_fit*1e6:.3f} μm")
    print("  ---")
    print("  [相干长度计算 (NSRL Eq. 9)]")
    print(f"  使用狭缝间距 d:    {d*1e6:.3f} μm")
    print(f"  使用可见度 V:    {V_fit:.6f}")
    print(f"  公式: Lc = sqrt(-d² / (2*ln(V)))")
    print(f"  高斯模型相干长度 Lc = {Lc_gauss_m * 1e6:.4f} μm")

    # --- 绘制高斯拟合结果图 (替换旧的图4) ---
    y_fit_full_gauss = gaussian_model_fit_func(x, A_fit, mu_fit, B_fit, x_offset_fit)
    
    # 计算 R² (仅在用于拟合的区域)
    ss_res = np.sum((y_data_fit - gaussian_model_fit_func(x_data_fit, *popt)) ** 2)
    ss_tot = np.sum((y_data_fit - np.mean(y_data_fit)) ** 2)
    R2_fit = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    plt.figure(figsize=(12, 7))
    plt.plot(pixels, norm_intensity, color='red', label='Observed (CSV)', alpha=0.7)
    plt.plot(pixels, y_fit_full_gauss, color='k', 
             label=f'Gaussian Model Fit (NSRL)\n'
                   f'V(μ) = {V_fit:.4f}, Lc = {Lc_gauss_m * 1e6:.3f} μm\n'
                   f'R² (in fit region) = {R2_fit:.4f}')
    
    # 灰色阴影标出被排除的中心区域
    # 【修复】现在可以正确访问在外部定义的 exclude_margin_px
    plt.axvspan(pixels[central_idx - exclude_margin_px], 
                pixels[central_idx + exclude_margin_px], 
                color='gray', alpha=0.12, label='Excluded center (for fit)')
    
    plt.ylabel('Intensity (a.u.)')
    plt.xlabel('Pixel Number')
    plt.title(f'Gaussian Model Fit (NSRL) vs Observed (d={d*1e6:.1f} um)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

except RuntimeError as e:
    print(f"\n[!!!] 高斯模型拟合失败: {e}")
    print("  请检查初始猜测值 (initial_guesses) 或 L 标定是否准确。")
    print("  如果 L 标定失败，条纹周期可能是错的。")


###############################################################################
# 保留原始脚本中的其他诊断图 (可见度、周边分析等)
# 注意：这些图现在仅作为对 *原始数据* 的诊断
# 它们与上面的高斯拟合计算 *无关*
###############################################################################

# 图6：可见度计算展示 (基于原始数据)
print("\n--- 正在生成原始数据的诊断图 ---")
def calculate_visibility(norm_intensity, use_smoothing=True):
    """基于中心主峰的可见度计算。
    1) 先用 Savitzky-Golay 平滑（可选）抑制噪声；
    2) 以平滑曲线的全局最大值作为中心主峰索引；
    3) 在该峰左右各取最近的极小值，取两者平均作为 Imin；
    4) V = (Imax - Imin) / (Imax + Imin)。
    """

    if use_smoothing:
        window_length = max(11, (len(norm_intensity) // 50) * 2 + 1)
        window_length = min(window_length, len(norm_intensity) - (1 - len(norm_intensity) % 2))
        if window_length <= 3:
            window_length = 5
        if window_length % 2 == 0:
            window_length += 1
        smooth_intensity = savgol_filter(norm_intensity, window_length, polyorder=3)
    else:
        smooth_intensity = norm_intensity

    minima = np.sort(argrelextrema(smooth_intensity, np.less, order=6)[0])
    maxima = np.sort(argrelextrema(smooth_intensity, np.greater, order=6)[0])

    if len(maxima) == 0 or len(minima) == 0:
        return 0

    central_peak_idx = int(np.argmax(smooth_intensity))

    left_min_candidates = minima[minima < central_peak_idx]
    right_min_candidates = minima[minima > central_peak_idx]

    if len(left_min_candidates) == 0 and len(right_min_candidates) == 0:
        return 0

    left_min_idx = left_min_candidates[-1] if len(left_min_candidates) > 0 else None
    right_min_idx = right_min_candidates[0] if len(right_min_candidates) > 0 else None

    Imax = float(norm_intensity[central_peak_idx])
    if left_min_idx is not None and right_min_idx is not None:
        Imin = float((norm_intensity[left_min_idx] + norm_intensity[right_min_idx]) / 2.0)
    elif left_min_idx is not None:
        Imin = float(norm_intensity[left_min_idx])
    else:
        Imin = float(norm_intensity[right_min_idx])

    visibility = (Imax - Imin) / (Imax + Imin)

    # 图5：可见度计算展示
    plt.figure(figsize=(10, 6))
    plt.plot(pixels, norm_intensity, color='tab:blue', label='Observed (CSV)')
    # 叠加显示平滑后的曲线（仅用于极值检测）
    plt.plot(pixels, smooth_intensity, '--', color='orange', alpha=0.7, label='Smoothed (for extrema)')
    # 显示所有极值点（半透明小点）
    if len(maxima) > 0:
        plt.plot(pixels[maxima], norm_intensity[maxima], '.', color='red', alpha=0.35, label='All maxima')
    if len(minima) > 0:
        plt.plot(pixels[minima], norm_intensity[minima], '.', color='green', alpha=0.35, label='All minima')
    # 高亮用于计算V的三个点（大点）
    plt.plot(pixels[central_peak_idx], norm_intensity[central_peak_idx], 'ro', ms=7, label='Central max (used)')
    if left_min_idx is not None:
        plt.plot(pixels[left_min_idx], norm_intensity[left_min_idx], 'go', ms=7, label='Left min (used)')
    if right_min_idx is not None:
        plt.plot(pixels[right_min_idx], norm_intensity[right_min_idx], 'mo', ms=7, label='Right min (used)')
    # 计算并标注条纹周期：优先使用“周边稳定区域”估计
    if left_min_idx is not None and right_min_idx is not None:
        pixel_period = None
        try:
            if '_px_period' in globals() and _px_period is not None:
                pixel_period = int(_px_period)
        except Exception:
            pixel_period = None
        if pixel_period is None:
            pixel_period = int(abs(right_min_idx - left_min_idx))
        phys_period_um = pixel_period * detec_pixel_size * 1e6
        # 在图中用双向箭头标注周期
        y_level = np.min(norm_intensity) + 0.15 * (np.max(norm_intensity) - np.min(norm_intensity))
        plt.annotate('',
                     xy=(pixels[left_min_idx], y_level),
                     xytext=(pixels[right_min_idx], y_level),
                     arrowprops=dict(arrowstyle='<->', color='gray', lw=1.5))
        plt.text((pixels[left_min_idx] + pixels[right_min_idx]) / 2.0,
                 y_level + 0.02 * (np.max(norm_intensity) - np.min(norm_intensity)),
                 f'{pixel_period} px (~{phys_period_um:.2f} μm)',
                 color='gray', ha='center', va='bottom')
        # 将可见度与周期加入图例
        plt.plot([], [], ' ', label=f'Visibility V (from Obs) = {visibility:.3f}')
        plt.plot([], [], ' ', label=f'Pixel period ≈ {pixel_period} px (~{phys_period_um:.2f} μm)')
    else:
        plt.plot([], [], ' ', label=f'Visibility V (from Obs) = {visibility:.3f}')
    plt.xlabel('Pixel Number')
    plt.ylabel('Intensity (a.u.)')
    plt.title('Fringe visibility estimation (from Observed Data)')
    # —— 新增：在同一图中标注所有相邻主极大/主极小的像素间距 ——
    ax = plt.gca()
    y0, y1 = ax.get_ylim()
    y_range = y1 - y0
    # 上方预留空间放置文字
    ax.set_ylim(y0, y1 + 0.25 * y_range)
    y0, y1 = ax.get_ylim()
    y_range = y1 - y0
    text_y_max = y1 - 0.06 * y_range
    text_y_min = y1 - 0.14 * y_range

    # 相邻主极大间距（红色）
    if len(maxima) >= 2:
        max_dxs = np.diff(pixels[maxima])
        for i, dx in enumerate(max_dxs):
            mid_x = 0.5 * (pixels[maxima[i]] + pixels[maxima[i + 1]])
            ax.text(
                mid_x,
                text_y_max,
                f"Δx(max)={dx:.2f}",
                color='red',
                ha='center',
                va='center',
                fontsize=8,
                rotation=90,
            )

    # 相邻主极小间距（绿色）
    if len(minima) >= 2:
        min_dxs = np.diff(pixels[minima])
        for i, dx in enumerate(min_dxs):
            mid_x = 0.5 * (pixels[minima[i]] + pixels[minima[i + 1]])
            ax.text(
                mid_x,
                text_y_min,
                f"Δx(min)={dx:.2f}",
                color='green',
                ha='center',
                va='center',
                fontsize=8,
                # 【【【*** 此处已修复 ***】】】
                rotation=90, # <--- 修复了 '9g' 错误
            )
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.show()

    return float(visibility)


V_obs_raw = calculate_visibility(norm_intensity)
print(f'The visibility (from raw data, centered) is {V_obs_raw}')



###############################################################################
# 周边稳定区域：周期估计与包络拟合（忽略中心异常）
def analyze_peripheral_period_and_envelope(series,
                                           exclude_fraction=0.22,
                                           order=6,
                                           smooth=True,
                                           exclude_margin_px=None):
    """仅利用中心两侧的稳定区域：
    - 估计条纹周期（像素与物理单位），使用相邻峰/谷间距中位数，鲁棒抗异常；
    - 用周边区域的极大/极小点拟合上下包络（样条），并用虚线在全域绘制；
    - 灰色阴影标出被排除的中心区域。
    """

    # 平滑以稳健提取极值
    if smooth:
        window_length = max(11, (len(series) // 50) * 2 + 1)
        window_length = min(window_length, len(series) - (1 - len(series) % 2))
        if window_length <= 3:
            window_length = 5
        if window_length % 2 == 0:
            window_length += 1
        s_series = savgol_filter(series, window_length, polyorder=3)
    else:
        s_series = series

    # 中心与排除区
    c = int(np.argmax(s_series))
    # 支持直接用像素设置左右屏蔽宽度；否则按比例
    if exclude_margin_px is not None:
        margin = int(max(1, exclude_margin_px))
    else:
        margin = int(max(30, exclude_fraction * len(series)))
    left_end = max(0, c - margin)
    right_start = min(len(series) - 1, c + margin)

    # 极值索引（在平滑曲线上寻找）
    all_maxima = np.sort(argrelextrema(s_series, np.greater, order=order)[0])
    all_minima = np.sort(argrelextrema(s_series, np.less, order=order)[0])

    left_mask_max = all_maxima < left_end
    right_mask_max = all_maxima > right_start
    left_mask_min = all_minima < left_end
    right_mask_min = all_minima > right_start

    peri_maxima = np.concatenate([all_maxima[left_mask_max], all_maxima[right_mask_max]])
    peri_minima = np.concatenate([all_minima[left_mask_min], all_minima[right_mask_min]])

    # 周边区域周期估计（相邻间距的中位数，峰/谷分别求，再取平均）
    periods_px = []
    if len(peri_maxima) >= 2:
        periods_px.append(float(np.median(np.diff(pixels[peri_maxima]))))
    if len(peri_minima) >= 2:
        periods_px.append(float(np.median(np.diff(pixels[peri_minima]))))
    period_px_peripheral = float(np.mean(periods_px)) if len(periods_px) > 0 else None

    # 用周边的极大/极小拟合包络（样条）
    upper_env = None
    lower_env = None
    if len(peri_maxima) >= 4:  # 样条至少需要若干点
        try:
            spl_up = UnivariateSpline(pixels[peri_maxima], series[peri_maxima], s=len(peri_maxima)*1e-2)
            upper_env = spl_up(pixels)
        except Exception:
            upper_env = None
    if len(peri_minima) >= 4:
        try:
            spl_lo = UnivariateSpline(pixels[peri_minima], series[peri_minima], s=len(peri_minima)*1e-2)
            lower_env = spl_lo(pixels)
        except Exception:
            lower_env = None

    # 绘图：观测 + 包络 + 排除区 + 周期标注
    plt.figure(figsize=(10, 6))
    plt.plot(pixels, series, color='tab:blue', label='Observed (CSV)')
    plt.plot(pixels, s_series, '--', color='orange', alpha=0.5, label='Smoothed')
    # 阴影中央排除区
    plt.axvspan(pixels[left_end], pixels[right_start], color='gray', alpha=0.12, label='Excluded center')

    if upper_env is not None:
        plt.plot(pixels, upper_env, '--', color='dimgray', lw=1.5, label='Upper envelope (peripheral fit)')
    if lower_env is not None:
        plt.plot(pixels, lower_env, '--', color='dimgray', lw=1.5, label='Lower envelope (peripheral fit)')

    if period_px_peripheral is not None:
        period_um = period_px_peripheral * detec_pixel_size * 1e6
        plt.plot([], [], ' ', label=f'Peripheral period ≈ {period_px_peripheral:.0f} px (~{period_um:.2f} μm)')

    plt.xlabel('Pixel Number')
    plt.ylabel('Intensity (a.u.)')
    plt.title('Peripheral-based period and envelopes (central anomaly ignored)')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    plt.show()

    return period_px_peripheral


def plot_theoretical_envelope_comparison():
    """绘制理论单缝衍射包络与数据包络的对比图（考虑高斯光斑）"""
    # 高斯光斑参数：3×1mm 为99%光强范围
    # 对于高斯分布，99%范围 ≈ 2.58σ，所以 σ = 范围/2.58
    sigma_x_mm = 3.0 / 2.58  # X方向标准差 (mm)
    sigma_y_mm = 1.0 / 2.58   # Y方向标准差 (mm)
    sigma_x_m = sigma_x_mm * 1e-3  # 转换为米
    sigma_y_m = sigma_y_mm * 1e-3
    
    # 计算理论单缝衍射包络（考虑高斯光源）
    lam = keV2m(ener)
    
    # 关键修正：使用像素坐标计算包络，而不是物理坐标
    # 将像素坐标转换为物理坐标进行计算
    x_physical = (pixels - central_idx) * detec_pixel_size
    
    # 方法1：简单单缝衍射包络
    sinc_arg = (np.pi * x_physical * a) / (lam * L)
    simple_envelope = (np.sinc(sinc_arg / np.pi)) ** 2
    
    # 方法2：考虑高斯光源的卷积效应
    # 高斯光源在双缝处的有效尺寸（考虑传播距离）
    # 假设光源到双缝距离为 R，则有效光源尺寸 ≈ σ * (R + L) / R
    R_source_m = 3.0  # 光源到双缝距离（次级光源）
    effective_sigma_x = sigma_x_m * (R_source_m + L) / R_source_m
    
    # 修正的包络：高斯光源与单缝衍射的卷积
    # 简化模型：高斯光源导致的有效缝宽展宽
    effective_slit_width = np.sqrt(a**2 + (effective_sigma_x)**2)
    conv_sinc_arg = (np.pi * x_physical * effective_slit_width) / (lam * L)
    gaussian_envelope = (np.sinc(conv_sinc_arg / np.pi)) ** 2
    
    # 归一化到与观测数据相同的尺度
    simple_envelope = simple_envelope / np.max(simple_envelope) * np.max(norm_intensity)
    gaussian_envelope = gaussian_envelope / np.max(gaussian_envelope) * np.max(norm_intensity)
    
    # 绘制对比图
    plt.figure(figsize=(12, 8))
    
    # 观测数据
    plt.plot(pixels, norm_intensity, color='tab:blue', label='Observed (CSV)', alpha=0.7)
    
    # 简单单缝衍射包络
    plt.plot(pixels, simple_envelope, '--', color='red', lw=2.0, 
             label=f'Simple single-slit envelope (a={a*1e6:.1f} μm)')
    
    # 考虑高斯光源的修正包络
    plt.plot(pixels, gaussian_envelope, '--', color='purple', lw=2.5, 
             label=f'Gaussian source envelope (σ={sigma_x_mm:.1f}×{sigma_y_mm:.1f}mm)')
    
    # 数据拟合包络已注释掉以便快速验证包络
    
    # 添加参数信息到图上
    info_text = f'Gaussian source: 3×1mm (99% range)\nEffective slit width: {effective_slit_width*1e6:.1f} μm\nR={R_source_m:.1f}m, L={L:.3f}m'
    plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # 在图中标注包络解析式
    eq_text = (
        'Simple envelope:  I_env(x) = I0 · sinc^2(π a x / (λ L))\n'
        'Gaussian envelope: I_env(x) ≈ I0 · sinc^2(π a_eff x / (λ L))\n'
        f'a = {a*1e6:.1f} μm,  a_eff = {effective_slit_width*1e6:.1f} μm'
    )
    plt.text(0.98, 0.02, eq_text, transform=plt.gca().transAxes,
             horizontalalignment='right', verticalalignment='bottom', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
    
    plt.xlabel('Pixel Number')
    plt.ylabel('Intensity (a.u.)')
    plt.title('Comparison: Theoretical vs Data-fitted Envelopes (with Gaussian Source)')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()
    
    # 打印参数信息
    print(f"[Gaussian Source Analysis]")
    print(f"  Source size: 3×1mm (99% range)")
    print(f"  Gaussian σ: {sigma_x_mm:.2f}×{sigma_y_mm:.2f} mm")
    print(f"  Effective σ at slit: {effective_sigma_x*1e6:.1f} μm")
    print(f"  Original slit width: {a*1e6:.1f} μm")
    print(f"  Effective slit width: {effective_slit_width*1e6:.1f} μm")


peripheral_period_px = analyze_peripheral_period_and_envelope(norm_intensity, exclude_margin_px=250)
if peripheral_period_px is not None:
    print(f"[Peripheral] Estimated period ≈ {peripheral_period_px:.2f} px (~{peripheral_period_px*detec_pixel_size*1e6:.2f} μm)")
else:
    print("[Peripheral] Failed to estimate period from peripheral regions.")

# 新增：理论包络与数据包络对比图
plot_theoretical_envelope_comparison()

###############################################################################
# 追加：L 标定计算过程的详细输出，放在脚本末尾便于核对
def print_L_calculation_summary():
    lam = keV2m(ener)
    USE_PERI = bool(globals().get('USE_PERIPHERAL_FOR_L', False))
    px_center = globals().get('_px_period_center')
    px_periph = globals().get('_px_period_periph')
    px_used = globals().get('_px_Gperiod')
    src = 'peripheral' if (USE_PERI and px_periph) else 'central'
    px_period_used = px_used
    delta_x_m = px_period_used * detec_pixel_size if px_period_used else None
    print('[CalibSummary][L from fringe period]')
    print(f'  source = {src}')
    if px_center:
        print(f'  center-based period = {px_center} px')
    if px_periph:
        print(f'  peripheral-based period = {px_periph} px')
    if delta_x_m is not None:
        print(f'  Δx = period * pixel_size = {px_period_used} * {detec_pixel_size:.6e} m = {delta_x_m:.6e} m ({delta_x_m*1e6:.3f} μm)')
        print(f'  L = Δx * d / λ = {delta_x_m:.6e} * {d:.6e} / {lam:.6e}')
        print(f'  \t=> L = {L:.6f} m (current)')
    else:
        print('  WARNING: pixel period undefined; cannot derive L.')

# 打印 L 标定总结
print_L_calculation_summary()