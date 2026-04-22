import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema, savgol_filter
from scipy.interpolate import UnivariateSpline
import os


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
d = 10e-6  # slit separation in m
L = 1  # slit to detector distance in m (initial guess; will be calibrated)
detec_pixel_size = 6.5e-6  # pixel size in m (fixed)

# --- 原有的中心周期估算方法 ---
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

# --- 【新增】基于边缘区域的周期估算方法 ---
def _estimate_peripheral_period_px(series, smooth=True, order=6, exclude_margin_px=250):
    """
    通过分析中心区域以外的条纹来估算周期，更稳健。
    1. 平滑曲线以稳定地寻找极小值。
    2. 找到所有极小值点。
    3. 排除中心最高点左右 `exclude_margin_px` 范围内的点。
    4. 对左、右两侧区域内相邻极小值的间距分别计算中位数。
    5. 返回两侧中位数的平均值作为最终周期。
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


# --- 【修改】L标定流程 ---
# 新增开关，True表示优先使用边缘区域进行L标定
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
# 模糊化条纹与曲线拟合（源扩展叠加）
extension = 7.8  # start with value from goodness-of-fit calc
blur_patt = np.zeros_like(coh_inter_patt(x))

for i in np.arange(0, extension, 0.05):
    blur_patt += coh_inter_patt_sft(x, detec_pixel_size, sft=i)
    blur_patt += coh_inter_patt_sft(x, detec_pixel_size, sft=-i)

blur_patt = blur_patt / np.linalg.norm(blur_patt)

# 图3：观测 vs 模糊化理论
fig = plt.figure(figsize=(10, 6))
ax2 = fig.add_subplot(111)
ax2.plot(pixels, norm_intensity, color='red', label='Observed (CSV)')
ax2.plot(pixels, blur_patt, color='k', label='Analytical (blurred)')
ax2.set_ylabel('Intensity (a.u.)')
ax2.set_xlabel('Pixel Number')
ax2.set_title('Observed vs blurred theoretical pattern')
ax2.grid(True, alpha=0.3)
ax2.legend()
plt.show()

###############################################################################
# 拟合优度 R^2 扫描
def Blurred_fringes(N):
    extension = float(N)
    # 始终包含中心未偏移分量，避免全零导致归一化问题
    blur = np.array(coh_inter_patt(x), dtype=float)
    # 当 extension 很小时，np.arange 可能为空，此时仅返回中心分量
    if extension > 0:
        for i in np.arange(0, extension, 0.1):
            if i == 0:
                continue
            blur += coh_inter_patt_sft(x, detec_pixel_size, sft=i)
            blur += coh_inter_patt_sft(x, detec_pixel_size, sft=-i)
    norm = np.linalg.norm(blur)
    if norm > 0:
        blur = blur / norm
    return blur


def _compute_window_and_mask():
    """返回用于 R² 计算的窗口 [s:e) 与排除中心区的有效掩码。"""
    period_px = (keV2m(ener) * L / d) / detec_pixel_size
    K = 8
    half = int(max(10, K * period_px))
    s = max(0, central_idx - half)
    e = min(len(norm_intensity), central_idx + half)
    exclude_margin_px = 250
    left_end = max(s, central_idx - exclude_margin_px)
    right_start = min(e, central_idx + exclude_margin_px)
    idx = np.arange(len(norm_intensity))
    in_window = (idx >= s) & (idx < e)
    exclude_center = (idx >= left_end) & (idx < right_start)
    valid = in_window & (~exclude_center)
    return s, e, valid


def R_squared(N):
    """未标定 R²：直接比较理论与观测。"""
    fit = Blurred_fringes(N)
    s, e, valid = _compute_window_and_mask()
    Y = norm_intensity[valid]
    F = fit[valid]
    ss_res = np.sum((Y - F) ** 2)
    data_mean = np.mean(Y)
    ss_tot = np.sum((Y - data_mean) ** 2)
    return 1 - (ss_res / ss_tot)


def R_squared_calibrated(N):
    """标定后 R²：对有效窗口内先做 y≈α·fit+b 的线性标定，再计算 R²。"""
    fit = Blurred_fringes(N)
    s, e, valid = _compute_window_and_mask()
    Y = norm_intensity[valid]
    F = fit[valid]
    finite = np.isfinite(Y) & np.isfinite(F)
    Y = Y[finite]
    F = F[finite]
    if Y.size < 2:
        return np.nan
    X = np.vstack([F, np.ones(F.shape[0])]).T
    try:
        alpha, b = np.linalg.lstsq(X, Y, rcond=None)[0]
    except Exception:
        return np.nan
    F_scaled = alpha * F + b
    ss_res = np.sum((Y - F_scaled) ** 2)
    data_mean = np.mean(Y)
    ss_tot = np.sum((Y - data_mean) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan


def three_stage_r2_scan():
    # Stage-1: [0, 500], step=10
    N1 = np.arange(0.0, 500.0 + 1e-9, 10.0)
    R1 = np.array([R_squared_calibrated(n) for n in N1])
    if np.all(~np.isfinite(R1)):
        raise RuntimeError('Stage-1 R^2 scan failed: all values are NaN')
    i1 = int(np.nanargmax(R1))
    c1 = float(N1[i1])

    # Stage-2: center ±50, step=2
    N2_min = max(0.0, c1 - 50.0)
    N2_max = c1 + 50.0
    N2 = np.arange(N2_min, N2_max + 1e-9, 2.0)
    R2 = np.array([R_squared_calibrated(n) for n in N2])
    if np.all(~np.isfinite(R2)):
        return {
            'N_stage1': N1, 'R_stage1': R1,
            'N_stage2': N2, 'R_stage2': R2,
            'N_stage3': np.array([]), 'R_stage3': np.array([]),
            'best_N': c1, 'best_R2': float(R1[i1])
        }
    i2 = int(np.nanargmax(R2))
    c2 = float(N2[i2])

    # Stage-3: center ±5, step=0.1
    N3_min = max(0.0, c2 - 5.0)
    N3_max = c2 + 5.0
    N3 = np.arange(N3_min, N3_max + 1e-9, 0.1)
    R3 = np.array([R_squared_calibrated(n) for n in N3])
    if np.all(~np.isfinite(R3)):
        return {
            'N_stage1': N1, 'R_stage1': R1,
            'N_stage2': N2, 'R_stage2': R2,
            'N_stage3': N3, 'R_stage3': R3,
            'best_N': c2, 'best_R2': float(R2[i2])
        }
    i3 = int(np.nanargmax(R3))
    c3 = float(N3[i3])
    return {
        'N_stage1': N1, 'R_stage1': R1,
        'N_stage2': N2, 'R_stage2': R2,
        'N_stage3': N3, 'R_stage3': R3,
        'best_N': c3, 'best_R2': float(R3[i3])
    }

scan_res = three_stage_r2_scan()

best_N = scan_res['best_N']
best_r2 = scan_res['best_R2']

print(f'The best fit occurs at N={best_N:.1f}')
print(f'The R2 (calibrated) of the best fit is {best_r2}')
print(f'R2 of preferred fit is {R_squared(12)}')

# 使用最佳 N 生成“幅度/背景对齐”的对比图（在保留原第三幅图的基础上新增一幅）
best_blur_patt = Blurred_fringes(best_N)

# 与 R^2 相同窗口且同样排除中心±250像素，做线性标定 y ≈ α·theory + b
period_px = (keV2m(ener) * L / d) / detec_pixel_size
K = 8
half = int(max(10, K * period_px))
s = max(0, central_idx - half)
e = min(len(norm_intensity), central_idx + half)

exclude_margin_px = 250
left_end = max(s, central_idx - exclude_margin_px)
right_start = min(e, central_idx + exclude_margin_px)
idx = np.arange(len(norm_intensity))
in_window = (idx >= s) & (idx < e)
exclude_center = (idx >= left_end) & (idx < right_start)
valid = in_window & (~exclude_center)

Y = norm_intensity[valid]
X = np.vstack([best_blur_patt[valid], np.ones(np.count_nonzero(valid))]).T
alpha, b = np.linalg.lstsq(X, Y, rcond=None)[0]
scaled_fit = alpha * best_blur_patt + b

# 计算标定后的 R^2（仅用于报告，不改变上面的扫描曲线）
data_mean_win = np.mean(Y)
ss_res_scaled = np.sum((Y - (alpha * best_blur_patt[valid] + b)) ** 2)
ss_tot_win = np.sum((Y - data_mean_win) ** 2)
R2_scaled = 1 - ss_res_scaled / ss_tot_win if ss_tot_win > 0 else 0.0

fig = plt.figure(figsize=(10, 6))
ax2b = fig.add_subplot(111)
ax2b.plot(pixels, norm_intensity, color='red', label='Observed (CSV)')
ax2b.plot(pixels, scaled_fit, color='k', label=f'Analytical (blurred, scaled)\nN={best_N:.1f}, α={alpha:.3f}, b={b:.3e}, R²={R2_scaled:.3f}')
ax2b.set_ylabel('Intensity (a.u.)')
ax2b.set_xlabel('Pixel Number')
ax2b.set_title('Observed vs scaled theoretical pattern (using best N)')
ax2b.grid(True, alpha=0.3)
ax2b.legend()
plt.show()

# 图4：R^2 扫描（三阶段，均为标定后：stage-1=10，stage-2=2，stage-3=0.1）
plt.figure(figsize=(10, 6))
plt.plot(scan_res['N_stage1'], scan_res['R_stage1'], '--', color='gray', alpha=0.7, label='R² calibrated (stage-1, step=10)')
plt.plot(scan_res['N_stage2'], scan_res['R_stage2'], '-', color='orange', alpha=0.9, label='R² calibrated (stage-2, step=2)')
if scan_res['N_stage3'].size:
    plt.plot(scan_res['N_stage3'], scan_res['R_stage3'], '-', color='tab:blue', label='R² calibrated (stage-3, step=0.1)')
plt.axvline(best_N, color='tab:green', linestyle=':', label=f'Best N = {best_N:.1f}')
plt.xlabel('Source extension N')
plt.ylabel(r'$R^{2}$')
plt.title('Goodness of fit: $R^{2}$ vs source extension N (two-stage calibrated)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

###########################################################################
# 可见度计算与展示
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
        plt.plot([], [], ' ', label=f'Visibility V = {visibility:.3f}')
        plt.plot([], [], ' ', label=f'Pixel period ≈ {pixel_period} px (~{phys_period_um:.2f} μm)')
    else:
        plt.plot([], [], ' ', label=f'Visibility V = {visibility:.3f}')
    plt.xlabel('Pixel Number')
    plt.ylabel('Intensity (a.u.)')
    plt.title('Fringe visibility estimation (centered at global max)')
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
                rotation=90,
            )
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.show()

    return float(visibility)


V = calculate_visibility(norm_intensity)
print(f'The visibility is {V}')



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
# 新增：对“最佳标定后拟合曲线”的对比度计算与展示（与观测对比）
def _visibility_from_series(series, order=6, use_smoothing=True):
    if use_smoothing:
        window_length = max(11, (len(series) // 50) * 2 + 1)
        window_length = min(window_length, len(series) - (1 - len(series) % 2))
        if window_length <= 3:
            window_length = 5
        if window_length % 2 == 0:
            window_length += 1
        smooth_series = savgol_filter(series, window_length, polyorder=3)
    else:
        smooth_series = series

    minima = np.sort(argrelextrema(smooth_series, np.less, order=order)[0])
    maxima = np.sort(argrelextrema(smooth_series, np.greater, order=order)[0])
    if len(maxima) == 0 or len(minima) == 0:
        return None
    c = int(np.argmax(smooth_series))
    left_mins = minima[minima < c]
    right_mins = minima[minima > c]
    if len(left_mins) == 0 and len(right_mins) == 0:
        return None
    left_idx = left_mins[-1] if len(left_mins) > 0 else None
    right_idx = right_mins[0] if len(right_mins) > 0 else None
    Imax = float(series[c])
    if left_idx is not None and right_idx is not None:
        Imin = float((series[left_idx] + series[right_idx]) / 2.0)
    elif left_idx is not None:
        Imin = float(series[left_idx])
    else:
        Imin = float(series[right_idx])
    V = (Imax - Imin) / (Imax + Imin)
    return {
        'central': c,
        'left_min': left_idx,
        'right_min': right_idx,
        'visibility': float(V),
        'Imax': float(Imax),
        'Imin': float(Imin),
        'x_Imax': float(pixels[c]) if 'pixels' in globals() else float(c),
        'x_left': float(pixels[left_idx]) if left_idx is not None and 'pixels' in globals() else None,
        'x_right': float(pixels[right_idx]) if right_idx is not None and 'pixels' in globals() else None,
        'smooth': smooth_series,
        'minima': minima,
        'maxima': maxima,
    }


def plot_best_fit_visibility_and_calibration():
    # 使用上文计算得到的 scaled_fit、best_N、alpha、b
    obs = _visibility_from_series(norm_intensity, order=6, use_smoothing=True)
    fitv = _visibility_from_series(scaled_fit, order=6, use_smoothing=True)

    plt.figure(figsize=(10, 6))
    # 观测曲线及其平滑与关键点
    plt.plot(pixels, norm_intensity, color='tab:red', label='Observed (CSV)')
    if obs is not None:
        plt.plot(pixels, obs['smooth'], '--', color='salmon', alpha=0.7, label='Observed smoothed')
        plt.plot(pixels[obs['central']], norm_intensity[obs['central']], 'ro', ms=7, label='Obs central max')
        if obs['left_min'] is not None:
            plt.plot(pixels[obs['left_min']], norm_intensity[obs['left_min']], 'go', ms=7, label='Obs left min')
        if obs['right_min'] is not None:
            plt.plot(pixels[obs['right_min']], norm_intensity[obs['right_min']], 'mo', ms=7, label='Obs right min')

    # 标定后理论曲线及其平滑与关键点
    plt.plot(pixels, scaled_fit, color='k', label='Analytical (blurred, scaled)')
    if fitv is not None:
        plt.plot(pixels, fitv['smooth'], '--', color='gray', alpha=0.7, label='Scaled fit smoothed')
        plt.plot(pixels[fitv['central']], scaled_fit[fitv['central']], 'ks', ms=6, label='Fit central max')
        if fitv['left_min'] is not None:
            plt.plot(pixels[fitv['left_min']], scaled_fit[fitv['left_min']], 'gs', ms=6, label='Fit left min')
        if fitv['right_min'] is not None:
            plt.plot(pixels[fitv['right_min']], scaled_fit[fitv['right_min']], 'ms', ms=6, label='Fit right min')

    # 周期箭头：优先使用“周边稳定区域”估计
    if obs is not None and obs['left_min'] is not None and obs['right_min'] is not None:
        pixel_period = None
        try:
            if '_px_period' in globals() and _px_period is not None:
                pixel_period = int(_px_period)
        except Exception:
            pixel_period = None
        if pixel_period is None:
            pixel_period = int(abs(obs['right_min'] - obs['left_min']))
        phys_period_um = pixel_period * detec_pixel_size * 1e6
        y_level = np.min(norm_intensity) + 0.15 * (np.max(norm_intensity) - np.min(norm_intensity))
        plt.annotate('',
                     xy=(pixels[obs['left_min']], y_level),
                     xytext=(pixels[obs['right_min']], y_level),
                     arrowprops=dict(arrowstyle='<->', color='gray', lw=1.5))
        plt.text((pixels[obs['left_min']] + pixels[obs['right_min']]) / 2.0,
                 y_level + 0.02 * (np.max(norm_intensity) - np.min(norm_intensity)),
                 f'{pixel_period} px (~{phys_period_um:.2f} μm)',
                 color='gray', ha='center', va='bottom')

    # 图例补充可见度与标定参数
    if obs is not None:
        plt.plot([], [], ' ', label=f'V_obs = {obs["visibility"]:.3f}')
    if fitv is not None:
        plt.plot([], [], ' ', label=f'V_fit(scaled) = {fitv["visibility"]:.3f}')
    plt.plot([], [], ' ', label=f'N = {best_N:.1f}, α = {alpha:.3f}, b = {b:.3e}')

    plt.xlabel('Pixel Number')
    plt.ylabel('Intensity (a.u.)')
    plt.title('Visibility on best scaled fit vs observed')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    plt.show()

    # 终端详细输出：可见度计算过程
    if obs is not None:
        print('[Visibility][Observed]')
        print(f"  Imax = {obs['Imax']:.6g} at pixel ~ {obs['x_Imax']:.2f}")
        if obs['left_min'] is not None and obs['right_min'] is not None:
            print(f"  Imin = avg({norm_intensity[obs['left_min']]:.6g}, {norm_intensity[obs['right_min']]:.6g}) = {obs['Imin']:.6g}")
            print(f"        at pixels ~ {obs['x_left']:.2f}, {obs['x_right']:.2f}")
        elif obs['left_min'] is not None:
            print(f"  Imin = {obs['Imin']:.6g} at pixel ~ {obs['x_left']:.2f}")
        else:
            print(f"  Imin = {obs['Imin']:.6g} at pixel ~ {obs['x_right']:.2f}")
        print(f"  V_obs = (Imax - Imin) / (Imax + Imin) = {obs['visibility']:.6f}")

    if fitv is not None:
        print('[Visibility][Scaled Fit]')
        print(f"  Imax = {fitv['Imax']:.6g} at pixel ~ {fitv['x_Imax']:.2f}")
        if fitv['left_min'] is not None and fitv['right_min'] is not None:
            print(f"  Imin = avg({scaled_fit[fitv['left_min']]:.6g}, {scaled_fit[fitv['right_min']]:.6g}) = {fitv['Imin']:.6g}")
            print(f"        at pixels ~ {fitv['x_left']:.2f}, {fitv['x_right']:.2f}")
        elif fitv['left_min'] is not None:
            print(f"  Imin = {fitv['Imin']:.6g} at pixel ~ {fitv['x_left']:.2f}")
        else:
            print(f"  Imin = {fitv['Imin']:.6g} at pixel ~ {fitv['x_right']:.2f}")
        print(f"  V_fit(scaled) = (Imax - Imin) / (Imax + Imin) = {fitv['visibility']:.6f}")


plot_best_fit_visibility_and_calibration()

###############################################################################
# 依据弯铁光源：计算 D0 与最终 D（在最优 N 下）
# 公式：D0 = λ/(4π) [衍射极限]；  D = (R / L) * N * δx + D0
# 其中：R=光源到双缝距离（m）；D0=衍射极限光源尺寸（m）；
#       N=最佳源扩展（无量纲）；δx=像素尺寸（m）；L=缝到探测器距离（m）。

def compute_D_with_bending_source(R_source_m: float, L_eff_m: float):
    lam = keV2m(ener)  # m
    D0_m = lam / (4 * np.pi)  # 衍射极限
    delta_x_m = detec_pixel_size
    N_opt = float(best_N)
    D_m = (R_source_m / L) * N_opt * delta_x_m + D0_m

    print('[Bending source D computation]')
    print(f'  λ = {lam:.6e} m  (from energy {ener} keV)')
    print(f'  R = {R_source_m:.3f} m,  L_eff = {L_eff_m:.3f} m,  L = {L:.6f} m (calibrated)')
    print(f'  N*δx = {N_opt:.3f} * {delta_x_m:.6e} m = {N_opt*delta_x_m:.6e} m')
    print(f'  D0 = λ/(4π) = {D0_m:.6e} m  ({D0_m*1e6:.3f} μm) [diffraction limit]')
    print(f'  D  = (R/L)*N*δx + D0 = {(R_source_m/L)*N_opt*delta_x_m + D0_m:.6e} m  ({D_m*1e6:.3f} μm)')
    # 相干长度：l_c = λ R / (2 D)
    lc_m = lam * R_source_m / (2.0 * D_m)
    print(f'  l_c = λ·R / (2D) = {lc_m:.6e} m  ({lc_m*1e6:.3f} μm)')

    # 便于外部使用
    return {
        'lambda_m': lam,
        'D0_m': D0_m,
        'D_m': D_m,
        'lc_m': lc_m,
        'N_opt': N_opt,
        'delta_x_m': delta_x_m,
    }


# 用户给定：R=3 m，次级光源有效长度 L_eff=1.7 m
_D_res = compute_D_with_bending_source(R_source_m=3.0, L_eff_m=1.7)

###############################################################################
# 追加：L 标定计算过程的详细输出，放在脚本末尾便于核对
def print_L_calculation_summary():
    lam = keV2m(ener)
    USE_PERI = bool(globals().get('USE_PERIPHERAL_FOR_L', False))
    px_center = globals().get('_px_period_center')
    px_periph = globals().get('_px_period_periph')
    px_used = globals().get('_px_period')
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
        print(f'    => L = {L:.6f} m (current)')
    else:
        print('  WARNING: pixel period undefined; cannot derive L.')

print_L_calculation_summary()

# =============================
# 图N：最终残差图（实测-拟合）
# 使用与R²相同的有效窗口，并在全域同时绘制，便于对比
try:
    residual_full = norm_intensity - scaled_fit
    s, e, valid_mask = _compute_window_and_mask()
    rms_full = float(np.sqrt(np.mean((residual_full[np.isfinite(residual_full)])**2)))
    rms_win = float(np.sqrt(np.mean((residual_full[valid_mask])**2))) if np.any(valid_mask) else float('nan')

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    ax.plot(pixels, residual_full, color='tab:purple', lw=1.2, label='Residual = Observed - Scaled fit (full)')
    # 高亮有效窗口
    ax.axvspan(pixels[s], pixels[e-1], color='gray', alpha=0.12, label='R² window')
    ax.axhline(0.0, color='k', lw=1.0, linestyle='--')

    # —— 计算并标注：主峰两侧最近极小的像素间距（以及物理尺寸）与主峰FWHM ——
    # 在窗口内平滑残差，提取极值
    res_win = residual_full[s:e]
    # Savitzky-Golay 平滑
    try:
        winlen = max(11, (len(res_win) // 50) * 2 + 1)
        if winlen % 2 == 0:
            winlen += 1
        res_sm = savgol_filter(res_win, winlen, polyorder=3)
    except Exception:
        res_sm = res_win

    # 主峰索引（窗口内）
    peak_rel = int(np.nanargmax(res_sm))
    peak_idx = s + peak_rel
    peak_val = float(res_sm[peak_rel])

    # 极小索引（窗口内）
    mins_rel = np.sort(argrelextrema(res_sm, np.less, order=6)[0])
    left_mins = mins_rel[mins_rel < peak_rel]
    right_mins = mins_rel[mins_rel > peak_rel]
    left_min_idx = s + int(left_mins[-1]) if left_mins.size else None
    right_min_idx = s + int(right_mins[0]) if right_mins.size else None

    # 画出主峰与两侧极小
    ax.plot(pixels[peak_idx], residual_full[peak_idx], 'ro', ms=6, label='Residual main peak')
    if left_min_idx is not None:
        ax.plot(pixels[left_min_idx], residual_full[left_min_idx], 'gs', ms=6, label='Left min')
    if right_min_idx is not None:
        ax.plot(pixels[right_min_idx], residual_full[right_min_idx], 'ms', ms=6, label='Right min')

    # 两侧极小间距与标注
    if left_min_idx is not None and right_min_idx is not None:
        span_px = int(pixels[right_min_idx] - pixels[left_min_idx])
        span_um = span_px * detec_pixel_size * 1e6
        y_ann = np.min(residual_full) + 0.12 * (np.max(residual_full) - np.min(residual_full))
        ax.annotate('', xy=(pixels[left_min_idx], y_ann), xytext=(pixels[right_min_idx], y_ann),
                    arrowprops=dict(arrowstyle='<->', color='crimson', lw=1.8))
        ax.text((pixels[left_min_idx] + pixels[right_min_idx]) / 2.0,
                y_ann + 0.02 * (np.max(residual_full) - np.min(residual_full)),
                f'min-to-min span ≈ {span_px} px (~{span_um:.1f} μm)',
                color='crimson', ha='center', va='bottom')

    # FWHM 计算与标注（基于平滑曲线 res_sm）
    if peak_val > 0:
        half = 0.5 * peak_val
        # 左半高点
        left_indices = np.where(res_sm[:peak_rel] < half)[0]
        if left_indices.size:
            i2 = left_indices[-1]
            i1 = i2 + 1
            # 线性插值
            x_left = s + i1 + (half - res_sm[i1]) / (res_sm[i2] - res_sm[i1] + 1e-12)
        else:
            x_left = float(s)
        # 右半高点
        right_indices = np.where(res_sm[peak_rel:] < half)[0]
        if right_indices.size:
            j1 = peak_rel + right_indices[0] - 1
            j2 = j1 + 1
            x_right = s + j1 + (half - res_sm[j1]) / (res_sm[j2] - res_sm[j1] + 1e-12)
        else:
            x_right = float(e - 1)
        fwhm_px = float(x_right - x_left)
        fwhm_um = fwhm_px * detec_pixel_size * 1e6
        # 标注FWHM
        y_f = peak_val * 0.5
        ax.hlines(y=y_f, xmin=x_left, xmax=x_right, colors='orange', linestyles='-', lw=2.0, label='FWHM')
        ax.text((x_left + x_right) / 2.0, y_f + 0.002,
                f'FWHM ≈ {fwhm_px:.1f} px (~{fwhm_um:.1f} μm)', color='orange', ha='center', va='bottom')

    ax.set_xlabel('Pixel Number')
    ax.set_ylabel('Residual (a.u.)')
    ax.set_title(f'Residuals between observed and scaled fit  (RMS full={rms_full:.4f}, RMS window={rms_win:.4f})')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.show()
except Exception as _:
    pass

