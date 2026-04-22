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
d = 5e-6  # slit separation in m
L = 1.5  # slit to detector distance in m (initial guess; will be calibrated)
detec_pixel_size = 6.5e-6  # pixel size in m (fixed)

# —— 基于观测像素周期反解 L：使理论周期 Δx=λL/d 与观测像素周期×像素尺寸一致 ——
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

_px_period = _estimate_pixel_period_px(norm_intensity)
if _px_period and _px_period > 0:
    lam = keV2m(ener)
    observed_period_m = _px_period * detec_pixel_size
    L_calibrated = observed_period_m * d / lam
    print(f"[Calib] pixel period = {_px_period} px, observed Δx = {observed_period_m*1e6:.3f} μm")
    print(f"[Calib] Calibrated L = {L_calibrated:.6f} m (was {L:.6f} m)")
    L = float(L_calibrated)
else:
    print("[Calib] Failed to estimate pixel period; keep L as given.")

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
    extension = N
    blur = np.zeros_like(coh_inter_patt(x))
    for i in np.arange(0, extension, 0.1):
        blur += coh_inter_patt_sft(x, detec_pixel_size, sft=i)
        blur += coh_inter_patt_sft(x, detec_pixel_size, sft=-i)
    blur = blur / np.linalg.norm(blur)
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
    X = np.vstack([fit[valid], np.ones(np.count_nonzero(valid))]).T
    alpha, b = np.linalg.lstsq(X, Y, rcond=None)[0]
    F_scaled = alpha * fit[valid] + b
    ss_res = np.sum((Y - F_scaled) ** 2)
    data_mean = np.mean(Y)
    ss_tot = np.sum((Y - data_mean) ** 2)
    return 1 - (ss_res / ss_tot)


# 分段扫描：第一段粗扫，第二段精扫
print("开始分段扫描...")

# 第一段：60-120，精度2的粗扫
print("第一段：粗扫 (N=60-120, 步长=2)")
r2_N_range_coarse = np.arange(60, 121, 2.0)  # 包含120
r2_scan_cal_coarse = [R_squared_calibrated(j) for j in r2_N_range_coarse]
r2_arr_cal_coarse = np.array(r2_scan_cal_coarse)
best_coarse_idx = int(np.argmax(r2_arr_cal_coarse))
best_coarse_N = r2_N_range_coarse[best_coarse_idx]
best_coarse_R2 = r2_arr_cal_coarse[best_coarse_idx]

print(f"粗扫最佳结果：N={best_coarse_N:.1f}, R²={best_coarse_R2:.6f}")

# 确定精扫范围：以粗扫最佳点为中心，±10的范围
fine_range_half = 10.0
fine_start = max(60, best_coarse_N - fine_range_half)
fine_end = min(120, best_coarse_N + fine_range_half)

# 第二段：精扫，精度0.1
print(f"第二段：精扫 (N={fine_start:.1f}-{fine_end:.1f}, 步长=0.1)")
r2_N_range_fine = np.arange(fine_start, fine_end + 0.05, 0.1)  # +0.05确保包含端点
r2_scan_cal_fine = [R_squared_calibrated(j) for j in r2_N_range_fine]
r2_arr_cal_fine = np.array(r2_scan_cal_fine)
best_fine_idx = int(np.argmax(r2_arr_cal_fine))
best_fine_N = r2_N_range_fine[best_fine_idx]
best_fine_R2 = r2_arr_cal_fine[best_fine_idx]

print(f"精扫最佳结果：N={best_fine_N:.1f}, R²={best_fine_R2:.6f}")

# 使用精扫结果
r2_N_range = r2_N_range_fine
r2_scan_cal = r2_scan_cal_fine
N_range = [j for j in r2_N_range]

r2_arr_cal = r2_arr_cal_fine
r2_max = float(np.max(r2_arr_cal))

best_fit = float(np.max(r2_arr_cal))
bestfit_index = int(np.argmax(r2_arr_cal))

print(f'最终最佳拟合：N={N_range[bestfit_index]:.1f}')
print(f'最终R² (calibrated) = {r2_max:.6f}')
print(f'R² of preferred fit is {R_squared(12):.6f}')

# 使用最佳 N 生成“幅度/背景对齐”的对比图（在保留原第三幅图的基础上新增一幅）
best_N = r2_N_range[bestfit_index]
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

# 图4：R^2 扫描（仅标定后）
plt.figure(figsize=(10, 6))
plt.plot(N_range, r2_scan_cal, color='tab:blue', label='R² (calibrated α,b)')
plt.xlabel('Source extension N')
plt.ylabel(r'$R^{2}$')
plt.title('Goodness of fit: $R^{2}$ vs source extension N (calibrated)')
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
    # 计算并标注像素条纹周期（左右极小值间距）
    if left_min_idx is not None and right_min_idx is not None:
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


peripheral_period_px = analyze_peripheral_period_and_envelope(norm_intensity, exclude_margin_px=250)
if peripheral_period_px is not None:
    print(f"[Peripheral] Estimated period ≈ {peripheral_period_px:.2f} px (~{peripheral_period_px*detec_pixel_size*1e6:.2f} μm)")
else:
    print("[Peripheral] Failed to estimate period from peripheral regions.")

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

    # 周期箭头：以观测的左右极小值为准
    if obs is not None and obs['left_min'] is not None and obs['right_min'] is not None:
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
# 公式：D0 ≈ λ * R / L_eff；  D = (R / L) * N * δx + D0
# 其中：R=光源到双缝距离（m）；L_eff=弯铁的有效辐射长度（m）；
#       N=最佳源扩展（无量纲）；δx=像素尺寸（m）；L=缝到探测器距离（m）。

def compute_D_with_bending_source(R_source_m: float, L_eff_m: float):
    lam = keV2m(ener)  # m
    D0_m = lam * (R_source_m / L_eff_m)
    delta_x_m = detec_pixel_size
    N_opt = float(best_N)
    D_m = (R_source_m / L) * N_opt * delta_x_m + D0_m

    print('[Bending source D computation]')
    print(f'  λ = {lam:.6e} m  (from energy {ener} keV)')
    print(f'  R = {R_source_m:.3f} m,  L_eff = {L_eff_m:.3f} m,  L = {L:.6f} m (calibrated)')
    print(f'  N*δx = {N_opt:.3f} * {delta_x_m:.6e} m = {N_opt*delta_x_m:.6e} m')
    print(f'  D0 = λ * R / L_eff = {D0_m:.6e} m  ({D0_m*1e6:.3f} μm)')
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


# 用户给定：R=18 m，弯铁有效长度 L_eff=1.7 m
_D_res = compute_D_with_bending_source(R_source_m=18.0, L_eff_m=1.7)