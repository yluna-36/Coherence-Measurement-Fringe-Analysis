import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema, savgol_filter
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

ener = 6.9  # keV
I_0 = 1
a = 3.2e-6  # slit width in m
d = 101e-6  # slit separation in m
L = 6.0  # slit to detector distance in m
detec_pixel_size = 0.72e-6  # pixel size in m

x = np.arange(-500, 500) * detec_pixel_size + 1e-9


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
ax2.plot(np.arange(len(blur_patt)), blur_patt, color='k', label='Analytical (blurred)')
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


def R_squared(N):
    fit = Blurred_fringes(N)
    ss_res = np.sum(np.square(norm_intensity[350:650] - fit[350:650]))
    data_mean = np.mean(norm_intensity[350:650])
    ss_tot = np.sum(np.square(norm_intensity[350:650] - data_mean))
    R2 = 1 - (ss_res / ss_tot)
    return R2


r2_scan = [R_squared(j) for j in np.arange(1, 30, 0.1)]
N_range = [j for j in np.arange(1, 30, 0.1)]

r2_arr = np.array(r2_scan)
r2_max = np.max(r2_arr)

best_fit = max(r2_scan)
bestfit_index = r2_scan.index(r2_max)

print(f'The best fit occurs at N={r2_scan.index(r2_max)+1}')
print(f'The R2 of the best fit is {r2_max}')
print(f'R2 of preferred fit is {R_squared(12)}')

# 图4：R^2 扫描
plt.figure(figsize=(10, 6))
plt.plot(N_range, r2_scan, color='tab:blue')
plt.xlabel('Source extension N')
plt.ylabel(r'$R^{2}$')
plt.title('Goodness of fit: $R^{2}$ vs source extension N')
plt.grid(True, alpha=0.3)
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
    # 将可见度加入图例
    plt.plot([], [], ' ', label=f'Visibility V = {visibility:.3f}')
    plt.xlabel('Pixel Number')
    plt.ylabel('Intensity (a.u.)')
    plt.title('Fringe visibility estimation (centered at global max)')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.show()

    return float(visibility)


V = calculate_visibility(norm_intensity)
print(f'The visibility is {V}')


