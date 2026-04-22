# -*- coding: utf-8 -*-
"""
Created on Mon May 19 16:21:15 2025

@author: XPCS-laptop
"""

import numpy as np
import matplotlib.pyplot as plt
from tifffile import imread
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_prominences
from scipy.ndimage import rotate

plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

wavelength = 13.5e-9
screen_distance = 1.3
pixel_size = 6.5e-6
roi = (0, 2046,1100, 1200)
image_path = "C:/Users/Administrator/OneDrive/a每日更新/相干性测量/cursor工作区/Diffraction-in-Python-master/test2.tif"
image = imread(image_path)
if image.ndim > 2:
    image = image[0]
if roi is not None:
    r0, r1, c0, c1 = roi
    image = image[r0:r1, c0:c1]
H, W = image.shape
f = np.fft.fft2(image)
fshift = np.fft.fftshift(f)
magnitude = np.abs(fshift)
log_magnitude = np.log1p(magnitude)
profile_y = np.mean(log_magnitude, axis=1)
freq_y = np.fft.fftshift(np.fft.fftfreq(H, d=pixel_size))
profile_y_norm = (profile_y - np.min(profile_y)) / (np.max(profile_y) - np.min(profile_y))

def double_slit_intensity_real_space(x, slit_width, wavelength, screen_distance, slit_distance):
    beta = np.pi * slit_width * x / (wavelength * screen_distance)
    beta = np.where(beta == 0, 1e-10, beta)
    delta = np.pi * slit_distance * x / (wavelength * screen_distance)
    return (np.sin(beta) / beta)**2 * (np.cos(delta))**2

def double_slit_intensity_freq_space(x, slit_width, wavelength, screen_distance, slit_distance):
    I_x = double_slit_intensity_real_space(x, slit_width, wavelength, screen_distance, slit_distance)
    I_k = np.abs(np.fft.fftshift(np.fft.fft(I_x)))
    I_k /= np.max(I_k)
    return I_k

def fit_double_slit_freq(freq, slit_width, slit_distance):
    N = len(freq)
    x = np.linspace(-N//2, N//2, N, endpoint=False) * pixel_size
    return double_slit_intensity_freq_space(x, slit_width, wavelength, screen_distance, slit_distance)

try:
    popt_y, _ = curve_fit(fit_double_slit_freq, freq_y, profile_y_norm,
                          p0=[1e-6, 5e-6], bounds=([0.8e-6, 3e-6], [1.2e-6, 7e-6]))
except RuntimeError:
    popt_y = [2e-6, 75e-6]

fit_curve_y = fit_double_slit_freq(freq_y, *popt_y)

def estimate_visibility(spectrum):
    # 用局部极大值法检测峰
    peaks = np.argwhere((spectrum[1:-1] > spectrum[:-2]) & (spectrum[1:-1] > spectrum[2:]))[:, 0] + 1
    center = len(spectrum) // 2
    center_peak_idx = np.argmin(np.abs(peaks - center))
    center_peak = peaks[center_peak_idx]
    print("零级峰和附近14个峰（共15个）:")
    start = max(center_peak_idx - 7, 0)
    end = min(center_peak_idx + 8, len(peaks))
    for i in range(start, end):
        p = peaks[i]
        tag = "(零级峰)" if i == center_peak_idx else ""
        print(f"  峰{i}: 位置={p}, 值={spectrum[p]:.4f} {tag}")
    if len(peaks) >= 3:
        left_peak = peaks[center_peak_idx-1] if center_peak_idx > 0 else None
        right_peak = peaks[center_peak_idx+1] if center_peak_idx < len(peaks)-1 else None
        if left_peak is not None and right_peak is not None:
            I0 = spectrum[center_peak]
            I1 = (spectrum[left_peak] + spectrum[right_peak]) / 2
            mu = 2 * I1 / I0
            print(f"零级峰值: {I0:.4f}")
            print(f"一级峰值: 左={spectrum[left_peak]:.4f}, 右={spectrum[right_peak]:.4f}, 平均={I1:.4f}")
            print(f"频域法相干性μ = 2 × (一级峰/零级峰) = 2 × ({I1:.4f} / {I0:.4f}) = {mu:.4f}")
            # 拟合曲线峰值
            fit_peaks = np.argwhere((fit_curve_y[1:-1] > fit_curve_y[:-2]) & (fit_curve_y[1:-1] > fit_curve_y[2:]))[:, 0] + 1
            fit_center = len(fit_curve_y) // 2
            fit_center_peak_idx = np.argmin(np.abs(fit_peaks - fit_center))
            fit_center_peak = fit_peaks[fit_center_peak_idx]
            fit_left_peak = fit_peaks[fit_center_peak_idx-1] if fit_center_peak_idx > 0 else None
            fit_right_peak = fit_peaks[fit_center_peak_idx+1] if fit_center_peak_idx < len(fit_peaks)-1 else None
            print("[拟合曲线] 零级峰和正负一级峰：")
            print(f"  零级峰: 位置={fit_center_peak}, 值={fit_curve_y[fit_center_peak]:.4f}")
            if fit_left_peak is not None:
                print(f"  负一级峰: 位置={fit_left_peak}, 值={fit_curve_y[fit_left_peak]:.4f}")
            else:
                print("  负一级峰: 未检测到")
            if fit_right_peak is not None:
                print(f"  正一级峰: 位置={fit_right_peak}, 值={fit_curve_y[fit_right_peak]:.4f}")
            else:
                print("  正一级峰: 未检测到")
            return mu
        else:
            print("未能检测到左右一级峰，相干度设为0")
            return 0
    else:
        print("检测到的峰不足3个，相干度设为0")
        return 0

fringe_visibility = estimate_visibility(profile_y_norm)

# 计算理论一级峰应在的像素位置
theory_dist = int(abs(1 / (popt_y[1] / 1e-6) / (freq_y[1] - freq_y[0])))  # 1/缝距（单位1/mm）转为像素
center = len(profile_y_norm) // 2
left_theory = center - theory_dist
right_theory = center + theory_dist
print(f"理论一级峰应在的位置: 左={left_theory}, 右={right_theory}")
# 在理论位置附近±N像素内找最大值
N = 5
left_peak = left_theory + np.argmax(profile_y_norm[left_theory-N:left_theory+N+1])
right_peak = right_theory + np.argmax(profile_y_norm[right_theory-N:right_theory+N+1])
print(f"物理位置法检测到的一级峰: 左={left_peak}, 值={profile_y_norm[left_peak]:.4f}; 右={right_peak}, 值={profile_y_norm[right_peak]:.4f}")

# --------- 只保留拟合直线像素（自动旋转矫正） ---------
H, W = image.shape
row_indices = np.arange(H)
center_x = np.argmax(image, axis=1)  # 每一行最大值的横坐标
fit = np.polyfit(row_indices, center_x, 1)  # 拟合直线 x = k*y + b
k, b = fit
angle = -np.degrees(np.arctan(k))  # 负号表示逆时针旋转
print(f"自动旋转矫正角度: {angle:.2f} 度")
rotated_image = rotate(image, angle, reshape=False, order=1)
# 重新提取竖直中心线
center_x_rot = np.argmax(rotated_image, axis=1)
centerline_image = np.zeros_like(rotated_image)
for y, x in zip(row_indices, center_x_rot):
    if 0 <= x < W:
        centerline_image[y, x] = rotated_image[y, x]
image = centerline_image
plt.figure(figsize=(6,8))
plt.imshow(image, cmap='gray')
plt.title('旋转矫正后仅中心线像素')
plt.show()
# --------- 新增结束 ---------

# --------- 对比傅里叶变换输入 ---------
# 1. 取一条线（当前image）
profile_y_line = np.mean(log_magnitude, axis=1)
profile_y_norm_line = (profile_y_line - np.min(profile_y_line)) / (np.max(profile_y_line) - np.min(profile_y_line))
print('【仅拟合直线像素】profile_y前10:', profile_y_line[:10])
print('【仅拟合直线像素】profile_y_norm前10:', profile_y_norm_line[:10])

# 2. 取一个范围（原始ROI裁剪image）
image_path = "C:/Users/Administrator/OneDrive/a每日更新/相干性测量/cursor工作区/Diffraction-in-Python-master/test.tif"
image_full = imread(image_path)
if image_full.ndim > 2:
    image_full = image_full[0]
if roi is not None:
    r0, r1, c0, c1 = roi
    image_full = image_full[r0:r1, c0:c1]
log_magnitude_full = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image_full))))
profile_y_range = np.mean(log_magnitude_full, axis=1)
profile_y_norm_range = (profile_y_range - np.min(profile_y_range)) / (np.max(profile_y_range) - np.min(profile_y_range))
print('【ROI范围】profile_y前10:', profile_y_range[:10])
print('【ROI范围】profile_y_norm前10:', profile_y_norm_range[:10])
# --------- 对比傅里叶变换输入 ---------

fig, axs = plt.subplots(1, 3, figsize=(18, 6))
axs[0].imshow(image, cmap='gray')
axs[0].set_title("原始图像")
axs[0].axis('off')
im1 = axs[1].imshow(log_magnitude, cmap='inferno')
axs[1].set_title("二维傅里叶频谱（对数）")
axs[1].axis('off')
fig.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)
axs[2].plot(freq_y * 1e-3, profile_y_norm, label='Y方向频谱')
axs[2].plot(freq_y * 1e-3, fit_curve_y, '--', label='理论拟合')
# --------- 标注0级和1级峰 ---------
peaks = np.argwhere((profile_y_norm[1:-1] > profile_y_norm[:-2]) & (profile_y_norm[1:-1] > profile_y_norm[2:]))[:, 0] + 1
if len(peaks) > 0:
    center_idx = np.argmin(np.abs(peaks - len(profile_y_norm)//2))
    center_peak = peaks[center_idx]
    axs[2].plot(freq_y[center_peak]*1e-3, profile_y_norm[center_peak], 'ro', label='0级峰')
    left_peak = peaks[center_idx-1] if center_idx > 0 else None
    right_peak = peaks[center_idx+1] if center_idx < len(peaks)-1 else None
    if left_peak is not None:
        axs[2].plot(freq_y[left_peak]*1e-3, profile_y_norm[left_peak], 'go', label='1级峰(左)')
    if right_peak is not None:
        axs[2].plot(freq_y[right_peak]*1e-3, profile_y_norm[right_peak], 'bo', label='1级峰(右)')
# --------- 标注拟合曲线的0级和1级峰 ---------
fit_peaks = np.argwhere((fit_curve_y[1:-1] > fit_curve_y[:-2]) & (fit_curve_y[1:-1] > fit_curve_y[2:]))[:, 0] + 1
if len(fit_peaks) > 0:
    fit_center_idx = np.argmin(np.abs(fit_peaks - len(fit_curve_y)//2))
    fit_center_peak = fit_peaks[fit_center_idx]
    axs[2].plot(freq_y[fit_center_peak]*1e-3, fit_curve_y[fit_center_peak], 'mo', label='拟合0级峰')
    fit_left_peak = fit_peaks[fit_center_idx-1] if fit_center_idx > 0 else None
    fit_right_peak = fit_peaks[fit_center_idx+1] if fit_center_idx < len(fit_peaks)-1 else None
    if fit_left_peak is not None:
        axs[2].plot(freq_y[fit_left_peak]*1e-3, fit_curve_y[fit_left_peak], 'co', label='拟合1级峰(左)')
    else:
        axs[2].plot([], [], 'co', label='拟合1级峰(左)')
    if fit_right_peak is not None:
        axs[2].plot(freq_y[fit_right_peak]*1e-3, fit_curve_y[fit_right_peak], 'yo', label='拟合1级峰(右)')
    else:
        axs[2].plot([], [], 'yo', label='拟合1级峰(右)')
axs[2].set_title(f"Y方向频谱拟合\n缝宽: {popt_y[0]*1e6:.2f} um, 缝距: {popt_y[1]*1e6:.2f} um, 相干度: {fringe_visibility:.3f}")
axs[2].set_xlabel("空间频率 (1/mm)")
axs[2].set_ylabel("归一化强度")
axs[2].grid(True)
axs[2].legend()
plt.tight_layout()
plt.show()
print({
    "fitted_slit_width_um": popt_y[0] * 1e6,
    "fitted_slit_distance_um": popt_y[1] * 1e6,
    "estimated_coherence_visibility": fringe_visibility
}) 