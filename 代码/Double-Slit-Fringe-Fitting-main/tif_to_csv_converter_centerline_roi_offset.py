# -*- coding: utf-8 -*-
"""
中心线/ROI/偏移线 三曲线对比（不考虑旋转）
- 读取TIF图像
- 以每行最大值位置作为中心线
- 提供两个滑块：
  1) ROI半宽（左右各取若干像素做均值）
  2) 水平偏移（仅用于“偏移线”曲线）
- 同时绘制三张曲线图：
  a) 中心线强度（单像素）
  b) 中心线左右ROI均值曲线
  c) 中心线平行偏移线（单像素）
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from tifffile import imread
import os
from scipy.signal import find_peaks, savgol_filter

plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def compute_center_x(image, robust=True, median_window=51, max_jump_px=40):
    """逐行取最大值位置作为中心；可选鲁棒处理以抑制离群与噪点。
    - median_window: 滑动中值窗口（奇数）
    - max_jump_px: 与中值偏差超过该像素数则视为离群，用中值替换
    """
    H, W = image.shape
    x_raw = np.argmax(image, axis=1).astype(int)
    if not robust:
        return x_raw

    # 滑动中值平滑
    k = int(max(3, median_window | 1))  # 确保为奇数
    half = k // 2
    x_med = np.empty_like(x_raw)
    for i in range(H):
        i0 = 0 if i - half < 0 else i - half
        i1 = H if i + half + 1 > H else i + half + 1
        x_med[i] = int(np.median(x_raw[i0:i1]))

    # 离群抑制：超过阈值的点用中值替换，然后再次轻度平滑
    dev = np.abs(x_raw - x_med)
    x_filt = np.where(dev > max_jump_px, x_med, x_raw)

    # 轻度平滑（小窗口）
    k2 = 9
    half2 = k2 // 2
    x_smooth = np.empty_like(x_filt)
    for i in range(H):
        i0 = 0 if i - half2 < 0 else i - half2
        i1 = H if i + half2 + 1 > H else i + half2 + 1
        x_smooth[i] = int(np.median(x_filt[i0:i1]))

    return x_smooth


def compute_curves(image, center_x, roi_half_width, offset_pixels):
    H, W = image.shape
    # 曲线1：中心线（单像素）
    y_idx = np.arange(H)
    x_center = center_x
    x_center = np.clip(x_center, 0, W - 1)
    curve_center = image[y_idx, x_center].astype(float)

    # 曲线2：ROI均值（中心线左右各 roi_half_width 个像素）
    curve_roi = np.zeros(H, dtype=float)
    if roi_half_width < 0:
        roi_half_width = 0
    for y in range(H):
        x0 = int(max(0, x_center[y] - roi_half_width))
        x1 = int(min(W, x_center[y] + roi_half_width + 1))
        if x1 > x0:
            curve_roi[y] = float(np.mean(image[y, x0:x1]))
        else:
            curve_roi[y] = float(image[y, x_center[y]])

    # 曲线3：偏移线（单像素，中心线水平平移 offset_pixels）
    x_shift = np.clip(x_center + int(offset_pixels), 0, W - 1)
    curve_offset = image[y_idx, x_shift].astype(float)

    return curve_center, curve_roi, curve_offset


def interactive_centerline_roi_offset(image_path, roi=None, robust_center=True, median_window=51, max_jump_px=40):
    print(f"正在处理TIF文件: {image_path}")
    image = imread(image_path)
    if image.ndim > 2:
        image = image[0]
        print("多帧图像，使用第一帧")

    if roi is not None:
        r0, r1, c0, c1 = roi
        image = image[r0:r1, c0:c1]
        print(f"ROI裁剪: {roi}")

    H, W = image.shape
    print(f"图像尺寸: {H} x {W}")

    center_x = compute_center_x(image, robust=robust_center, median_window=median_window, max_jump_px=max_jump_px)

    # 初始参数
    init_roi_half_width = 3
    init_offset = 0

    curve_center, curve_roi, curve_offset = compute_curves(
        image, center_x, init_roi_half_width, init_offset
    )

    # 布局：左侧两张曲线 + 1张“锁定y轴”的ROI曲线 + 2张V局部放大(50~100, 50~500)，右侧一张图像示意
    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(6, 2, width_ratios=[2.2, 1.0], height_ratios=[1, 1, 0.8, 0.6, 0.6, 0.001])
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.08, top=0.95, hspace=0.32, wspace=0.2)

    y_pixels = np.arange(H)

    # 中心线
    ax1 = fig.add_subplot(gs[0, 0])
    line_center, = ax1.plot(y_pixels, curve_center, color='C0', linewidth=1.5)
    ax1.set_title('中心线强度（单像素）')
    ax1.set_xlabel('像素位置（行）')
    ax1.set_ylabel('强度')
    ax1.grid(True)

    # ROI均值
    ax2 = fig.add_subplot(gs[1, 0])
    line_roi, = ax2.plot(y_pixels, curve_roi, color='C1', linewidth=1.5)
    ax2.set_title('中心线左右ROI均值（半宽可调）')
    ax2.set_xlabel('像素位置（行）')
    ax2.set_ylabel('强度')
    ax2.grid(True)

    # 第三行：ROI均值（锁定y轴）
    ax2_fixed = fig.add_subplot(gs[2, 0])
    line_roi_fixed, = ax2_fixed.plot(y_pixels, curve_roi, color='C1', linewidth=1.2)
    ax2_fixed.set_title('中心线左右ROI均值（锁定y轴，便于对比稀释）')
    ax2_fixed.set_xlabel('像素位置（行）')
    ax2_fixed.set_ylabel('强度')
    ax2_fixed.grid(True)
    # 锁定y轴上限以初始曲线为基准
    y_fixed_max = max(1.0, float(np.max(curve_roi)) * 1.05)
    y_fixed_min = 0.0
    ax2_fixed.set_ylim(y_fixed_min, y_fixed_max)

    # 右侧：原始图像 + 采样示意覆盖
    ax_img = fig.add_subplot(gs[:, 1])
    ax_img.imshow(image, cmap='gray', origin='upper')
    ax_img.set_title('光斑与采样示意')
    ax_img.set_xlabel('X（列）')
    ax_img.set_ylabel('Y（行）')
    ax_img.set_xlim(0, W - 1)
    ax_img.set_ylim(H - 1, 0)

    # 初始覆盖：黄色虚线为“偏移线”采样；红色半透明带为“ROI 带状区域”
    x_shift = np.clip(center_x + init_offset, 0, W - 1)
    x_left = np.clip(center_x - init_roi_half_width, 0, W - 1)
    x_right = np.clip(center_x + init_roi_half_width, 0, W - 1)
    # 去除水平偏移黄虚线，仅保留ROI带状区域
    band_poly = ax_img.fill_betweenx(y_pixels, x_left, x_right, color='red', alpha=0.25)

    # V(50~100 px) 局部放大
    ax_v_zoom = fig.add_subplot(gs[3, 0])
    ax_v_zoom.set_title('V(ROI) 局部放大：w ∈ [50, 100] px')
    ax_v_zoom.set_xlabel('ROI半宽 (px)')
    ax_v_zoom.set_ylabel('V')
    ax_v_zoom.grid(True)

    def find_peak_minima(curve):
        """在主峰两侧寻找“就近且显著”的两个谷值点。
        策略：
        - 先对曲线做轻度 Savitzky-Golay 平滑，以抑制毛刺
        - 取主峰位置 peak_idx（平滑后）
        - 在 peak 左右各自的窗口内（长度为曲线长度的1/4，至少20）寻找局部最小；
          如无严格局部最小，则取窗口内全局最小。
        返回 (peak_idx, left_min_idx, right_min_idx)
        """
        n = curve.size
        if n == 0:
            return None, None, None
        # Savitzky-Golay 平滑
        try:
            win = max(5, min(n // 5 * 2 + 1, 101))  # 奇数窗口，<=101
            if win >= n:
                win = n - 1 if (n - 1) % 2 == 1 else n - 2
                win = max(5, win)
            smooth = savgol_filter(curve.astype(float), window_length=win, polyorder=2, mode='interp')
        except Exception:
            smooth = curve.astype(float)

        peak_idx = int(np.argmax(smooth))

        def local_min_in_range(arr, a, b):
            a = max(1, int(a))
            b = min(n - 2, int(b))
            if b <= a:
                return None
            # 局部极小（比相邻两边小等于）
            candidates = []
            for i in range(a, b + 1):
                if arr[i] <= arr[i - 1] and arr[i] <= arr[i + 1]:
                    candidates.append(i)
            if candidates:
                # 选择离峰最近者
                dists = [abs(i - peak_idx) for i in candidates]
                return int(candidates[int(np.argmin(dists))])
            # 兜底：取该窗口内的全局最小
            i_min = int(a + np.argmin(arr[a:b + 1]))
            return i_min

        span = max(20, n // 4)
        left_min = local_min_in_range(smooth, peak_idx - span, peak_idx - 1)
        right_min = local_min_in_range(smooth, peak_idx + 1, peak_idx + span)
        return peak_idx, left_min, right_min

    def compute_visibility(curve):
        if curve.size == 0:
            return np.nan
        Imax = float(np.max(curve))
        if Imax <= 0:
            return np.nan
        peak_idx, left_idx, right_idx = find_peak_minima(curve)
        mins = []
        if left_idx is not None:
            mins.append(float(curve[left_idx]))
        if right_idx is not None:
            mins.append(float(curve[right_idx]))
        if len(mins) == 0:
            return np.nan
        Imin = float(np.mean(mins))
        denom = Imax + Imin
        if denom <= 0:
            return np.nan
        return (Imax - Imin) / denom

    max_w = 500
    # 采样点数适中，避免交互卡顿
    num_samples = 40
    widths_sample = np.linspace(0, max_w, num_samples, dtype=int)
    widths_sample = np.unique(widths_sample)

    def compute_V_curve(current_offset):
        Vs = []
        for w in widths_sample:
            _, c_roi_tmp, _ = compute_curves(image, center_x, int(w), int(current_offset))
            Vs.append(compute_visibility(c_roi_tmp))
        return np.array(Vs)

    v_vals = compute_V_curve(init_offset)

    def nearest_idx(arr, val):
        return int(np.argmin(np.abs(arr - val)))

    mask_zoom = (widths_sample >= 50) & (widths_sample <= 100)
    w_zoom = widths_sample[mask_zoom]
    v_zoom = v_vals[mask_zoom]
    if w_zoom.size >= 2:
        line_vz, = ax_v_zoom.plot(w_zoom, v_zoom, '-o', ms=4, color='tab:blue')
        i50 = nearest_idx(widths_sample, 50)
        i100 = nearest_idx(widths_sample, 100)
        p50, = ax_v_zoom.plot([widths_sample[i50]], [v_vals[i50]], 'o', color='tab:red', ms=6)
        p100, = ax_v_zoom.plot([widths_sample[i100]], [v_vals[i100]], 'o', color='tab:green', ms=6)
        dv = v_vals[i100] - v_vals[i50]
        pad = max(1e-3, float(np.ptp(v_zoom)) * 0.1)
        ax_v_zoom.set_ylim(float(np.min(v_zoom) - pad), float(np.max(v_zoom) + pad))
        txt_v = ax_v_zoom.text(0.02, 0.95, f'V(50)={v_vals[i50]:.3f}, V(100)={v_vals[i100]:.3f}\nΔV={dv:.4f}',
                               transform=ax_v_zoom.transAxes, ha='left', va='top',
                               bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
    else:
        line_vz, = ax_v_zoom.plot([], [], '-')
        p50, = ax_v_zoom.plot([], [], 'o')
        p100, = ax_v_zoom.plot([], [], 'o')
        txt_v = ax_v_zoom.text(0.02, 0.95, '区间[50,100]无足够采样点', transform=ax_v_zoom.transAxes,
                               ha='left', va='top', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

    # V(50~500 px) 局部放大
    ax_v_zoom_big = fig.add_subplot(gs[4, 0])
    ax_v_zoom_big.set_title('V(ROI) 局部放大：w ∈ [50, 500] px')
    ax_v_zoom_big.set_xlabel('ROI半宽 (px)')
    ax_v_zoom_big.set_ylabel('V')
    ax_v_zoom_big.grid(True)

    mask_zoom_big = (widths_sample >= 50) & (widths_sample <= 500)
    w_zoom_big = widths_sample[mask_zoom_big]
    v_zoom_big = v_vals[mask_zoom_big]
    if w_zoom_big.size >= 2:
        line_vz_big, = ax_v_zoom_big.plot(w_zoom_big, v_zoom_big, '-o', ms=4, color='tab:purple')
        i50b0 = nearest_idx(widths_sample, 50)
        i500b0 = nearest_idx(widths_sample, 500)
        p50_big, = ax_v_zoom_big.plot([widths_sample[i50b0]], [v_vals[i50b0]], 'o', color='tab:red', ms=6)
        p500_big, = ax_v_zoom_big.plot([widths_sample[i500b0]], [v_vals[i500b0]], 'o', color='tab:green', ms=6)
        dv_big = v_vals[i500b0] - v_vals[i50b0]
        pad_big = max(1e-3, float(np.ptp(v_zoom_big)) * 0.1)
        if np.isfinite(pad_big):
            ax_v_zoom_big.set_ylim(float(np.min(v_zoom_big) - pad_big), float(np.max(v_zoom_big) + pad_big))
        txt_v_big = ax_v_zoom_big.text(0.02, 0.95, f'V(50)={v_vals[i50b0]:.3f}, V(500)={v_vals[i500b0]:.3f}\nΔV={dv_big:.4f}',
                                       transform=ax_v_zoom_big.transAxes, ha='left', va='top',
                                       bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
    else:
        line_vz_big, = ax_v_zoom_big.plot([], [], '-')
        p50_big, = ax_v_zoom_big.plot([], [], 'o')
        p500_big, = ax_v_zoom_big.plot([], [], 'o')
        txt_v_big = ax_v_zoom_big.text(0.02, 0.95, '区间[50,500]无足够采样点', transform=ax_v_zoom_big.transAxes,
                                       ha='left', va='top', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

    # 在第二幅与锁定y轴图上标出用于V的三个点（主峰/左右极小）
    pk2, lm2, rm2 = find_peak_minima(curve_roi)
    peak_mark2, = ax2.plot([pk2] if pk2 is not None else [],
                           [curve_roi[pk2]] if pk2 is not None else [],
                           marker='o', color='magenta', linestyle='None', ms=5, label='Imax')
    lmin_mark2, = ax2.plot([lm2] if lm2 is not None else [],
                           [curve_roi[lm2]] if lm2 is not None else [],
                           marker='o', color='cyan', linestyle='None', ms=4, label='Imin')
    rmin_mark2, = ax2.plot([rm2] if rm2 is not None else [],
                           [curve_roi[rm2]] if rm2 is not None else [],
                           marker='o', color='cyan', linestyle='None', ms=4)

    peak_mark2f, = ax2_fixed.plot([pk2] if pk2 is not None else [],
                                  [curve_roi[pk2]] if pk2 is not None else [],
                                  marker='o', color='magenta', linestyle='None', ms=5)
    lmin_mark2f, = ax2_fixed.plot([lm2] if lm2 is not None else [],
                                  [curve_roi[lm2]] if lm2 is not None else [],
                                  marker='o', color='cyan', linestyle='None', ms=4)
    rmin_mark2f, = ax2_fixed.plot([rm2] if rm2 is not None else [],
                                  [curve_roi[rm2]] if rm2 is not None else [],
                                  marker='o', color='cyan', linestyle='None', ms=4)

    # 滑块：ROI半宽
    ax_slider_w = plt.axes([0.12, 0.08, 0.76, 0.035])
    slider_w = Slider(ax_slider_w, 'ROI半宽 (px)', 0, 500, valinit=init_roi_half_width, valstep=1)

    # 去除水平偏移滑块，底部仅保留空间

    def on_change(val):
        roi_w = int(slider_w.val)
        offset = 0
        c_center, c_roi, c_offset = compute_curves(image, center_x, roi_w, offset)
        line_center.set_ydata(c_center)
        line_roi.set_ydata(c_roi)
        line_roi_fixed.set_ydata(c_roi)
        # 自适应刷新
        ax1.relim(); ax1.autoscale_view()
        ax2.relim(); ax2.autoscale_view()
        # 锁定y轴图不改变y范围，仅更新数据
        ax2_fixed.set_ylim(y_fixed_min, y_fixed_max)
        # 更新V点标注
        pk, lm, rm = find_peak_minima(c_roi)
        if pk is None:
            peak_mark2.set_data([], [])
            peak_mark2f.set_data([], [])
        else:
            peak_mark2.set_data([pk], [c_roi[pk]])
            peak_mark2f.set_data([pk], [c_roi[pk]])
        if lm is None:
            lmin_mark2.set_data([], [])
            lmin_mark2f.set_data([], [])
        else:
            lmin_mark2.set_data([lm], [c_roi[lm]])
            lmin_mark2f.set_data([lm], [c_roi[lm]])
        if rm is None:
            rmin_mark2.set_data([], [])
            rmin_mark2f.set_data([], [])
        else:
            rmin_mark2.set_data([rm], [c_roi[rm]])
            rmin_mark2f.set_data([rm], [c_roi[rm]])
        # 更新右侧覆盖
        # 不再更新偏移线
        # 重绘 ROI 带状区域：先移除再添加
        nonlocal band_poly
        try:
            band_poly.remove()
        except Exception:
            pass
        x_left2 = np.clip(center_x - roi_w, 0, W - 1)
        x_right2 = np.clip(center_x + roi_w, 0, W - 1)
        band_poly = ax_img.fill_betweenx(y_pixels, x_left2, x_right2, color='red', alpha=0.25)

        # 更新 V(50~100) 局部放大
        v_vals2 = compute_V_curve(offset)
        mask_zoom2 = (widths_sample >= 50) & (widths_sample <= 100)
        w_zoom2 = widths_sample[mask_zoom2]
        v_zoom2 = v_vals2[mask_zoom2]
        if w_zoom2.size >= 2:
            line_vz.set_data(w_zoom2, v_zoom2)
            i50b = nearest_idx(widths_sample, 50)
            i100b = nearest_idx(widths_sample, 100)
            p50.set_data([widths_sample[i50b]], [v_vals2[i50b]])
            p100.set_data([widths_sample[i100b]], [v_vals2[i100b]])
            dv2 = v_vals2[i100b] - v_vals2[i50b]
            pad2 = max(1e-3, float(np.ptp(v_zoom2)) * 0.1)
            ax_v_zoom.set_xlim(float(np.min(w_zoom2)), float(np.max(w_zoom2)))
            ax_v_zoom.set_ylim(float(np.min(v_zoom2) - pad2), float(np.max(v_zoom2) + pad2))
            txt_v.set_text(f'V(50)={v_vals2[i50b]:.3f}, V(100)={v_vals2[i100b]:.3f}\nΔV={dv2:.4f}')
        else:
            line_vz.set_data([], [])
            p50.set_data([], [])
            p100.set_data([], [])
            txt_v.set_text('区间[50,100]无足够采样点')

        # 更新 V(50~500) 局部放大
        mask_zoom2_big = (widths_sample >= 50) & (widths_sample <= 500)
        w_zoom2_big = widths_sample[mask_zoom2_big]
        v_zoom2_big = v_vals2[mask_zoom2_big]
        if w_zoom2_big.size >= 2:
            line_vz_big.set_data(w_zoom2_big, v_zoom2_big)
            i50c = nearest_idx(widths_sample, 50)
            i500c = nearest_idx(widths_sample, 500)
            p50_big.set_data([widths_sample[i50c]], [v_vals2[i50c]])
            p500_big.set_data([widths_sample[i500c]], [v_vals2[i500c]])
            dv2_big = v_vals2[i500c] - v_vals2[i50c]
            pad2_big = max(1e-3, float(np.ptp(v_zoom2_big)) * 0.1)
            ax_v_zoom_big.set_xlim(float(np.min(w_zoom2_big)), float(np.max(w_zoom2_big)))
            ax_v_zoom_big.set_ylim(float(np.min(v_zoom2_big) - pad2_big), float(np.max(v_zoom2_big) + pad2_big))
            txt_v_big.set_text(f'V(50)={v_vals2[i50c]:.3f}, V(500)={v_vals2[i500c]:.3f}\nΔV={dv2_big:.4f}')
        else:
            line_vz_big.set_data([], [])
            p50_big.set_data([], [])
            p500_big.set_data([], [])
            txt_v_big.set_text('区间[50,500]无足够采样点')
        fig.canvas.draw_idle()

    slider_w.on_changed(on_change)

    plt.show()


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 按需替换你的TIF文件名
    image_path = os.path.join(script_dir, 'roll-rock 15um.tif')
    roi = None

    print('=== 中心线/ROI/偏移线 三曲线对比（不考虑旋转）===')
    print(f'图像文件: {image_path}')

    # 启用鲁棒中心线，抑制尾部异常“伸长”噪点
    interactive_centerline_roi_offset(image_path, roi, robust_center=True, median_window=61, max_jump_px=60)


if __name__ == '__main__':
    main()


