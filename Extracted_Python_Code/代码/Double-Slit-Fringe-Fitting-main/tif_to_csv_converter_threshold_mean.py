# -*- coding: utf-8 -*-
"""
TIF到CSV转换器（阈值-列均值法）
功能：
- 读取TIF图像；可选ROI裁剪
- 将低于阈值的像素置零，得到阈值化图像
- 对于每一列，仅对高于阈值的像素求平均（分子：该列阈值以上像素强度之和；分母：该列阈值以上像素数量）
- 生成列方向的强度剖面并保存为CSV
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tifffile import imread
import os
from scipy.signal import find_peaks
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (触发3D投影注册)

plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def render_image_3d(image, pixel_size, title='强度三维地形图'):
    """以三维地形图方式展示图像强度。
    为保证速度，自动按步长抽样。
    横纵轴以微米显示，高度为原始灰度。
    """
    H, W = image.shape
    stride = max(1, int(min(H, W) // 300))
    y = np.arange(0, H, stride) * pixel_size * 1e6
    x = np.arange(0, W, stride) * pixel_size * 1e6
    X, Y = np.meshgrid(x, y)
    Z = image[::stride, ::stride].astype(float)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', linewidth=0, antialiased=True)
    ax.set_xlabel('X (μm)')
    ax.set_ylabel('Y (μm)')
    ax.set_zlabel('灰度')
    ax.set_title(title)
    ax.view_init(elev=45, azim=-60)
    fig.colorbar(surf, shrink=0.6, aspect=12, pad=0.08, label='灰度')
    plt.tight_layout()
    plt.show()


def extract_intensity_profile_threshold_mean(
    image_path,
    roi=None,
    pixel_size=6.5e-6,
    save_csv=True,
    show_plots=True,
    threshold=None,
    interactive=False,
    show_3d=True,
):
    """
    从TIF图像中提取强度剖面（阈值过滤后每列求平均）

    参数:
    - image_path: TIF文件路径
    - roi: 感兴趣区域 (r0, r1, c0, c1)，None表示使用整个图像
    - pixel_size: 像素尺寸 (m)，用于标注含义；当前输出仍以像素为横轴
    - save_csv: 是否保存CSV文件
    - show_plots: 是否显示图像/曲线
    - threshold: 阈值（绝对强度）。None时自动取图像第90百分位作为阈值。

    返回:
    - pixels: 列索引（像素）
    - norm_intensity: 归一化强度（剖面）
    - csv_filename: 保存的CSV文件名（或None）
    """

    print(f"正在处理TIF文件: {image_path}")

    # 读取图像
    image = imread(image_path)
    if image.ndim > 2:
        image = image[0]
        print("多帧图像，使用第一帧")

    # ROI裁剪
    if roi is not None:
        r0, r1, c0, c1 = roi
        image = image[r0:r1, c0:c1]
        print(f"ROI裁剪: {roi}")

    H, W = image.shape
    print(f"图像尺寸: {H} x {W}")

    # 交互模式：先绘制三维图，再打开滑块实时查看阈值影响
    if interactive:
        init_threshold = float(threshold) if threshold is not None else float(np.percentile(image, 90))
        print(f"进入交互模式，初始阈值: {init_threshold:.3f}")
        if show_plots and show_3d:
            render_image_3d(image, pixel_size, title='强度三维地形图（原始图像）')
        interactive_threshold_explorer(image, pixel_size, init_threshold)
        # 交互模式仅用于可视化，不保存CSV，直接返回空结果
        return np.array([]), np.array([]), None

    # 非交互：设定固定阈值
    if threshold is None:
        threshold = float(np.percentile(image, 90))
        print(f"未提供阈值，自动使用第90百分位: threshold={threshold:.3f}")
    else:
        print(f"使用提供的阈值: threshold={threshold}")

    # 阈值化：低于阈值置零（用于展示与计算的便捷）
    masked_image = image.copy().astype(float)
    masked_image[masked_image < threshold] = 0.0

    if show_plots and show_3d:
        render_image_3d(image, pixel_size, title='强度三维地形图（原始图像）')

    if show_plots:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].imshow(image, cmap='gray')
        axes[0].set_title('原始图像')
        axes[0].axis('off')

        # 避免全零情况下的显示问题
        nonzero = masked_image[masked_image > 0]
        if nonzero.size > 0:
            vmin, vmax = np.percentile(nonzero, [5, 99.5])
            axes[1].imshow(masked_image, cmap='gray', vmin=vmin, vmax=vmax)
        else:
            axes[1].imshow(masked_image, cmap='gray')
        axes[1].set_title(f'阈值化图像 (threshold={threshold:.3f})')
        axes[1].axis('off')

        plt.tight_layout()
        plt.show()

    # 计算每列的阈值以上像素的平均值
    print("计算阈值以上像素的列均值剖面...")
    profile = np.zeros(W, dtype=float)

    # 逐列：分子=该列阈值以上像素强度之和；分母=数量
    # 用原始强度值参与求和，但只统计阈值以上像素
    for c in range(W):
        column = image[:, c]
        mask = column >= threshold
        count = int(np.count_nonzero(mask))
        if count > 0:
            profile[c] = float(np.sum(column[mask])) / float(count)
        else:
            profile[c] = 0.0

    # 横轴（列索引）
    pixels = np.arange(W)

    # 归一化：与原脚本一致使用L2范数归一化，避免全零除零
    norm = np.linalg.norm(profile)
    if norm > 0:
        norm_intensity = profile / norm
    else:
        norm_intensity = profile

    # 寻找主峰与两侧首个极小值，用于测量主极小间距
    left_min_idx = None
    right_min_idx = None
    try:
        peak_idx = int(np.argmax(profile))
        minima_idx, _ = find_peaks(-profile)
        left_candidates = minima_idx[minima_idx < peak_idx]
        right_candidates = minima_idx[minima_idx > peak_idx]
        if left_candidates.size > 0:
            left_min_idx = int(left_candidates[-1])
        if right_candidates.size > 0:
            right_min_idx = int(right_candidates[0])
    except Exception as e:
        print(f"自动寻找极小值时出错: {e}")

    if show_plots:
        plt.figure(figsize=(12, 8))

        plt.subplot(2, 1, 1)
        plt.plot(pixels, profile, 'b-', linewidth=1, alpha=0.8)
        plt.xlabel('像素位置（列）')
        plt.ylabel('列均值强度（阈值以上）')
        plt.title('原始列均值强度剖面（阈值过滤）')
        plt.grid(True)

        # 在原始剖面上标注两个主极小及其间距
        if left_min_idx is not None and right_min_idx is not None:
            y_top = np.max(profile) * 0.92
            plt.axvline(left_min_idx, color='orange', linestyle='--', alpha=0.9)
            plt.axvline(right_min_idx, color='orange', linestyle='--', alpha=0.9)
            plt.scatter([left_min_idx, right_min_idx], [profile[left_min_idx], profile[right_min_idx]],
                        color='orange', zorder=5)
            delta_px = right_min_idx - left_min_idx
            delta_um = delta_px * pixel_size * 1e6
            plt.annotate('', xy=(left_min_idx, y_top), xytext=(right_min_idx, y_top),
                         arrowprops=dict(arrowstyle='<->', color='orange', linewidth=1.5))
            plt.text((left_min_idx + right_min_idx) / 2.0, y_top * 1.02,
                     f'Δx = {delta_px} px ({delta_um:.2f} μm)',
                     color='orange', ha='center', va='bottom')

        # 计算并显示对比度（上图）
        V = compute_visibility_contrast(profile, left_min_idx, right_min_idx)
        if np.isfinite(V):
            ax = plt.gca()
            ax.text(0.02, 0.95, f'对比度 V = {V:.3f} ({V*100:.1f}%)', transform=ax.transAxes,
                    ha='left', va='top', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

        plt.subplot(2, 1, 2)
        plt.plot(pixels, norm_intensity, 'r-', linewidth=2)
        plt.xlabel('像素位置（列）')
        plt.ylabel('归一化强度')
        plt.title('归一化强度剖面')
        plt.grid(True)

        # 在归一化剖面上同步标注
        if left_min_idx is not None and right_min_idx is not None:
            y_top2 = np.max(norm_intensity) * 0.92
            plt.axvline(left_min_idx, color='orange', linestyle='--', alpha=0.9)
            plt.axvline(right_min_idx, color='orange', linestyle='--', alpha=0.9)
            plt.scatter([left_min_idx, right_min_idx], [norm_intensity[left_min_idx], norm_intensity[right_min_idx]],
                        color='orange', zorder=5)
            delta_px = right_min_idx - left_min_idx
            delta_um = delta_px * pixel_size * 1e6
            plt.annotate('', xy=(left_min_idx, y_top2), xytext=(right_min_idx, y_top2),
                         arrowprops=dict(arrowstyle='<->', color='orange', linewidth=1.5))
            plt.text((left_min_idx + right_min_idx) / 2.0, y_top2 * 1.02,
                     f'Δx = {delta_px} px ({delta_um:.2f} μm)',
                     color='orange', ha='center', va='bottom')

        # 在归一化图上同步显示对比度（与上图一致）
        V = compute_visibility_contrast(profile, left_min_idx, right_min_idx)
        if np.isfinite(V):
            ax = plt.gca()
            ax.text(0.02, 0.95, f'对比度 V = {V:.3f} ({V*100:.1f}%)', transform=ax.transAxes,
                    ha='left', va='top', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

        plt.tight_layout()
        plt.show()

    # 保存为CSV
    csv_filename = None
    if save_csv:
        df = pd.DataFrame({
            'Distance_(_)': pixels,
            'Gray_Value': norm_intensity * 1000.0
        })

        base_name = os.path.splitext(image_path)[0]
        csv_filename = f"{base_name}_threshold_mean_profile.csv"
        df.to_csv(csv_filename, index=False)
        print(f"强度剖面已保存到: {csv_filename}")
        print("\nCSV文件内容预览:")
        print(df.head())
        print(f"数据点数量: {len(df)}")

    return pixels, norm_intensity, csv_filename


def batch_process_tif_files_threshold_mean(folder_path, roi=None, pixel_size=6.5e-6, threshold=None):
    """
    批量处理文件夹中的TIF文件（阈值-列均值法）
    """

    print(f"批量处理文件夹: {folder_path}")
    tif_files = []
    for file in os.listdir(folder_path):
        if file.lower().endswith('.tif') or file.lower().endswith('.tiff'):
            tif_files.append(os.path.join(folder_path, file))

    print(f"找到 {len(tif_files)} 个TIF文件")

    results = []
    for i, tif_file in enumerate(tif_files):
        print(f"\n处理文件 {i+1}/{len(tif_files)}: {os.path.basename(tif_file)}")
        try:
            pixels, norm_intensity, csv_filename = extract_intensity_profile_threshold_mean(
                tif_file, roi, pixel_size, save_csv=True, show_plots=False, threshold=threshold
            )
            results.append({
                'tif_file': tif_file,
                'csv_file': csv_filename,
                'data_points': len(pixels)
            })
        except Exception as e:
            print(f"处理文件 {tif_file} 时出错: {e}")

    print(f"\n批量处理完成，成功处理 {len(results)} 个文件")
    return results


# ====== 提前定义：交互滑块所需的辅助函数 ======
def compute_profile_and_minima(image, threshold):
    H, W = image.shape
    profile = np.zeros(W, dtype=float)
    for c in range(W):
        column = image[:, c]
        mask = column >= threshold
        count = int(np.count_nonzero(mask))
        profile[c] = float(np.sum(column[mask])) / float(count) if count > 0 else 0.0

    pixels = np.arange(W)
    norm = np.linalg.norm(profile)
    norm_intensity = profile / norm if norm > 0 else profile

    left_min_idx = None
    right_min_idx = None
    try:
        peak_idx = int(np.argmax(profile))
        minima_idx, _ = find_peaks(-profile)
        left_candidates = minima_idx[minima_idx < peak_idx]
        right_candidates = minima_idx[minima_idx > peak_idx]
        if left_candidates.size > 0:
            left_min_idx = int(left_candidates[-1])
        if right_candidates.size > 0:
            right_min_idx = int(right_candidates[0])
    except Exception:
        pass

    return pixels, profile, norm_intensity, left_min_idx, right_min_idx


def compute_visibility_contrast(profile, left_min_idx, right_min_idx):
    """计算可见度对比度 V = (Imax - Imin) / (Imax + Imin)。
    Imin 取两侧主极小的平均；若只有一侧，则用该侧；都没有则返回 NaN。
    """
    if profile.size == 0:
        return np.nan
    Imax = float(np.max(profile))
    mins = []
    if left_min_idx is not None:
        mins.append(float(profile[left_min_idx]))
    if right_min_idx is not None:
        mins.append(float(profile[right_min_idx]))
    if len(mins) == 0:
        return np.nan
    Imin = float(np.mean(mins))
    denom = Imax + Imin
    if denom <= 0:
        return np.nan
    return (Imax - Imin) / denom


def interactive_threshold_explorer(image, pixel_size, init_threshold):
    pixels, profile, norm_intensity, left_min_idx, right_min_idx = compute_profile_and_minima(image, init_threshold)
    V = compute_visibility_contrast(profile, left_min_idx, right_min_idx)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    plt.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.95, hspace=0.28)

    # 初始绘制
    ax1, ax2 = axes
    line1, = ax1.plot(pixels, profile, 'b-', linewidth=1, alpha=0.8)
    ax1.set_xlabel('像素位置（列）')
    ax1.set_ylabel('列均值强度（阈值以上）')
    title1 = '原始列均值强度剖面（阈值过滤）' if not np.isfinite(V) else f'原始列均值强度剖面（阈值过滤）  |  V={V:.3f} ({V*100:.1f}%)'
    ax1.set_title(title1)
    ax1.grid(True)

    line2, = ax2.plot(pixels, norm_intensity, 'r-', linewidth=2)
    ax2.set_xlabel('像素位置（列）')
    ax2.set_ylabel('归一化强度')
    title2 = '归一化强度剖面' if not np.isfinite(V) else f'归一化强度剖面  |  V={V:.3f} ({V*100:.1f}%)'
    ax2.set_title(title2)
    ax2.grid(True)

    # 极小值标注（使用可变句柄便于更新）
    annos = []

    def draw_minima(ax, ydata, l_idx, r_idx):
        for a in annos[:]:
            a.remove()
            annos.remove(a)
        if l_idx is None or r_idx is None:
            return
        y_top = np.max(ydata) * 0.92 if np.max(ydata) > 0 else 1.0
        axv1 = ax.axvline(l_idx, color='orange', linestyle='--', alpha=0.9)
        axv2 = ax.axvline(r_idx, color='orange', linestyle='--', alpha=0.9)
        sc = ax.scatter([l_idx, r_idx], [ydata[l_idx], ydata[r_idx]], color='orange', zorder=5)
        delta_px = r_idx - l_idx
        delta_um = delta_px * pixel_size * 1e6
        arr = ax.annotate('', xy=(l_idx, y_top), xytext=(r_idx, y_top),
                          arrowprops=dict(arrowstyle='<->', color='orange', linewidth=1.5))
        txt = ax.text((l_idx + r_idx) / 2.0, y_top * 1.02,
                      f'Δx = {delta_px} px ({delta_um:.2f} μm)',
                      color='orange', ha='center', va='bottom')
        annos.extend([axv1, axv2, sc, arr, txt])

    draw_minima(ax1, profile, left_min_idx, right_min_idx)
    draw_minima(ax2, norm_intensity, left_min_idx, right_min_idx)

    # 滑块
    ax_slider = plt.axes([0.12, 0.04, 0.76, 0.035])
    min_val = float(np.percentile(image, 10))
    max_val = float(np.percentile(image, 99.9))
    slider = Slider(ax_slider, '阈值', min_val, max_val, valinit=init_threshold, valstep=1)

    def on_change(val):
        th = slider.val
        x, prof, normi, l_idx, r_idx = compute_profile_and_minima(image, th)
        V2 = compute_visibility_contrast(prof, l_idx, r_idx)
        line1.set_ydata(prof)
        line2.set_ydata(normi)
        ax1.relim(); ax1.autoscale_view()
        ax2.relim(); ax2.autoscale_view()
        t1 = '原始列均值强度剖面（阈值过滤）' if not np.isfinite(V2) else f'原始列均值强度剖面（阈值过滤）  |  V={V2:.3f} ({V2*100:.1f}%)'
        t2 = '归一化强度剖面' if not np.isfinite(V2) else f'归一化强度剖面  |  V={V2:.3f} ({V2*100:.1f}%)'
        ax1.set_title(t1)
        ax2.set_title(t2)
        draw_minima(ax1, prof, l_idx, r_idx)
        draw_minima(ax2, normi, l_idx, r_idx)
        fig.canvas.draw_idle()

    slider.on_changed(on_change)
    plt.show()

def main():
    """示例主程序（请按需修改路径与阈值）"""

    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, "5um 73.75.tif")
    roi = None
    pixel_size = 6.5e-6
    threshold = 5379  # 固定阈值；如需自动阈值可改回None
    interactive = True  # 开启交互滑块查看阈值影响

    print("=== TIF到CSV转换器（阈值-列均值法）===")
    print(f"图像文件: {image_path}")
    print(f"ROI设置: {roi}")
    print(f"像素尺寸: {pixel_size*1e6:.2f} μm")

    try:
        pixels, norm_intensity, csv_filename = extract_intensity_profile_threshold_mean(
            image_path, roi, pixel_size, save_csv=not interactive, show_plots=True, threshold=threshold, interactive=interactive
        )

        # 交互模式仅显示图，不返回数据，避免对空数组求统计
        if pixels.size > 0 and norm_intensity.size > 0:
            print("\n=== 处理完成 ===")
            print(f"提取的数据点数量: {len(pixels)}")
            print(f"CSV文件: {csv_filename}")
            print(f"强度范围: {np.min(norm_intensity):.4f} - {np.max(norm_intensity):.4f}")
            print("\n=== 统计信息 ===")
            print(f"平均强度: {np.mean(norm_intensity):.4f}")
            print(f"标准差: {np.std(norm_intensity):.4f}")
            print(f"峰值位置: {int(np.argmax(norm_intensity))}")

    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        print("请检查文件路径、阈值与参数设置")


if __name__ == "__main__":
    main()
def render_image_3d(image, pixel_size, title='强度三维地形图'):
    """以三维地形图方式展示图像强度。
    为保证速度，自动按步长抽样。
    横纵轴以微米显示，高度为原始灰度。
    """
    H, W = image.shape
    stride = max(1, int(min(H, W) // 300))
    y = np.arange(0, H, stride) * pixel_size * 1e6
    x = np.arange(0, W, stride) * pixel_size * 1e6
    X, Y = np.meshgrid(x, y)
    Z = image[::stride, ::stride].astype(float)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', linewidth=0, antialiased=True)
    ax.set_xlabel('X (μm)')
    ax.set_ylabel('Y (μm)')
    ax.set_zlabel('灰度')
    ax.set_title(title)
    ax.view_init(elev=45, azim=-60)
    fig.colorbar(surf, shrink=0.6, aspect=12, pad=0.08, label='灰度')
    plt.tight_layout()
    plt.show()


# ====== 辅助：交互滑块 ======
def compute_profile_and_minima(image, threshold):
    H, W = image.shape
    profile = np.zeros(W, dtype=float)
    for c in range(W):
        column = image[:, c]
        mask = column >= threshold
        count = int(np.count_nonzero(mask))
        profile[c] = float(np.sum(column[mask])) / float(count) if count > 0 else 0.0

    pixels = np.arange(W)
    norm = np.linalg.norm(profile)
    norm_intensity = profile / norm if norm > 0 else profile

    left_min_idx = None
    right_min_idx = None
    try:
        peak_idx = int(np.argmax(profile))
        minima_idx, _ = find_peaks(-profile)
        left_candidates = minima_idx[minima_idx < peak_idx]
        right_candidates = minima_idx[minima_idx > peak_idx]
        if left_candidates.size > 0:
            left_min_idx = int(left_candidates[-1])
        if right_candidates.size > 0:
            right_min_idx = int(right_candidates[0])
    except Exception:
        pass

    return pixels, profile, norm_intensity, left_min_idx, right_min_idx


def interactive_threshold_explorer(image, pixel_size, init_threshold):
    pixels, profile, norm_intensity, left_min_idx, right_min_idx = compute_profile_and_minima(image, init_threshold)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    plt.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.95, hspace=0.28)

    # 初始绘制
    ax1, ax2 = axes
    line1, = ax1.plot(pixels, profile, 'b-', linewidth=1, alpha=0.8)
    ax1.set_xlabel('像素位置（列）')
    ax1.set_ylabel('列均值强度（阈值以上）')
    ax1.set_title('原始列均值强度剖面（阈值过滤）')
    ax1.grid(True)

    line2, = ax2.plot(pixels, norm_intensity, 'r-', linewidth=2)
    ax2.set_xlabel('像素位置（列）')
    ax2.set_ylabel('归一化强度')
    ax2.set_title('归一化强度剖面')
    ax2.grid(True)

    # 极小值标注（使用可变句柄便于更新）
    annos = []

    def draw_minima(ax, ydata, l_idx, r_idx):
        for a in annos[:]:
            a.remove()
            annos.remove(a)
        if l_idx is None or r_idx is None:
            return
        y_top = np.max(ydata) * 0.92 if np.max(ydata) > 0 else 1.0
        axv1 = ax.axvline(l_idx, color='orange', linestyle='--', alpha=0.9)
        axv2 = ax.axvline(r_idx, color='orange', linestyle='--', alpha=0.9)
        sc = ax.scatter([l_idx, r_idx], [ydata[l_idx], ydata[r_idx]], color='orange', zorder=5)
        delta_px = r_idx - l_idx
        delta_um = delta_px * pixel_size * 1e6
        arr = ax.annotate('', xy=(l_idx, y_top), xytext=(r_idx, y_top),
                          arrowprops=dict(arrowstyle='<->', color='orange', linewidth=1.5))
        txt = ax.text((l_idx + r_idx) / 2.0, y_top * 1.02,
                      f'Δx = {delta_px} px ({delta_um:.2f} μm)',
                      color='orange', ha='center', va='bottom')
        annos.extend([axv1, axv2, sc, arr, txt])

    draw_minima(ax1, profile, left_min_idx, right_min_idx)
    draw_minima(ax2, norm_intensity, left_min_idx, right_min_idx)

    # 滑块
    ax_slider = plt.axes([0.12, 0.04, 0.76, 0.035])
    min_val = float(np.percentile(image, 10))
    max_val = float(np.percentile(image, 99.9))
    slider = Slider(ax_slider, '阈值', min_val, max_val, valinit=init_threshold, valstep=1)

    def on_change(val):
        th = slider.val
        x, prof, normi, l_idx, r_idx = compute_profile_and_minima(image, th)
        line1.set_ydata(prof)
        line2.set_ydata(normi)
        ax1.relim(); ax1.autoscale_view()
        ax2.relim(); ax2.autoscale_view()
        draw_minima(ax1, prof, l_idx, r_idx)
        draw_minima(ax2, normi, l_idx, r_idx)
        fig.canvas.draw_idle()

    slider.on_changed(on_change)
    plt.show()


