# -*- coding: utf-8 -*-
"""
读取直通光斑 TIF（灰度）并绘制三维高度图：X/Y 为像素坐标或物理尺寸，Z 为灰度值。
参考读取方式：tif_to_csv_converter.py
目标文件名：Undiffracted beam.tif
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # 激活 3D 投影
from tifffile import imread


plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_tif_as_array(tif_path: str) -> np.ndarray:
    img = imread(tif_path)
    if img.ndim > 2:
        img = img[0]
    return img.astype(np.float64)


def plot_3d_surface(image: np.ndarray,
                    pixel_size_m: float = 6.5e-6,
                    use_physical_axes: bool = False,
                    downsample: int = 1,
                    cmap: str = 'viridis',
                    elev: float = 30.0,
                    azim: float = -60.0,
                    title: str = 'Undiffracted beam - 3D surface'):
    """绘制 3D 曲面。
    - use_physical_axes=True 时，X/Y 单位为 μm；否则为像素。
    - downsample>1 可降采样加速绘制。
    """
    H, W = image.shape
    if downsample and downsample > 1:
        image = image[::downsample, ::downsample]
        H, W = image.shape

    if use_physical_axes:
        x = np.arange(W) * pixel_size_m * 1e6
        y = np.arange(H) * pixel_size_m * 1e6
        x_label = 'X (μm)'
        y_label = 'Y (μm)'
    else:
        x = np.arange(W)
        y = np.arange(H)
        x_label = 'X (pixel)'
        y_label = 'Y (pixel)'

    X, Y = np.meshgrid(x, y)
    Z = image

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # 为了视觉效果，对 Z 做归一化到 [0, 1]
    z_min = float(np.min(Z))
    z_max = float(np.max(Z))
    Zn = (Z - z_min) / (z_max - z_min + 1e-12)

    surf = ax.plot_surface(X, Y, Zn, cmap=cmap, linewidth=0, antialiased=True)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_zlabel('Normalized intensity')
    ax.set_title(title)
    ax.view_init(elev=elev, azim=azim)
    fig.colorbar(surf, shrink=0.6, aspect=12, label='Normalized intensity')
    plt.tight_layout()
    plt.show()


def annotate_bright_region_extent(image: np.ndarray,
                                  pixel_size_m: float = 6.5e-6,
                                  init_ratio: float = 0.6,
                                  min_pixels: int = 2000) -> None:
    """在二维图上标注“亮区”的 X/Y 跨度。
    - init_ratio: 初始阈值= init_ratio * max(gray)。若亮区过小，逐步降低阈值直到达到最小像素数。
    - min_pixels: 亮区像素最少阈值（防止碎片）。
    算法：阈值分割→取所有超过阈值的像素的包围盒→做跨度标注。
    """
    Z = image.astype(float)
    z_max = float(np.max(Z))
    thr = init_ratio * z_max
    mask = Z >= thr
    # 若亮区过小，逐步降低阈值
    step = 0.05
    while np.count_nonzero(mask) < min_pixels and thr > 0.2 * z_max:
        thr -= step * z_max
        mask = Z >= thr

    ys, xs = np.where(mask)
    if ys.size == 0:
        # 兜底：使用全图
        y0, y1, x0, x1 = 0, Z.shape[0]-1, 0, Z.shape[1]-1
    else:
        y0, y1 = int(np.min(ys)), int(np.max(ys))
        x0, x1 = int(np.min(xs)), int(np.max(xs))

    H, W = Z.shape
    px_um = pixel_size_m * 1e6
    width_px = x1 - x0 + 1
    height_px = y1 - y0 + 1
    width_um = width_px * px_um
    height_um = height_px * px_um

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(Z, cmap='gray')
    ax.set_title('Bright region extent annotations')
    ax.set_xlabel('X (pixel)')
    ax.set_ylabel('Y (pixel)')

    # 画包围盒
    rect_x = [x0, x1, x1, x0, x0]
    rect_y = [y0, y0, y1, y1, y0]
    ax.plot(rect_x, rect_y, color='yellow', lw=2)

    # X 方向箭头
    y_pos = max(y1 + 0.05 * H, y1 + 10)
    y_pos = min(y_pos, H - 1)
    ax.annotate('', xy=(x0, y_pos), xytext=(x1, y_pos),
                arrowprops=dict(arrowstyle='<->', color='lime', lw=2))
    ax.text((x0 + x1) / 2, y_pos - 0.03 * H,
            f'bright X span: {width_px} px  ≈  {width_um:.1f} μm',
            color='lime', ha='center', va='top', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.35, edgecolor='none'))

    # Y 方向箭头（移到亮区右侧，尽量不遮挡主体）
    x_pos = x1 + 0.08 * W
    x_pos = min(max(x_pos, x1 + 10), W - 1)
    ax.annotate('', xy=(x_pos, y0), xytext=(x_pos, y1),
                arrowprops=dict(arrowstyle='<->', color='deepskyblue', lw=2))
    text_x = min(x_pos + 0.02 * W, W - 1)
    ax.text(text_x, (y0 + y1) / 2,
            f'bright Y span: {height_px} px\n≈  {height_um:.1f} μm',
            color='deepskyblue', ha='left', va='center', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.35, edgecolor='none'))

    # 角标：像素尺寸与阈值
    ax.text(0.01, 0.01,
            f'Pixel size = 6.5 μm × 6.5 μm\nthreshold ≈ {thr/z_max:.2f}·max',
            transform=ax.transAxes,
            color='w', fontsize=10, ha='left', va='bottom',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.25, edgecolor='none'))

    plt.tight_layout()
    plt.show()
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    tif_path = os.path.join(script_dir, 'Undiffracted beam.tif')
    if not os.path.exists(tif_path):
        raise FileNotFoundError(f'找不到 TIF 文件: {tif_path}')

    print('读取图像...')
    img = load_tif_as_array(tif_path)
    H, W = img.shape
    print(f'图像尺寸: {H} x {W}')
    print(f'灰度范围: min={np.min(img):.3f}, max={np.max(img):.3f}')

    # 画像素坐标下的 3D 曲面（全分辨率可能较慢，可按需降采样）
    plot_3d_surface(img,
                    pixel_size_m=6.5e-6,
                    use_physical_axes=False,
                    downsample=2,
                    cmap='viridis',
                    elev=35, azim=-60,
                    title='Undiffracted beam - 3D surface (pixel axes)')

    # 画物理坐标（μm）
    plot_3d_surface(img,
                    pixel_size_m=6.5e-6,
                    use_physical_axes=True,
                    downsample=2,
                    cmap='plasma',
                    elev=35, azim=-50,
                    title='Undiffracted beam - 3D surface (μm axes)')

    # 明亮区域跨度标注
    annotate_bright_region_extent(img, pixel_size_m=6.5e-6, init_ratio=0.6, min_pixels=2000)

    # 新图：二维注释图，标注 X/Y 最大跨度（像素与物理尺寸）
    H, W = img.shape
    px = 6.5e-6
    width_um = W * px * 1e6
    height_um = H * px * 1e6

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(img, cmap='gray')
    ax.set_title('Undiffracted beam - extent annotations')
    ax.set_xlabel('X (pixel)')
    ax.set_ylabel('Y (pixel)')

    # X 方向双向箭头（图像下方 5% 位置）
    y_pos = H - 0.05 * H
    ax.annotate('', xy=(0, y_pos), xytext=(W - 1, y_pos),
                arrowprops=dict(arrowstyle='<->', color='lime', lw=2))
    ax.text((W - 1) / 2, y_pos - 0.04 * H,
            f'X span: {W} px  ≈  {width_um:.1f} μm',
            color='lime', ha='center', va='top', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.3, edgecolor='none'))

    # Y 方向双向箭头（图像右侧 95% 宽度位置）
    x_pos = W - 0.05 * W
    ax.annotate('', xy=(x_pos, 0), xytext=(x_pos, H - 1),
                arrowprops=dict(arrowstyle='<->', color='deepskyblue', lw=2))
    ax.text(x_pos - 0.02 * W, (H - 1) / 2,
            f'Y span: {H} px\n≈  {height_um:.1f} μm',
            color='deepskyblue', ha='right', va='center', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.3, edgecolor='none'))

    # 边界文本：像素尺寸信息
    ax.text(0.01, 0.01, f'Pixel size = 6.5 μm × 6.5 μm', transform=ax.transAxes,
            color='w', fontsize=10, ha='left', va='bottom',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.25, edgecolor='none'))

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()


