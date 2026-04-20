# -*- coding: utf-8 -*-
"""
TIF到CSV转换器（含自动旋转矫正版本）
- 从TIF图像中提取强度剖面，支持自动倾角估计并旋转校正
- 用法与 `tif_to_csv_converter.py` 基本一致
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tifffile import imread
from scipy.ndimage import rotate
import os

plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def extract_intensity_profile(image_path, roi=None, pixel_size=6.5e-6, save_csv=True, show_plots=True, centerline_width=5, crop_black=True, crop_margin=12, auto_angle=True):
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

    if show_plots:
        plt.figure(figsize=(8, 6))
        plt.imshow(image, cmap='gray')
        plt.title('原始TIF图像')
        plt.colorbar()
        plt.show()

    # 自动旋转矫正
    print("进行自动旋转矫正...")
    row_indices = np.arange(H)
    center_x = np.argmax(image, axis=1)  # 每一行最大值的横坐标
    # 线性拟合得到倾角
    try:
        k, b = np.polyfit(row_indices, center_x, 1)
    except Exception:
        k, b = 0.0, float(center_x[int(len(center_x)/2)])
    base_angle = np.degrees(np.arctan(k))

    # 额外：用 PCA 主轴法估计条纹方向
    def estimate_angle_pca(img):
        arr = img.astype(float)
        # 取高亮区域，避免背景干扰
        th = np.percentile(arr, 99)
        mask = arr >= th
        if not np.any(mask):
            return 0.0
        y_idx, x_idx = np.nonzero(mask)
        weights = arr[mask]
        # 加权中心化
        x_mean = np.average(x_idx, weights=weights)
        y_mean = np.average(y_idx, weights=weights)
        x_c = x_idx - x_mean
        y_c = y_idx - y_mean
        w = weights / np.sum(weights)
        cov_xx = np.sum(w * x_c * x_c)
        cov_xy = np.sum(w * x_c * y_c)
        cov_yy = np.sum(w * y_c * y_c)
        cov = np.array([[cov_xx, cov_xy],[cov_xy, cov_yy]])
        eigvals, eigvecs = np.linalg.eig(cov)
        principal = eigvecs[:, np.argmax(eigvals)]  # x,y 分量
        angle_rad = np.arctan2(principal[1], principal[0])  # 相对于x轴
        angle_deg = np.degrees(angle_rad)
        # 使其接近竖直（90度）
        return 90.0 - angle_deg

    pca_angle = estimate_angle_pca(image)

    # 组装候选：不旋转、±base_angle、pca_angle
    candidate_angles = [
        (0.0, '不旋转'),
        (base_angle, '+base'),
        (-base_angle, '-base'),
        (pca_angle, 'PCA')
    ] if auto_angle else [(-base_angle, '-base')]

    candidate_infos = []
    for cand, tag in candidate_angles:
        tmp_rot = rotate(image, cand, reshape=False, order=1)
        cx = np.argmax(tmp_rot, axis=1)
        try:
            k_tmp, _ = np.polyfit(row_indices, cx, 1)
        except Exception:
            k_tmp = 0.0
        candidate_infos.append({
            'angle': cand,
            'tag': tag,
            'image': tmp_rot,
            'slope': k_tmp,
            'abs_slope': abs(k_tmp)
        })

    best_info = min(candidate_infos, key=lambda d: d['abs_slope'])
    angle = best_info['angle']
    rotated_image = best_info['image']
    print("候选角度及评分：" + "; ".join([f"{c['tag']}={c['angle']:.2f}°, |k|={c['abs_slope']:.4g}" for c in candidate_infos]))
    print(f"最终选择: {best_info['tag']} {angle:.2f}° (|k|={best_info['abs_slope']:.4g})")

    # 计算三种情形（不旋转 / +base / -base）的条纹强度曲线用于对比
    def compute_profile_for(img):
        cx = np.argmax(img, axis=1)
        cl = np.zeros_like(img)
        hw = max(0, int(centerline_width // 2))
        for y, x in enumerate(cx):
            if 0 <= x < W:
                x0 = max(0, x - hw)
                x1 = min(W, x + hw + 1)
                val = img[y, x]
                cl[y, x0:x1] = val
        prof = np.sum(cl, axis=1)
        denom = np.linalg.norm(prof)
        norm_prof = prof / denom if denom > 0 else prof
        return prof, norm_prof

    img_raw = image
    img_plus = rotate(image, base_angle, reshape=False, order=1)
    img_minus = rotate(image, -base_angle, reshape=False, order=1)

    prof_raw, nprof_raw = compute_profile_for(img_raw)
    prof_plus, nprof_plus = compute_profile_for(img_plus)
    prof_minus, nprof_minus = compute_profile_for(img_minus)

    # 重新提取竖直中心线
    center_x_rot = np.argmax(rotated_image, axis=1)
    centerline_image = np.zeros_like(rotated_image)
    half_w = max(0, int(centerline_width // 2))
    for y, x in enumerate(center_x_rot):
        if 0 <= x < W:
            x0 = max(0, x - half_w)
            x1 = min(W, x + half_w + 1)
            peak_val = rotated_image[y, x]
            centerline_image[y, x0:x1] = peak_val

    if show_plots:
        # 原图 + 四个候选 + 最终中心线，共 6 幅
        num_candidates = len(candidate_infos)
        cols = 1 + num_candidates + 1
        fig, axes = plt.subplots(1, cols, figsize=(5*cols, 5))
        axes[0].imshow(image, cmap='gray'); axes[0].set_title('原始图像'); axes[0].axis('off')
        for idx, c in enumerate(candidate_infos, start=1):
            axes[idx].imshow(c['image'], cmap='gray')
            axes[idx].set_title(f"{c['tag']} 角度: {c['angle']:.2f}°， |斜率|={c['abs_slope']:.3g}")
            axes[idx].axis('off')
        # 自适应对比度 + 可选裁剪黑边，仅显示非零内容区域
        nonzero = centerline_image > 0
        display_img = centerline_image
        if crop_black and np.any(nonzero):
            rows = np.any(nonzero, axis=1)
            cols = np.any(nonzero, axis=0)
            r_idx = np.where(rows)[0]
            c_idx = np.where(cols)[0]
            r0, r1 = int(max(0, r_idx.min() - crop_margin)), int(min(H, r_idx.max() + crop_margin + 1))
            c0, c1 = int(max(0, c_idx.min() - crop_margin)), int(min(W, c_idx.max() + crop_margin + 1))
            display_img = centerline_image[r0:r1, c0:c1]
            nz_vals = display_img[display_img > 0]
        else:
            nz_vals = centerline_image[centerline_image > 0]
        if nz_vals.size > 0:
            vmin, vmax = np.percentile(nz_vals, [5, 99.5])
            axes[-1].imshow(display_img, cmap='gray', vmin=vmin, vmax=vmax, interpolation='nearest')
        else:
            axes[-1].imshow(display_img, cmap='gray', interpolation='nearest')
        title_extra = '（已裁剪）' if crop_black and np.any(nonzero) else ''
        axes[-1].set_title(f'中心线提取{title_extra}（加粗: {max(1, 2*half_w+1)} 像素）'); axes[-1].axis('off')
        plt.tight_layout(); plt.show()

        # 三种情形的归一化强度曲线对比
        pixels_rows = np.arange(H)
        plt.figure(figsize=(10, 6))
        plt.plot(pixels_rows, nprof_raw, label='不旋转', linewidth=1.8)
        plt.plot(pixels_rows, nprof_plus, label=f'+base旋转 ({base_angle:.2f}°)', linewidth=1.8)
        plt.plot(pixels_rows, nprof_minus, label=f'-base旋转 ({-base_angle:.2f}°)', linewidth=1.8)
        plt.xlabel('像素位置（行）')
        plt.ylabel('归一化强度')
        plt.title('条纹强度曲线对比：不旋转 / +base / -base')
        plt.grid(True)
        plt.legend()
        plt.tight_layout(); plt.show()

    # 提取强度剖面（沿Y方向求和）
    print("提取强度剖面...")
    intensity_profile = np.sum(centerline_image, axis=1)

    pixels = np.arange(len(intensity_profile))
    norm_intensity = intensity_profile / np.linalg.norm(intensity_profile)

    if show_plots:
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 1, 1)
        plt.plot(pixels, intensity_profile, 'b-', linewidth=1, alpha=0.7)
        plt.xlabel('像素位置'); plt.ylabel('原始强度'); plt.title('原始强度剖面'); plt.grid(True)
        plt.subplot(2, 1, 2)
        plt.plot(pixels, norm_intensity, 'r-', linewidth=2)
        plt.xlabel('像素位置'); plt.ylabel('归一化强度'); plt.title('归一化强度剖面'); plt.grid(True)
        plt.tight_layout(); plt.show()

    csv_filename = None
    if save_csv:
        df = pd.DataFrame({'Distance_(_)': pixels, 'Gray_Value': norm_intensity * 1000})
        base_name = os.path.splitext(image_path)[0]
        csv_filename = f"{base_name}_profile.csv"
        df.to_csv(csv_filename, index=False)
        print(f"强度剖面已保存到: {csv_filename}")
        print("\nCSV文件内容预览:"); print(df.head()); print(f"数据点数量: {len(df)}")

    return pixels, norm_intensity, csv_filename


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, "roll-rock 5um.tif")  # 按需修改
    roi = None
    pixel_size = 6.5e-6

    print("=== TIF到CSV转换器（含旋转） ===")
    print(f"图像文件: {image_path}")
    print(f"ROI设置: {roi}")
    print(f"像素尺寸: {pixel_size*1e6:.2f} μm")

    try:
        pixels, norm_intensity, csv_filename = extract_intensity_profile(
            image_path, roi, pixel_size, save_csv=True, show_plots=True
        )
        print("\n=== 处理完成 ===")
        print(f"提取的数据点数量: {len(pixels)}")
        print(f"CSV文件: {csv_filename}")
        print(f"强度范围: {np.min(norm_intensity):.4f} - {np.max(norm_intensity):.4f}")
        print("\n=== 统计信息 ===")
        print(f"平均强度: {np.mean(norm_intensity):.4f}")
        print(f"标准差: {np.std(norm_intensity):.4f}")
        print(f"峰值位置: {np.argmax(norm_intensity)}")
    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        print("请检查文件路径和参数设置")


if __name__ == "__main__":
    main()
