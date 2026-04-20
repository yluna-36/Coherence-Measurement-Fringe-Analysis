import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
import tkinter as tk
from tkinter import filedialog
import sif_parser as sif_reader
import sys

def process_sif(file_path):
    data, info = sif_reader.np_open(file_path)
    img = np.squeeze(data).astype(np.float64)
    # 去底噪与归一化
    bg = np.percentile(img, 10)
    img = np.maximum(img - bg, 0)
    img /= np.max(img)
    # 找质心定位
    blurred = ndimage.gaussian_filter(img, sigma=5)
    cy, cx = ndimage.center_of_mass(blurred > (np.max(blurred)*0.1))
    return img, cy, cx, info

# ==============================================================================
# 交互选择两个文件
# ==============================================================================
root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)

print("请选择：【通孔 (无遮挡)】的 SIF 文件")
file_free = filedialog.askopenfilename(title="选择通孔文件")
if not file_free: sys.exit()

print("请选择：【带 0.5x0.5 方孔】的 SIF 文件")
file_aperture = filedialog.askopenfilename(title="选择方孔文件")
if not file_aperture: sys.exit()

# 处理数据
img_f, cy_f, cx_f, info_f = process_sif(file_free)
img_a, cy_a, cx_a, info_a = process_sif(file_aperture)

# 物理参数 (假设像素一致)
px_mm = 0.0065
x_vec = (np.arange(img_f.shape[1]) - cx_f) * px_mm
y_vec = (np.arange(img_f.shape[0]) - cy_f) * px_mm
x_vec_a = (np.arange(img_a.shape[1]) - cx_a) * px_mm
y_vec_a = (np.arange(img_a.shape[0]) - cy_a) * px_mm

# 提取 1D Profile
pro_x_f = np.mean(img_f, axis=0)
pro_y_f = np.mean(img_f, axis=1)
pro_x_a = np.mean(img_a, axis=0)
pro_y_a = np.mean(img_a, axis=1)

# ==============================================================================
# 绘图比对
# ==============================================================================
fig, axs = plt.subplots(1, 2, figsize=(16, 7))

# X 方向对比
axs[0].plot(x_vec, pro_x_f/np.max(pro_x_f), 'k--', label='Free Beam (No Mask)')
axs[0].plot(x_vec_a, pro_x_a/np.max(pro_x_a), 'r-', lw=2, label='Masked Beam (0.5x0.5 Hole)')
axs[0].axvline(-0.25, color='gray', linestyle=':', label='Hole Edge (±0.25mm)')
axs[0].axvline(0.25, color='gray', linestyle=':')
axs[0].set_title("Horizontal (X) Profile Comparison")
axs[0].set_xlabel("X (mm)"); axs[0].legend()
axs[0].set_xlim(-3, 3); axs[0].grid(alpha=0.2)

# Y 方向对比
axs[1].plot(y_vec, pro_y_f/np.max(pro_y_f), 'k--', label='Free Beam (No Mask)')
axs[1].plot(y_vec_a, pro_y_a/np.max(pro_y_a), 'b-', lw=2, label='Masked Beam (0.5x0.5 Hole)')
axs[1].axvline(-0.25, color='gray', linestyle=':', label='Hole Edge (±0.25mm)')
axs[1].axvline(0.25, color='gray', linestyle=':')
axs[1].set_title("Vertical (Y) Profile Comparison")
axs[1].set_xlabel("Y (mm)"); axs[1].legend()
axs[1].set_xlim(-3, 3); axs[1].grid(alpha=0.2)

plt.suptitle(f"截断效应分析：对比通孔与 0.5x0.5 方孔的影响", fontsize=14)
plt.tight_layout()
plt.show()
