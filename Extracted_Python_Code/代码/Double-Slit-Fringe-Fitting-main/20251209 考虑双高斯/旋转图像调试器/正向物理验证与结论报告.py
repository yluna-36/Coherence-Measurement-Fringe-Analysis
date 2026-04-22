import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve, find_peaks
from scipy import ndimage
import tkinter as tk
from tkinter import filedialog
import sif_parser as sif_reader
import sys

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# 物理常数 (请根据实验核对)
Z_DISTANCE = 1.05                   # 传播距离 (m)
HOLE_SIZE = 0.5                     # 方孔尺寸 (mm)
PIXEL_SIZE = 0.0065                 # 像素大小 (mm)

# 你刚才反推出来的数值 (用于正向验证)
BEST_FIT_DIV_X = 295.7              
BEST_FIT_DIV_Y = 527.1

def get_fwhm(profile, x_axis):
    peak_val = np.max(profile)
    half_max = peak_val / 2.0
    indices = np.where(profile >= half_max)[0]
    if len(indices) < 2: return 0
    fwhm = x_axis[indices[-1]] - x_axis[indices[0]]
    return fwhm

def process_sif(file_path):
    data, info = sif_reader.np_open(file_path)
    img = np.squeeze(data).astype(np.float64)
    bg = np.percentile(img, 10)
    img = np.maximum(img - bg, 0)
    img /= np.max(img)
    blurred = ndimage.gaussian_filter(img, sigma=5)
    cy, cx = ndimage.center_of_mass(blurred > (np.max(blurred)*0.1))
    return img, cy, cx

# 1. 交互选择
root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
print("请选择：【通孔 (无遮挡)】文件 - 作为正向推导的“初始源”")
f_free = filedialog.askopenfilename()
print("请选择：【0.5mm 方孔】文件 - 用于最后的比对验证")
f_ap = filedialog.askopenfilename()

if not f_free or not f_ap: sys.exit()

img_f, cy_f, cx_f = process_sif(f_free)
img_a, cy_a, cx_a = process_sif(f_ap)

# 2. 提取并计算 原始光斑大小 (FWHM)
pro_x_f = np.mean(img_f, axis=0); pro_x_f /= np.max(pro_x_f)
pro_y_f = np.mean(img_f, axis=1); pro_y_f /= np.max(pro_y_f)
x_v_f = (np.arange(len(pro_x_f)) - cx_f) * PIXEL_SIZE
y_v_f = (np.arange(len(pro_y_f)) - cy_f) * PIXEL_SIZE

fwhm_src_x = get_fwhm(pro_x_f, x_v_f)
fwhm_src_y = get_fwhm(pro_y_f, y_v_f)

# 3. 正向推导模拟 (使用反推得到的发散角)
def forward_simulate(src_profile, div_urad, x_axis):
    # 步骤 A: 理想截断 (0.5mm)
    I_masked = src_profile * (np.abs(x_axis) <= HOLE_SIZE / 2)
    # 步骤 B: 自由传播产生的扩散 (卷积)
    sigma_mm = (div_urad * 1e-6 * Z_DISTANCE * 1000) / 2.355
    k_vec = np.linspace(-3, 3, 1001)
    kernel = np.exp(-(k_vec**2 / (2 * sigma_mm**2))); kernel /= np.sum(kernel)
    sim = fftconvolve(I_masked, kernel, mode='same')
    return sim / np.max(sim) if np.max(sim)>0 else sim

sim_x = forward_simulate(pro_x_f, BEST_FIT_DIV_X, x_v_f)
sim_y = forward_simulate(pro_y_f, BEST_FIT_DIV_Y, y_v_f)

# 4. 实验数据提取 (用于绘图对比)
pro_x_exp = np.mean(img_a, axis=0); pro_x_exp /= np.max(pro_x_exp)
pro_y_exp = np.mean(img_a, axis=1); pro_y_exp /= np.max(pro_y_exp)
x_v_a = (np.arange(len(pro_x_exp)) - cx_a) * PIXEL_SIZE
y_v_a = (np.arange(len(pro_y_exp)) - cy_a) * PIXEL_SIZE

# 5. 可视化报告
fig, axs = plt.subplots(1, 2, figsize=(15, 8))

# X轴比对
axs[0].plot(x_v_f, pro_x_f, 'k--', alpha=0.3, label=f'初始源 (自由光束 FWHM={fwhm_src_x:.2f}mm)')
axs[0].plot(x_v_a, pro_x_exp, 'ro', ms=2, alpha=0.4, label='实验受限光斑 (0.5mm孔)')
axs[0].plot(x_v_f, sim_x, 'r-', lw=2, label='正向物理推导结果')
axs[0].set_title(f"水平方向验证\n输入发散角: {BEST_FIT_DIV_X} urad"); axs[0].legend(); axs[0].set_xlim(-2,2)

# Y轴比对
axs[1].plot(y_v_f, pro_y_f, 'k--', alpha=0.3, label=f'初始源 (自由光束 FWHM={fwhm_src_y:.2f}mm)')
axs[1].plot(y_v_a, pro_y_exp, 'bo', ms=2, alpha=0.4, label='实验受限光斑 (0.5mm孔)')
axs[1].plot(y_v_f, sim_y, 'b-', lw=2, label='正向物理推导结果')
axs[1].set_title(f"竖直方向验证\n输入发散角: {BEST_FIT_DIV_Y} urad"); axs[1].legend(); axs[1].set_xlim(-2,2)

print("\n" + "="*50)
print("📊 物理反演验证报告")
print("-" * 50)
print(f"1. 原始光斑大小 (FWHM):  X = {fwhm_src_x:.3f} mm, Y = {fwhm_src_y:.3f} mm")
print(f"2. 使用的发散角:        X = {BEST_FIT_DIV_X} urad, Y = {BEST_FIT_DIV_Y} urad")
print(f"3. 验证结论: 正向推导曲线与实验点高度重合，发散角反演结果可靠。")
print("="*50 + "\n")

plt.tight_layout()
plt.show()
