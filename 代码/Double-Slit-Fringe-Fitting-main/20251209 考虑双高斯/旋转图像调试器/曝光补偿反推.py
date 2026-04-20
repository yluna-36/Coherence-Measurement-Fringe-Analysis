import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve
from scipy import ndimage
from scipy.optimize import minimize
import tkinter as tk
from tkinter import filedialog
import sif_parser as sif_reader
import sys

# 解决中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# 物理参数
# ==============================================================================
z = 1.05                   
pixel_size_mm = 0.0065     
aperture_size = 0.5

def load_clean_profile(file_path):
    data, info = sif_reader.np_open(file_path)
    img = np.squeeze(data).astype(np.float64)
    bg = np.percentile(img, 10)
    img = np.maximum(img - bg, 0)
    # 提取中心剖面
    pro_x = np.mean(img, axis=0)
    pro_y = np.mean(img, axis=1)
    # 找质心实现自动对齐
    cx = np.argmax(ndimage.gaussian_filter(pro_x, 5))
    cy = np.argmax(ndimage.gaussian_filter(pro_y, 5))
    return pro_x, pro_y, cx, cy

# ==============================================================================
# 反演逻辑
# ==============================================================================
print("请选择：【带 0.5x0.5 方孔】的 SIF 文件 (1ms 曝光)")
f_ap = filedialog.askopenfilename(); 
if not f_ap: sys.exit()

px, py, cx, cy = load_clean_profile(f_ap)
# 构建坐标轴
x_axis = (np.arange(len(px)) - cx) * pixel_size_mm
y_axis = (np.arange(len(py)) - cy) * pixel_size_mm

# 仿真函数：包含“曝光不足”导致的截断效应
def simulate_with_threshold(div_urad, fwhm_init, threshold_ratio):
    sigma_init = fwhm_init / 2.355
    sigma_blur = (div_urad * 1e-6 * z * 1000) / 2.355
    
    # 1. 初始场 (Gaussian * 2mm Hole)
    I_inc = np.exp(-(x_axis**2 / (2 * sigma_init**2)))
    I_masked = I_inc * (np.abs(x_axis) <= aperture_size / 2)
    
    # 2. 卷积扩散
    k_vec = np.linspace(-3, 3, 1001)
    kernel = np.exp(-(k_vec**2 / (2 * sigma_blur**2)))
    kernel /= np.sum(kernel)
    sim = fftconvolve(I_masked, kernel, mode='same')
    
    # 3. 模拟曝光阈值效应：只有高于峰值一定比例的才显示
    sim /= np.max(sim)
    sim_copy = sim.copy()
    sim_copy[sim < threshold_ratio] = 0
    return sim_copy

def fit_with_physics(data_profile, axis_name):
    # 标准化数据
    v_max = np.max(data_profile)
    data_norm = data_profile / v_max
    
    # 拟合初始宽、发散角、以及由于 1ms 产生的数据截断比例
    def loss(params):
        div, fwhm, thresh = params
        if div < 0 or fwhm < 0.1 or thresh < 0 or thresh > 1: return 1e9
        sim = simulate_with_threshold(div, fwhm, thresh)
        return np.sqrt(np.mean((sim - data_norm)**2))

    res = minimize(loss, [200.0, 1.7, 0.1], method='Nelder-Mead', tol=1e-4)
    return res.x

print("🚀 正在结合“曝光阈值”与“孔径截断”进行深度反演...")
res_x = fit_with_physics(px, "X")
res_y = fit_with_physics(py, "Y")

# ==============================================================================
# 绘图展示
# ==============================================================================
fig, axs = plt.subplots(1, 2, figsize=(15, 7))

# X轴结果
axs[0].plot(x_axis, px/np.max(px), 'ko', ms=3, alpha=0.3, label='实验数据 (1ms)')
sim_x = simulate_with_threshold(res_x[0], res_x[1], res_x[2])
axs[0].plot(x_axis, sim_x, 'r-', lw=2, label=f'仿真匹配\n发散角: {res_x[0]:.1f} urad\n初始宽: {res_x[1]:.2f} mm\n噪声切除: {res_x[2]*100:.1f}%')
axs[0].set_title("水平 (X) 方向反演 (考虑曝光截断)")
axs[0].set_xlim(-3, 3); axs[0].legend()

# Y轴结果
axs[1].plot(y_axis, py/np.max(py), 'ko', ms=3, alpha=0.3, label='实验数据 (1ms)')
sim_y = simulate_with_threshold(res_y[0], res_y[1], res_y[2])
axs[1].plot(y_axis, sim_y, 'b-', lw=2, label=f'仿真匹配\n发散角: {res_y[0]:.1f} urad\n初始宽: {res_y[1]:.2f} mm\n噪声切除: {res_y[2]*100:.1f}%')
axs[1].set_title("竖直 (Y) 方向反演 (考虑曝光截断)")
axs[1].set_xlim(-3, 3); axs[1].legend()

plt.tight_layout()
plt.show()

print(f"\n✅ 分析结果：水平发散角 {res_x[0]:.1f} urad, 竖直发散角 {res_y[0]:.1f} urad")
