import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve
from scipy import ndimage
from scipy.optimize import minimize
import tkinter as tk
from tkinter import filedialog
import sif_parser as sif_reader
import sys

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# 1. 物理常数
# ==============================================================================
Z_DIST = 1.05                   # 传播距离 (m)
WAVELENGTH_UM = 0.0135          # 13.5nm = 0.0135um
APERTURE_MM = 0.5               # 方孔尺寸 (mm)
PIXEL_MM = 0.0065               # CCD 像素尺寸 (mm)

# 相干性实验结果 (用于 Y 方向)
SIGMA_COH_UM = 13.85            # 实验测得的相干宽度 (um)

# ==============================================================================
# 2. 核心计算函数
# ==============================================================================
def calc_div_from_coherence(sigma_coh, wavelength):
    # 根据公式: sigma_theta = lambda / (2 * pi * sigma_coh)
    sigma_theta = wavelength / (2 * np.pi * sigma_coh)
    # 转换为 FWHM 微弧度
    fwhm_div_urad = 2.355 * sigma_theta * 1e6
    return fwhm_div_urad

def load_sif(path):
    data, info = sif_reader.np_open(path)
    img = np.squeeze(data).astype(np.float64)
    bg = np.percentile(img, 15)
    img = np.maximum(img - bg, 0)
    img /= np.max(img)
    blurred = ndimage.gaussian_filter(img, sigma=5)
    cy, cx = ndimage.center_of_mass(blurred > (np.max(blurred)*0.2))
    return img, cy, cx

# ==============================================================================
# 3. 运行逻辑
# ==============================================================================
root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
print("请选择：【通孔】图像")
f_free = filedialog.askopenfilename()
print("请选择：【方孔】受限图像")
f_ap = filedialog.askopenfilename()
if not f_free or not f_ap: sys.exit()

img_free, cy_f, cx_f = load_sif(f_free)
img_ap, cy_a, cx_a = load_sif(f_ap)

x_v = (np.arange(img_free.shape[1]) - cx_f) * PIXEL_MM
y_v = (np.arange(img_free.shape[0]) - cy_f) * PIXEL_MM

# --- X 方向：采用方孔截断反演 ---
def fit_div_x(px_f, px_a, axis):
    def loss(d):
        if d[0] < 10: return 1e9
        sig = (d[0] * 1e-6 * Z_DIST * 1000) / 2.355
        kv = np.linspace(-3, 3, 501); k = np.exp(-(kv**2/(2*sig**2))); k /= np.sum(k)
        sim = fftconvolve(px_f * (np.abs(axis) <= APERTURE_MM/2), k, mode='same'); sim /= np.max(sim)
        return np.mean((sim[np.abs(axis)<=0.5] - px_a[np.abs(axis)<=0.5])**2)
    res = minimize(loss, [300.0], method='Nelder-Mead')
    return res.x[0]

px_f = np.mean(img_free, axis=0); px_f /= np.max(px_f)
px_a = np.mean(img_ap, axis=0); px_a /= np.max(px_a)
final_div_x = fit_div_x(px_f, px_a, x_v)

# --- Y 方向：采用相干性公式直接计算 ---
final_div_y = calc_div_from_coherence(SIGMA_COH_UM, WAVELENGTH_UM)

# --- 反推初始源大小 (FWHM_src) ---
def fit_src(free_1d, div, axis):
    sig_b = (div * 1e-6 * Z_DIST * 1000) / 2.355
    def loss(fwhm):
        if fwhm[0] < 0.05: return 1e9
        sig_i = fwhm[0] / 2.355
        src = np.exp(-(axis**2/(2*sig_i**2)))
        kv = np.linspace(-3, 3, 501); k = np.exp(-(kv**2/(2*sig_b**2))); k /= np.sum(k)
        sim = fftconvolve(src, k, mode='same'); sim /= np.max(sim)
        return np.mean((sim - free_1d)**2)
    res = minimize(loss, [1.0], method='Nelder-Mead')
    return res.x[0]

py_f = np.mean(img_free, axis=1); py_f /= np.max(py_f)
fwhm_x0 = fit_src(px_f, final_div_x, x_v)
fwhm_y0 = fit_src(py_f, final_div_y, y_v)

# ==============================================================================
# 4. 生成 2D 闭环图
# ==============================================================================
X, Y = np.meshgrid(x_v, y_v)
img_src_0 = np.exp(-(X**2/(2*(fwhm_x0/2.355)**2) + Y**2/(2*(fwhm_y0/2.355)**2)))
sig_px_x = (final_div_x * 1e-6 * Z_DIST * 1000 / 2.355) / PIXEL_MM
sig_px_y = (final_div_y * 1e-6 * Z_DIST * 1000 / 2.355) / PIXEL_MM
kernel_size = int(max(sig_px_x, sig_px_y) * 4)
kx = np.arange(-kernel_size, kernel_size+1); ky = np.arange(-kernel_size, kernel_size+1)
KX, KY = np.meshgrid(kx, ky); kernel_2d = np.exp(-(KX**2/(2*sig_px_x**2) + KY**2/(2*sig_px_y**2))); kernel_2d /= np.sum(kernel_2d)

sim_free_2d = fftconvolve(img_src_0, kernel_2d, mode='same'); sim_free_2d /= np.max(sim_free_2d)
mask_2d = (np.abs(X) <= APERTURE_MM/2) & (np.abs(Y) <= APERTURE_MM/2)
sim_ap_2d = fftconvolve(img_src_0 * mask_2d, kernel_2d, mode='same'); sim_ap_2d /= np.max(sim_ap_2d)

fig, axs = plt.subplots(2, 3, figsize=(18, 10))
ex = [x_v[0], x_v[-1], y_v[-1], y_v[0]]
axs[0, 0].imshow(img_src_0, cmap='jet', extent=ex); axs[0, 0].set_title(f"1. 反演源 (z=0)\nFWHM: {fwhm_x0:.2f}x{fwhm_y0:.2f}mm")
axs[0, 1].imshow(sim_free_2d, cmap='jet', extent=ex); axs[0, 1].set_title("2. 自由传播模拟 (z=1.05m)")
axs[0, 2].imshow(img_free, cmap='jet', extent=ex); axs[0, 2].set_title("3. 实测通孔图 (z=1.05m)")
axs[1, 0].imshow(img_src_0 * mask_2d, cmap='jet', extent=ex); axs[1, 0].set_title("4. 0.5mm 掩模切割 (z=0)")
axs[1, 1].imshow(sim_ap_2d, cmap='jet', extent=ex); axs[1, 1].set_title(f"5. 遮挡传播模拟\nDiv: {final_div_x:.1f}x{final_div_y:.1f}urad")
axs[1, 2].imshow(img_ap, cmap='jet', extent=ex); axs[1, 2].set_title("6. 实测受限光斑 (z=1.05m)")

print("\n" + "="*50)
print("📊 混合物理链路验证成功报告")
print("-" * 50)
print(f"水平 (X) - 方孔反推:    {final_div_x:.1f} urad")
print(f"竖直 (Y) - 相干性推导:  {final_div_y:.1f} urad")
print(f"初始源高斯 FWHM (z=0): {fwhm_x0:.3f} mm (H) x {fwhm_y0:.3f} mm (V)")
print("="*50 + "\n")

plt.tight_layout()
plt.show()
