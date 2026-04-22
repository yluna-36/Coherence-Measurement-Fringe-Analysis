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

def load_and_preprocess(file_path):
    data, info = sif_reader.np_open(file_path)
    img = np.squeeze(data).astype(np.float64)
    bg = np.percentile(img, 15)
    img = np.maximum(img - bg, 0)
    img /= np.max(img)
    blurred = ndimage.gaussian_filter(img, sigma=5)
    cy, cx = ndimage.center_of_mass(blurred > (np.max(blurred)*0.2))
    return img, cy, cx

root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
print("请选择：【通孔】图像")
f_free = filedialog.askopenfilename()
print("请选择：【方孔】受限图像")
f_ap = filedialog.askopenfilename()

if not f_free or not f_ap: sys.exit()

img_exp_free, cy_f, cx_f = load_and_preprocess(f_free)
img_exp_masked, cy_a, cx_a = load_and_preprocess(f_ap)

# 构建坐标轴
x_len, y_len = img_exp_free.shape[1], img_exp_free.shape[0]
x_v = (np.arange(x_len) - cx_f) * pixel_size_mm
y_v = (np.arange(y_len) - cy_f) * pixel_size_mm
X, Y = np.meshgrid(x_v, y_v)

# ==============================================================================
# 1. 第一步：反演发散角 Div_x, Div_y (基于之前的 1D profile 法)
# ==============================================================================
def fit_div_1d(src_1d, target_1d, axis_v):
    mask = (np.abs(axis_v) <= aperture_size/2)
    def loss(d):
        if d[0] < 10: return 1e9
        sig = (d[0] * 1e-6 * z * 1000) / 2.355
        kv = np.linspace(-3, 3, 1001)
        k = np.exp(-(kv**2/(2*sig**2))); k /= np.sum(k)
        sim = fftconvolve(src_1d*mask, k, mode='same'); sim /= np.max(sim)
        return np.mean((sim[np.abs(axis_v)<=0.5] - target_1d[np.abs(axis_v)<=0.5])**2)
    res = minimize(loss, [200.0], method='Nelder-Mead')
    return res.x[0]

px_f, py_f = np.mean(img_exp_free, axis=0), np.mean(img_exp_free, axis=1)
px_a, py_a = np.mean(img_exp_masked, axis=0), np.mean(img_exp_masked, axis=1)
px_f /= np.max(px_f); py_f /= np.max(py_f)
px_a /= np.max(px_a); py_a /= np.max(py_a)

div_x = fit_div_1d(px_f, px_a, x_v)
div_y = fit_div_1d(py_f, py_a, y_v)

# ==============================================================================
# 2. 第二步：反演 z=0 处的初始光斑大小 (FWHM_src)
# ==============================================================================
def fit_source_size(exp_free_1d, div, axis_v):
    sig_blur = (div * 1e-6 * z * 1000) / 2.355
    def loss(fwhm):
        if fwhm[0] < 0.1: return 1e9
        sig_i = fwhm[0] / 2.355
        I_src = np.exp(-(axis_v**2 / (2 * sig_i**2)))
        kv = np.linspace(-3, 3, 1001)
        k = np.exp(-(kv**2/(2*sig_blur**2))); k /= np.sum(k)
        sim = fftconvolve(I_src, k, mode='same'); sim /= np.max(sim)
        return np.mean((sim - exp_free_1d)**2)
    res = minimize(loss, [1.5], method='Nelder-Mead')
    return res.x[0]

fwhm_x0 = fit_source_size(px_f, div_x, x_v)
fwhm_y0 = fit_source_size(py_f, div_y, y_v)

# ==============================================================================
# 3. 全量模拟计算 (2D)
# ==============================================================================
# A. 构建 z=0 处的拟合初始源 (2D)
img_src_0 = np.exp(-(X**2/(2*(fwhm_x0/2.355)**2) + Y**2/(2*(fwhm_y0/2.355)**2)))

# B. 自由传播 1.05m 模拟 (通孔模拟)
sig_px_x = (div_x * 1e-6 * z * 1000 / 2.355) / pixel_size_mm
sig_px_y = (div_y * 1e-6 * z * 1000 / 2.355) / pixel_size_mm
kernel_size = int(max(sig_px_x, sig_px_y) * 4)
kx = np.arange(-kernel_size, kernel_size+1); ky = np.arange(-kernel_size, kernel_size+1)
KX, KY = np.meshgrid(kx, ky)
kernel = np.exp(-(KX**2/(2*sig_px_x**2) + KY**2/(2*sig_px_y**2))); kernel /= np.sum(kernel)

img_sim_free = fftconvolve(img_src_0, kernel, mode='same'); img_sim_free /= np.max(img_sim_free)

# C. 方孔遮挡传播 1.05m 模拟 (方孔模拟)
mask_2d = (np.abs(X) <= aperture_size/2) & (np.abs(Y) <= aperture_size/2)
img_sim_masked = fftconvolve(img_src_0 * mask_2d, kernel, mode='same'); img_sim_masked /= np.max(img_sim_masked)

# ==============================================================================
# 4. 绘图展示 (3x2 布局)
# ==============================================================================
fig, axs = plt.subplots(2, 3, figsize=(18, 11))
ex = [x_v[0], x_v[-1], y_v[-1], y_v[0]]

# 第一行：通孔自由传播链路
axs[0, 0].imshow(img_src_0, cmap='jet', extent=ex); axs[0, 0].set_title(f"1. 反演初始源 (z=0)\n(FWHM: {fwhm_x0:.2f}x{fwhm_y0:.2f}mm)")
axs[0, 1].imshow(img_sim_free, cmap='jet', extent=ex); axs[0, 1].set_title(f"2. 自由传播模拟 (z=1.05m)\n(源发散角: {div_x:.1f}x{div_y:.1f} urad)")
axs[0, 2].imshow(img_exp_free, cmap='jet', extent=ex); axs[0, 2].set_title("3. 实测通孔图像 (z=1.05m)")

# 第二行：方孔遮挡传播链路
axs[1, 0].imshow(img_src_0 * mask_2d, cmap='jet', extent=ex); axs[1, 0].set_title("4. 初始场 + 0.5mm掩模 (z=0)")
axs[1, 1].imshow(img_sim_masked, cmap='jet', extent=ex); axs[1, 1].set_title(f"5. 遮挡传播模拟 (z=1.05m)\n(受限扩散: {div_x:.1f}x{div_y:.1f} urad)")
axs[1, 2].imshow(img_exp_masked, cmap='jet', extent=ex); axs[1, 2].set_title("6. 实测受限光斑 (z=1.05m)")

for ax in axs.flat:
    ax.set_xlim(-1, 1); ax.set_ylim(1, -1); ax.set_xlabel("mm"); ax.set_ylabel("mm")

print(f"\n✅ 全链路物理参数反演成功！")
print(f"   - 初始光斑大小: {fwhm_x0:.2f} mm (H) x {fwhm_y0:.2f} mm (V)")
print(f"   - 原始光束发散角: {div_x:.1f} urad (H) x {div_y:.1f} urad (V)")
print(f"   - 0.5mm受限后扩散值: {div_x:.1f} urad (H) x {div_y:.1f} urad (V)")
print("-" * 50)

plt.tight_layout()
plt.show()
