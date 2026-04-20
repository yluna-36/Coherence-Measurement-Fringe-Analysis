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
# 1. 物理参数
# ==============================================================================
z = 1.05                   
pixel_size_mm = 0.0065     
aperture_size = 0.5        

def process_sif_refined(file_path):
    data, info = sif_reader.np_open(file_path)
    img = np.squeeze(data).astype(np.float64)
    # 强制减去本底，防止远处噪声抬高发散角
    bg = np.percentile(img, 15) # 稍微多扣一点背景
    img = np.maximum(img - bg, 0)
    # 找质心
    blurred = ndimage.gaussian_filter(img, sigma=5)
    cy, cx = ndimage.center_of_mass(blurred > (np.max(blurred)*0.2))
    return img, cy, cx

# ==============================================================================
# 2. 交互选择
# ==============================================================================
root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
print("请选择：【通孔 (无遮挡)】图像")
f_free = filedialog.askopenfilename()
print("请选择：【0.5mm 方孔】受限图像")
f_ap = filedialog.askopenfilename()

if not f_free or not f_ap: sys.exit()

img_f, cy_f, cx_f = process_sif_refined(f_free)
img_a, cy_a, cx_a = process_sif_refined(f_ap)

# 提取并归一化
pro_x_f = np.mean(img_f, axis=0); pro_x_f /= np.max(pro_x_f)
pro_x_a = np.mean(img_a, axis=0); pro_x_a /= np.max(pro_x_a)
pro_y_f = np.mean(img_f, axis=1); pro_y_f /= np.max(pro_y_f)
pro_y_a = np.mean(img_a, axis=1); pro_y_a /= np.max(pro_y_a)

x_v_f = (np.arange(len(pro_x_f)) - cx_f) * pixel_size_mm
x_v_a = (np.arange(len(pro_x_a)) - cx_a) * pixel_size_mm
y_v_f = (np.arange(len(pro_y_f)) - cy_f) * pixel_size_mm
y_v_a = (np.arange(len(pro_y_a)) - cy_a) * pixel_size_mm

# ==============================================================================
# 3. 核心拟合：对主峰进行像素级精准匹配
# ==============================================================================
def fit_robust(source, target, axis_vec):
    I_masked_init = source * (np.abs(axis_vec) <= aperture_size/2)
    # 自动确定拟合带：只取主峰周围 0.4mm 范围
    fit_mask = np.abs(axis_vec) <= 0.45 
    
    def objective(div):
        if div[0] < 0: return 1e9
        sig = (div[0] * 1e-6 * z * 1000) / 2.355
        k_v = np.linspace(-3, 3, 1001)
        kernel = np.exp(-(k_v**2/(2*sig**2))); kernel /= np.sum(kernel)
        sim = fftconvolve(I_masked_init, kernel, mode='same')
        sim = sim / np.max(sim) if np.max(sim)>0 else sim
        # MSE 计算
        return np.mean((sim[fit_mask] - target[fit_mask])**2)

    res = minimize(objective, [100.0], method='Nelder-Mead', tol=1e-5)
    return res.x[0]

print("⚖️ 正在进行高精度物理反演...")
div_x = fit_robust(pro_x_f, pro_x_a, x_v_a)
div_y = fit_robust(pro_y_f, pro_y_a, y_v_a)

# ==============================================================================
# 4. 绘图展示
# ==============================================================================
fig, axs = plt.subplots(1, 2, figsize=(15, 7))

# X轴
axs[0].plot(x_v_a, pro_x_a, 'ro', ms=2, alpha=0.3, label='实验点')
sig_x = (div_x * 1e-6 * z * 1000) / 2.355
k_vec = np.linspace(-3, 3, 1001); kernel_x = np.exp(-(k_vec**2/(2*sig_x**2))); kernel_x /= np.sum(kernel_x)
sim_x = fftconvolve(pro_x_f*(np.abs(x_v_f)<=0.25), kernel_x, mode='same'); sim_x /= np.max(sim_x)
axs[0].plot(x_v_f, sim_x, 'r-', lw=2, label=f'拟合解 (Div_X: {div_x:.1f} urad)')
axs[0].set_title("水平 (X) 方向"); axs[0].legend(); axs[0].set_xlim(-1.5, 1.5)

# Y轴
axs[1].plot(y_v_a, pro_y_a, 'bo', ms=2, alpha=0.3, label='实验点')
sig_y = (div_y * 1e-6 * z * 1000) / 2.355
kernel_y = np.exp(-(k_vec**2/(2*sig_y**2))); kernel_y /= np.sum(kernel_y)
sim_y = fftconvolve(pro_y_f*(np.abs(y_v_f)<=0.25), kernel_y, mode='same'); sim_y /= np.max(sim_y)
axs[1].plot(y_v_f, sim_y, 'b-', lw=2, label=f'拟合解 (Div_Y: {div_y:.1f} urad)')
axs[1].set_title("竖直 (Y) 方向"); axs[1].legend(); axs[1].set_xlim(-1.5, 1.5)

print("-" * 50)
print(f"✅ 反演修正完成！")
print(f"  水平发散角: {div_x:.1f} urad")
print(f"  竖直发散角: {div_y:.1f} urad")
print("-" * 50)

plt.tight_layout()
plt.show()
