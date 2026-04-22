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

# 拟合范围 (mm) - 关键修改：只看中心 +/- 0.6mm 范围，排除杂散光干扰
FIT_HALF_WIDTH = 0.6       

def process_sif(file_path):
    data, info = sif_parser_np(file_path)
    img = np.squeeze(data).astype(np.float64)
    bg = np.percentile(img, 10)
    img = np.maximum(img - bg, 0)
    img /= np.max(img)
    blurred = ndimage.gaussian_filter(img, sigma=5)
    cy, cx = ndimage.center_of_mass(blurred > (np.max(blurred)*0.1))
    return img, cy, cx

def sif_parser_np(path):
    # 封装一下读取逻辑
    return sif_reader.np_open(path)

# ==============================================================================
# 2. 交互选择
# ==============================================================================
root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
print("请选择：【通孔 (无遮挡)】文件")
f_free = filedialog.askopenfilename()
print("请选择：【0.5mm 方孔】文件")
f_ap = filedialog.askopenfilename()

if not f_free or not f_ap: sys.exit()

img_f, cy_f, cx_f = process_sif(f_free)
img_a, cy_a, cx_a = process_sif(f_ap)

# 提取 Profile
pro_x_f = np.mean(img_f, axis=0); pro_x_f /= np.max(pro_x_f)
pro_x_a = np.mean(img_a, axis=0); pro_x_a /= np.max(pro_x_a)
pro_y_f = np.mean(img_f, axis=1); pro_y_f /= np.max(pro_y_f)
pro_y_a = np.mean(img_a, axis=1); pro_y_a /= np.max(pro_y_a)

x_v_f = (np.arange(len(pro_x_f)) - cx_f) * pixel_size_mm
x_v_a = (np.arange(len(pro_x_a)) - cx_a) * pixel_size_mm
y_v_f = (np.arange(len(pro_y_f)) - cy_f) * pixel_size_mm
y_v_a = (np.arange(len(pro_y_a)) - cy_a) * pixel_size_mm

# ==============================================================================
# 3. 核心：带“拟合窗”的发散角反演
# ==============================================================================
def compute_divergence_robust(source_profile, target_profile, axis_vec):
    # 模拟进入方孔后的初始切面
    I_masked = source_profile * (np.abs(axis_vec) <= aperture_size/2)
    
    # 定义窗口：只拟合中心区域
    mask_fit = np.abs(axis_vec) <= FIT_HALF_WIDTH
    
    def loss(div_urad):
        if div_urad[0] < 0: return 1e9
        sigma_mm = (div_urad[0] * 1e-6 * z * 1000) / 2.355
        k_vec = np.linspace(-3, 3, 1001)
        kernel = np.exp(-(k_vec**2 / (2 * sigma_mm**2))); kernel /= np.sum(kernel)
        
        sim = fftconvolve(I_masked, kernel, mode='same')
        sim /= np.max(sim)
        
        # 核心：只计算窗口内的均方误差
        error = np.sqrt(np.mean((sim[mask_fit] - target_profile[mask_fit])**2))
        return error

    res = minimize(loss, [150.0], method='Nelder-Mead')
    return res.x[0]

print("🚀 正在执行精准拟合 (已启用杂散光剔除)...")
div_x = compute_divergence_robust(pro_x_f, pro_x_a, x_v_a)
div_y = compute_divergence_robust(pro_y_f, pro_y_a, y_v_a)

# ==============================================================================
# 4. 绘图展示
# ==============================================================================
fig, axs = plt.subplots(1, 2, figsize=(15, 7))

# 水平方向对比与拟合
axs[0].plot(x_v_f, pro_x_f, 'k--', label='通孔原始光束')
axs[0].plot(x_v_a, pro_x_a, 'ro', ms=3, alpha=0.3, label='方孔实验数据')
sigma_x = (div_x * 1e-6 * z * 1000) / 2.355
k_vec = np.linspace(-3, 3, 1001); kernel_x = np.exp(-(k_vec**2/(2*sigma_x**2))); kernel_x /= np.sum(kernel_x)
sim_x = fftconvolve(pro_x_f*(np.abs(x_v_f)<=0.25), kernel_x, mode='same'); sim_x /= np.max(sim_x)
axs[0].plot(x_v_f, sim_x, 'r-', lw=2, label=f'精准拟合 (Div_X: {div_x:.1f} urad)')
# 画出拟合窗口
axs[0].axvspan(-FIT_HALF_WIDTH, FIT_HALF_WIDTH, color='gray', alpha=0.1, label='有效拟合窗口')
axs[0].set_title("水平 (X) 方向"); axs[0].legend(); axs[0].set_xlim(-2, 2)

# 竖直方向对比与拟合
axs[1].plot(y_v_f, pro_y_f, 'k--', label='通孔原始光束')
axs[1].plot(y_v_a, pro_y_a, 'bo', ms=3, alpha=0.3, label='方孔实验数据')
sigma_y = (div_y * 1e-6 * z * 1000) / 2.355
kernel_y = np.exp(-(k_vec**2/(2*sigma_y**2))); kernel_y /= np.sum(kernel_y)
sim_y = fftconvolve(pro_y_f*(np.abs(y_v_f)<=0.25), kernel_y, mode='same'); sim_y /= np.max(sim_y)
axs[1].plot(y_v_f, sim_y, 'b-', lw=2, label=f'精准拟合 (Div_Y: {div_y:.1f} urad)')
# 画出拟合窗口
axs[1].axvspan(-FIT_HALF_WIDTH, FIT_HALF_WIDTH, color='gray', alpha=0.1, label='有效拟合窗口')
axs[1].set_title("竖直 (Y) 方向"); axs[1].legend(); axs[1].set_xlim(-2, 2)

print(f"\n✅ 修正后结果：\n水平发散角: {div_x:.1f} μrad\n竖直发散角: {div_y:.1f} μrad")
plt.tight_layout()
plt.show()
