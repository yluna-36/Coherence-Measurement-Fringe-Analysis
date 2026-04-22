import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve
from scipy import ndimage
from scipy.optimize import minimize
import tkinter as tk
from tkinter import filedialog
import sif_parser as sif_reader
import sys

# 解决中文乱码问题 (Windows 常用字体)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# 1. 物理参数
# ==============================================================================
z = 1.05                   
pixel_size_mm = 0.0065     
aperture_size = 0.5        # 已修改：现在设为 0.5mm

def process_sif(file_path):
    data, info = sif_reader.np_open(file_path)
    img = np.squeeze(data).astype(np.float64)
    bg = np.percentile(img, 10)
    img = np.maximum(img - bg, 0)
    img /= np.max(img)
    blurred = ndimage.gaussian_filter(img, sigma=5)
    cy, cx = ndimage.center_of_mass(blurred > (np.max(blurred)*0.1))
    return img, cy, cx

# ==============================================================================
# 2. 交互选择
# ==============================================================================
root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
print("请选择：【通孔 (无遮挡)】文件")
f_free = filedialog.askopenfilename()
print("请选择：【2x2 方孔】文件")
f_ap = filedialog.askopenfilename()

if not f_free or not f_ap: sys.exit()

img_f, cy_f, cx_f = process_sif(f_free)
img_a, cy_a, cx_a = process_sif(f_ap)

# 提取 Profile
pro_x_f = np.mean(img_f, axis=0); pro_x_f /= np.max(pro_x_f)
pro_x_a = np.mean(img_a, axis=0); pro_x_a /= np.max(pro_x_a)
pro_y_f = np.mean(img_f, axis=1); pro_y_f /= np.max(pro_y_f)
pro_y_a = np.mean(img_a, axis=1); pro_y_a /= np.max(pro_y_a)

# 构建坐标轴 (mm)
x_v_f = (np.arange(len(pro_x_f)) - cx_f) * pixel_size_mm
x_v_a = (np.arange(len(pro_x_a)) - cx_a) * pixel_size_mm
y_v_f = (np.arange(len(pro_y_f)) - cy_f) * pixel_size_mm
y_v_a = (np.arange(len(pro_y_a)) - cy_a) * pixel_size_mm

# ==============================================================================
# 3. 核心：通过通孔曲线作为“源”来反演发散角
# ==============================================================================
# 由于通孔本身宽于 2mm，我们假设进入方孔前的场就是通孔测到的分布
def compute_divergence(source_profile, target_profile, x_axis, aperture=0.5):
    # 模拟进入方孔后的初始切面
    I_inc = np.interp(x_axis, x_axis, source_profile) # 取通孔分布
    I_masked = I_inc * (np.abs(x_axis) <= aperture/2)
    
    def loss(div_urad):
        sigma_mm = (div_urad[0] * 1e-6 * z * 1000) / 2.355
        if sigma_mm < 0: return 1e9
        
        # 卷积模型
        dx = x_axis[1] - x_axis[0]
        k_vec = np.linspace(-3, 3, 1001)
        kernel = np.exp(-(k_vec**2 / (2 * sigma_mm**2)))
        kernel /= np.sum(kernel)
        
        sim = fftconvolve(I_masked, kernel, mode='same')
        sim /= np.max(sim)
        return np.sqrt(np.mean((sim - target_profile)**2))

    res = minimize(loss, [200.0], method='Nelder-Mead')
    return res.x[0]

print("🚀 正在结合通孔基准与方孔截断进行发散角反演...")
div_x = compute_divergence(pro_x_f, pro_x_a, x_v_a, aperture=aperture_size)
div_y = compute_divergence(pro_y_f, pro_y_a, y_v_a, aperture=aperture_size)

# ==============================================================================
# 4. 绘图展示
# ==============================================================================
fig, axs = plt.subplots(1, 2, figsize=(15, 7))

# 水平方向对比与拟合
axs[0].plot(x_v_f, pro_x_f, 'k--', label='通孔原始光束 (无限制)')
axs[0].plot(x_v_a, pro_x_a, 'ro', ms=3, alpha=0.3, label='方孔实验数据')
# 绘制拟合后的曲线
sigma_x = (div_x * 1e-6 * z * 1000) / 2.355
k_vec = np.linspace(-3, 3, 1001)
kernel_x = np.exp(-(k_vec**2/(2*sigma_x**2))); kernel_x /= np.sum(kernel_x)
I_m_x = pro_x_f * (np.abs(x_v_f) <= aperture_size / 2)
sim_x = fftconvolve(I_m_x, kernel_x, mode='same'); sim_x /= np.max(sim_x)
axs[0].plot(x_v_f, sim_x, 'r-', lw=2, label=f'截断拟合结果 (Div_X: {div_x:.1f} urad)')
axs[0].set_title("水平 (X) 方向对比与反推"); axs[0].legend(); axs[0].set_xlim(-3, 3)

# 竖直方向对比与拟合
axs[1].plot(y_v_f, pro_y_f, 'k--', label='通孔原始光束 (无限制)')
axs[1].plot(y_v_a, pro_y_a, 'bo', ms=3, alpha=0.3, label='方孔实验数据')
sigma_y = (div_y * 1e-6 * z * 1000) / 2.355
kernel_y = np.exp(-(k_vec**2/(2*sigma_y**2))); kernel_y /= np.sum(kernel_y)
I_m_y = pro_y_f * (np.abs(y_v_f) <= aperture_size / 2)
sim_y = fftconvolve(I_m_y, kernel_y, mode='same'); sim_y /= np.max(sim_y)
axs[1].plot(y_v_f, sim_y, 'b-', lw=2, label=f'截断拟合结果 (Div_Y: {div_y:.1f} urad)')
axs[1].set_title("竖直 (Y) 方向对比与反推"); axs[1].legend(); axs[1].set_xlim(-3, 3)

print(f"\n✅ 反演完成！\n水平发散角: {div_x:.1f} μrad\n竖直发散角: {div_y:.1f} μrad")
plt.tight_layout()
plt.show()
