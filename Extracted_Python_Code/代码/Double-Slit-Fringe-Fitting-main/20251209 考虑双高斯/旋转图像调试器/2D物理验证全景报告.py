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
    # 背景扣除
    bg = np.percentile(img, 15)
    img = np.maximum(img - bg, 0)
    img /= np.max(img)
    # 定位
    blurred = ndimage.gaussian_filter(img, sigma=5)
    cy, cx = ndimage.center_of_mass(blurred > (np.max(blurred)*0.2))
    return img, cy, cx

# 1. 选择文件
root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
print("请选择：【通孔 (无遮挡)】图像")
f_free = filedialog.askopenfilename()
print("请选择：【0.5mm 方孔】受限图像")
f_ap = filedialog.askopenfilename()

if not f_free or not f_ap: sys.exit()

img_experimental_free, cy_f, cx_f = load_and_preprocess(f_free)
img_experimental_masked, cy_a, cx_a = load_and_preprocess(f_ap)

# 2. 首先通过 1D 反推发散角 (核心逻辑)
def get_1d_profiles(img, cy, cx):
    px = np.mean(img, axis=0); px /= np.max(px)
    py = np.mean(img, axis=1); py /= np.max(py)
    return px, py

px_f, py_f = get_1d_profiles(img_experimental_free, cy_f, cx_f)
px_a, py_a = get_1d_profiles(img_experimental_masked, cy_a, cx_a)

x_v = (np.arange(img_experimental_free.shape[1]) - cx_f) * pixel_size_mm
y_v = (np.arange(img_experimental_free.shape[0]) - cy_f) * pixel_size_mm

def fit_div(source_1d, target_1d, axis_v):
    I_masked = source_1d * (np.abs(axis_v) <= aperture_size/2)
    def loss(div):
        if div[0] < 0: return 1e9
        sig = (div[0] * 1e-6 * z * 1000) / 2.355
        k_v = np.linspace(-3, 3, 1001)
        kern = np.exp(-(k_v**2/(2*sig**2))); kern /= np.sum(kern)
        sim = fftconvolve(I_masked, kern, mode='same'); sim /= np.max(sim)
        return np.mean((sim[np.abs(axis_v)<=0.5] - target_1d[np.abs(axis_v)<=0.5])**2)
    res = minimize(loss, [150.0], method='Nelder-Mead')
    return res.x[0]

print("🔍 正在反演物理参数...")
div_x = fit_div(px_f, px_a, x_v)
div_y = fit_div(py_f, py_a, y_v)

# 3. 执行 2D 正向物理模拟报告
print("🎨 正在生成 2D 物理全景验证...")
# 构建 2D 掩模
X, Y = np.meshgrid(x_v, y_v)
mask_2d = (np.abs(X) <= aperture_size/2) & (np.abs(Y) <= aperture_size/2)

# 基于真实 2D 通孔图产生受限光场
img_field_at_aperture = img_experimental_free * mask_2d

# 2D 卷积 (扩散过程)
sig_px_x = (div_x * 1e-6 * z * 1000 / 2.355) / pixel_size_mm
sig_px_y = (div_y * 1e-6 * z * 1000 / 2.355) / pixel_size_mm

kernel_size = int(max(sig_px_x, sig_px_y) * 4)
kx = np.arange(-kernel_size, kernel_size+1)
ky = np.arange(-kernel_size, kernel_size+1)
KX, KY = np.meshgrid(kx, ky)
kernel_2d = np.exp(-(KX**2/(2*sig_px_x**2) + KY**2/(2*sig_px_y**2)))
kernel_2d /= np.sum(kernel_2d)

img_simulated_masked = fftconvolve(img_field_at_aperture, kernel_2d, mode='same')
img_simulated_masked /= np.max(img_simulated_masked)

# 4. 绘图：四维验证全景图
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(2, 2)

extent = [x_v[0], x_v[-1], y_v[-1], y_v[0]]

# 图1: 实测通孔图 (Source)
ax0 = fig.add_subplot(gs[0, 0])
ax0.imshow(img_experimental_free, cmap='jet', extent=extent)
ax0.set_title("1. 实测通孔 2D 图像 (反演发射源)")
ax0.set_xlim(-1, 1); ax0.set_ylim(1, -1)

# 图2: 理想切割后的场 (Intermediate)
ax1 = fig.add_subplot(gs[0, 1])
ax1.imshow(img_field_at_aperture, cmap='jet', extent=extent)
ax1.set_title("2. 模拟 0.5mm 方孔切割后的初始场")
ax1.set_xlim(-1, 1); ax1.set_ylim(1, -1)

# 图3: 模拟得到的 2D 受限光斑 (Simulation)
ax2 = fig.add_subplot(gs[1, 0])
ax2.imshow(img_simulated_masked, cmap='jet', extent=extent)
ax2.set_title(f"3. 正向模拟扩散后的 2D 图像\n(Div_X:{div_x:.1f}, Div_Y:{div_y:.1f})")
ax2.set_xlim(-1, 1); ax2.set_ylim(1, -1)

# 图4: 实测受限光斑 (Experiment)
ax3 = fig.add_subplot(gs[1, 1])
ax3.imshow(img_experimental_masked, cmap='jet', extent=extent)
ax3.set_title("4. 实测 0.5mm 方孔受限光斑 (归一化)")
ax3.set_xlim(-1, 1); ax3.set_ylim(1, -1)

print("\n" + "="*50)
print("📊 2D 物理反演验证报告")
print("-" * 50)
print(f"反演结论：水平发散角 {div_x:.1f} urad, 竖直发散角 {div_y:.1f} urad")
print(f"验证状态：请对比图中 [3. 正向模拟] 与 [4. 实测光斑] 的轮廓形状。")
print("="*50 + "\n")

plt.tight_layout()
plt.show()
