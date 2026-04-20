import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve
from scipy import ndimage
from scipy.optimize import minimize
import tkinter as tk
from tkinter import filedialog
import sif_parser as sif_reader
from skimage.transform import resize
import sys

# ==============================================================================
# 1. 核心物理常数 (固定项)
# ==============================================================================
z = 1.05                   # 传播距离 (m)
aperture_size = 0.5        # 已修改：限束孔尺寸 (mm)
pixel_size_mm = 0.0065     # CCD 物理像素大小 (6.5 um)

fit_fov_mm = 6.0           # 拟合视场 (mm)
resolution = 512           
dx = fit_fov_mm / resolution 

# ==============================================================================
# 2. 读取 SIF 照片
# ==============================================================================
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)
print("等待选择文件...")
file_path = filedialog.askopenfilename(
    title="全参数反演：请选择 SIF 图像文件",
    filetypes=[("Andor SIF Images", "*.sif"), ("All Files", "*.*")]
)

if not file_path:
    sys.exit()

raw_data, info = sif_reader.np_open(file_path)
raw_image = np.squeeze(raw_data).astype(np.float64)
print(f"📁 成功加载文件: {file_path}")

# 数据清洗
bg_noise = np.percentile(raw_image, 10) 
clean_image = raw_image - bg_noise
clean_image[clean_image < 0] = 0
clean_image /= np.max(clean_image)

# ==============================================================================
# 3. 图像预处理
# ==============================================================================
blurred = ndimage.gaussian_filter(clean_image, sigma=3)
center_y, center_x = ndimage.center_of_mass(blurred > (np.max(blurred)*0.1))

px_width = int(fit_fov_mm / pixel_size_mm)
y_s, y_e = int(center_y - px_width//2), int(center_y + px_width//2)
x_s, x_e = int(center_x - px_width//2), int(center_x + px_width//2)

def safe_crop(img, y1, y2, x1, x2):
    res = np.zeros((y2-y1, x2-x1))
    s_y1, s_y2 = max(0, y1), min(img.shape[0], y2)
    s_x1, s_x2 = max(0, x1), min(img.shape[1], x2)
    if s_y2 > s_y1 and s_x2 > s_x1:
        res[s_y1-y1:s_y2-y1, s_x1-x1:s_x2-x1] = img[s_y1:s_y2, s_x1:s_x2]
    return res

cropped = safe_crop(clean_image, y_s, y_e, x_s, x_e)
target_ccd = resize(cropped, (resolution, resolution), anti_aliasing=True)

# 提取 1D 投影
profile_x_data = np.mean(target_ccd, axis=0)
profile_y_data = np.mean(target_ccd, axis=1)
profile_x_data /= np.max(profile_x_data)
profile_y_data /= np.max(profile_y_data)

# ==============================================================================
# 4. 全自动 1D 反演模型 (初始大小 & 发散角 同时寻找)
# ==============================================================================
x_vec = np.linspace(-fit_fov_mm/2, fit_fov_mm/2, resolution)

def profile_simulation(fwhm_init, div_urad):
    # 1. 初始分布 (Gaussian * 2mm Hole)
    sigma_init = fwhm_init / 2.355
    I_inc = np.exp(-(x_vec**2 / (2 * sigma_init**2)))
    mask = np.abs(x_vec) <= (aperture_size / 2)
    I_masked = I_inc * mask
    
    # 2. 卷积扩散
    sigma_blur = (div_urad * 1e-6 * z * 1000) / 2.355
    if sigma_blur < 1e-6: return I_masked / np.max(I_masked)
    
    k_vec = np.linspace(-fit_fov_mm, fit_fov_mm, resolution*2)
    kernel = np.exp(-(k_vec**2 / (2 * sigma_blur**2)))
    kernel /= np.sum(kernel)
    
    sim = fftconvolve(I_masked, kernel, mode='same')
    return sim / (np.max(sim) if np.max(sim) > 0 else 1)

def fit_axis(data_profile):
    """同时拟合 FWHM_init 和 Div"""
    def loss(params):
        fwhm_guess, div_guess = params
        # 约束：初始光斑不能是负的，发散角也不能是负的
        if fwhm_guess < 0.1 or div_guess < 0: return 1e9
        sim = profile_simulation(fwhm_guess, div_guess)
        return np.sqrt(np.mean((sim - data_profile)**2))
    
    # 初始猜测：[FWHM=1.0mm, Div=200urad]
    res = minimize(loss, [1.0, 200.0], method='Nelder-Mead', tol=1e-4)
    return res.x

print("⚙️ 正在执行双参数 X/Y 轴独立反演...")
result_x = fit_axis(profile_x_data)
result_y = fit_axis(profile_y_data)

final_fwhm_x, final_div_x = result_x
final_fwhm_y, final_div_y = result_y

# ==============================================================================
# 5. 生成 2D 验证并显示
# ==============================================================================
def simulate_2d(fx, fy, dx, dy):
    X, Y = np.meshgrid(x_vec, x_vec)
    I_inc = np.exp(-(X**2/(2*(fx/2.355)**2) + Y**2/(2*(fy/2.355)**2)))
    I_init = I_inc * (np.abs(X) <= aperture_size / 2) * (np.abs(Y) <= aperture_size / 2)
    
    sig_x, sig_y = (dx*1e-6*z*1000)/2.355, (dy*1e-6*z*1000)/2.355
    k_vec = np.linspace(-1.5, 1.5, 201)
    KX, KY = np.meshgrid(k_vec, k_vec)
    kernel = np.exp(-(KX**2/(2*sig_x**2) + KY**2/(2*sig_y**2)))
    kernel /= np.sum(kernel)
    
    sim2d = fftconvolve(I_init, kernel, mode='same')
    return sim2d / np.max(sim2d)

sim_2d = simulate_2d(final_fwhm_x, final_fwhm_y, final_div_x, final_div_y)

# 打印最终物理结论
print("\n" + "🎯 反演物理结论 " + "="*34)
print(f"水平方向 (X): 初始 FWHM = {final_fwhm_x:.2f} mm | 发散角 = {final_div_x:.1f} μrad")
print(f"竖直方向 (Y): 初始 FWHM = {final_fwhm_y:.2f} mm | 发散角 = {final_div_y:.1f} μrad")
print("="*50)

# 绘图
fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 2)

ax0 = fig.add_subplot(gs[0, 0])
ax0.imshow(target_ccd, cmap='gray', extent=[-3,3,-3,3])
ax0.set_title("Experimental CCD Image")

ax1 = fig.add_subplot(gs[0, 1])
ax1.imshow(sim_2d, cmap='gray', extent=[-3,3,-3,3])
ax1.set_title(f"Reconstructed Forward Simulation\n(X:{final_div_x:.0f}urad, Y:{final_div_y:.0f}urad)")

ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(x_vec, profile_x_data, 'ko', ms=3, alpha=0.3, label='Data')
ax2.plot(x_vec, profile_simulation(final_fwhm_x, final_div_x), 'r-', label=f'Fit (Init:{final_fwhm_x:.2f}mm, Div:{final_div_x:.0f})')
ax2.set_title("X-Axis Fit Details"); ax2.legend()

ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(x_vec, profile_y_data, 'ko', ms=3, alpha=0.3, label='Data')
ax3.plot(x_vec, profile_simulation(final_fwhm_y, final_div_y), 'b-', label=f'Fit (Init:{final_fwhm_y:.2f}mm, Div:{final_div_y:.0f})')
ax3.set_title("Y-Axis Fit Details"); ax3.legend()

plt.tight_layout()
plt.show()