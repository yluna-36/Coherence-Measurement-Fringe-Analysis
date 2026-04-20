import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.signal import fftconvolve
from scipy import ndimage
from scipy.optimize import minimize
import tkinter as tk
from tkinter import filedialog
import sif_parser as sif_reader
from skimage.transform import resize
import sys

# ==============================================================================
# 1. 核心物理参数配置 (请严格核对)
# ==============================================================================
z = 1.05                   # 传播距离 (m)
aperture_size = 0.5        # 限束孔尺寸 (mm)
pixel_size_mm = 0.009      # CCD 物理像素大小 (9 um = 0.009 mm)

# 小孔扫描得到的真实初始光斑 FWHM (mm)
fwhm_initial_x = 1.760  
fwhm_initial_y = 1.488  

# 仿真坐标系设置
fov_mm = 5.0               # 仿真视场中心向外延伸 5mm (总视场 10x10 mm)
resolution = 400           # 迭代矩阵分辨率
dx = (fov_mm * 2) / resolution

# ==============================================================================
# 2. 交互式导入与读取真实 SIF 照片
# ==============================================================================
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)

print("等待选择文件...")
file_path = filedialog.askopenfilename(
    title="请选择 0.5x0.5 穿孔限束的 SIF 图像文件",
    filetypes=[("Andor SIF Images", "*.sif"), ("All Files", "*.*")]
)

if not file_path:
    print("❌ 未选择文件，程序已终止。")
    sys.exit()

print(f"📁 成功加载文件: {file_path}")

# 兼容 sif_parser 的读取方式
raw_data, info = sif_reader.np_open(file_path)
raw_image = np.squeeze(raw_data).astype(np.float64)

# 减去本底噪声并归一化
bg_noise = np.percentile(raw_image, 5) 
clean_image = raw_image - bg_noise
clean_image[clean_image < 0] = 0       
clean_image = clean_image / np.max(clean_image)

# ==============================================================================
# 3. 智能质心定位与物理对齐裁剪
# ==============================================================================
target_physical_width = fov_mm * 2  
pixels_needed = int(target_physical_width / pixel_size_mm)

# 阈值过滤，找寻真实物理重心
threshold = np.max(clean_image) * 0.2
core_spot = np.copy(clean_image)
core_spot[core_spot < threshold] = 0 

center_y, center_x = ndimage.center_of_mass(core_spot)
center_y, center_x = int(center_y), int(center_x)

half_crop = pixels_needed // 2

y_min = max(0, center_y - half_crop)
y_max = min(clean_image.shape[0], center_y + half_crop)
x_min = max(0, center_x - half_crop)
x_max = min(clean_image.shape[1], center_x + half_crop)

# ==============================================================================
# 4. 诊断图：肉眼确认裁剪质量
# ==============================================================================
print("\n👀 请在弹出的图像窗口中确认：")
print("   1. 红十字是否完美锁定了光斑核心？")
print("   2. 绿色虚线框是否包含了整个光斑？")
print("👉 确认无误后，关闭该图像窗口，程序才会开始反演计算...\n")

fig_diag, ax_diag = plt.subplots(figsize=(8, 8))
im = ax_diag.imshow(clean_image, cmap='gray', origin='upper')
ax_diag.plot(center_x, center_y, 'r+', markersize=20, markeredgewidth=2, label='Auto Center of Mass')

rect = patches.Rectangle(
    (x_min, y_min), x_max - x_min, y_max - y_min,
    linewidth=2, edgecolor='lime', facecolor='none', linestyle='--', 
    label=f'{target_physical_width}mm Physical Crop Area'
)
ax_diag.add_patch(rect)
ax_diag.set_title(f"Diagnostic Check\nCenter ({center_x}, {center_y}) | Crop: {x_max-x_min} x {y_max-y_min} px")
ax_diag.legend()
plt.colorbar(im, ax=ax_diag, shrink=0.8)
plt.show() 

# ==============================================================================
# 5. 生成标准化的 Target CCD 矩阵
# ==============================================================================
cropped_image = clean_image[y_min:y_max, x_min:x_max]

final_crop = np.zeros((pixels_needed, pixels_needed))
start_y = half_crop - (center_y - y_min)
start_x = half_crop - (center_x - x_min)
final_crop[start_y:start_y+(y_max-y_min), start_x:start_x+(x_max-x_min)] = cropped_image

target_ccd = resize(final_crop, (resolution, resolution), anti_aliasing=True)

# ==============================================================================
# 6. 重建真实初始光场 (引入 2x2 掩膜)
# ==============================================================================
x_range = np.linspace(-fov_mm, fov_mm, resolution)
y_range = np.linspace(-fov_mm, fov_mm, resolution)
X_mm, Y_mm = np.meshgrid(x_range, y_range)

sigma_init_x = fwhm_initial_x / 2.355
sigma_init_y = fwhm_initial_y / 2.355

I_gaussian = np.exp(-(X_mm**2 / (2 * sigma_init_x**2) + Y_mm**2 / (2 * sigma_init_y**2)))

mask = (np.abs(X_mm) <= aperture_size / 2) & (np.abs(Y_mm) <= aperture_size / 2)
I_initial_masked = I_gaussian * mask

# ==============================================================================
# 7. 正向传播核心算法与损失函数
# ==============================================================================
def simulate_propagation(div_x_urad, div_y_urad):
    sigma_blur_x = (div_x_urad * 1e-6 * z * 1000) / 2.355
    sigma_blur_y = (div_y_urad * 1e-6 * z * 1000) / 2.355
    
    sigma_px_x = sigma_blur_x / dx
    sigma_px_y = sigma_blur_y / dx
    
    kernel_size = int(max(sigma_px_x, sigma_px_y) * 4)
    if kernel_size < 1: kernel_size = 1
    
    kx = np.arange(-kernel_size, kernel_size + 1)
    ky = np.arange(-kernel_size, kernel_size + 1)
    KX, KY = np.meshgrid(kx, ky)
    
    kernel = np.exp(-(KX**2 / (2 * sigma_px_x**2) + KY**2 / (2 * sigma_px_y**2)))
    kernel /= np.sum(kernel)
    
    I_ccd = fftconvolve(I_initial_masked, kernel, mode='same')
    return I_ccd / np.max(I_ccd)

def loss_function(params):
    div_x, div_y = params
    simulated_ccd = simulate_propagation(div_x, div_y)
    rmse = np.sqrt(np.mean((simulated_ccd - target_ccd)**2))
    return rmse

# ==============================================================================
# 8. 启动优化器 (升级为 L-BFGS-B，防止发散)
# ==============================================================================
print("🚀 开始全自动正向迭代反演发散角...")
initial_guess = [150.0, 300.0]

# 强制发散角必须在 10 到 1500 urad 之间，防止跑飞
bounds = ((10.0, 1500.0), (10.0, 1500.0))

result = minimize(loss_function, initial_guess, method='L-BFGS-B', bounds=bounds)

fitted_div_x, fitted_div_y = result.x
print("-" * 50)
print(f"✅ 反演完成！(优化状态: {result.success})")
print(f"📐 真实的水平发散角 (Div_X): {fitted_div_x:.1f} μrad")
print(f"📐 真实的竖直发散角 (Div_Y): {fitted_div_y:.1f} μrad")
print(f"📉 最终拟合误差 (RMSE): {result.fun:.5f}")
print("-" * 50)

# ==============================================================================
# 9. 结果比对可视化
# ==============================================================================
final_simulated_ccd = simulate_propagation(fitted_div_x, fitted_div_y)

fig_res, axs = plt.subplots(1, 3, figsize=(16, 5))
extent = [-fov_mm, fov_mm, -fov_mm, fov_mm]

axs[0].imshow(I_initial_masked, cmap='jet', extent=extent)
axs[0].set_title(f"Reconstructed Initial Beam\n(Masked by {aperture_size}x{aperture_size} mm)")

axs[1].imshow(target_ccd, cmap='gray', extent=extent)
axs[1].set_title("Experimental SIF Image\n(Target @ CCD)")

axs[2].imshow(final_simulated_ccd, cmap='gray', extent=extent)
axs[2].set_title(f"Fitted Simulated Image\n(X: {fitted_div_x:.1f} urad, Y: {fitted_div_y:.1f} urad)")

for ax in axs:
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    # 画出 2x2 方孔的真实物理轮廓辅助线
    ax.plot([-aperture_size/2, aperture_size/2, aperture_size/2, -aperture_size/2, -aperture_size/2], 
            [-aperture_size/2, -aperture_size/2, aperture_size/2, aperture_size/2, -aperture_size/2], 
            'r--', alpha=0.5)

plt.tight_layout()
plt.show()