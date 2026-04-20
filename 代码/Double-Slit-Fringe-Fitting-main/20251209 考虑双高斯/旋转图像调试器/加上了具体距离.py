import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve

# ================= 1. 你的真实实验参数 =================
wavelength = 13.5e-9  # 13.5 nm
a = 1e-6            # 狭缝宽度 1.2 um
L_slit = 400e-6       # 狭缝长度 400 um
z = 1.05              # 探测器距离 1.05 m
d = 10e-6             # [关键] 双缝间距：决定里面有多少个小光斑，请填入真实值！

# div_x = 177.8e-6      # 水平发散角 
# div_y = 341.4e-6      # 竖直发散角 
div_x = 395.1e-6        # 水平发散角 (新的)
div_y = 753.8e-6        # 竖直发散角 (新的)
# ================= 2. 直接构建真实的物理坐标系 (mm) =================

fov_mm = 10
resolution = 1500 # 提高分辨率以看清密集的细条纹

x_range = np.linspace(-fov_mm, fov_mm, resolution)
y_range = np.linspace(-fov_mm, fov_mm, resolution)
X_mm, Y_mm = np.meshgrid(x_range, y_range)

# 将物理坐标反推回角度，用于计算衍射公式
TX = (X_mm / 1000) / z
TY = (Y_mm / 1000) / z

# ================= 3. 理想 2D 干涉场计算 =================
def ideal_double_slit(tx, ty, slit_dist, measure_dir='horizontal'):
    if measure_dir == 'horizontal':
        sinc_x = np.sinc((a * tx) / wavelength)**2
        sinc_y = np.sinc((L_slit * ty) / wavelength)**2 
        interference = np.cos((np.pi * slit_dist * tx) / wavelength)**2
    else:
        sinc_y = np.sinc((a * ty) / wavelength)**2
        sinc_x = np.sinc((L_slit * tx) / wavelength)**2
        interference = np.cos((np.pi * slit_dist * ty) / wavelength)**2
    return sinc_x * sinc_y * interference

I_ideal_h = ideal_double_slit(TX, TY, d, 'horizontal')
I_ideal_v = ideal_double_slit(TX, TY, d, 'vertical')

# ================= 4. 引入发散角进行卷积涂抹 =================
def apply_divergence(ideal_img, fwhm_x, fwhm_y, tx, ty):
    # 计算高斯核的像素级 sigma
    sigma_x = (fwhm_x / 2.355) / (tx[0, 1] - tx[0, 0])
    sigma_y = (fwhm_y / 2.355) / (ty[1, 0] - ty[0, 0])
    
    kernel_size = int(max(sigma_x, sigma_y) * 4) # 动态设置核大小
    kx = np.arange(-kernel_size, kernel_size+1)
    ky = np.arange(-kernel_size, kernel_size+1)
    KX, KY = np.meshgrid(kx, ky)
    
    kernel = np.exp(-(KX**2 / (2*sigma_x**2) + KY**2 / (2*sigma_y**2)))
    if np.sum(kernel) == 0: return ideal_img # 防止极小sigma时除零错误
    kernel /= np.sum(kernel)
    
    return fftconvolve(ideal_img, kernel, mode='same')

# 生成最终图像
I_real_h = apply_divergence(I_ideal_h, div_x, div_y, TX, TY)
I_real_v = apply_divergence(I_ideal_v, div_x, div_y, TX, TY)

# ================= 5. 画图展示 =================
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
extent_mm = [-fov_mm, fov_mm, -fov_mm, fov_mm]

# 调整 vmin 和 vmax 让干涉条纹显示得更清楚 (模拟 CCD 曝光)
axs[0].imshow(I_real_h, cmap='gray', extent=extent_mm, aspect='auto', vmax=np.max(I_real_h)*0.8)
axs[0].set_title(f"Horizontal Measurement\n(Divergence: {div_x*1e6:.1f} urad)")

axs[1].imshow(I_real_v, cmap='gray', extent=extent_mm, aspect='auto', vmax=np.max(I_real_v)*0.8)
axs[1].set_title(f"Vertical Measurement\n(Divergence: {div_y*1e6:.1f} urad)")

for ax in axs:
    ax.set_xlabel("CCD X Position (mm)")
    ax.set_ylabel("CCD Y Position (mm)")

plt.tight_layout()
plt.show()