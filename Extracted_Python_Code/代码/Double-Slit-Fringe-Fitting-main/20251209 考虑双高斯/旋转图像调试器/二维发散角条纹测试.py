import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve

# ================= 1. 实验基本参数 =================
wavelength = 13.5e-9  # 13.5 nm EUV
a = 1e-6              # 狭缝宽度 (1 um)
d = 10e-6             # 双缝间距 (10 um，请根据实际情况修改!)
L_slit = 50e-6        # 狭缝长度 (假设为 50 um)

# 从 SHADOW 提取的发散角 (单位: rad)
div_x = 177.8e-6      # 水平发散角 (测量水平相干性时影响对比度)
div_y = 341.4e-6      # 竖直发散角 (测量竖直相干性时影响对比度)

# ================= 2. 构建 2D 接收面 (CCD角度域) =================
# 假设 CCD 接收范围为 -2 mrad 到 2 mrad
theta_x = np.linspace(-0.002, 0.002, 400)
theta_y = np.linspace(-0.002, 0.002, 400)
TX, TY = np.meshgrid(theta_x, theta_y)

# ================= 3. 生成 0 发散角的“理想干涉图” =================
def ideal_double_slit(tx, ty, slit_dist, measure_dir='horizontal'):
    # 单缝衍射包络 (Sinc^2)
    sinc_x = np.sinc((a * tx) / wavelength)**2
    sinc_y = np.sinc((L_slit * ty) / wavelength)**2 # 假设狭缝长度方向的衍射
    
    if measure_dir == 'vertical':
        sinc_y = np.sinc((a * ty) / wavelength)**2
        sinc_x = np.sinc((L_slit * tx) / wavelength)**2

    # 双缝干涉项 (Cos^2)
    if measure_dir == 'horizontal':
        interference = np.cos((np.pi * slit_dist * tx) / wavelength)**2
    else:
        interference = np.cos((np.pi * slit_dist * ty) / wavelength)**2
        
    return sinc_x * sinc_y * interference

# 生成水平和竖直方向的理想图
I_ideal_h = ideal_double_slit(TX, TY, d, 'horizontal')
I_ideal_v = ideal_double_slit(TX, TY, d, 'vertical')

# ================= 4. 引入 SHADOW 发散角进行“涂抹” (卷积) =================
def apply_divergence(ideal_img, fwhm_x, fwhm_y, tx, ty):
    sigma_x = (fwhm_x / 2.355) / (tx[0, 1] - tx[0, 0]) # 转换为像素尺度的 sigma
    sigma_y = (fwhm_y / 2.355) / (ty[1, 0] - ty[0, 0])
    
    # 构建高斯核
    kernel_size = 50
    kx = np.arange(-kernel_size, kernel_size+1)
    ky = np.arange(-kernel_size, kernel_size+1)
    KX, KY = np.meshgrid(kx, ky)
    kernel = np.exp(-(KX**2 / (2*sigma_x**2) + KY**2 / (2*sigma_y**2)))
    kernel /= np.sum(kernel)
    
    # 2D 卷积
    return fftconvolve(ideal_img, kernel, mode='same')

# 生成真实光斑 (引入发散角)
I_real_h = apply_divergence(I_ideal_h, div_x, div_y, TX, TY)
I_real_v = apply_divergence(I_ideal_v, div_y, div_x, TX, TY) # 注意测量竖直相干性时，发散角的对应关系

# ================= 5. 画图对比 (模拟 CCD 图像) =================
fig, axs = plt.subplots(2, 2, figsize=(10, 10))

# 理想情况 (0 发散角)
axs[0, 0].imshow(I_ideal_h, cmap='gray', extent=[-2, 2, -2, 2])
axs[0, 0].set_title("Ideal Horizontal (0 Divergence)")
axs[0, 1].imshow(I_ideal_v, cmap='gray', extent=[-2, 2, -2, 2])
axs[0, 1].set_title("Ideal Vertical (0 Divergence)")

# 真实情况 (SHADOW 发散角)
axs[1, 0].imshow(I_real_h, cmap='gray', extent=[-2, 2, -2, 2])
axs[1, 0].set_title(f"Real Horizontal\n(Div: {div_x*1e6:.1f} urad)")
axs[1, 1].imshow(I_real_v, cmap='gray', extent=[-2, 2, -2, 2])
axs[1, 1].set_title(f"Real Vertical\n(Div: {div_y*1e6:.1f} urad)")

for ax in axs.flat:
    ax.set_xlabel("Angle (mrad)")
    ax.set_ylabel("Angle (mrad)")

plt.tight_layout()
plt.show()