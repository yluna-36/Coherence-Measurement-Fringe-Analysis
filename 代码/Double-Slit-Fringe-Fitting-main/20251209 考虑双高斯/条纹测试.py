import numpy as np
import matplotlib.pyplot as plt

# ================= 1. 输入实验和仿真参数 =================
wavelength = 13.5e-9  # 波长 13.5 nm
a = 1e-6              # 缝宽 1 um (假设你的双缝单缝宽度是 1um)
d = 10e-6             # 双缝间距 10 um (请根据你真实的实验双缝间距修改此处！！！)

# 从 SHADOW 中提取的发散角 FWHM (单位: rad)
fwhm_h = 177.8e-6     # 水平方向发散角
fwhm_v = 341.4e-6     # 竖直方向发散角

# 角度坐标系 (模拟探测器上的接收角度范围，-2 mrad 到 2 mrad)
theta = np.linspace(-0.002, 0.002, 4000)

# ================= 2. 核心物理公式 =================
# 理想点光源的单缝衍射包络 (Sinc^2)
alpha = np.pi * a * theta / wavelength
sinc_env = np.sinc(alpha / np.pi)**2 

# 理想点光源的双缝干涉项
beta = np.pi * d * theta / wavelength
interference = np.cos(beta)**2

# 理想双缝衍射总光强 (100% 相干)
I_ideal = sinc_env * interference

# 不考虑干涉的纯衍射包络 (也就是老师说的“不考虑相干性”的光斑轮廓)
I_incoherent_env = sinc_env 

# 定义高斯光源分布函数 (模拟 SHADOW 跑出来的发散角)
def gaussian_beam(theta_array, fwhm):
    sigma = fwhm / 2.355
    g = np.exp(-(theta_array)**2 / (2 * sigma**2))
    return g / np.sum(g) # 归一化

# ================= 3. 卷积操作 (真实光斑模拟) =================
# 生成水平和竖直的发散角核函数
kernel_h = gaussian_beam(theta, fwhm_h)
kernel_v = gaussian_beam(theta, fwhm_v)

# 将理想光斑与光源发散角进行卷积，得到实际探测器上的光斑形状
# 1. 水平方向的实际光斑
I_real_h = np.convolve(I_ideal, kernel_h, mode='same')
# 2. 竖直方向的实际光斑
I_real_v = np.convolve(I_ideal, kernel_v, mode='same')

# ================= 4. 画图展示结果 =================
plt.figure(figsize=(12, 6))

# 水平方向 (发散角较小，保留了较好的干涉条纹)
plt.subplot(1, 2, 1)
plt.plot(theta*1000, I_real_h / np.max(I_real_h), 'b-', label='Simulated Fringes (Horizontal)')
plt.plot(theta*1000, np.convolve(I_incoherent_env, kernel_h, mode='same') / np.max(I_real_h), 'k--', alpha=0.5, label='Incoherent Envelope')
plt.title(f'Horizontal (Divergence: {fwhm_h*1e6:.1f} urad)')
plt.xlabel('Detection Angle (mrad)')
plt.ylabel('Normalized Intensity')
plt.legend()
plt.grid(True, alpha=0.3)

# 竖直方向 (发散角巨大，条纹被严重抹平)
plt.subplot(1, 2, 2)
plt.plot(theta*1000, I_real_v / np.max(I_real_v), 'r-', label='Simulated Fringes (Vertical)')
plt.plot(theta*1000, np.convolve(I_incoherent_env, kernel_v, mode='same') / np.max(I_real_v), 'k--', alpha=0.5, label='Incoherent Envelope')
plt.title(f'Vertical (Divergence: {fwhm_v*1e6:.1f} urad)')
plt.xlabel('Detection Angle (mrad)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()