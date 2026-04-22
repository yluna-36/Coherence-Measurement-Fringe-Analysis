import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve, find_peaks

# ================= 1. 真实实验参数 =================
wavelength = 13.5e-9  # 13.5 nm
a = 1.2e-6            # 狭缝宽度 1.2 um 
L_slit = 400e-6       # 狭缝长度 400 um
z = 1.05              # 探测器距离 1.05 m
d = 10e-6             # [关键] 双缝间距：请填入真实值！

# SHADOW 发散角 FWHM (rad)
# div_x = 177.8e-6      # 水平发散角 
# div_y = 341.4e-6      # 竖直发散角 
div_x = 395.1e-6        # 水平发散角 (新的)
div_y = 753.8e-6        # 竖直发散角 (新的)
# ================= 2. 构建物理坐标系 (mm) =================
fov_mm = 10
resolution = 1500

x_range = np.linspace(-fov_mm, fov_mm, resolution)
y_range = np.linspace(-fov_mm, fov_mm, resolution)
X_mm, Y_mm = np.meshgrid(x_range, y_range)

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
    sigma_x = (fwhm_x / 2.355) / (tx[0, 1] - tx[0, 0])
    sigma_y = (fwhm_y / 2.355) / (ty[1, 0] - ty[0, 0])
    
    kernel_size = int(max(sigma_x, sigma_y) * 4) 
    kx = np.arange(-kernel_size, kernel_size+1)
    ky = np.arange(-kernel_size, kernel_size+1)
    KX, KY = np.meshgrid(kx, ky)
    
    kernel = np.exp(-(KX**2 / (2*sigma_x**2) + KY**2 / (2*sigma_y**2)))
    if np.sum(kernel) == 0: return ideal_img 
    kernel /= np.sum(kernel)
    
    return fftconvolve(ideal_img, kernel, mode='same')

I_real_h = apply_divergence(I_ideal_h, div_x, div_y, TX, TY)
I_real_v = apply_divergence(I_ideal_v, div_x, div_y, TX, TY)

# ================= 5. 提取 1D 中心截线 =================
mid_idx = resolution // 2

profile_h = I_real_h[mid_idx, :]
profile_h = profile_h / np.max(profile_h)

profile_v = I_real_v[:, mid_idx]
profile_v = profile_v / np.max(profile_v)

# ================= 6. 核心：自动寻峰与可见度计算 =================
def calculate_visibility(profile):
    # I_max 显然是中心主极大的最高点
    I_max = np.max(profile)
    
    # 寻找所有的波谷 (通过寻找负分布的波峰来实现)
    troughs, _ = find_peaks(-profile)
    
    if len(troughs) == 0:
        return 0.0 # 如果发散角大到连波谷都没了（全糊了），可见度为 0
        
    # 找到距离中心点 (resolution // 2) 最近的那个波谷，作为 I_min
    center_idx = len(profile) // 2
    closest_trough_idx = min(troughs, key=lambda x: abs(x - center_idx))
    I_min = profile[closest_trough_idx]
    
    # 计算可见度
    visibility = (I_max - I_min) / (I_max + I_min)
    return visibility, I_max, I_min

# 计算并打印结果
V_h, h_max, h_min = calculate_visibility(profile_h)
V_v, v_max, v_min = calculate_visibility(profile_v)

print("-" * 50)
print(f"【水平测量】(发散角 {div_x*1e6:.1f} urad)")
print(f"  I_max: {h_max:.4f}, I_min: {h_min:.4f}  => 理论对比度 V = {V_h:.4f}")
print(f"【竖直测量】(发散角 {div_y*1e6:.1f} urad)")
print(f"  I_max: {v_max:.4f}, I_min: {v_min:.4f}  => 理论对比度 V = {V_v:.4f}")
print("-" * 50)

# ================= 7. 画图展示 (2x2 组合图) =================
fig, axs = plt.subplots(2, 2, figsize=(14, 10), gridspec_kw={'height_ratios': [1, 1]})
extent_mm = [-fov_mm, fov_mm, -fov_mm, fov_mm]

# --- 第一排：2D 图像 ---
axs[0, 0].imshow(I_real_h, cmap='gray', extent=extent_mm, aspect='auto', vmax=np.max(I_real_h)*0.8)
axs[0, 0].set_title(f"Horizontal 2D\n(Div_X: {div_x*1e6:.1f} urad)")
axs[0, 0].set_ylabel("CCD Y Position (mm)")

axs[0, 1].imshow(I_real_v, cmap='gray', extent=extent_mm, aspect='auto', vmax=np.max(I_real_v)*0.8)
axs[0, 1].set_title(f"Vertical 2D\n(Div_Y: {div_y*1e6:.1f} urad)")

# --- 第二排：1D 截面曲线 ---
axs[1, 0].plot(x_range, profile_h, 'b-', label='Simulated Intensity')
# 画出 I_max 和 I_min 的辅助线
axs[1, 0].axhline(h_max, color='green', linestyle='--', alpha=0.5, label='I_max')
axs[1, 0].axhline(h_min, color='red', linestyle='--', alpha=0.5, label='I_min')
axs[1, 0].set_title(f"Horizontal 1D Profile\nVisibility (V) = {V_h:.3f}")
axs[1, 0].set_xlabel("CCD X Position (mm)")
axs[1, 0].set_ylabel("Normalized Intensity")
axs[1, 0].grid(True, alpha=0.3)
axs[1, 0].legend()

axs[1, 1].plot(y_range, profile_v, 'r-', label='Simulated Intensity')
# 画出 I_max 和 I_min 的辅助线
axs[1, 1].axhline(v_max, color='green', linestyle='--', alpha=0.5, label='I_max')
axs[1, 1].axhline(v_min, color='red', linestyle='--', alpha=0.5, label='I_min')
axs[1, 1].set_title(f"Vertical 1D Profile\nVisibility (V) = {V_v:.3f}")
axs[1, 1].set_xlabel("CCD Y Position (mm)")
axs[1, 1].grid(True, alpha=0.3)
axs[1, 1].legend()

plt.tight_layout()
plt.show()