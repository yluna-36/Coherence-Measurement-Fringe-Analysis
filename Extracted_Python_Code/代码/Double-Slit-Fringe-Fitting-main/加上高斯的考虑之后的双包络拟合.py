import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema, savgol_filter
from scipy.optimize import curve_fit
import os

# ==============================================================================
# 1. 基础参数与数据读取 (保持原汁原味)
# ==============================================================================

# 构造 CSV 路径
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_file_path = os.path.join(script_dir, 'roll-rock 5um_profile.csv')

if not os.path.exists(csv_file_path):
    print(f"错误：找不到文件 {csv_file_path}")
    print("请先运行 tif_to_csv_converter.py 生成 roll-rock 5um_profile.csv")
    raise SystemExit(1)

# 读取数据
img_data = pd.read_csv(csv_file_path)
pixels = np.array(img_data['Distance_(_)'])
counts = np.array(img_data['Gray_Value'])

# 归一化与中心化
norm_intensity = counts / np.linalg.norm(counts)
central_idx = int(np.argmax(norm_intensity))  # 以观测最大值为中心

# 物理常数
def keV2m(keV):
    """Converts Photon Energy [keV] to wavelength [m]."""
    wl = 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998
    return wl

ener = 0.0918  # keV
lam = keV2m(ener)
a = 1.1e-6     # 单缝宽度 (1.1 um) - 【已知物理量，固定】
d = 5e-6       # 双缝间距 (5 um)
detec_pixel_size = 6.5e-6  # 像素尺寸

# 初始 L 猜测
L = 1.0 

print(f"--- 实验参数 ---")
print(f"波长 lambda: {lam*1e10:.4f} Angstrom")
print(f"缝宽 a: {a*1e6:.2f} um")
print(f"缝距 d: {d*1e6:.2f} um")

# ==============================================================================
# 2. L 距离自动标定 (保留原程序的智能逻辑)
# ==============================================================================

def _estimate_peripheral_period_px(series, smooth=True, order=6, exclude_margin_px=250):
    """通过周边稳定条纹估算周期 (避免中心过曝或异常的影响)"""
    if smooth:
        window_length = max(11, (len(series) // 50) * 2 + 1)
        sm = savgol_filter(series, window_length, polyorder=3)
    else:
        sm = series
    
    c = int(np.argmax(sm))
    mins_all = np.sort(argrelextrema(sm, np.less, order=order)[0])
    
    # 仅使用中心一定范围外的极小值
    left = mins_all[mins_all < c - exclude_margin_px]
    right = mins_all[mins_all > c + exclude_margin_px]
    
    candidates = []
    if left.size >= 2: candidates.append(np.median(np.diff(left)))
    if right.size >= 2: candidates.append(np.median(np.diff(right)))
        
    if len(candidates) == 0: return None
    return float(np.mean(candidates))

# 执行 L 标定
_px_period = _estimate_peripheral_period_px(norm_intensity, exclude_margin_px=250)

if _px_period and _px_period > 0:
    observed_period_m = _px_period * detec_pixel_size
    L_calibrated = observed_period_m * d / lam
    print(f"\n--- L 标定结果 ---")
    print(f"检测到条纹周期: {_px_period:.2f} px")
    print(f"标定后的 L: {L_calibrated:.4f} m")
    L = float(L_calibrated)
else:
    print("\n[警告] 无法自动标定 L，使用默认值 1.0m")

# 生成物理坐标轴 x (以中心峰为 0)
x = (np.arange(len(pixels)) - central_idx) * detec_pixel_size

# ==============================================================================
# 3. 核心拟合：双重包络模型 (Gaussian Beam * Single Slit)
# ==============================================================================

def combined_physical_model(x_data, A, mu, w_beam, B, x_off):
    """
    物理模型：
    I = A * [高斯光束轮廓] * [单缝衍射因子] * [双缝干涉因子] + B
    
    参数:
    A: 振幅因子
    mu: 条纹可见度 (Visibility)
    w_beam: 入射高斯光束的束腰半径 (1/e^2 处) - 【关键新增参数】
    B: 背景底噪
    x_off: 中心微小偏移修正
    """
    # 坐标修正
    x_shift = x_data - x_off
    
    # 1. 入射光束包络 (Gaussian Beam Profile)
    # 描述光束本身的能量集中情况
    beam_envelope = np.exp(-2 * (x_shift**2) / (w_beam**2))
    
    # 2. 单缝衍射包络 (Single Slit Diffraction)
    # 描述缝宽 a 对光的限制 (Sinc函数)
    # 注意：a 是外部全局变量，固定为 1.1e-6，不作为拟合参数
    beta = (np.pi * a * x_shift) / (lam * L)
    diffraction_envelope = (np.sinc(beta / np.pi))**2
    
    # 3. 双缝干涉条纹 (Interference Fringes)
    delta = (2 * np.pi * d * x_shift) / (lam * L)
    interference_term = 1.0 + mu * np.cos(delta)
    
    return A * beam_envelope * diffraction_envelope * interference_term + B

print(f"\n--- 开始执行双重包络拟合 (不剔除中心数据) ---")

# 准备拟合数据 (选取中心附近的一段，或者全段)
# 这里我们取中心左右各 800 像素，保证包含主要特征
fit_window = 800
s_idx = max(0, central_idx - fit_window)
e_idx = min(len(norm_intensity), central_idx + fit_window)

x_fit = x[s_idx:e_idx]
y_fit = norm_intensity[s_idx:e_idx]

# 初始猜测 [A, mu, w_beam, B, x_off]
# w_beam 猜 2mm (2e-3)
p0 = [np.max(y_fit)/2, 0.7, 2e-3, 0.0, 0.0]

# 边界限制
# w_beam 必须大于 0
bounds = (
    [0,    0,   1e-5, 0,   -1e-3], # min
    [np.inf, 1.0, 10e-3, np.inf, 1e-3]  # max
)

try:
    popt, pcov = curve_fit(combined_physical_model, x_fit, y_fit, p0=p0, bounds=bounds)
    A_fit, mu_fit, w_beam_fit, B_fit, x_off_fit = popt
    
    # 计算相干长度 Lc
    if 0 < mu_fit < 1:
        Lc_val = np.sqrt(-d**2 / (2 * np.log(mu_fit)))
    else:
        Lc_val = 0

    print(f"拟合成功!")
    print(f"  > 入射光束宽度 (w_beam): {w_beam_fit*1e3:.3f} mm (这是之前缺失的关键!)")
    print(f"  > 条纹可见度 (mu):       {mu_fit:.4f}")
    print(f"  > 相干长度 (Lc):         {Lc_val*1e6:.3f} um")
    print(f"  > 中心偏移:              {x_off_fit*1e6:.2f} um")

    # ==============================================================================
    # 4. 绘图：全家福展示
    # ==============================================================================
    
    # 生成全域的拟合曲线
    y_model_total = combined_physical_model(x, *popt)
    
    # 生成【分解包络】用于展示
    # 1. 仅高斯光束 (假设没有缝，光直接打在屏幕上的轮廓)
    y_beam_only = A_fit * np.exp(-2 * ((x - x_off_fit)**2) / (w_beam_fit**2)) + B_fit
    
    # 2. 仅单缝衍射 (假设光束无限宽，纯粹由缝a决定的轮廓)
    # 为了在图上能看清，我们让它乘上 A_fit 的峰值，实际上它在边缘应该比起伏的数据更平缓
    beta_full = (np.pi * a * (x - x_off_fit)) / (lam * L)
    y_diffraction_only = A_fit * (np.sinc(beta_full / np.pi))**2 + B_fit
    
    # 3. 组合包络 (高斯 * 单缝，这是干涉条纹的“天花板”)
    y_envelope_limit = A_fit * np.exp(-2 * ((x - x_off_fit)**2) / (w_beam_fit**2)) * (np.sinc(beta_full / np.pi))**2 * (1 + mu_fit) + B_fit

    plt.figure(figsize=(12, 7))
    
    # 原始数据
    plt.plot(pixels, norm_intensity, color='red', alpha=0.5, label='Observed Data (Raw)')
    
    # 完整拟合
    plt.plot(pixels, y_model_total, color='black', linewidth=1.5, label=f'Full Physical Fit (R2=...)')
    
    # 分解成分展示
    plt.plot(pixels, y_beam_only, '--', color='green', linewidth=2, alpha=0.8, 
             label=f'Input Beam Profile (Gaussian, w={w_beam_fit*1e3:.2f}mm)')
    
    plt.plot(pixels, y_diffraction_only, '--', color='blue', linewidth=1.5, alpha=0.6,
             label=f'Single Slit Envelope (Sinc, a={a*1e6:.1f}um)')

    plt.title(f"Double Envelope Fitting: Slit ({a*1e6}um) x Beam ({w_beam_fit*1e3:.2f}mm)\nVis={mu_fit:.3f}, Lc={Lc_val*1e6:.2f}um")
    plt.xlabel("Pixel")
    plt.ylabel("Intensity")
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    # 标注光束宽度
    plt.axvspan(pixels[central_idx] - w_beam_fit/detec_pixel_size/2, 
                pixels[central_idx] + w_beam_fit/detec_pixel_size/2, 
                color='green', alpha=0.05, label='Beam Width Area')

    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"拟合失败: {e}")
    import traceback
    traceback.print_exc()