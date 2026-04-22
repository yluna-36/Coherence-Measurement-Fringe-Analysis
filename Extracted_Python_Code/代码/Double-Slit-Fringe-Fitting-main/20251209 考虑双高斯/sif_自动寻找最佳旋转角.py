import os
import numpy as np
import sif_parser
import cv2
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
from scipy.optimize import curve_fit

# ==============================================================================
# 🎛️ 【扫描配置区域】
# ==============================================================================

# =================扫描与自动定位配置=================
ANGLE_STEP = 0.1          # 精细扫描的步长 (亚度数级逼近)
SCAN_RADIUS = 5.0         # 粗定位后，物理精扫的扩展半径 (比如 ±5°)

COMPARE_DEVIATION = 3.0   # 弹出的第二张对比图中要偏离的度数

INTEGRATION_WIDTH = 2     # 积分半宽

# 物理参数 (务必和前面的代码保持一致)
ENER = 0.0918             # 光子能量 [keV] (13.5nm)
FIXED_L = 1.046           # 探测器距离 [m] 
PIXEL_SIZE = 6.5e-6       # 像素大小 [m] 
DEFAULT_SLIT_WIDTH_A = 1.2e-6
DEFAULT_SLIT_DIST_D = 10e-6

# ==============================================================================
# 🛠️ 核心计算函数 (同前)
# ==============================================================================

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def rotate_image(image, angle):
    if abs(angle) < 0.01: return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)

def single_slit_interference_model(x_data, A, mu, B, x_off, d, a):
    lam = keV2m(ENER)
    x = x_data - x_off
    fringe = 1.0 + mu * np.cos((2 * np.pi * x * d) / (lam * FIXED_L))
    envelope = (np.sinc((x * a) / (lam * FIXED_L)))**2
    return A * fringe * envelope + B

def analyze_at_angle(img_data, angle):
    """在指定角度下提取曲线并拟合，仅返回所需核心指标"""
    rotated = rotate_image(img_data.astype(np.float32), angle)
    
    blurred = cv2.GaussianBlur(rotated, (5, 5), 0)
    _, _, _, maxLoc = cv2.minMaxLoc(blurred)
    cx, cy = maxLoc
    
    y_s, y_e = max(0, int(cy-INTEGRATION_WIDTH)), min(rotated.shape[0], int(cy+INTEGRATION_WIDTH+1))
    profile = np.mean(rotated[y_s:y_e, :], axis=0)
    norm_profile = profile / np.max(profile)
    
    center_idx = np.argmax(norm_profile)
    x_meters = (np.arange(len(norm_profile)) - center_idx) * PIXEL_SIZE
    
    s, e = max(0, center_idx-350), min(len(norm_profile), center_idx+350)
    x_fit = x_meters[s:e]
    y_fit = norm_profile[s:e]
    
    p0 = [0.8, 0.4, 0.05, 0.0, DEFAULT_SLIT_DIST_D, DEFAULT_SLIT_WIDTH_A]
    bounds = (
        [0, 0, 0, -1e-4, 1e-6, 0.1e-6],
        [np.inf, 1.0, np.inf, 1e-4, 100e-6, 50e-6]
    )
    
    try:
        popt, _ = curve_fit(single_slit_interference_model, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=10000)
        y_pred = single_slit_interference_model(x_fit, *popt)
        
        # 计算回归优度 R2
        ss_res = np.sum((y_fit - y_pred)**2)
        ss_tot = np.sum((y_fit - np.mean(y_fit))**2)
        r2 = 1 - (ss_res / ss_tot)
        
        return {
            'angle': angle,
            'mu': popt[1],
            'd_fit': popt[4],
            'x': x_fit * 1e3,
            'y': y_fit,
            'y_pred': y_pred,
            'r2': r2
        }
    except Exception as ex:
        return None

# ==============================================================================
# 🔍 阶段一：傅里叶频谱粗定位
# ==============================================================================
def coarse_locate_by_fft(img_data):
    """利用 2D-FFT 全局频谱特征，快速锁定干涉条纹的近似偏航角"""
    img = img_data.astype(np.float32)
    img = img - np.mean(img)
    
    h, w = img.shape
    win_y = np.hanning(h)
    win_x = np.hanning(w)
    window = np.outer(win_y, win_x)
    img_win = img * window
    
    f = np.fft.fft2(img_win)
    fshift = np.fft.fftshift(f)
    mag_spectrum = np.abs(fshift)
    
    # 屏蔽低频直流分量 (DC offset)
    cy, cx = h // 2, w // 2
    r_mask = 30
    y_grid, x_grid = np.ogrid[:h, :w]
    mask = (x_grid - cx)**2 + (y_grid - cy)**2 <= r_mask**2
    mag_spectrum[mask] = 0
    
    # 获取最高空间频率的坐标（条纹法向方向）
    peak_y, peak_x = np.unravel_index(np.argmax(mag_spectrum), mag_spectrum.shape)
    
    dy = peak_y - cy
    dx = peak_x - cx
    angle_deg = np.degrees(np.arctan2(dy, dx))
    
    if angle_deg < 0:
        angle_deg += 180
    return angle_deg

# ==============================================================================
# 🚀 阶段二：物理包络精扫主程序
# ==============================================================================

def run_auto_search():
    root = tk.Tk(); root.withdraw()
    file_path = filedialog.askopenfilename(title="选择一个 SIF 文件进行最佳旋转角自动搜索")
    root.destroy()
    if not file_path: return

    print(f"正在读取文件: {os.path.basename(file_path)}")
    data, info = sif_parser.np_open(file_path)
    if data.ndim == 3: data = np.squeeze(data)

    # 1. 执行傅里叶频谱粗定位
    fft_angle = coarse_locate_by_fft(data)
    print("=" * 50)
    print(f"🎯 【第一阶段：2D-FFT 频谱全局定向】")
    print(f"发现主空间频率！初步预估条纹偏航角约为: {fft_angle:.2f}°")
    
    # 2. 动态生成精扫区间
    auto_start = np.round(fft_angle - SCAN_RADIUS, 1)
    auto_end = np.round(fft_angle + SCAN_RADIUS, 1)
    
    angles = np.arange(auto_start, auto_end + ANGLE_STEP, ANGLE_STEP)
    results_mu = []
    results_d = []
    valid_angles = []

    print("-" * 50)
    print(f"🚀 【第二阶段：极细步长物理回归扫描】")
    print(f"自适应逼近域锁定：[{auto_start}°, {auto_end}°]")
    print(f"正在以 {ANGLE_STEP}° 的增量步长对物理相干包络进行遍历拟合...")
    print("=" * 50)
    
    for ang in angles:
        res = analyze_at_angle(data, ang)
        if res:
            valid_angles.append(ang)
            results_mu.append(res['mu'])
            results_d.append(res['d_fit'] * 1e6) # 转码微米方便直观观看
            print(f"尝试角度: {ang:5.1f}° | 算得可见度: {res['mu']:.4f} | 拟合极小缝距 d: {res['d_fit']*1e6:.2f} μm")
        else:
            print(f"尝试角度: {ang:5.1f}° | 拟合失败 ❌")

    if not valid_angles:
        print("❌ 所有角度均拟合失败，请检查数据。")
        return

    # 寻找绝对最优的极值点
    max_idx = np.argmax(results_mu)
    best_angle = valid_angles[max_idx]
    best_mu = results_mu[max_idx]
    
    max_d_idx = np.argmax(results_d)
    best_d_angle = valid_angles[max_d_idx]
    best_d = results_d[max_d_idx]
    
    print("-" * 40)
    print(f"【分析结论】")
    print(f"最优旋转角 (实现最大可见度): {best_angle}° (此时 μ = {best_mu:.4f})")
    print(f"最优方向角 (对应最大拟合缝距): {best_d_angle}° (此时 d = {best_d:.2f} μm)")
    print("-" * 40)

    # ==========================================
    # 绘图出可视化的抛物线证明报告
    # ==========================================
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, num="相干性参数关联分析")
    
    # 绘制曲线1：可见度
    ax1.plot(valid_angles, results_mu, 'r.-', lw=1.5, markersize=5)
    ax1.axvline(best_angle, color='gray', linestyle='--', alpha=0.7)
    ax1.set_ylabel('拟合可见度 μ', fontsize=12, fontweight='bold')
    ax1.set_title(f'旋转角度对相干性评估参数的影响\n({os.path.basename(file_path)})', fontsize=14)
    ax1.grid(True, alpha=0.4)
    # 标注极值点
    ax1.annotate(f'最优对齐角\n({best_angle:.1f}°, μ={best_mu:.4f})', 
                 xy=(best_angle, best_mu), 
                 xytext=(best_angle + 1, best_mu * 0.95),
                 arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5), 
                 fontsize=11, bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    # 绘制曲线2：缝距 d
    ax2.plot(valid_angles, results_d, 'b.-', lw=1.5, markersize=5)
    ax2.axvline(best_d_angle, color='gray', linestyle='--', alpha=0.7)
    ax2.set_ylabel('理论拟合缝距 d (μm)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('旋转角度 (°)', fontsize=13)
    ax2.grid(True, alpha=0.4)
    # 标注极值点
    ax2.annotate(f'极限周期对应角\n({best_d_angle:.1f}°, d={best_d:.2f}μm)', 
                 xy=(best_d_angle, best_d), 
                 xytext=(best_d_angle - 3, best_d * 0.999),
                 arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5), 
                 fontsize=11, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    
    plt.tight_layout()
    save_dir = os.path.dirname(file_path)
    save_name1 = os.path.splitext(os.path.basename(file_path))[0] + "_1抛物线对齐寻找图.png"
    save_path1 = os.path.join(save_dir, save_name1)
    plt.savefig(save_path1, dpi=200)

    # ==========================================
    # 绘制图2：最优情况与偏离3度情况下的强对比
    # ==========================================
    res_opt = analyze_at_angle(data, best_angle)
    res_dev = analyze_at_angle(data, best_angle + COMPARE_DEVIATION)
    
    if res_opt and res_dev:
        fig2 = plt.figure(figsize=(15, 7), num="干涉条纹拟合曲线对比")
        
        # 左图：最优角度
        ax3 = plt.subplot(1, 2, 1)
        ax3.plot(res_opt['x'], res_opt['y'], 'k.', ms=2, alpha=0.3, label='实验数据')
        ax3.plot(res_opt['x'], res_opt['y_pred'], 'r-', lw=1.5, label='拟合曲线')
        ax3.set_title(f"最优旋转视角 ({best_angle:.1f}°)", fontsize=14) 
        ax3.set_xlabel("位置 (mm)"); ax3.set_ylabel("归一化强度")
        info_opt = (f"可见度 μ: {res_opt['mu']:.4f}\n"
                    f"拟合优度 $R^2$: {res_opt['r2']:.4f}\n"
                    f"拟合缝距 d: {res_opt['d_fit']*1e6:.2f} μm")
        ax3.text(0.05, 0.95, info_opt, transform=ax3.transAxes, va='top', 
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), fontsize=11)
        ax3.legend(loc='upper right')

        # 右图：偏离角度
        ax4 = plt.subplot(1, 2, 2)
        ax4.plot(res_dev['x'], res_dev['y'], 'k.', ms=2, alpha=0.3, label='实验数据')
        ax4.plot(res_dev['x'], res_dev['y_pred'], 'b-', lw=1.5, label='拟合曲线')
        ax4.set_title(f"旋转偏离 {COMPARE_DEVIATION}° ({best_angle + COMPARE_DEVIATION:.1f}°)", fontsize=14) 
        ax4.set_xlabel("位置 (mm)")
        
        mu_drop = (res_opt['mu'] - res_dev['mu']) / res_opt['mu'] * 100
        info_dev = (f"可见度 μ: {res_dev['mu']:.4f}\n"
                    f"拟合优度 $R^2$: {res_dev['r2']:.4f}\n"
                    f"拟合缝距 d: {res_dev['d_fit']*1e6:.2f} μm\n\n"
                    f"参数相对变化:\n"
                    f"可见度下降比: {mu_drop:.2f}%")
        ax4.text(0.05, 0.95, info_dev, transform=ax4.transAxes, va='top', 
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), fontsize=11)
        ax4.legend(loc='upper right')

        plt.suptitle(f"旋转失调误差对干涉条纹对比度的影响分析", fontsize=15, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        save_name2 = os.path.splitext(os.path.basename(file_path))[0] + "_2最优与偏离对比图.png"
        save_path2 = os.path.join(save_dir, save_name2)
        plt.savefig(save_path2, dpi=200)

    print(f"✅ 扫描和绘图完成！2套报告图表均已保存至所在目录。")
    # 一次性将两个图表展示出来 (如果你的 IDE 支持的话，会弹出两个窗口)
    plt.show()

if __name__ == "__main__":
    run_auto_search()
