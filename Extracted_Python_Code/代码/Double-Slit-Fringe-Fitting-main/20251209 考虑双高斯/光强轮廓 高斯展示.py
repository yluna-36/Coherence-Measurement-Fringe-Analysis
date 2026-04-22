import os
import re
import numpy as np
import pandas as pd
import sif_parser
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import tkinter as tk
from tkinter import filedialog
from scipy.optimize import curve_fit
from matplotlib.ticker import MultipleLocator # 🚨 导入刻度控制模块

# ==============================================================================
# 🎛️ 【基本配置区域】
# ==============================================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False   

def gaussian_1d(x, A, mu, sigma, B):
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2) + B

def calc_fwhm(sigma):
    return 2.3548 * abs(sigma)

def parse_coords_from_filename(filename):
    name_only = os.path.splitext(filename)[0]
    matches = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", name_only)
    if len(matches) >= 2:
        # 🚨 修正：你的命名规则是 Y 在前，X 在后
        y_val = float(matches[-2])  # 倒数第二个现在是 Y
        x_val = float(matches[-1])  # 倒数第一个现在是 X
        return x_val, y_val
    return None, None

# ==============================================================================
# 🚀 核心处理流程
# ==============================================================================
def process_pinhole_scans():
    print(f"{'='*60}")
    print(f"🌟 同步辐射光束 3D 轮廓重建 (修正坐标反转与比例尺)")
    print(f"{'='*60}\n")

    root = tk.Tk(); root.withdraw()
    file_paths = filedialog.askopenfilenames(title="请框选所有的扫描 SIF 文件 (包含小孔字样)", filetypes=[("Andor SIF", "*.sif")])
    root.destroy()

    if not file_paths: return
    data_records = []
    
    print("正在提取并积分光斑能量...")
    for file in file_paths:
        filename = os.path.basename(file)
        if "小孔" not in filename: continue
            
        x, y = parse_coords_from_filename(filename)
        if x is None or y is None: continue
            
        try:
            img_data, _ = sif_parser.np_open(file)
            if img_data.ndim == 3 and img_data.shape[0] == 1: 
                img_data = np.squeeze(img_data, axis=0)
            
            img_float = img_data.astype(float)
            bg_level = np.percentile(img_float, 10)
            clean_img = img_float - bg_level
            clean_img[clean_img < 0] = 0  
            total_intensity = np.sum(clean_img)
            
            data_records.append({'Filename': filename, 'X': x, 'Y': y, 'Intensity': total_intensity})
        except Exception as e:
            print(f"  ❌ 读取 {filename} 失败: {e}")

    df = pd.DataFrame(data_records)
    if df.empty: return

    # 分离 X 和 Y 扫描数据
    common_y = df['Y'].mode()[0]
    df_x_scan = df[df['Y'] == common_y].sort_values(by='X')
    common_x = df['X'].mode()[0]
    df_y_scan = df[df['X'] == common_x].sort_values(by='Y')

    # ==============================================================================
    # 📊 拟合与 3D 绘图
    # ==============================================================================
    fig = plt.figure(figsize=(18, 6))
    fig.suptitle("EUV 光束空间轮廓与 3D 山峰重建", fontsize=18, fontweight='bold')
    
    ax1 = fig.add_subplot(131)
    ax2 = fig.add_subplot(132)
    ax3 = fig.add_subplot(133, projection='3d')

    def fit_and_plot_1d(ax, df_subset, axis_name, color_theme):
        coords = df_subset[axis_name].values
        intensities = df_subset['Intensity'].values
        max_i = np.max(intensities)
        y_norm = intensities / max_i if max_i > 0 else intensities
        
        p0 = [1.0, coords[np.argmax(y_norm)], np.std(coords), 0.0]
        try:
            popt, _ = curve_fit(gaussian_1d, coords, y_norm, p0=p0, maxfev=10000)
            fwhm = calc_fwhm(popt[2])
            
            ax.plot(coords, y_norm, 'ko', label='实测数据')
            x_smooth = np.linspace(min(coords), max(coords), 200)
            ax.plot(x_smooth, gaussian_1d(x_smooth, *popt), color=color_theme, lw=2, label='高斯拟合')
            ax.axvline(popt[1], color=color_theme, linestyle='--', alpha=0.5)
            
            ax.set_title(f"{axis_name} 轴截面 (FWHM={fwhm:.3f}mm)", fontsize=14)
            ax.legend()
            return popt, (min(coords), max(coords))
        except:
            return None, None

    print("\n🔬 开始二维拟合与 3D 重建...")
    popt_x, range_x = fit_and_plot_1d(ax1, df_x_scan, 'X', 'red')
    popt_y, range_y = fit_and_plot_1d(ax2, df_y_scan, 'Y', 'blue')

    # 🏔️ 3D 山峰重建核心逻辑
    if popt_x is not None and popt_y is not None:
        A_x, mu_x, sigma_x, B_x = popt_x
        A_y, mu_y, sigma_y, B_y = popt_y
        
        x_grid = np.linspace(range_x[0], range_x[1], 100)
        y_grid = np.linspace(range_y[0], range_y[1], 100)
        X_mesh, Y_mesh = np.meshgrid(x_grid, y_grid)
        
        A_avg = (A_x + A_y) / 2.0
        Z_mesh = A_avg * np.exp(-0.5 * ((X_mesh - mu_x) / sigma_x)**2) * \
                         np.exp(-0.5 * ((Y_mesh - mu_y) / sigma_y)**2)
        
        surf = ax3.plot_surface(X_mesh, Y_mesh, Z_mesh, cmap='jet', edgecolor='none', alpha=0.9)
        ax3.contourf(X_mesh, Y_mesh, Z_mesh, zdir='z', offset=-0.1, cmap='jet', alpha=0.5)
        ax3.scatter(mu_x, mu_y, A_avg, color='white', s=50, edgecolor='black', label=f'光束中心 ({mu_x:.2f}, {mu_y:.2f})')
        
        ax3.set_xlabel('X 坐标 (mm)', labelpad=10)
        ax3.set_ylabel('Y 坐标 (mm)', labelpad=10)
        ax3.set_zlabel('相对光强', labelpad=10)
        ax3.set_zlim(-0.1, 1.1)
        ax3.set_title("重建 2D 高斯光束山峰", fontsize=15)
        ax3.legend()

        # 🚨 强制 X 轴和 Y 轴的物理比例尺绝对 1:1 🚨
        x_min, x_max = range_x
        y_min, y_max = range_y
        x_mid = (x_max + x_min) / 2.0
        y_mid = (y_max + y_min) / 2.0
        
        # 找到 X 和 Y 扫描中的最大跨度
        max_span = max(x_max - x_min, y_max - y_min)
        
        # 强行让 X 轴和 Y 轴显示相同的坐标范围长度
        ax3.set_xlim(x_mid - max_span / 2, x_mid + max_span / 2)
        ax3.set_ylim(y_mid - max_span / 2, y_mid + max_span / 2)
        
        # 强制 3D 图框的长宽比为 1:1，高度压到 0.6
        try:
            ax3.set_box_aspect((1, 1, 0.6))
        except AttributeError:
            pass # 兼容旧版 matplotlib
            
        # 强制 X 和 Y 的网格线每隔 0.5 mm 画一格
        ax3.xaxis.set_major_locator(MultipleLocator(0.5))
        ax3.yaxis.set_major_locator(MultipleLocator(0.5))

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    output_dir = os.path.dirname(file_paths[0])
    save_path = os.path.join(output_dir, "Beam_Profile_3D_Report.png")
    plt.savefig(save_path, dpi=200)
    print(f"✅ 3D报告已保存至: {save_path}")
    plt.show()

if __name__ == "__main__":
    process_pinhole_scans()