import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, argrelextrema
from scipy.optimize import curve_fit
import tkinter as tk
from tkinter import filedialog
import os

# ==============================================================================
# 0. 【配置】中文与字体设置
# ==============================================================================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

# ==============================================================================
# 1. 物理参数设置
# ==============================================================================
ener = 0.0918       # [keV]
a = 1.1e-6          # 单缝宽度 [m]
d = 15e-6           # 双缝间距 [m]
detec_pixel_size = 6.5e-6  # 像素尺寸 [m]

print(f"{'='*50}")
print(f"  批量动态周期拟合工具 (修复符号显示)")
print(f"  d: {d*1e6} um, a: {a*1e6} um, E: {ener} keV")
print(f"{'='*50}")

# ==============================================================================
# 工具函数
# ==============================================================================
def select_files_gui():
    """弹出窗口选择多个 CSV 文件"""
    root = tk.Tk()
    root.withdraw()
    print("⏳ 请选择 CSV 文件 (支持按住 Ctrl 多选)...")
    file_paths = filedialog.askopenfilenames(
        title="请选择 CSV 文件 (可多选)", 
        filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
    )
    root.destroy()
    return file_paths

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def gaussian_model_dynamic_L(x_data, A, mu, B, x_offset_m, L_fit):
    """拟合模型"""
    lam = keV2m(ener)
    x_shifted = x_data - x_offset_m
    # 干涉项
    cos_term = np.cos((2 * np.pi * x_shifted * d) / (lam * L_fit))
    fringe_term = 1.0 + mu * cos_term
    # 衍射包络
    sinc_val = np.sinc((x_shifted * a) / (lam * L_fit)) 
    envelope_term = sinc_val**2
    return A * fringe_term * envelope_term + B

def calculate_r_squared(y_true, y_pred):
    """计算 R^2"""
    residuals = y_true - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1 - (ss_res / ss_tot)
    return r2

# ==============================================================================
# 单个文件处理逻辑
# ==============================================================================
def process_single_file(file_path, output_folder):
    filename = os.path.basename(file_path)
    name_no_ext = os.path.splitext(filename)[0]
    
    try:
        # 1. 读取数据
        img_data = pd.read_csv(file_path)
        
        # 兼容列名
        if 'Gray_Value' in img_data.columns: counts = np.array(img_data['Gray_Value'])
        elif 'Intensity' in img_data.columns: counts = np.array(img_data['Intensity'])
        else: counts = np.array(img_data.iloc[:, -1]) 

        pixels = np.arange(len(counts))
        norm_intensity = counts / np.max(counts)

        # 2. 找中心
        window_len = int(len(norm_intensity) * 0.05)
        if window_len % 2 == 0: window_len += 1
        smoothed = savgol_filter(norm_intensity, max(5, window_len), polyorder=2)
        central_idx = int(np.argmax(smoothed))

        # 3. 粗略估算 L
        maxs = argrelextrema(smoothed, np.greater, order=10)[0]
        lam = keV2m(ener)
        if len(maxs) >= 2:
            diffs = np.diff(maxs)
            px_period = np.median(diffs)
            L_rough = (px_period * detec_pixel_size * d) / lam
        else:
            L_rough = 1.0 
            
        # 4. 准备拟合数据
        x = (pixels - central_idx) * detec_pixel_size
        period_px_est = (lam * L_rough / d) / detec_pixel_size
        window_half = int(period_px_est * 12) 
        s = max(0, central_idx - window_half)
        e = min(len(norm_intensity), central_idx + window_half)
        
        x_fit = x[s:e]
        y_fit = norm_intensity[s:e]

        # 5. 执行拟合
        p0 = [np.max(y_fit)/2, 0.5, 0, 0, L_rough]
        bounds = (
            [0,       0,   0,   -1e-3, L_rough*0.8], 
            [np.inf, 1.0, np.inf, 1e-3, L_rough*1.2]
        )
        
        popt, pcov = curve_fit(gaussian_model_dynamic_L, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=10000)
        A_fit, V_fit, B_fit, x_off_fit, L_final = popt
        
        # 计算 R^2
        y_fit_pred = gaussian_model_dynamic_L(x_fit, *popt)
        r_squared = calculate_r_squared(y_fit, y_fit_pred)

        # 计算相干长度 Lc
        Lc_m = np.sqrt(-d**2 / (2 * np.log(V_fit))) if 0 < V_fit < 1 else 0

        # ==========================================================
        # 6. 绘图与保存
        # ==========================================================
        plt.figure(figsize=(10, 6))
        
        plt.plot(x*1e3, norm_intensity, 'k.', markersize=2, alpha=0.2, label='原始数据 (Data)')
        
        y_calc_full = gaussian_model_dynamic_L(x, *popt)
        plt.plot(x*1e3, y_calc_full, 'r-', linewidth=1.5, label='拟合曲线 (Fit)')

        # --- 【关键修改点】 使用 LaTeX 语法 $R^2$ 解决方框问题 ---
        result_text = (
            f"文件: {filename}\n"
            f"----------------------\n"
            f"可见度 (μ)  = {V_fit:.4f}\n"
            f"拟合优度 $R^2$ = {r_squared:.4f}\n" 
            f"反推 L      = {L_final:.4f} m\n"
            f"相干长度 Lc = {Lc_m*1e6:.2f} μm"
        )
        # 注意上面这行：$R^2$ 会告诉程序用数学公式画，不再依赖中文字库
        
        box_color = 'wheat' if r_squared > 0.8 else 'lightpink'

        plt.text(0.02, 0.95, result_text, transform=plt.gca().transAxes,
                 fontsize=11, verticalalignment='top', fontname='SimHei',
                 bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.6))

        plt.title(f"干涉条纹拟合分析: {name_no_ext}", fontsize=13)
        plt.xlabel("位置 Position (mm)")
        plt.ylabel("归一化光强 Normalized Intensity")
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        
        save_path = os.path.join(output_folder, f"{name_no_ext}_RESULT.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        
        print(f"✅ [成功] {filename} -> μ={V_fit:.3f}, R^2={r_squared:.4f}")
        return True

    except Exception as e:
        print(f"❌ [失败] {filename}: {e}")
        return False

# ==============================================================================
# 主程序入口
# ==============================================================================
if __name__ == "__main__":
    files = select_files_gui()
    
    if not files:
        print("⚠️ 未选择文件。")
    else:
        first_file_dir = os.path.dirname(files[0])
        output_dir = os.path.join(first_file_dir, "fitting_results")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        print(f"📂 结果保存至: {output_dir}")
        print(f"🚀 开始处理 {len(files)} 个文件...\n")
        
        success_count = 0
        for f in files:
            if process_single_file(f, output_dir):
                success_count += 1
                
        print(f"\n🎉 完毕! 成功: {success_count} / {len(files)}")