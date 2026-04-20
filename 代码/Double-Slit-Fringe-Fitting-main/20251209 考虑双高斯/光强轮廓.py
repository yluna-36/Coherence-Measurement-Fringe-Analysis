import os
import re
import numpy as np
import pandas as pd
import sif_parser
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
from scipy.optimize import curve_fit

# ==============================================================================
# 🎛️ 【基本配置区域】
# ==============================================================================
# 绘图字体设置 (解决中文显示乱码问题)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False   

# 拟合高斯函数模型
def gaussian_1d(x, A, mu, sigma, B):
    """
    一维高斯模型:
    A: 峰值强度
    mu: 中心坐标
    sigma: 标准差 (控制宽度)
    B: 背景常数
    """
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2) + B

# 计算半高全宽 FWHM
def calc_fwhm(sigma):
    return 2.3548 * abs(sigma)

# 从文件名智能提取 X 和 Y 坐标
def parse_coords_from_filename(filename):
    """
    利用正则表达式提取文件名中的数字。
    例如 "1 16.8 -10.5 小孔.sif" -> 返回 X=16.8, Y=-10.5
    """
    name_only = os.path.splitext(filename)[0]
    # 提取所有带有或不带小数点的数字 (支持负数)
    matches = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", name_only)
    if len(matches) >= 2:
        x_val = float(matches[-2])  # 永远取倒数第二个数字作为 X
        y_val = float(matches[-1])  # 永远取倒数第一个数字作为 Y
        return x_val, y_val
    else:
        return None, None

# ==============================================================================
# 🚀 核心处理流程
# ==============================================================================
def process_pinhole_scans():
    print(f"{'='*60}")
    print(f"🌟 同步辐射小孔扫描光束轮廓 (Beam Profiling) 自动分析")
    print(f"{'='*60}\n")

    # 1. 弹窗选择文件
    root = tk.Tk(); root.withdraw()
    file_paths = filedialog.askopenfilenames(title="请框选所有的扫描 SIF 文件 (支持全选)", filetypes=[("Andor SIF", "*.sif")])
    root.destroy()

    if not file_paths:
        print("未选择文件，程序退出。")
        return

    data_records = []
    
    # 2. 批量读取、过滤与光强积分
    print("正在提取并积分光斑能量...")
    for file in file_paths:
        filename = os.path.basename(file)
        
        # 🛡️ 核心过滤逻辑：只处理名字里带“小孔”的文件
        if "小孔" not in filename:
            print(f"  ⏭️ 跳过非小孔文件: {filename}")
            continue
            
        x, y = parse_coords_from_filename(filename)
        
        if x is None or y is None:
            print(f"  ⚠️ 警告: 无法从 {filename} 提取坐标，跳过。")
            continue
            
        try:
            # 读取 SIF 数据
            img_data, info = sif_parser.np_open(file)
            if img_data.ndim == 3 and img_data.shape[0] == 1: 
                img_data = np.squeeze(img_data, axis=0)
            
            img_float = img_data.astype(float)
            
            # 智能底噪扣除: 假设最暗的 10% 像素代表背景暗场
            bg_level = np.percentile(img_float, 10)
            clean_img = img_float - bg_level
            clean_img[clean_img < 0] = 0  # 负数归零，防止负噪声干扰积分
            
            # 对整个画面进行 2D 积分，得到该坐标下的总光通量
            total_intensity = np.sum(clean_img)
            
            data_records.append({'Filename': filename, 'X': x, 'Y': y, 'Intensity': total_intensity})
            print(f"  ✅ 解析成功: X={x}, Y={y} | 积分光强={total_intensity:.1f}")
            
        except Exception as e:
            print(f"  ❌ 读取 {filename} 失败: {e}")

    # 3. 数据整理入 Pandas DataFrame
    df = pd.DataFrame(data_records)
    if df.empty:
        print("没有找到有效的'小孔'数据，请检查文件名！")
        return

    # 自动识别水平扫描和竖直扫描
    # 逻辑: 找到出现次数最多的 Y 坐标，说明这组数据是在该 Y 高度下做的 X 扫描
    common_y = df['Y'].mode()[0]
    df_x_scan = df[df['Y'] == common_y].sort_values(by='X')
    
    # 同理找到出现次数最多的 X 坐标，说明是在该 X 下做的 Y 扫描
    common_x = df['X'].mode()[0]
    df_y_scan = df[df['X'] == common_x].sort_values(by='Y')

    # ==============================================================================
    # 📊 拟合与绘图
    # ==============================================================================
    output_dir = os.path.dirname(file_paths[0])
    
    # 导出 CSV 数据表，方便之后查阅
    df.to_csv(os.path.join(output_dir, "Pinhole_Scan_RawData.csv"), index=False)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("EUV 光束十字截面轮廓高斯拟合 (Beam Profile)", fontsize=16, fontweight='bold')

    def fit_and_plot(ax, df_subset, axis_name, common_val, other_axis_name):
        if len(df_subset) < 3:
            ax.set_title(f"{axis_name} 轴扫描数据不足")
            return
            
        coords = df_subset[axis_name].values
        intensities = df_subset['Intensity'].values
        
        # 归一化，让最高点变为 1，方便统一拟合标准
        max_i = np.max(intensities)
        y_norm = intensities / max_i if max_i > 0 else intensities
        
        # 初始猜测参数 p0=[A, mu, sigma, B]
        p0 = [1.0, coords[np.argmax(y_norm)], np.std(coords), 0.0]
        
        try:
            # 核心高斯拟合
            popt, pcov = curve_fit(gaussian_1d, coords, y_norm, p0=p0, maxfev=10000)
            A, mu, sigma, B = popt
            fwhm = calc_fwhm(sigma)
            
            # 绘制原始数据散点
            ax.plot(coords, y_norm, 'ko', label='实测积分数据', markersize=6)
            
            # 绘制平滑的高斯曲线
            x_smooth = np.linspace(min(coords), max(coords), 200)
            y_smooth = gaussian_1d(x_smooth, *popt)
            ax.plot(x_smooth, y_smooth, 'r-', lw=2, label='高斯包络拟合')
            
            # 标出中心点和 FWHM 虚线区间
            ax.axvline(mu, color='blue', linestyle='--', alpha=0.5)
            ax.axvspan(mu - fwhm/2, mu + fwhm/2, color='red', alpha=0.1, label='FWHM 范围')
            
            # 在图角添加物理参数文本框
            text_str = f"固定 {other_axis_name} = {common_val} mm\n绝对中心 $\mu$ = {mu:.3f} mm\n光斑宽度 FWHM = {fwhm:.3f} mm"
            ax.text(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=11,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            print(f"🔬 {axis_name} 轴分析完成: 中心 = {mu:.3f}, FWHM = {fwhm:.3f} mm")
            
        except Exception as e:
            ax.plot(coords, y_norm, 'ko-', label='实测数据 (拟合失败)')
            print(f"⚠️ {axis_name} 轴拟合失败: 请检查数据点是否太少或形状异常。({e})")

        ax.set_xlabel(f"{axis_name} 坐标 (mm)", fontsize=12)
        ax.set_ylabel("归一化光强", fontsize=12)
        ax.set_title(f"{axis_name} 方向光斑截面", fontsize=14)
        ax.legend(loc='lower center')
        ax.grid(True, linestyle='--', alpha=0.6)

    # 分别调用函数拟合 X 截面和 Y 截面
    fit_and_plot(ax1, df_x_scan, 'X', common_y, 'Y')
    fit_and_plot(ax2, df_y_scan, 'Y', common_x, 'X')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # 自动保存结果图到源文件所在目录
    save_path = os.path.join(output_dir, "Pinhole_Scan_Profile_Report.png")
    plt.savefig(save_path, dpi=200)
    print(f"\n✅ 报告已生成并自动保存至:\n{save_path}")
    
    # 弹出最终的高清大图
    plt.show()

if __name__ == "__main__":
    process_pinhole_scans()