import os
import numpy as np
import pandas as pd
import sif_parser
import tifffile
import cv2
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, argrelextrema
from scipy.optimize import curve_fit
import tkinter as tk
from tkinter import filedialog
from PIL import Image

# ==============================================================================
# 🎛️ 【用户配置区域】 (User Configuration)
# 请在这里根据你的实验情况修改参数
# ==============================================================================

# --- 1. 物理参数 ---
ENER = 0.0918         # 能量 [keV]
SLIT_WIDTH_A = 1e-6   # 单缝宽度标称值 a [m] (仅作为拟合的初始猜测值)
SLIT_DIST_D  = 10e-6  # 双缝间距 d [m] (固定值，不参与动态拟合)
PIXEL_SIZE   = 6.5e-6 # 相机像素尺寸 [m]

# --- 2. 图像处理参数 ---
# 'X' = 横向切片 (适用于旋转90度的图，光斑是上下长的)
# 'Y' = 竖向切片 (适用于正常图，光斑是左右长的)
CUT_DIRECTION = 'Y'     

INTEGRATION_WIDTH = 2   # 切片积分半宽 (中心线 ±N 像素平均)

# --- 3. 绘图设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
plt.rcParams['axes.unicode_minus'] = False    # 负号显示

# ==============================================================================
# 🛠️ 核心功能函数库
# ==============================================================================

def keV2m(keV):
    """能量转波长"""
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def normalize_to_8bit(data):
    """将16bit数据拉伸到8bit用于预览"""
    data = data.astype(np.float32)
    p_min, p_max = np.min(data), np.max(data)
    if p_max == p_min: return np.zeros(data.shape, dtype=np.uint8)
    norm = (data - p_min) / (p_max - p_min) * 255.0
    return norm.astype(np.uint8)

def calculate_r_squared(y_true, y_pred):
    """计算拟合优度 R^2"""
    residuals = y_true - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return 1 - (ss_res / ss_tot)

def gaussian_model_dynamic_L_and_a(x_data, A, mu, B, x_offset_m, L_fit, a_fit):
    """
    🔥 升级版物理模型: 同时拟合距离 L 和 缝宽 a
    x_data:     位置坐标
    A:          振幅
    mu:         可见度 (Visibility)
    B:          背景
    x_offset_m: 中心偏移
    L_fit:      相机距离 (动态变量)
    a_fit:      单缝宽度 (动态变量, 也就是你想要的 '缝宽变成数值')
    """
    lam = keV2m(ENER)
    x_shifted = x_data - x_offset_m
    
    # 1. 干涉项 (Interference Fringe) - 控制条纹频率
    # 这里依然使用固定的双缝间距 SLIT_DIST_D
    cos_term = np.cos((2 * np.pi * x_shifted * SLIT_DIST_D) / (lam * L_fit))
    fringe_term = 1.0 + mu * cos_term
    
    # 2. 衍射包络 (Diffraction Envelope) - 控制光斑轮廓
    # ⚠️ 关键修改: 这里使用的是传入的参数 a_fit，而不是全局常量
    sinc_val = np.sinc((x_shifted * a_fit) / (lam * L_fit)) 
    envelope_term = sinc_val**2
    
    return A * fringe_term * envelope_term + B

# ==============================================================================
# 🚀 单个文件全流程处理
# ==============================================================================
def process_pipeline(file_path, output_root):
    filename = os.path.basename(file_path)
    name_no_ext = os.path.splitext(filename)[0]
    print(f"\n🔵 正在处理: {filename}")

    # 定义子文件夹路径
    dir_tif = os.path.join(output_root, "01_Converted_TIF")
    dir_png = os.path.join(output_root, "02_Preview_PNG")
    dir_csv = os.path.join(output_root, "03_Extracted_Data")
    dir_res = os.path.join(output_root, "04_Fitting_Result")

    try:
        # ---------------------------------------------------------
        # 1. SIF 转 TIF
        # ---------------------------------------------------------
        data, info = sif_parser.np_open(file_path)
        # 降维处理 (1, H, W) -> (H, W)
        if data.ndim == 3 and data.shape[0] == 1:
            data = np.squeeze(data, axis=0)
        
        # 防溢出 + 转16bit
        data = np.clip(data, 0, 65535).astype(np.uint16)
        
        # 保存 TIF
        tif_path = os.path.join(dir_tif, name_no_ext + ".tif")
        tifffile.imwrite(tif_path, data)
        print(f"  ✅ [1/4] TIF 转换完成")

        # ---------------------------------------------------------
        # 2. 生成预览 PNG
        # ---------------------------------------------------------
        img_8bit = normalize_to_8bit(data)
        png_path = os.path.join(dir_png, name_no_ext + "_preview.png")
        Image.fromarray(img_8bit).save(png_path)
        print(f"  ✅ [2/4] PNG 预览生成")

        # ---------------------------------------------------------
        # 3. 提取光强数据 (CSV)
        # ---------------------------------------------------------
        # 找光斑中心
        img_float = data.astype(float)
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        minVal, maxVal, minLoc, maxLoc = cv2.minMaxLoc(blurred)
        cx, cy = maxLoc

        # 根据方向切片
        if CUT_DIRECTION == 'X': # 横向切 (旋转图)
            y_s = max(0, cy - INTEGRATION_WIDTH)
            y_e = min(data.shape[0], cy + INTEGRATION_WIDTH + 1)
            strip = img_float[y_s:y_e, :]
            profile = np.mean(strip, axis=0) # 沿Y轴平均，剩X轴
            axis_len = len(profile)
        else: # 纵向切 (正常图)
            x_s = max(0, cx - INTEGRATION_WIDTH)
            x_e = min(data.shape[1], cx + INTEGRATION_WIDTH + 1)
            strip = img_float[:, x_s:x_e]
            profile = np.mean(strip, axis=1) # 沿X轴平均，剩Y轴
            axis_len = len(profile)

        # 保存 CSV
        df = pd.DataFrame({'Pixel': np.arange(axis_len), 'Intensity': profile})
        csv_path = os.path.join(dir_csv, name_no_ext + ".csv")
        df.to_csv(csv_path, index=False)
        print(f"  ✅ [3/4] 数据提取完成 (CSV)")

        # ---------------------------------------------------------
        # 4. 物理拟合分析 (升级版)
        # ---------------------------------------------------------
        # 准备数据
        counts = profile
        pixels = np.arange(len(counts))
        norm_intensity = counts / np.max(counts)

        # 找中心用于拟合坐标
        win_len = int(len(norm_intensity) * 0.05) | 1 # 保证奇数
        smoothed = savgol_filter(norm_intensity, max(5, win_len), 2)
        fit_center_idx = int(np.argmax(smoothed))

        # 物理坐标构造
        x_meters = (pixels - fit_center_idx) * PIXEL_SIZE

        # 粗算 L (作为初始猜测)
        maxs = argrelextrema(smoothed, np.greater, order=10)[0]
        lam = keV2m(ENER)
        if len(maxs) >= 2:
            L_rough = (np.median(np.diff(maxs)) * PIXEL_SIZE * SLIT_DIST_D) / lam
        else:
            L_rough = 1.0

        # 拟合范围 (截取中心部分)
        period_est_px = (lam * L_rough / SLIT_DIST_D) / PIXEL_SIZE
        half_w = int(period_est_px * 12)
        s, e = max(0, fit_center_idx - half_w), min(len(norm_intensity), fit_center_idx + half_w)
        
        x_fit, y_fit = x_meters[s:e], norm_intensity[s:e]

        # 🔥 设置 6 个参数的初始值和边界
        # 参数顺序: [A, mu, B, offset, L, a]
        # p0: 初始猜测值
        # bounds: (下界, 上界)
        p0 = [0.5, 0.5, 0, 0, L_rough, SLIT_WIDTH_A] 
        
        # 边界约束:
        # a 的范围放宽到 0.1um ~ 50um，允许算法自动寻找
        bounds = (
            [0,      0,   0,      -1e-3, L_rough*0.8, 0.1e-6], 
            [np.inf, 1.0, np.inf,  1e-3, L_rough*1.2, 50e-6]
        )
        
        try:
            # 执行拟合
            popt, _ = curve_fit(gaussian_model_dynamic_L_and_a, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=10000)
            
            # 解包 6 个参数
            A_fit, V_fit, B_fit, off_fit, L_final, a_final = popt
            
            # 算相干长度 Lc (基于拟合出的 V)
            Lc_m = np.sqrt(-SLIT_DIST_D**2 / (2 * np.log(V_fit))) if 0 < V_fit < 1 else 0
            
            # 计算预测曲线 (用于R^2和画图)
            y_pred = gaussian_model_dynamic_L_and_a(x_fit, *popt)
            r2 = calculate_r_squared(y_fit, y_pred)

            # --- 画最终结果图 ---
            plt.figure(figsize=(10, 6))
            plt.plot(x_meters*1e3, norm_intensity, 'k.', ms=2, alpha=0.2, label='原始数据')
            # 使用拟合出的所有参数画完整曲线
            plt.plot(x_meters*1e3, gaussian_model_dynamic_L_and_a(x_meters, *popt), 'r-', lw=1.5, label='拟合曲线')
            
            # 信息框 (新增拟合缝宽显示)
            info_txt = (
                f"文件: {name_no_ext}\n"
                f"----------------------\n"
                f"可见度 (μ)  = {V_fit:.4f}\n"
                f"拟合优度 $R^2$ = {r2:.4f}\n"
                f"拟合缝宽 a  = {a_final*1e6:.2f} μm (动态)\n"
                f"反推距离 L  = {L_final:.4f} m\n"
                f"相干长度 Lc = {Lc_m*1e6:.2f} μm"
            )
            bg_color = 'wheat' if r2 > 0.8 else 'lightpink'
            plt.text(0.02, 0.95, info_txt, transform=plt.gca().transAxes,
                     fontsize=11, va='top', bbox=dict(boxstyle='round', facecolor=bg_color, alpha=0.6))
            
            plt.title(f"全流程分析结果 (动态缝宽版): {name_no_ext}")
            plt.xlabel("位置 (mm)")
            plt.ylabel("归一化光强")
            plt.legend()
            
            res_path = os.path.join(dir_res, name_no_ext + "_RESULT.png")
            plt.savefig(res_path, dpi=150)
            plt.close()
            
            print(f"  ✅ [4/4] 拟合成功! V={V_fit:.3f}, a={a_final*1e6:.2f}um, R^2={r2:.3f}")
            return True

        except Exception as e:
            print(f"  ⚠️ 拟合步骤出错 (可能数据质量太差): {e}")
            return False

    except Exception as e:
        print(f"❌ 处理文件 {filename} 时发生严重错误: {e}")
        return False

# ==============================================================================
# 主入口
# ==============================================================================
if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"🚀 SIF 全能物理分析流水线 (Dynamic Slit Width Version)")
    print(f"   当前配置: 切片方向 [{CUT_DIRECTION}], 双缝间距 d={SLIT_DIST_D*1e6} um")
    print(f"   注意: 缝宽 a 将从 {SLIT_WIDTH_A*1e6} um 开始自动优化")
    print(f"{'='*60}\n")

    # 1. 选择文件
    root = tk.Tk()
    root.withdraw()
    files = filedialog.askopenfilenames(
        title="请选择 SIF 文件 (支持多选)", 
        filetypes=[("Andor SIF", "*.sif"), ("All Files", "*.*")]
    )
    root.destroy()

    if not files:
        print("⚠️ 未选择文件，程序退出。")
    else:
        # 2. 创建目录结构
        base_dir = os.path.dirname(files[0])
        result_root = os.path.join(base_dir, "Pipeline_Results")
        
        sub_dirs = ["01_Converted_TIF", "02_Preview_PNG", "03_Extracted_Data", "04_Fitting_Result"]
        for sd in sub_dirs:
            os.makedirs(os.path.join(result_root, sd), exist_ok=True)
            
        print(f"📂 结果将保存在: {result_root}")
        print(f"📋 共选中 {len(files)} 个文件，开始处理...\n")

        # 3. 循环处理
        success_count = 0
        for f in files:
            if process_pipeline(f, result_root):
                success_count += 1
        
        print(f"\n{'='*60}")
        print(f"🎉 流水线运行结束! 成功: {success_count} / 总数: {len(files)}")
        print(f"📁 请查看文件夹: {result_root}")
        # os.startfile(result_root) # 如在Mac/Linux下运行请注释此行