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
# ==============================================================================

# --- 1. 物理参数 ---
ENER = 0.0918       # 能量 [keV]
SLIT_DIST_D  = 30e-6    # 双缝间距 d [m]
PIXEL_SIZE   = 6.5e-6   # 相机像素尺寸 [m]

# 【注意】现在这个值只是一个“初始猜测值”，程序会自动在这个值附近寻找最优解
SLIT_WIDTH_GUESS = 1.1e-6   # 单缝宽度 a 的初始猜测 [m]

# --- 2. 图像处理参数 ---
# 'X' = 横向切片 (适用于旋转90度的图，光斑是上下长的)
# 'Y' = 竖向切片 (适用于正常图，光斑是左右长的)
CUT_DIRECTION = 'Y'     

INTEGRATION_WIDTH = 2   # 切片积分半宽

# --- 3. 挖空设置 ---
# 挖去中心最亮点左右各多少个像素？(解决中心过曝问题)
EXCLUDE_RADIUS = 300    

# --- 4. 绘图设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
plt.rcParams['axes.unicode_minus'] = False    # 负号显示

# ==============================================================================
# 🛠️ 核心功能函数库
# ==============================================================================

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def normalize_to_8bit(data):
    data = data.astype(np.float32)
    p_min, p_max = np.min(data), np.max(data)
    if p_max == p_min: return np.zeros(data.shape, dtype=np.uint8)
    norm = (data - p_min) / (p_max - p_min) * 255.0
    return norm.astype(np.uint8)

def calculate_r_squared(y_true, y_pred):
    """只基于参与拟合的数据计算 R^2"""
    residuals = y_true - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return 1 - (ss_res / ss_tot)

def double_slit_model_variable_a(x_data, A, mu, B, x_offset_m, L_fit, a_fit):
    """
    物理拟合模型 (缝宽 a 是变量)
    """
    lam = keV2m(ENER)
    x_shifted = x_data - x_offset_m
    
    # 干涉项 (Interference) - 控制条纹密度
    # 周期由 d 和 L 决定
    cos_term = np.cos((2 * np.pi * x_shifted * SLIT_DIST_D) / (lam * L_fit))
    fringe_term = 1.0 + mu * cos_term
    
    # 衍射包络 (Diffraction Envelope) - 控制整体轮廓宽窄
    # 宽度由 a (a_fit) 和 L 决定
    # 注意: numpy.sinc(x) = sin(pi*x)/(pi*x)
    # 物理公式 sinc 参数为: a * x / (lambda * L)
    val = (x_shifted * a_fit) / (lam * L_fit)
    sinc_val = np.sinc(val) 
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
    dir_res = os.path.join(output_root, "04_Fitting_Result_Opt_A") # 文件夹名注明优化A

    try:
        # ---------------------------------------------------------
        # 1. SIF 转 TIF
        # ---------------------------------------------------------
        data, info = sif_parser.np_open(file_path)
        if data.ndim == 3 and data.shape[0] == 1:
            data = np.squeeze(data, axis=0)
        
        data = np.clip(data, 0, 65535).astype(np.uint16)
        
        tifffile.imwrite(os.path.join(dir_tif, name_no_ext + ".tif"), data)

        # ---------------------------------------------------------
        # 2. 生成预览 PNG
        # ---------------------------------------------------------
        img_8bit = normalize_to_8bit(data)
        Image.fromarray(img_8bit).save(os.path.join(dir_png, name_no_ext + "_preview.png"))

        # ---------------------------------------------------------
        # 3. 提取光强数据 (CSV)
        # ---------------------------------------------------------
        img_float = data.astype(float)
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        _, _, _, maxLoc = cv2.minMaxLoc(blurred)
        cx, cy = maxLoc

        if CUT_DIRECTION == 'X': 
            y_s = max(0, cy - INTEGRATION_WIDTH)
            y_e = min(data.shape[0], cy + INTEGRATION_WIDTH + 1)
            profile = np.mean(img_float[y_s:y_e, :], axis=0)
        else:
            x_s = max(0, cx - INTEGRATION_WIDTH)
            x_e = min(data.shape[1], cx + INTEGRATION_WIDTH + 1)
            profile = np.mean(img_float[:, x_s:x_e], axis=1)

        # 保存 CSV
        df = pd.DataFrame({'Pixel': np.arange(len(profile)), 'Intensity': profile})
        df.to_csv(os.path.join(dir_csv, name_no_ext + ".csv"), index=False)
        print(f"  ✅ [步骤1-3] 格式转换与数据提取完成")

        # ---------------------------------------------------------
        # 4. 【核心】挖心 + 变缝宽物理拟合
        # ---------------------------------------------------------
        norm_intensity = profile / np.max(profile)
        pixels = np.arange(len(norm_intensity))

        # 找中心 (为了构建坐标轴)
        win_len = int(len(norm_intensity) * 0.05) | 1
        smoothed = savgol_filter(norm_intensity, max(5, win_len), 2)
        fit_center_idx = int(np.argmax(smoothed)) # 这里的中心用于坐标零点
        
        # 构建物理坐标 (x=0 在光斑中心)
        x_meters = (pixels - fit_center_idx) * PIXEL_SIZE

        # 粗算 L (只用平滑后的波峰)
        maxs = argrelextrema(smoothed, np.greater, order=10)[0]
        lam = keV2m(ENER)
        if len(maxs) >= 2:
            L_rough = (np.median(np.diff(maxs)) * PIXEL_SIZE * SLIT_DIST_D) / lam
        else:
            L_rough = 1.0

        # --- 准备拟合数据 (Masking) ---
        period_est_px = (lam * L_rough / SLIT_DIST_D) / PIXEL_SIZE
        window_half = int(period_est_px * 12) 
        start_idx = max(0, fit_center_idx - window_half)
        end_idx   = min(len(norm_intensity), fit_center_idx + window_half)

        x_roi = x_meters[start_idx:end_idx]
        y_roi = norm_intensity[start_idx:end_idx]
        
        # 挖空掩膜
        exclude_width_m = EXCLUDE_RADIUS * PIXEL_SIZE
        mask = np.abs(x_roi) > exclude_width_m
        
        x_fit = x_roi[mask]
        y_fit = y_roi[mask]
        
        if len(x_fit) < 10:
            print("  ⚠️ [警告] 挖去中心后剩余点数太少，无法拟合！")
            return False

        # --- 拟合配置 (加入 a_fit) ---
        # 参数顺序: [A, mu, B, x_offset, L, a]
        p0 = [0.5, 0.5, 0, 0, L_rough, SLIT_WIDTH_GUESS] 
        
        # 限制范围
        # L: 允许波动 ±20%
        # a: 允许在猜测值的 0.1倍 到 5倍 之间波动 (非常宽的范围，足够它找到最优解)
        bounds = (
            [0,      0,   0,   -1e-3, L_rough*0.8, SLIT_WIDTH_GUESS*0.1], 
            [np.inf, 1.0, np.inf, 1e-3, L_rough*1.2, SLIT_WIDTH_GUESS*5.0]
        )
        
        try:
            # 调用拟合
            popt, _ = curve_fit(double_slit_model_variable_a, x_fit, y_fit, p0=p0, bounds=bounds, maxfev=15000)
            
            A_f, V_f, B_f, off_f, L_f, a_final = popt
            
            Lc_m = np.sqrt(-SLIT_DIST_D**2 / (2 * np.log(V_f))) if 0 < V_f < 1 else 0
            
            # 计算拟合优度
            y_pred_masked = double_slit_model_variable_a(x_fit, *popt)
            r2 = calculate_r_squared(y_fit, y_pred_masked)

            # --- 画图 ---
            plt.figure(figsize=(10, 6))
            
            # 1. 数据点
            plt.plot(x_roi*1e3, y_roi, '.', color='lightgray', markersize=3, label='剔除中心')
            plt.plot(x_fit*1e3, y_fit, 'k.', markersize=3, label='拟合数据')
            
            # 2. 拟合结果
            y_pred_full = double_slit_model_variable_a(x_roi, *popt)
            plt.plot(x_roi*1e3, y_pred_full, 'r-', lw=1.5, label='拟合曲线')
            
            # 挖空边界
            plt.axvline(exclude_width_m*1e3, color='blue', linestyle='--', alpha=0.3)
            plt.axvline(-exclude_width_m*1e3, color='blue', linestyle='--', alpha=0.3)

            # 信息框 (增加了精修后的 a)
            info_txt = (
                f"文件: {name_no_ext}\n"
                f"挖空半径: ±{EXCLUDE_RADIUS} px\n"
                f"----------------------\n"
                f"可见度 (μ)  = {V_f:.4f}\n"
                f"拟合优度 $R^2$ = {r2:.4f}\n"
                f"精修缝宽 a  = {a_final*1e6:.3f} μm\n"
                f"(初始猜测: {SLIT_WIDTH_GUESS*1e6:.1f} μm)\n"
                f"反推距离 L  = {L_f:.4f} m\n"
                f"相干长度 Lc = {Lc_m*1e6:.2f} μm"
            )
            bg_color = 'wheat' if r2 > 0.8 else 'lightpink'
            plt.text(0.02, 0.95, info_txt, transform=plt.gca().transAxes,
                     fontsize=11, va='top', bbox=dict(boxstyle='round', facecolor=bg_color, alpha=0.6))
            
            plt.title(f"自动寻优缝宽拟合: {name_no_ext}")
            plt.xlabel("位置 (mm)")
            plt.ylabel("归一化光强")
            plt.legend()
            
            res_path = os.path.join(dir_res, name_no_ext + "_OPT_A_RESULT.png")
            plt.savefig(res_path, dpi=150)
            plt.close()
            
            print(f"  ✅ 成功! V={V_f:.3f}, R^2={r2:.3f}, a={a_final*1e6:.3f}um")
            return True

        except Exception as e:
            print(f"  ⚠️ 拟合步骤出错: {e}")
            return False

    except Exception as e:
        print(f"❌ 严重错误: {e}")
        return False

# ==============================================================================
# 主入口
# ==============================================================================
if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"🚀 SIF 变缝宽 + 挖心 拟合流水线")
    print(f"   配置: 切片[{CUT_DIRECTION}], 挖空[±{EXCLUDE_RADIUS} px], 初始a={SLIT_WIDTH_GUESS*1e6}um")
    print(f"{'='*60}\n")

    root = tk.Tk()
    root.withdraw()
    files = filedialog.askopenfilenames(
        title="请选择 SIF 文件", 
        filetypes=[("Andor SIF", "*.sif"), ("All Files", "*.*")]
    )
    root.destroy()

    if not files:
        print("⚠️ 未选择文件。")
    else:
        base_dir = os.path.dirname(files[0])
        result_root = os.path.join(base_dir, "Optimized_A_Results")
        
        sub_dirs = ["01_Converted_TIF", "02_Preview_PNG", "03_Extracted_Data", "04_Fitting_Result_Opt_A"]
        for sd in sub_dirs:
            os.makedirs(os.path.join(result_root, sd), exist_ok=True)
            
        print(f"📂 结果将保存在: {result_root}")
        print(f"📋 共选中 {len(files)} 个文件...\n")

        success_count = 0
        for f in files:
            if process_pipeline(f, result_root):
                success_count += 1
        
        print(f"\n🎉 结束! 成功: {success_count} / {len(files)}")
        os.startfile(result_root)