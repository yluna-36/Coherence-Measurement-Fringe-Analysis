import os
import numpy as np
import pandas as pd
import sif_parser
import tifffile
import cv2
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
from PIL import Image
import time
import shutil
import re

# 引入拟合需要的科学计算库
from scipy.signal import savgol_filter, argrelextrema
from scipy.optimize import curve_fit

# ==============================================================================
# 🎛️ 【用户配置区域】 (User Configuration)
# ==============================================================================

# --- 1. 📂 智能分类与图像设置 ---
IS_VERTICAL = False  # True=竖直方向, False=水平方向 (指条纹变化的抽帧方向)
AUTO_DETECT_ROTATION = False    # 【新增】是否自动检测旋转角度
ROTATION_ANGLE = 0           # 图像旋转角度 (当 AUTO_DETECT_ROTATION=False 时生效)
INTEGRATION_WIDTH = 2        # 切片积分宽度

# --- 2. 🔬 物理实验参数 ---
ENER = 0.0918           # 光子能量 [keV]
DEFAULT_SLIT_WIDTH_A = 1e-6     # 单缝宽度 a [m] (此版本中已转作动态拟合初始值)

AUTO_DETECT_SLIT_DIST = False    # 是否根据文件名自动判断 5um/10um/15um。设为 False 则强制使用下方的默认值
DEFAULT_SLIT_DIST_D  = 5e-6    # 默认双缝间距 d [m] (如果关掉自动判断，或文件名中找不到时，强制用此值)

PIXEL_SIZE   = 6.5e-6   # 相机像素尺寸 [m]

# --- 3. 🚫 异常数据屏蔽 (NEW! 关键修改) ---
# 针对中心光斑有高次谐波突变/伪影的情况
ENABLE_MASK_CENTER = True   # 是否开启“挖掉中心”功能
MASK_RADIUS_PX = 200          # 核心参数：挖掉中心左右各多少个像素 (例如 15 表示总共挖掉 30 像素宽)
                            # 如果你的突变很窄，设 10；如果很宽，设 20-30。看图调整。

# --- 4. 绘图设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False   

# ==============================================================================
# 🛠️ 核心工具函数库
# ==============================================================================

def normalize_to_8bit(data):
    data = data.astype(np.float32)
    p_min, p_max = np.min(data), np.max(data)
    if p_max == p_min: return np.zeros(data.shape, dtype=np.uint8)
    norm = (data - p_min) / (p_max - p_min) * 255.0
    return norm.astype(np.uint8)

def rotate_image(image, angle):
    if abs(angle) < 0.001: return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated

def estimate_fringe_angle(image, is_vertical=False):
    """
    使用傅里叶变换(FFT)自动估算条纹的倾斜角度。
    算法思路：条纹在频域表现为垂直于条纹方向的特征点。
    """
    # 1. 预处理：缩放和归一化（加速计算）
    h, w = image.shape
    img_resized = cv2.resize(image.astype(np.float32), (512, 512))
    
    # 2. FFT
    f = np.fft.fft2(img_resized)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    
    # 3. 屏蔽中心DC成分
    ch, cw = magnitude.shape
    r = 15
    magnitude[ch//2-r:ch//2+r, cw//2-r:cw//2+r] = 0
    
    # 4. 寻找功率最大的点（条纹的一阶衍射峰）
    y, x = np.unravel_index(np.argmax(magnitude), magnitude.shape)
    
    # 5. 计算角度
    # dy, dx 是频域点相对于中心的坐标
    dy = y - ch // 2
    dx = x - cw // 2
    
    # angle_rad 是波矢量（垂直于条纹）的角度
    angle_rad = np.arctan2(dy, dx)
    angle_deg = np.degrees(angle_rad)
    
    # 目标：
    # 如果是水平扫(X方向，IS_VERTICAL=False)，希望波矢量在水平线上（0度或180度）
    # 如果是竖直扫(Y方向，IS_VERTICAL=True)，希望波矢量在垂直线上（90度或-90度）
    
    if not is_vertical:
        # 目标是 0 度。如果 angle_deg 在 [-90, 90] 之间，旋转角即为 -angle_deg
        # 否则如果是 [90, 270]，则旋转角为 180 - angle_deg
        if abs(angle_deg) > 90:
            if angle_deg > 0: corr_angle = -(angle_deg - 180)
            else: corr_angle = -(angle_deg + 180)
        else:
            corr_angle = -angle_deg
    else:
        # 目标是 90 度
        # 使得波矢量指向垂直方向
        corr_angle = -(angle_deg - 90)
        if corr_angle > 90: corr_angle -= 180
        if corr_angle < -90: corr_angle += 180

    return corr_angle

def keV2m(keV):
    return 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998

def calculate_r_squared(y_true, y_pred):
    residuals = y_true - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return 1 - (ss_res / ss_tot)

def guess_slit_dist_from_filename(filename, default_d):
    """
    智能判断文件名中的缝间距 (5um, 10um, 15um 等)
    """
    if not AUTO_DETECT_SLIT_DIST:
        return default_d

    # 严格匹配带来明确单位的 15, 10, 5 (如 10um, 15微米, 5间距)，防止误伤诸如 0.5s_ 的文件名
    match = re.search(r'(?<!\d)(15|10|5)\s*(?:um|µm|微米|间距)', filename, re.IGNORECASE)
    if match:
        val = int(match.group(1))
        return val * 1e-6
    
    # 查找是否有例如 d=10, d=5 这样的显式标记
    match_d = re.search(r'd\s*=\s*(15|10|5)(?!\d)', filename, re.IGNORECASE)
    if match_d:
        val = int(match_d.group(1))
        return val * 1e-6

    return default_d

# 固定 L=1.164 m，缝宽和缝间距作为动态拟合参数
FIXED_L = 1.037  # [m] 探测器与狭缝的固定距离

def gaussian_model_fixed_L_dynamic_slit(x_data, A, mu, B, x_offset_m, slit_width_fit, d_fit):
    """ 杨氏双缝干涉物理模型 (固定L，动态缝宽+动态缝间距) """
    lam = keV2m(ENER)
    x_shifted = x_data - x_offset_m
    cos_term = np.cos((2 * np.pi * x_shifted * d_fit) / (lam * FIXED_L))
    fringe_term = 1.0 + mu * cos_term
    sinc_val = np.sinc((x_shifted * slit_width_fit) / (lam * FIXED_L)) 
    envelope_term = sinc_val**2
    return A * fringe_term * envelope_term + B

def parse_filename_rules(filename, exposure_time):
    name_only = os.path.splitext(filename)[0]
    
    if IS_VERTICAL:
        cut_direction = 'Y'; direction_name = "竖直"
    else:
        cut_direction = 'X'; direction_name = "水平"
    print(f"  🔍 [分类] 方向 -> {direction_name}")

    if exposure_time > 1.0: grating_label = "1400线"; grating_folder = "1400lines"
    else: grating_label = "300线"; grating_folder = "300lines"

    prefix = "00"
    if grating_folder == "300lines": prefix = "01" if direction_name == "水平" else "02"
    else: prefix = "03" if direction_name == "水平" else "04"
        
    category_folder = f"{prefix}_{grating_label}_{direction_name}"
    return cut_direction, grating_label, category_folder

def save_metadata(info, save_path):
    try:
        exposure = info.get('ExposureTime', 0.0)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(f"⏱️ Exposure: {exposure}s\n" + "-"*20 + "\n")
            for k, v in info.items(): f.write(f"{k}: {v}\n")
    except: pass

# ==============================================================================
# 🚀 批量处理主流程 (动态L拟合，显示反推距离)
# ==============================================================================
def process_file(file_path, base_output_root):
    filename = os.path.basename(file_path)
    print(f"\n🔵 正在处理: {filename}")

    try:
        # ====== 智能推断间距 ======
        current_d = guess_slit_dist_from_filename(filename, DEFAULT_SLIT_DIST_D)
        print(f"  📏 [智能识别] 从文件名判断当前双缝间距 d = {current_d*1e6:.1f} um")
        # ==========================

        # 1. 读取 & 分类
        data, info = sif_parser.np_open(file_path)
        exposure_val = float(info.get('ExposureTime', 0.0))
        if data.ndim == 3 and data.shape[0] == 1: data = np.squeeze(data, axis=0)
        
        cut_dir, grating_label, category_folder = parse_filename_rules(filename, exposure_val)
        
        category_root = os.path.join(base_output_root, category_folder)
        dirs = {
            'tif': os.path.join(category_root, "01_TIF"),
            'png': os.path.join(category_root, "02_PNG"),
            'csv': os.path.join(category_root, "03_CSV"),
            'check': os.path.join(category_root, "04_Check_Plots"),
            'phy': os.path.join(category_root, "05_Physics_Report"),
            'meta': os.path.join(category_root, "06_Info")
        }
        for d in dirs.values(): os.makedirs(d, exist_ok=True)

        name_no_ext = os.path.splitext(filename)[0]
        save_metadata(info, os.path.join(dirs['meta'], name_no_ext + "_info.txt"))

        # 2. 图像处理
        data = np.clip(data, 0, 65535).astype(np.uint16)
        
        # --- 智能旋转检测 ---
        if AUTO_DETECT_ROTATION:
            detected_angle = estimate_fringe_angle(data, IS_VERTICAL)
            print(f"  🌀 [自动旋转] 检测到倾斜角度，应用校正: {detected_angle:.2f}°")
            final_angle = detected_angle
        else:
            final_angle = ROTATION_ANGLE
            
        if abs(final_angle) > 0.001:
            data = rotate_image(data, final_angle)
        
        tifffile.imwrite(os.path.join(dirs['tif'], name_no_ext + ".tif"), data)
        Image.fromarray(normalize_to_8bit(data)).save(os.path.join(dirs['png'], name_no_ext + ".png"))

        # 3. 提取曲线
        img_float = data.astype(float)
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        cx, cy = cv2.minMaxLoc(blurred)[3]

        if cut_dir == 'X':
            y_s, y_e = max(0, cy-INTEGRATION_WIDTH), min(data.shape[0], cy+INTEGRATION_WIDTH+1)
            profile = np.mean(img_float[y_s:y_e, :], axis=0)
            cut_coords, is_vert = (y_s, y_e), False
        else:
            x_s, x_e = max(0, cx-INTEGRATION_WIDTH), min(data.shape[1], cx+INTEGRATION_WIDTH+1)
            profile = np.mean(img_float[:, x_s:x_e], axis=1)
            cut_coords, is_vert = (x_s, x_e), True

        pd.DataFrame({'Pixel': np.arange(len(profile)), 'Intensity': profile}).to_csv(
            os.path.join(dirs['csv'], name_no_ext + ".csv"), index=False)

        # 4. 生成 Check 图
        plt.figure(figsize=(10, 8))
        plt.suptitle(f"{filename}\n方向:{cut_dir}\n(识别到间距 {current_d*1e6:.1f}um)", fontweight='bold')
        plt.subplot(2,1,1); plt.imshow(normalize_to_8bit(data), cmap='gray', aspect='auto')
        if is_vert: plt.axvline(cut_coords[0], c='r'); plt.axvline(cut_coords[1], c='r')
        else: plt.axhline(cut_coords[0], c='r'); plt.axhline(cut_coords[1], c='r')
        plt.subplot(2,1,2); plt.plot(profile, 'r-', lw=1);
        plt.savefig(os.path.join(dirs['check'], name_no_ext + "_check.png"), dpi=150); plt.close()

        # =========================================================
        # 🔬 5. 物理拟合 (带 Masking)
        # =========================================================
        try:
            counts = profile
            pixels = np.arange(len(counts))
            norm_intensity = counts / np.max(counts)

            # 找中心 — 改进版：通过最高点定位异常峰，通过其他峰反推真正的中心
            win_len = int(len(norm_intensity) * 0.05) | 1
            smoothed = savgol_filter(norm_intensity, max(5, win_len), 2)
            lam = keV2m(ENER)
            
            # Step 1: 全局最高点
            global_max_idx = int(np.argmax(norm_intensity))
            
            # Step 2: 找所有局部极大值
            maxs = argrelextrema(smoothed, np.greater, order=10)[0]
            
            # Step 3: 估算条纹周期 (使用当前的动态间距 current_d)
            if len(maxs) >= 2:
                peak_diffs = np.diff(maxs)
                period_px_est = float(np.median(peak_diffs))
            else:
                period_px_est = (lam * 1.0 / current_d) / PIXEL_SIZE  # fallback
            
            # Step 4: 排除异常峰附近的极大值
            good_peaks = maxs[np.abs(maxs - global_max_idx) > period_px_est * 0.5]
            
            if len(good_peaks) >= 2:
                n_values = np.round((good_peaks - global_max_idx) / period_px_est).astype(int)
                inferred_centers = good_peaks - n_values * period_px_est
                fit_center_idx = int(np.round(np.median(inferred_centers)))
            else:
                fit_center_idx = global_max_idx
            
            print(f"  📍 [中心推断] 全局最高点={global_max_idx}, "
                  f"推断中心={fit_center_idx}, 周期≈{period_px_est:.1f}px, "
                  f"使用了{len(good_peaks)}个好峰")
            
            x_meters = (pixels - fit_center_idx) * PIXEL_SIZE

            # 估算 L (用当前的周期和间距)
            L_rough = (period_px_est * PIXEL_SIZE * current_d) / lam

            # 确定拟合范围 (Total Range)
            period_px = (lam * L_rough / current_d) / PIXEL_SIZE
            half_w = int(period_px * 15)
            s_idx, e_idx = max(0, fit_center_idx - half_w), min(len(norm_intensity), fit_center_idx + half_w)
            
            x_fit = x_meters[s_idx:e_idx]
            y_fit = norm_intensity[s_idx:e_idx]

            # --- 🚫 构建屏蔽掩膜 (Masking) ---
            fit_mask = np.ones(len(x_fit), dtype=bool)
            
            if ENABLE_MASK_CENTER:
                center_in_slice = np.argmin(np.abs(x_fit)) 
                m_start = max(0, center_in_slice - MASK_RADIUS_PX)
                m_end = min(len(x_fit), center_in_slice + MASK_RADIUS_PX)
                fit_mask[m_start:m_end] = False
                print(f"  🛡️ [Shield] 已屏蔽中心 {m_end - m_start} 个像素")

            x_for_fitting = x_fit[fit_mask]
            y_for_fitting = y_fit[fit_mask]

            # 执行拟合 (固定L, 初始值和边界使用 current_d)
            # 6个参数: A, mu, B, x_offset, a, d
            p0 = [0.8, 0.5, 0.05, 0.0, DEFAULT_SLIT_WIDTH_A, current_d] 
            
            # 放宽 d 的拟合边界，允许上下浮动 20%
            bounds = (
                [0,      0,   0,      -1e-3, DEFAULT_SLIT_WIDTH_A*0.1, current_d*0.8],
                [np.inf, 1.0, np.inf,  1e-3, DEFAULT_SLIT_WIDTH_A*10,  current_d*1.2]
            )
            
            popt, _ = curve_fit(gaussian_model_fixed_L_dynamic_slit, x_for_fitting, y_for_fitting, p0=p0, bounds=bounds, maxfev=10000)
            A_fit, V_fit, B_fit, off_fit, slit_width_final, d_final = popt
            
            # 用拟合出的 d 来计算相干长度
            if 0 < V_fit < 1: Lc_m = np.sqrt(-d_final**2 / (2 * np.log(V_fit)))
            else: Lc_m = 0

            # R^2
            y_pred_valid = gaussian_model_fixed_L_dynamic_slit(x_for_fitting, *popt)
            r2 = calculate_r_squared(y_for_fitting, y_pred_valid)

            # --- 📊 绘图 ---
            plt.figure(figsize=(10, 6))
            if ENABLE_MASK_CENTER:
                plt.plot(x_fit[~fit_mask]*1e3, y_fit[~fit_mask], 'x', color='gray', alpha=0.5, label='屏蔽数据 (Masked)')
            
            plt.plot(x_for_fitting*1e3, y_for_fitting, 'k.', ms=3, alpha=0.3, label='有效数据 (Valid)')
            
            y_curve_full = gaussian_model_fixed_L_dynamic_slit(x_fit, *popt)
            plt.plot(x_fit*1e3, y_curve_full, 'r-', lw=2, label='拟合曲线 (Fitted)')
            
            info_text = (
                f"文件名: {filename}\n"
                f"自动识别间距: {current_d*1e6:.1f} um\n"
                f"---------------------------\n"
                f"拟合优度 $R^2$ = {r2:.4f}\n"
                f"可见度 $\mu$   = {V_fit:.4f}\n"
                f"相干长度 Lc  = {Lc_m*1e6:.2f} $\mu m$\n"
                f"固定距离 L   = {FIXED_L:.3f} m\n"
                f"动态缝宽 a   = {slit_width_final*1e6:.4f} $\\mu m$\n"
                f"最终缝距 d   = {d_final*1e6:.4f} $\\mu m$\n"
            )
            plt.text(0.02, 0.95, info_text, transform=plt.gca().transAxes,
                     fontsize=11, va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
            
            plt.title(f"物理拟合报告 (认:{current_d*1e6:.0f}um, 拟d={d_final*1e6:.2f}um): {name_no_ext}")
            plt.xlabel("位置 (mm)"); plt.ylabel("归一化光强")
            plt.legend()
            
            plt.savefig(os.path.join(dirs['phy'], name_no_ext + "_REPORT.png"), dpi=150)
            plt.close()
            print(f"  ✅ [拟合成功] 识别d={current_d*1e6:.0f}um, V={V_fit:.3f}, Lc={Lc_m*1e6:.1f}um, a={slit_width_final*1e6:.2f}um, d={d_final*1e6:.2f}um, R²={r2:.4f}")

        except Exception as e:
            print(f"  ⚠️ [拟合失败] {e}")
        
        return True

    except Exception as e:
        print(f"❌ 严重错误: {e}")
        return False

# ==============================================================================
# 主程序
# ==============================================================================
if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"🚀 SIF 终极工具: 智能分类(判断5/10/15um间距) + 物理拟合 + 固定L加动态缝宽")
    print(f"   🛡️ 中心屏蔽: {'开启' if ENABLE_MASK_CENTER else '关闭'} (半径 {MASK_RADIUS_PX} px)")
    print(f"   📏 默认间距: {DEFAULT_SLIT_DIST_D*1e6:.1f}um (当取不到时), pix={PIXEL_SIZE*1e6:.1f}um")
    print(f"{'='*60}\n")

    root = tk.Tk(); root.withdraw()
    files = filedialog.askopenfilenames(title="请选择 SIF 文件", filetypes=[("Andor SIF", "*.sif")])
    root.destroy()

    if files:
        base_dir = os.path.dirname(files[0])
        folder_suffix = "竖直" if IS_VERTICAL else "水平"
        result_root = os.path.join(base_dir, f"Spot_Analysis_{folder_suffix}_Masked_AutoD")
        
        for f in files: process_file(f, result_root)
        os.startfile(result_root)
