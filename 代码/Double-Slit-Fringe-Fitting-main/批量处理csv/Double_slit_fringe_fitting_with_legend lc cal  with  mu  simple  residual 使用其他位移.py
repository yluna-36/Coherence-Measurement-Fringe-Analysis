import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema, savgol_filter
from scipy.interpolate import UnivariateSpline
import os
from scipy.optimize import curve_fit

# --- 【【【新增：解决中文乱码】】】 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False  
# --- 【【【************************】】】 ---


def analyze_fringe_data(csv_filename, slit_separation_d, show_plots=True):
    """
    对单个杨氏双缝干涉数据CSV文件进行完整的高斯模型分析。
    """
    
    print(f"\n{'='*80}")
    print(f"--- 正在开始分析: {csv_filename} (d = {slit_separation_d*1e6:.1f} um) ---")
    print(f"{'='*80}")
    
    ##################################################################################
    # 读取观测强度分布（从 CSV）
    
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_dir = os.getcwd() 
        
    csv_file_path = os.path.join(script_dir, csv_filename)

    if not os.path.exists(csv_file_path):
        print(f"错误：找不到文件 {csv_file_path}")
        # 【【【MODIFIED: 返回 6 个值】】】
        return (slit_separation_d, np.nan, np.nan, None, np.nan, np.nan) 

    img_data = pd.read_csv(csv_file_path)

    # --- 【【【*** MODIFIED: 自动检测列名 ***】】】 ---
    if 'Distance_(_)' in img_data.columns and 'Gray_Value' in img_data.columns:
        pixels = np.array(img_data['Distance_(_)'])
        counts = np.array(img_data['Gray_Value'])
        print("  成功读取 'Distance_(_)' 和 'Gray_Value' 列。")
    elif 'Pixel_Y' in img_data.columns:
        pixels_col_name = 'Pixel_Y'
        intensity_col_name = None
        for col in img_data.columns:
            if col != 'Pixel_Y':
                intensity_col_name = col
                break
        
        if intensity_col_name:
            pixels = np.array(img_data[pixels_col_name])
            counts = np.array(img_data[intensity_col_name])
            print(f"  警告：未找到标准列名。已使用 '{pixels_col_name}' 和 '{intensity_col_name}'。")
        else:
            print("  错误：在CSV中找不到可用的 Intensity 列。")
            # 【【【MODIFIED: 返回 6 个值】】】
            return (slit_separation_d, np.nan, np.nan, None, np.nan, np.nan)
    else:
        print("  错误：CSV 必须包含 'Distance_(_)'/'Gray_Value' 或 'Pixel_Y'/[Intensity_...] 列。")
        # 【【【MODIFIED: 返回 6 个值】】】
        return (slit_separation_d, np.nan, np.nan, None, np.nan, np.nan)
    # --- 【【【*** END OF MODIFIED BLOCK ***】】】 ---


    norm_intensity = counts / np.linalg.norm(counts)
    
    # 【【【MODIFIED: 提早计算 central_idx 并确保其在返回时可用】】】
    try:
        central_idx = int(np.argmax(norm_intensity))
    except (ValueError, TypeError):
        print("  错误：无法计算 central_idx，强度数据可能无效。")
        return (slit_separation_d, np.nan, np.nan, None, np.nan, np.nan)

    # 图1：观测强度曲线（来自CSV）
    if show_plots:
        plt.figure(figsize=(10, 6))
        plt.plot(pixels, norm_intensity, c='k', label=f'观测值 ({csv_filename})')
        plt.xlabel('Pixel Number')
        plt.ylabel('Intensity (a.u.)')
        plt.title(f'观测强度曲线 ({csv_filename})')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig(f"plot_01_observed_{csv_filename}.png")
        plt.show()

    #################################################################################
    # 初始化系统参数并输出理想情况图
    def keV2m(keV):
        """Converts Photon Energy [keV] to wavelength [m]."""
        wl = 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998
        return wl

    # --- 这些参数在所有文件中共享 ---
    ener = 0.0918  # keV
    I_0 = 1
    a = 1.1e-6  # slit width in m
    detec_pixel_size = 6.5e-6  # pixel size in m (fixed)
    # --- ---------------------- ---
    
    d = slit_separation_d 
    L = 1  

    # --- 原有的中心周期估算方法 ---
    def _estimate_pixel_period_px(series, smooth=True, order=6):
        if smooth:
            window_length = max(11, (len(series) // 50) * 2 + 1)
            window_length = min(window_length, len(series) - (1 - len(series) % 2))
            if window_length <= 3: window_length = 5
            if window_length % 2 == 0: window_length += 1
            sm = savgol_filter(series, window_length, polyorder=3)
        else:
            sm = series
        mins = np.sort(argrelextrema(sm, np.less, order=order)[0])
        if len(mins) == 0: return None
        c = int(np.argmax(sm))
        left = mins[mins < c]
        right = mins[mins > c]
        if len(left) == 0 or len(right) == 0: return None
        return int(right[0] - left[-1])

    # --- 基于边缘区域的周期估算方法 ---
    def _estimate_peripheral_period_px(series, smooth=True, order=6, exclude_margin_px=250):
        if smooth:
            window_length = max(11, (len(series) // 50) * 2 + 1)
            window_length = min(window_length, len(series) - (1 - len(series) % 2))
            if window_length <= 3: window_length = 5
            if window_length % 2 == 0: window_length += 1
            sm = savgol_filter(series, window_length, polyorder=3)
        else:
            sm = series
        c = int(np.argmax(sm))
        mins_all = np.sort(argrelextrema(sm, np.less, order=order)[0])
        left = mins_all[mins_all < c - exclude_margin_px]
        right = mins_all[mins_all > c + exclude_margin_px]
        candidates = []
        if left.size >= 2: candidates.append(np.median(np.diff(left)))
        if right.size >= 2: candidates.append(np.median(np.diff(right)))
        if len(candidates) == 0: return None
        return int(float(np.mean(candidates)))


    # --- L标定流程 ---
    USE_PERIPHERAL_FOR_L = True
    _px_period_center = _estimate_pixel_period_px(norm_intensity) 
    _px_period_periph = _estimate_peripheral_period_px(norm_intensity, exclude_margin_px=250)
    _px_period = _px_period_periph if (USE_PERIPHERAL_FOR_L and _px_period_periph) else _px_period_center

    if _px_period and _px_period > 0:
        lam = keV2m(ener)
        observed_period_m = _px_period * detec_pixel_size
        L_calibrated = observed_period_m * d / lam
        print(f"--- L Calibration ---")
        print(f"  Method used: {'Peripheral Regions' if (USE_PERIPHERAL_FOR_L and _px_period_periph) else 'Central Fringe'}")
        print(f"  Estimated pixel period = {_px_period} px")
        print(f"  Observed physical period Δx = {observed_period_m*1e6:.3f} μm")
        print(f"  Calibrated L = {L_calibrated:.6f} m (initial guess was {L:.1f} m)")
        L = float(L_calibrated)
    else:
        print("[Warning] Failed to estimate pixel period automatically. Keeping initial L.")
        # 【【【MODIFIED: 返回 6 个值】】】
        return (d, np.nan, np.nan, None, central_idx, np.nan) 

    # 采用“数据驱动”的x：与CSV等长、以观测中心峰为零点
    x = (np.arange(len(pixels)) - central_idx) * detec_pixel_size + 1e-9

    def coh_inter_patt(x_local, a_local, d_local, L_local):
        lam = keV2m(ener)
        sinq_part = ((np.sin((np.pi * x_local * a_local) / (lam * L_local)) / 
                      ((np.pi * x_local * a_local) / (lam * L_local)))** 2)
        sinq_part = np.nan_to_num(sinq_part, nan=1)
        inter_pat = I_0 * (np.cos((np.pi * x_local * d_local) / (lam * L_local)) ** 2) * sinq_part
        return inter_pat

    # 图2：理想双缝干涉（完全相干）+ 极大/极小
    if show_plots:
        inter_pat = coh_inter_patt(x, a, d, L)
        max_vals = np.sort(argrelextrema(inter_pat, np.greater)[0])
        min_vals = np.sort(argrelextrema(inter_pat, np.less)[0])
        fig = plt.figure(figsize=(10, 6))
        ax1 = fig.add_subplot(111)
        ax1.plot(x, inter_pat, color='tab:blue', label='理想干涉 (完全相干)')
        ax1.plot(x[max_vals], inter_pat[max_vals], 'o', color='tab:orange', linestyle='none', label='Maxima')
        ax1.plot(x[min_vals], inter_pat[min_vals], 'o', color='tab:green', linestyle='none', label='Minima')
        ax1.set_xlabel('Position (m)')
        ax1.set_ylabel('Intensity (a.u.)')
        ax1.set_title(f'理想双缝干涉 (d={d*1e6:.1f} um)')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        plt.savefig(f"plot_02_ideal_{csv_filename}.png")
        plt.show()

    ##############################################################################
    # 高斯模型 (NSRL) 拟合
    ##############################################################################

    def gaussian_model_fit_func(x_data, A, mu, B, x_offset_m):
        """ 高斯模型 (NSRL) 的拟合函数。 """
        lam = keV2m(ener)
        x_shifted = x_data - x_offset_m
        cos_term_arg = (2 * np.pi * x_shifted * d) / (lam * L)
        fringe_term = 1.0 + mu * np.cos(cos_term_arg)
        env_arg = (np.pi * x_shifted * a) / (lam * L)
        envelope_term = (np.sinc(env_arg / np.pi))**2
        return A * fringe_term * envelope_term + B

    # --- 准备拟合数据 (关键：排除中心伪影) ---
    exclude_margin_px = 250  # 定义排除范围

    def _compute_window_and_mask_for_fit():
        """返回用于拟合的窗口 [s:e) 与排除中心区的有效掩码。"""
        period_px = (keV2m(ener) * L / d) / detec_pixel_size
        K = 8
        half = int(max(10, K * period_px))
        s = max(0, central_idx - half)
        e = min(len(norm_intensity), central_idx + half)
        left_end = max(s, central_idx - exclude_margin_px)
        right_start = min(e, central_idx + exclude_margin_px)
        idx = np.arange(len(norm_intensity))
        in_window = (idx >= s) & (idx < e)
        exclude_center = (idx >= left_end) & (idx < right_start)
        valid = in_window & (~exclude_center)
        return s, e, valid

    s, e, valid_mask = _compute_window_and_mask_for_fit()
    x_data_fit = x[valid_mask]  
    y_data_fit = norm_intensity[valid_mask] 

    if len(y_data_fit) < 10: # 如果有效数据点太少
        print("[错误] 排除中心伪影后，剩余数据点过少，无法拟合。")
        # 【【【MODIFIED: 返回 6 个值】】】
        return (d, np.nan, np.nan, None, central_idx, np.nan) 

    # --- 运行高斯拟合 ---
    print("\n--- 正在执行高斯模型 (NSRL) 拟合 ---")
    A_guess = np.max(y_data_fit) / 2.0  
    mu_guess = 0.5  
    B_guess = np.min(y_data_fit)  
    x_offset_guess = 0.0 
    initial_guesses = [A_guess, mu_guess, B_guess, x_offset_guess]
    bounds = (
        [0, 0, 0, -detec_pixel_size*L*10], # 最小值 (A, mu, B, x_offset)
        [np.inf, 1.0, np.inf, detec_pixel_size*L*10] # 最大值 (mu 不能超过 1.0)
    )

    # --- MODIFIED: 确保这些总是有值 ---
    V_fit = np.nan
    Lc_gauss_m = np.nan
    R2_fit = np.nan # 【【【NEW: 初始化 R2】】】
    residual_data_to_return = None 

    try:
        popt, pcov = curve_fit(
            gaussian_model_fit_func, 
            x_data_fit, 
            y_data_fit, 
            p0=initial_guesses, 
            bounds=bounds,
            maxfev=10000
        )
        
        A_fit, mu_fit, B_fit, x_offset_fit = popt
        V_fit = mu_fit  
        
        if V_fit <= 0 or V_fit >= 1:
            print(f"  [错误] 拟合的可见度 V = {V_fit:.6f} 超出 (0, 1) 范围。")
            Lc_gauss_m = np.nan
        else:
            Lc_gauss_m = np.sqrt( -d**2 / (2 * np.log(V_fit)) )

        # --- 【【【NEW: 总是计算 R2 (拟合优度) ***】】】 ---
        y_fit_in_region = gaussian_model_fit_func(x_data_fit, *popt)
        ss_res = np.sum((y_data_fit - y_fit_in_region) ** 2)
        ss_tot = np.sum((y_data_fit - np.mean(y_data_fit)) ** 2)
        R2_fit = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        # --- 【【【*** END OF NEW BLOCK ***】】】 ---

        # --- 打印拟合结果 ---
        print("--- 高斯模型 (NSRL) 拟合与计算结果 ---")
        print("  [拟合参数 (NSRL Eq. 10)]")
        print(f"  拟合振幅 A:        {A_fit:.6f}")
        print(f"  拟合可见度 V (μ):  {V_fit:.6f}")
        print(f"  拟合背景 B:        {B_fit:.6f}")
        print(f"  拟合中心偏移 x_off:  {x_offset_fit*1e6:.3f} μm")
        print("  ---")
        print("  [相干长度计算 (NSRL Eq. 9)]")
        print(f"  使用狭缝间距 d:    {d*1e6:.3f} μm")
        print(f"  使用可见度 V:    {V_fit:.6f}")
        print(f"  公式: Lc = sqrt(-d² / (2*ln(V)))")
        print(f"  高斯模型相干长度 Lc = {Lc_gauss_m * 1e6:.4f} μm")
        print("  ---")
        print("  [拟合质量]")
        print(f"  拟合优度 R² (在拟合区域内) = {R2_fit:.6f}")
        
        # --- 【【【*** NEW: 无条件计算残差 ***】】】 ---
        y_fit_full_gauss = gaussian_model_fit_func(x, A_fit, mu_fit, B_fit, x_offset_fit)
        residual = norm_intensity - y_fit_full_gauss
        residual_data_to_return = (pixels, residual) # 存储以供返回
        # --- 【【【*** END OF NEW BLOCK ***】】】 ---

        if show_plots:
            # (R2_fit 已在上面计算)

            # 创建2x1子图
            fig, (ax1, ax2) = plt.subplots(
                2, 1, 
                figsize=(12, 9), 
                sharex=True, 
                gridspec_kw={'height_ratios': [3, 1]} 
            )
            fig.suptitle(f'高斯模型拟合 (NSRL) vs 观测值 (d={d*1e6:.1f} um)', fontsize=16)

            # --- 1. 顶部图 (ax1): 主拟合图 ---
            ax1.plot(pixels, norm_intensity, color='red', label='观测值 (CSV)', alpha=0.7)
            ax1.plot(pixels, y_fit_full_gauss, color='k', 
                     label=f'高斯模型拟合 (NSRL)\n'
                           f'V(μ) = {V_fit:.4f}, Lc = {Lc_gauss_m * 1e6:.3f} μm\n'
                           f'R² (拟合区域内) = {R2_fit:.4f}')
            
            ax1.axvspan(pixels[central_idx - exclude_margin_px], 
                        pixels[central_idx + exclude_margin_px], 
                        color='gray', alpha=0.12, label='排除拟合的中心区域(伪影)')
            
            ax1.set_ylabel('Intensity (a.u.)')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            ax1.set_title("主拟合图") 

            # --- 2. 底部图 (ax2): 残差图 ---
            # (residual 变量已在上面计算)
            ax2.plot(pixels, residual, '.-', color='gray', label='残差 (观测值 - 拟合值)', markersize=3, lw=0.5)
            ax2.axhline(0, color='red', linestyle='--', lw=1, label='y=0 (完美拟合)')
            
            ax2.axvspan(pixels[central_idx - exclude_margin_px], 
                        pixels[central_idx + exclude_margin_px], 
                        color='gray', alpha=0.12)
            
            ax2.set_ylabel('残差 (a.u.)')
            ax2.set_xlabel('Pixel Number')
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc='upper right')
            ax2.set_title("残差图 (观测值 - 拟合值)") 
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.95]) 
            plt.savefig(f"plot_03_fit_and_residual_{csv_filename}.png")
            plt.show()
        
    except RuntimeError as e:
        print(f"\n[!!!] 高斯模型拟合失败: {e}")
        pass # V_fit, Lc_gauss_m, R2_fit, residual_data_to_return 保持为 np.nan/None

    ###############################################################################
    # (省略了已注释掉的诊断函数... calculate_visibility, etc.)
    ###############################################################################
    
    # ... (print_L_calculation_summary 函数定义) ...
    def print_L_calculation_summary():
        lam = keV2m(ener)
        USE_PERI = bool(globals().get('USE_PERIPHERAL_FOR_L', False))
        px_center = globals().get('_px_period_center')
        px_periph = globals().get('_px_period_periph')
        px_used = globals().get('_px_period') 
        src = 'peripheral' if (USE_PERI and px_periph) else 'central'
        px_period_used = px_used
        delta_x_m = px_period_used * detec_pixel_size if px_period_used else None
        print('\n[CalibSummary][L from fringe period]')
        print(f'  source = {src}')
        if px_center:
            print(f'  center-based period = {px_center} px')
        if px_periph:
            print(f'  peripheral-based period = {px_periph} px')
        if delta_x_m is not None:
            print(f'  Δx = period * pixel_size = {px_period_used} * {detec_pixel_size:.6e} m = {delta_x_m:.6e} m ({delta_x_m*1e6:.3f} μm)')
            print(f'  L = Δx * d / λ = {delta_x_m:.6e} * {d:.6e} / {lam:.6e}')
            print(f'  \t=> L = {L:.6f} m (current)')
        else:
            print('  WARNING: pixel period undefined; cannot derive L.')

    # 打印 L 标定总结
    print_L_calculation_summary()
    
    print(f"\n--- 完成分析: {csv_filename} ---")
    
    # --- 【【【*** MODIFIED: 确保总能返回 6 个值 ***】】】 ---
    return (d, V_fit, Lc_gauss_m, residual_data_to_return, central_idx, R2_fit)
    ###############################################################################


###############################################################################
# 【【【*** 主执行程序 (已为新实验修改) ***】】】
###############################################################################

def gaussian_ccf_model(d_array, Lc):
    """
    高斯相干函数(CCF)的理论模型。
    V(d) = exp(-d^2 / (2*Lc^2))
    (*** 注意：在此次扫描实验中，此函数不再用于最终拟合 ***)
    """
    return np.exp(-d_array**2 / (2 * Lc**2))

if __name__ == "__main__":
    
    # 1. 定义新的任务列表 (d 固定, base_pos 变化)
    # (d_um 都是 5.0, base_pos_um 来自文件名)
    JOBS = [
        {'file': '5um 73.30_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.30},
        {'file': '5um 73.40_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.40},
        {'file': '5um 73.45_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.45},
        {'file': '5um 73.55_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.55},
        {'file': '5um 73.60_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.60},
        {'file': '5um 73.65_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.65},
        {'file': '5um 73.70_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.70},
        {'file': '5um 73.75_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.75},
        {'file': '5um 73.80_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.80},
        {'file': '5um 73.85_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.85},
        {'file': '5um 73.90_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 73.90},
        {'file': '5um 74.00_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 74.00},
        {'file': '5um 74.10_profile_v_avg.csv', 'd_um': 5.0, 'base_pos_um': 74.10},
    ]
    
    all_results = []
    
    # 2. 准备新的变量来存储结果
    base_positions_um = []
    fitted_visibilities = []
    individual_Lc_values_um = [] # <-- 用于存储表观 Lc
    comparison_residuals = [] # <-- 用于存储残差数据
    all_central_indices = [] # 【【【NEW: 存储中心位置】】】
    all_R2_values = []       # 【【【NEW: 存储 R2 值】】】
    
    # 3. 循环执行所有任务
    SHOW_PLOTS_PER_FILE = False # *** 建议设为 False，避免弹出 13 个图 ***
    
    # --- 【【【*** 修正了文件检查的路径逻辑 ***】】】 ---
    print("--- GANG 正在检查所需的 CSV 文件 ---")
    
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_dir = os.getcwd() 
        
    print(f"--- 脚本将从以下目录查找 CSV: {script_dir} ---")
        
    files_found = True
    for job in JOBS:
        full_path_to_check = os.path.join(script_dir, job['file'])
        if not os.path.exists(full_path_to_check):
            print(f"[错误] 找不到文件: {full_path_to_check}")
            files_found = False
    
    if not files_found:
        print("\n[!!!] 缺少一个或多个 CSV 文件。请将它们放在脚本所在的目录中。")
        print("脚本将退出。")
    else:
        print("所有 CSV 文件均已找到。开始分析...")
        
        for job in JOBS:
            result_tuple = analyze_fringe_data(
                csv_filename=job['file'], 
                slit_separation_d=job['d_um'] * 1e-6, 
                show_plots=SHOW_PLOTS_PER_FILE
            )
            all_results.append(result_tuple)
            
            # --- 【【【*** NEW: 解包并收集扫描结果 (6个值) ***】】】 ---
            d_m, V_fit, Lc_m, residual_data, central_idx, R2_fit = result_tuple

            # 收集 R2 和 central_idx (即使拟合失败也收集，用于绘图)
            all_central_indices.append(central_idx)
            all_R2_values.append(R2_fit)
            base_positions_um.append(job['base_pos_um']) # 总是添加，以保持列表长度一致

            if np.isfinite(V_fit) and np.isfinite(Lc_m):
                # 4. 收集成功的拟合结果
                fitted_visibilities.append(V_fit)
                individual_Lc_values_um.append(Lc_m * 1e6) # 收集 Lc 值 (转为 um)
                
                # 【【【NEW: 打印 R2】】】
                print(f"  - 基座: {job['base_pos_um']} um, V_fit = {V_fit:.4f}, 表观 Lc = {Lc_m*1e6:.3f} um, R² = {R2_fit:.4f}")
                
                if residual_data is not None:
                    comparison_residuals.append({
                        'd_um': job['d_um'], # 存储 d 以供参考
                        'base_pos_um': job['base_pos_um'], # 存储基座位置
                        'pixels': residual_data[0],
                        'residual': residual_data[1]
                    })
            else:
                # 即使拟合失败，也填充占位符，以保持列表对齐
                fitted_visibilities.append(np.nan)
                individual_Lc_values_um.append(np.nan)
                print(f"  - 基座: {job['base_pos_um']} um: 拟合失败")

            # --- 【【【*** END OF NEW BLOCK ***】】】 ---

            
        print(f"\n{'='*80}")
        print("--- 扫描分析完成 - 开始最终总结 ---")
        print(f"{'='*80}")

        # 【【【*** 5. (已删除) 方法 A: 平均值法 ***】】】
        # 【【【*** 6. (已删除) 方法 B: 全局 CCF 拟合法 ***】】】
        
        # --- 【【【*** 7. NEW: 绘制扫描结果图 ***】】】 ---
        
        if len(base_positions_um) > 0:
            
            # 为了让绘图更美观，按基座位置排序
            # (注意：由于我们现在有 nan，排序和绘图需要处理 nan)
            valid_fit_indices = ~np.isnan(fitted_visibilities)
            
            sorted_pos = np.array(base_positions_um)
            sorted_vis = np.array(fitted_visibilities)
            sorted_Lc = np.array(individual_Lc_values_um)
            sorted_R2 = np.array(all_R2_values)
            
            # --- 图 1: V (可见度) vs. 基座位置 ---
            plt.figure(figsize=(10, 6))
            plt.plot(sorted_pos[valid_fit_indices], sorted_vis[valid_fit_indices], 'o-', ms=8, 
                     label=f'扫描数据 (d = {JOBS[0]["d_um"]:.1f} um)')
            plt.xlabel('基座扫描位置 (μm)')
            plt.ylabel('拟合的可见度 V (μ_fit)')
            plt.title(f'空间相干性扫描 (d = {JOBS[0]["d_um"]:.1f} um 固定)')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.savefig("plot_NEW_coherence_scan_d5um.png")
            plt.show()
            print("已保存图表 1: plot_NEW_coherence_scan_d5um.png")
            
            # --- 图 2: 表观 Lc vs. 基座位置 ---
            plt.figure(figsize=(10, 6))
            plt.plot(sorted_pos[valid_fit_indices], sorted_Lc[valid_fit_indices], 'o-', ms=8, color='orange', 
                     label=f'扫描数据 (d = {JOBS[0]["d_um"]:.1f} um)')
            plt.xlabel('基座扫描位置 (μm)')
            plt.ylabel(f'表观相干长度 Lc (μm) [d={JOBS[0]["d_um"]:.1f}um]') 
            plt.title(f'表观 Lc vs. 基座位置 (d = {JOBS[0]["d_um"]:.1f} um 固定)') 
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.savefig("plot_NEW_Lc_scan_d5um.png") 
            plt.show()
            print("已保存图表 2: plot_NEW_Lc_scan_d5um.png")

            # --- 【【【NEW: 图 3: R² (拟合优度) vs. 基座位置】】】 ---
            plt.figure(figsize=(10, 6))
            plt.plot(sorted_pos[valid_fit_indices], sorted_R2[valid_fit_indices], 'o-', ms=8, color='green', 
                     label=f'拟合优度 (d = {JOBS[0]["d_um"]:.1f} um)')
            plt.xlabel('基座扫描位置 (μm)')
            plt.ylabel(f'拟合优度 R²') 
            plt.title(f'R² vs. 基座位置 (d = {JOBS[0]["d_um"]:.1f} um 固定)') 
            plt.ylim(min(0.8, np.nanmin(sorted_R2)-0.05), 1.05) # 设置 Y 轴范围，更好地查看
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.savefig("plot_NEW_R_squared_scan_d5um.png") 
            plt.show()
            print("已保存图表 3: plot_NEW_R_squared_scan_d5um.png")
            
        else:
            print("没有足够的有效数据点来绘图。")
        
        # --- 【【【*** 8. (保留并修正) 绘制残差对比图 ***】】】 ---
        if len(comparison_residuals) > 0:
            print("\n--- 正在生成残差对比图 ---")
            
            # --- 图 1: 全范围 ---
            plt.figure(figsize=(12, 7))
            num_lines = len(comparison_residuals)
            colors = plt.cm.viridis(np.linspace(0, 1, num_lines))
            
            for i, res_data in enumerate(comparison_residuals):
                pos_val = res_data['base_pos_um']
                plt.plot(res_data['pixels'], res_data['residual'], 
                         label=f"BasePos = {pos_val:.2f} um 残差", 
                         lw=1.0, alpha=0.7, color=colors[i])
            
            plt.axhline(0, color='k', linestyle='--', lw=1)
            plt.xlabel('Pixel Number')
            plt.ylabel('残差 (观测值 - 拟合值)')
            plt.title('所有实验的残差对比图 (全范围)') 
            plt.legend(fontsize='x-small', loc='center left', bbox_to_anchor=(1, 0.5))
            plt.grid(True, alpha=0.3)
            plt.tight_layout(rect=[0, 0, 0.85, 1])
            plt.savefig("plot_08_residual_comparison_FULL.png")
            print("已保存全范围的残差图: plot_08_residual_comparison_FULL.png")
            plt.show() 
            
            # --- 【【【MODIFIED: 图 2: 动态放大的伪影区域】】】 ---
            plt.figure(figsize=(12, 7)) 
            
            for i, res_data in enumerate(comparison_residuals):
                pos_val = res_data['base_pos_um']
                plt.plot(res_data['pixels'], res_data['residual'], 
                         label=f"BasePos = {pos_val:.2f} um 残差", 
                         lw=1.0, alpha=0.7, color=colors[i])

            plt.axhline(0, color='k', linestyle='--', lw=1)
            plt.xlabel('Pixel Number')
            plt.ylabel('残差 (观测值 - 拟合值)')
            plt.title('所有实验的残差对比图 (动态放大伪影区域)') 
            plt.legend(fontsize='x-small', loc='center left', bbox_to_anchor=(1, 0.5))
            plt.grid(True, alpha=0.3)
            
            # --- 【【【NEW: 动态计算 X 轴范围】】】 ---
            try:
                min_center = np.nanmin(all_central_indices)
                max_center = np.nanmax(all_central_indices)
                margin = 350 # (比排除的 250 稍大)
                plt.xlim(min_center - margin, max_center + margin) 
                print(f"  动态设置 X 轴范围为: ({min_center - margin}, {max_center + margin})")
            except Exception as e:
                print(f"  [警告] 无法动态设置 X 轴: {e}。退回固定范围。")
                plt.xlim(750, 1250)
            # --- 【【【END OF NEW BLOCK】】】 ---
            
            plt.ylim(-0.005, 0.025) 
            
            plt.tight_layout(rect=[0, 0, 0.85, 1])
            plt.savefig("plot_08_residual_comparison_ZOOMED.png")
            print("已保存(修正后的)放大的残差图: plot_08_residual_comparison_ZOOMED.png")
            
            plt.show() 
            
        # --- 【【【*** END OF NEW BLOCK ***】】】 ---
