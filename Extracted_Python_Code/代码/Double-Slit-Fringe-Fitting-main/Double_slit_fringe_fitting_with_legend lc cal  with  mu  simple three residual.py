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
    
    # --- 【【【*** 恢复了原始的路径逻辑 ***】】】 ---
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_dir = os.getcwd() 
        
    csv_file_path = os.path.join(script_dir, csv_filename)
    # --- 【【【*** END OF MODIFIED BLOCK ***】】】 ---

    if not os.path.exists(csv_file_path):
        print(f"错误：找不到文件 {csv_file_path}")
        return (slit_separation_d, np.nan, np.nan, None) # --- MODIFIED: 返回 4 个值

    img_data = pd.read_csv(csv_file_path)

    pixels = np.array(img_data['Distance_(_)'])
    counts = np.array(img_data['Gray_Value'])

    norm_intensity = counts / np.linalg.norm(counts)
    central_idx = int(np.argmax(norm_intensity))  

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
        return (d, np.nan, np.nan, None) # --- MODIFIED: 返回 4 个值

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
        return (d, np.nan, np.nan, None) # --- MODIFIED: 返回 4 个值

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
    residual_data_to_return = None # --- NEW ---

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
        
        # --- 【【【*** NEW: 无条件计算残差 ***】】】 ---
        y_fit_full_gauss = gaussian_model_fit_func(x, A_fit, mu_fit, B_fit, x_offset_fit)
        residual = norm_intensity - y_fit_full_gauss
        residual_data_to_return = (pixels, residual) # 存储以供返回
        # --- 【【【*** END OF NEW BLOCK ***】】】 ---

        # --- 【【【*** MODIFIED: 使用已计算的残差 ***】】】 ---
        if show_plots:
            ss_res = np.sum((y_data_fit - gaussian_model_fit_func(x_data_fit, *popt)) ** 2)
            ss_tot = np.sum((y_data_fit - np.mean(y_data_fit)) ** 2)
            R2_fit = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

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
        # --- 【【【*** END OF MODIFIED BLOCK ***】】】 ---
        
    except RuntimeError as e:
        print(f"\n[!!!] 高斯模型拟合失败: {e}")
        pass # V_fit, Lc_gauss_m, residual_data_to_return 保持为 np.nan/None

    ###############################################################################
    # 【【【*** START OF PRESERVED BLOCK (NOW COMMENTED) ***】】】
    ###############################################################################
    
    # ... (calculate_visibility 函数定义) ...
    def calculate_visibility(norm_intensity, use_smoothing=True):
        if use_smoothing:
            window_length = max(11, (len(norm_intensity) // 50) * 2 + 1)
            window_length = min(window_length, len(norm_intensity) - (1 - len(norm_intensity) % 2))
            if window_length <= 3: window_length = 5
            if window_length % 2 == 0: window_length += 1
            smooth_intensity = savgol_filter(norm_intensity, window_length, polyorder=3)
        else:
            smooth_intensity = norm_intensity
        minima = np.sort(argrelextrema(smooth_intensity, np.less, order=6)[0])
        maxima = np.sort(argrelextrema(smooth_intensity, np.greater, order=6)[0])
        if len(maxima) == 0 or len(minima) == 0: return 0
        central_peak_idx = int(np.argmax(smooth_intensity))
        left_min_candidates = minima[minima < central_peak_idx]
        right_min_candidates = minima[minima > central_peak_idx]
        if len(left_min_candidates) == 0 and len(right_min_candidates) == 0: return 0
        left_min_idx = left_min_candidates[-1] if len(left_min_candidates) > 0 else None
        right_min_idx = right_min_candidates[0] if len(right_min_candidates) > 0 else None
        Imax = float(norm_intensity[central_peak_idx])
        if left_min_idx is not None and right_min_idx is not None:
            Imin = float((norm_intensity[left_min_idx] + norm_intensity[right_min_idx]) / 2.0)
        elif left_min_idx is not None:
            Imin = float(norm_intensity[left_min_idx])
        else:
            Imin = float(norm_intensity[right_min_idx])
        visibility = (Imax - Imin) / (Imax + Imin)
        if show_plots:
            plt.figure(figsize=(10, 6))
            plt.plot(pixels, norm_intensity, color='tab:blue', label='观测值 (CSV)')
            plt.plot(pixels, smooth_intensity, '--', color='orange', alpha=0.7, label='平滑后 (用于寻峰)')
            plt.plot(pixels[central_peak_idx], norm_intensity[central_peak_idx], 'ro', ms=7, label='中心峰 (使用)')
            if left_min_idx is not None:
                plt.plot(pixels[left_min_idx], norm_intensity[left_min_idx], 'go', ms=7, label='左侧谷 (使用)')
            if right_min_idx is not None:
                plt.plot(pixels[right_min_idx], norm_intensity[right_min_idx], 'mo', ms=7, label='右侧谷 (使用)')
            if left_min_idx is not None and right_min_idx is not None:
                pixel_period = None
                try:
                    if '_px_period' in globals() and _px_period is not None: pixel_period = int(_px_period)
                except Exception: pixel_period = None
                if pixel_period is None: pixel_period = int(abs(right_min_idx - left_min_idx))
                phys_period_um = pixel_period * detec_pixel_size * 1e6
                y_level = np.min(norm_intensity) + 0.15 * (np.max(norm_intensity) - np.min(norm_intensity))
                plt.annotate('', xy=(pixels[left_min_idx], y_level), xytext=(pixels[right_min_idx], y_level),
                             arrowprops=dict(arrowstyle='<->', color='gray', lw=1.5))
                plt.text((pixels[left_min_idx] + pixels[right_min_idx]) / 2.0,
                         y_level + 0.02 * (np.max(norm_intensity) - np.min(norm_intensity)),
                         f'{pixel_period} px (~{phys_period_um:.2f} μm)',
                         color='gray', ha='center', va='bottom')
                plt.plot([], [], ' ', label=f'可见度 V (来自观测值) = {visibility:.3f}')
                plt.plot([], [], ' ', label=f'Pixel period ≈ {pixel_period} px (~{phys_period_um:.2f} μm)')
            else:
                plt.plot([], [], ' ', label=f'可见度 V (来自观测值) = {visibility:.3f}')
            plt.xlabel('Pixel Number')
            plt.ylabel('Intensity (a.u.)')
            plt.title('条纹可见度估算 (来自观测数据)')
            ax = plt.gca()
            y0, y1 = ax.get_ylim()
            y_range = y1 - y0
            ax.set_ylim(y0, y1 + 0.25 * y_range)
            y0, y1 = ax.get_ylim()
            y_range = y1 - y0
            text_y_max = y1 - 0.06 * y_range
            text_y_min = y1 - 0.14 * y_range
            if len(maxima) >= 2:
                max_dxs = np.diff(pixels[maxima])
                for i, dx in enumerate(max_dxs):
                    mid_x = 0.5 * (pixels[maxima[i]] + pixels[maxima[i + 1]])
                    ax.text(mid_x, text_y_max, f"Δx(max)={dx:.2f}", color='red', ha='center',
                            va='center', fontsize=8, rotation=90)
            if len(minima) >= 2:
                min_dxs = np.diff(pixels[minima])
                for i, dx in enumerate(min_dxs):
                    mid_x = 0.5 * (pixels[minima[i]] + pixels[minima[i + 1]])
                    ax.text(mid_x, text_y_min, f"Δx(min)={dx:.2f}", color='green', ha='center',
                            va='center', fontsize=8, rotation=90)
            plt.legend(loc='upper right')
            plt.grid(True, alpha=0.3)
            plt.savefig(f"plot_05_diag_visibility_{csv_filename}.png")
            plt.show()
        return float(visibility)

    # ... (analyze_peripheral_period_and_envelope 函数定义) ...
    def analyze_peripheral_period_and_envelope(series, order=6, smooth=True, exclude_margin_px=None):
        if smooth:
            window_length = max(11, (len(series) // 50) * 2 + 1)
            window_length = min(window_length, len(series) - (1 - len(series) % 2))
            if window_length <= 3: window_length = 5
            if window_length % 2 == 0: window_length += 1
            s_series = savgol_filter(series, window_length, polyorder=3)
        else:
            s_series = series
        c = int(np.argmax(s_series))
        if exclude_margin_px is not None:
            margin = int(max(1, exclude_margin_px))
        else:
            margin = int(max(30, 0.22 * len(series))) # 默认 0.22 
        left_end = max(0, c - margin)
        right_start = min(len(series) - 1, c + margin)
        all_maxima = np.sort(argrelextrema(s_series, np.greater, order=order)[0])
        all_minima = np.sort(argrelextrema(s_series, np.less, order=order)[0])
        peri_maxima = np.concatenate([all_maxima[all_maxima < left_end], all_maxima[all_maxima > right_start]])
        peri_minima = np.concatenate([all_minima[all_minima < left_end], all_minima[all_minima > right_start]])
        periods_px = []
        if len(peri_maxima) >= 2:
            periods_px.append(float(np.median(np.diff(pixels[peri_maxima]))))
        if len(peri_minima) >= 2:
            periods_px.append(float(np.median(np.diff(pixels[peri_minima]))))
        period_px_peripheral = float(np.mean(periods_px)) if len(periods_px) > 0 else None
        
        if show_plots:
            upper_env = None
            lower_env = None
            if len(peri_maxima) >= 4:
                try:
                    spl_up = UnivariateSpline(pixels[peri_maxima], series[peri_maxima], s=len(peri_maxima)*1e-2)
                    upper_env = spl_up(pixels)
                except Exception: upper_env = None
            if len(peri_minima) >= 4:
                try:
                    spl_lo = UnivariateSpline(pixels[peri_minima], series[peri_minima], s=len(peri_minima)*1e-2)
                    lower_env = spl_lo(pixels)
                except Exception: lower_env = None
            plt.figure(figsize=(10, 6))
            plt.plot(pixels, series, color='tab:blue', label='观测值 (CSV)')
            plt.plot(pixels, s_series, '--', color='orange', alpha=0.5, label='平滑后')
            plt.axvspan(pixels[left_end], pixels[right_start], color='gray', alpha=0.12, label='排除中心区域')
            if upper_env is not None:
                plt.plot(pixels, upper_env, '--', color='dimgray', lw=1.5, label='上包络 (边缘拟合)')
            if lower_env is not None:
                plt.plot(pixels, lower_env, '--', color='dimgray', lw=1.5, label='下包络 (边缘拟合)')
            if period_px_peripheral is not None:
                period_um = period_px_peripheral * detec_pixel_size * 1e6
                plt.plot([], [], ' ', label=f'边缘周期 ≈ {period_px_peripheral:.0f} px (~{period_um:.2f} μm)')
            plt.xlabel('Pixel Number')
            plt.ylabel('Intensity (a.u.)')
            plt.title('基于边缘的周期和包络 (忽略中心异常)')
            plt.grid(True, alpha=0.3)
            plt.legend(loc='upper right')
            plt.savefig(f"plot_06_diag_peripheral_{csv_filename}.png")
            plt.show()
        return period_px_peripheral

    # ... (plot_theoretical_envelope_comparison 函数定义) ...
    def plot_theoretical_envelope_comparison():
        sigma_x_mm = 3.0 / 2.58
        sigma_y_mm = 1.0 / 2.58
        sigma_x_m = sigma_x_mm * 1e-3
        lam = keV2m(ener)
        x_physical = (pixels - central_idx) * detec_pixel_size
        sinc_arg = (np.pi * x_physical * a) / (lam * L)
        simple_envelope = (np.sinc(sinc_arg / np.pi)) ** 2
        R_source_m = 3.0
        effective_sigma_x = sigma_x_m * (R_source_m + L) / R_source_m
        effective_slit_width = np.sqrt(a**2 + (effective_sigma_x)**2)
        conv_sinc_arg = (np.pi * x_physical * effective_slit_width) / (lam * L)
        gaussian_envelope = (np.sinc(conv_sinc_arg / np.pi)) ** 2
        simple_envelope = simple_envelope / np.max(simple_envelope) * np.max(norm_intensity)
        gaussian_envelope = gaussian_envelope / np.max(gaussian_envelope) * np.max(norm_intensity)
        if show_plots:
            plt.figure(figsize=(12, 8))
            plt.plot(pixels, norm_intensity, color='tab:blue', label='观测值 (CSV)', alpha=0.7)
            plt.plot(pixels, simple_envelope, '--', color='red', lw=2.0, label=f'简单单缝包络 (a={a*1e6:.1f} μm)')
            plt.plot(pixels, gaussian_envelope, '--', color='purple', lw=2.5, label=f'高斯源包络 (σ={sigma_x_mm:.1f}×{sigma_y_mm:.1f}mm)')
            info_text = f'高斯源: 3×1mm (99% range)\n有效狭缝宽度: {effective_slit_width*1e6:.1f} μm\nR={R_source_m:.1f}m, L={L:.3f}m'
            plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes, verticalalignment='top', fontsize=9,
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            eq_text = ('简单包络:  I_env(x) = I0 · sinc^2(π a x / (λ L))\n'
                       '高斯包络: I_env(x) ≈ I0 · sinc^2(π a_eff x / (λ L))\n'
                       f'a = {a*1e6:.1f} μm,  a_eff = {effective_slit_width*1e6:.1f} μm')
            plt.text(0.98, 0.02, eq_text, transform=plt.gca().transAxes, horizontalalignment='right', 
                     verticalalignment='bottom', fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
            plt.xlabel('Pixel Number')
            plt.ylabel('Intensity (a.u.)')
            plt.title('对比: 理论包络 vs 数据拟合包络 (含高斯源)')
            plt.grid(True, alpha=0.3)
            plt.legend(loc='upper right')
            plt.tight_layout()
            plt.savefig(f"plot_07_diag_envelope_{csv_filename}.png")
            plt.show()
        print(f"[Gaussian Source Analysis]")
        print(f"  Source size: 3×1mm (99% range)")
        print(f"  Gaussian σ: {sigma_x_mm:.2f}×{sigma_y_mm:.2f} mm")
        print(f"  Effective σ at slit: {effective_sigma_x*1e6:.1f} μm")
        print(f"  Original slit width: {a*1e6:.1f} μm")
        print(f"  Effective slit width: {effective_slit_width*1e6:.1f} μm")

    # --- 【【【*** MODIFIED: 注释掉了用户指定的诊断图 ***】】】 ---
    # --- 执行诊断图 ---
    if show_plots:
        print("\n--- 正在生成原始数据的诊断图 ---")
        
        # V_obs_raw = calculate_visibility(norm_intensity)
        # print(f'The visibility (from raw data, centered) is {V_obs_raw}')
        
        # peripheral_period_px = analyze_peripheral_period_and_envelope(norm_intensity, exclude_margin_px=250)
        # if peripheral_period_px is not None:
        #     print(f"[Peripheral] Estimated period ≈ {peripheral_period_px:.2f} px (~{peripheral_period_px*detec_pixel_size*1e6:.2f} μm)")
        # else:
        #     print("[Peripheral] Failed to estimate period from peripheral regions.")
        
        # plot_theoretical_envelope_comparison()
        
        print("... 已跳过 'calculate_visibility', 'analyze_peripheral_period_and_envelope', 'plot_theoretical_envelope_comparison' 诊断图。")
    # --- 【【【*** END OF MODIFIED BLOCK ***】】】 ---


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
    
    # --- 【【【*** MODIFIED: 确保总能返回 4 个值 ***】】】 ---
    return (d, V_fit, Lc_gauss_m, residual_data_to_return)
    ###############################################################################


###############################################################################
# 【【【*** 主执行程序 ***】】】
###############################################################################

def gaussian_ccf_model(d_array, Lc):
    """
    高斯相干函数(CCF)的理论模型。
    V(d) = exp(-d^2 / (2*Lc^2))
    """
    return np.exp(-d_array**2 / (2 * Lc**2))

if __name__ == "__main__":
    
    # 1. 定义任务列表
    JOBS = [
        {'file': 'roll-rock 5um_profile.csv', 'd_um': 5.0},
        {'file': 'roll-rock 10um_profile.csv', 'd_um': 10.0},
        {'file': 'roll-rock 15um_profile.csv', 'd_um': 15.0},
    ]
    
    all_results = []
    
    # 2. 循环执行所有任务
    SHOW_PLOTS_PER_FILE = True 
    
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
            
        print(f"\n{'='*80}")
        print("--- 批量分析完成 - 开始最终总结 ---")
        print(f"{'='*80}")

        # 3. 收集有效数据 (d, V)
        d_values = []
        V_values = []
        individual_Lcs_um = []
        comparison_residuals = [] # --- 【【【*** NEW: 存储残差数据 ***】】】 ---
        
        print("  [单个文件拟合结果总结]")
        # --- 【【【*** MODIFIED: 解包 4 个值 ***】】】 ---
        for (d_m, V, Lc_m, residual_data) in all_results:
            d_um = d_m * 1e6
            if np.isfinite(V) and np.isfinite(Lc_m):
                d_values.append(d_m)
                V_values.append(V)
                individual_Lcs_um.append(Lc_m * 1e6)
                print(f"  - d = {d_um:2.0f} um: V_fit = {V:.4f}  =>  Individual Lc = {Lc_m*1e6:.3f} um")
                
                # --- 【【【*** NEW: 收集残差数据 ***】】】 ---
                if residual_data is not None:
                    comparison_residuals.append({
                        'd_um': d_um,
                        'pixels': residual_data[0],
                        'residual': residual_data[1]
                    })
                # --- 【【【*** END OF NEW BLOCK ***】】】 ---
                
            else:
                print(f"  - d = {d_um:2.0f} um: 拟合失败")

        # 【【【*** 方法 A (平均值法) ***】】】
        if len(individual_Lcs_um) > 0:
            avg_Lc_um = np.mean(individual_Lcs_um)
            std_Lc_um = np.std(individual_Lcs_um)
            rel_std_percent = (std_Lc_um / avg_Lc_um) * 100 if avg_Lc_um > 0 else 0.0
            
            print("\n  [方法 A: 平均值法 (NSRL 论文方法)]")
            print(f"  单独计算的 Lc 值 (μm): {[round(lc, 3) for lc in individual_Lcs_um]}")
            print(f"  =============================================")
            print(f"  平均相干长度 Lc = {avg_Lc_um:.4f} μm")
            print(f"  =============================================")
            print(f"  标准差 (Std Dev) = {std_Lc_um:.4f} μm")
            print(f"  相对标准偏差 (RSD) = {rel_std_percent:.2f} %")
        else:
            print("\n  [方法 A: 平均值法 (NSRL 论文方法)]")
            print("  没有足够的有效数据点来计算平均值。")
            avg_Lc_um = np.nan
                
        # 【【【*** 方法 B: 全局 CCF 拟合法 ***】】】
        print("\n  [方法 B: 全局 CCF 拟合法]")
        if len(d_values) < 2:
            print("  [!!!] 最终 CCF 拟合失败：有效的拟合结果少于2个。")
        else:
            d_values = np.array(d_values)
            V_values = np.array(V_values)
            
            # 4. 执行最终的 CCF 拟合
            try:
                initial_Lc_guess = avg_Lc_um * 1e-6 if not np.isnan(avg_Lc_um) else 6e-6 
            except Exception:
                initial_Lc_guess = 6e-6 
                
            try:
                popt_ccf, pcov_ccf = curve_fit(
                    gaussian_ccf_model, 
                    d_values, 
                    V_values, 
                    p0=[initial_Lc_guess],
                    bounds=([0], [np.inf]) 
                )
                
                final_Lc_m = popt_ccf[0]
                final_Lc_um = final_Lc_m * 1e6
                
                # 计算 R²
                V_fit_ccf = gaussian_ccf_model(d_values, final_Lc_m)
                ss_res = np.sum((V_values - V_fit_ccf) ** 2)
                ss_tot = np.sum((V_values - np.mean(V_values)) ** 2)
                R2_ccf = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

                print(f"  拟合 {len(d_values)} 个 (d, V) 数据点")
                print(f"  最终 CCF 拟合 R²:     {R2_ccf:.6f}")
                print(f"  =============================================")
                print(f"  最终 CCF 拟合相干长度 Lc = {final_Lc_um:.4f} um")
                print(f"  =============================================")
                
                # 5. 绘制最终 CCF 曲线
                plt.figure(figsize=(10, 6))
                plt.plot(d_values * 1e6, V_values, 'o', ms=8, 
                         label='数据点 (来自单个拟合的 V 值)')
                
                d_smooth = np.linspace(0, np.max(d_values) * 1.1, 200)
                V_smooth = gaussian_ccf_model(d_smooth, final_Lc_m)
                
                plt.plot(d_smooth * 1e6, V_smooth, '-', 
                         label=f'高斯 CCF 拟合 (方法 B)\n$V(d) = \exp(-d^2 / (2 \cdot L_c^2))$\n'
                               f'$L_c = {final_Lc_um:.3f}$ μm (R² = {R2_ccf:.4f})')
                
                if not np.isnan(avg_Lc_um): 
                    V_avg_curve = gaussian_ccf_model(d_smooth, avg_Lc_um * 1e-6)
                    plt.plot(d_smooth * 1e6, V_avg_curve, '--', color='gray',
                             label=f'平均值法 (方法 A)\n$L_c = {avg_Lc_um:.3f}$ μm (RSD = {rel_std_percent:.1f}%)')

                
                plt.xlabel('Slit Separation d (μm)')
                plt.ylabel('Visibility V (μ_fit)')
                plt.title('最终高斯相干函数 (CCF) 拟合对比')
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.savefig("plot_04_final_CCF_fit.png")
                plt.show()

            except RuntimeError as e:
                print(f"\n[!!!] 最终 CCF 拟合失败: {e}")
                
        
# --- 【【【*** NEW: 第 6 步 - 绘制残差对比图 ***】】】 ---
        if len(comparison_residuals) > 0:
            print("\n--- 正在生成残差对比图 ---")
            
            # --- 图 1: 全范围 ---
            plt.figure(figsize=(12, 7))
            styles = {5.0: '-', 10.0: '--', 15.0: ':'}
            alphas = {5.0: 0.6, 10.0: 0.8, 15.0: 1.0} 
            
            for res_data in comparison_residuals:
                d_val = res_data['d_um']
                plt.plot(res_data['pixels'], res_data['residual'], 
                         label=f"d = {d_val:.0f} um 残差", 
                         linestyle=styles.get(d_val, '-'), 
                         lw=1.0, 
                         alpha=alphas.get(d_val, 0.8))
            
            plt.axhline(0, color='k', linestyle='--', lw=1)
            plt.xlabel('Pixel Number')
            plt.ylabel('残差 (观测值 - 拟合值)')
            plt.title('所有实验的残差对比图 (全范围)') # <-- 更新标题
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig("plot_08_residual_comparison_FULL.png")
            print("已保存全范围的残差图: plot_08_residual_comparison_FULL.png")
            plt.show() # 显示全范围图
            
            # --- 图 2: 放大伪影区域 ---
            plt.figure(figsize=(12, 7)) # 创建一个新的图窗
            
            for res_data in comparison_residuals:
                d_val = res_data['d_um']
                plt.plot(res_data['pixels'], res_data['residual'], 
                         label=f"d = {d_val:.0f} um 残差", 
                         linestyle=styles.get(d_val, '-'), 
                         lw=1.0, 
                         alpha=alphas.get(d_val, 0.8))

            plt.axhline(0, color='k', linestyle='--', lw=1)
            plt.xlabel('Pixel Number')
            plt.ylabel('残差 (观测值 - 拟合值)')
            plt.title('所有实验的残差对比图 (放大伪影区域)') 
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # --- 【【【*** MODIFIED: 调整坐标轴范围 ***】】】 ---
            plt.xlim(750, 1250) 
            plt.ylim(-0.005, 0.025) # 调整 Y 轴范围以更好地显示峰值
            # --- 【【【*** END OF MODIFIED BLOCK ***】】】 ---
            
            plt.savefig("plot_08_residual_comparison_ZOOMED.png")
            print("已保存放大的残差图: plot_08_residual_comparison_ZOOMED.png")
            
            plt.show() # 显示放大后的图
            
        # --- 【【【*** END OF NEW BLOCK ***】】】 ---