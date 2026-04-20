import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema, savgol_filter
from scipy.interpolate import UnivariateSpline
import os
from scipy.optimize import curve_fit

def _calculate_visibility_from_series(series, pixels, order=6, use_smoothing=True):
    """
    [辅助函数] 从一条给定的1D曲线上，使用NSRL论文的 Imax/Imin 方法估算 V。
    返回: (V_measured, Imax, Imin) 或 (np.nan, np.nan, np.nan)
    """
    local_series = np.nan_to_num(series)
    if use_smoothing:
        window_length = max(11, (len(local_series) // 50) * 2 + 1)
        window_length = min(window_length, len(local_series) - (1 - len(local_series) % 2))
        if window_length <= 3: window_length = 5
        if window_length % 2 == 0: window_length += 1
        smooth_intensity = savgol_filter(local_series, window_length, polyorder=3)
    else:
        smooth_intensity = local_series # Use original if not smoothing

    minima = np.sort(argrelextrema(smooth_intensity, np.less, order=order)[0])
    maxima = np.sort(argrelextrema(smooth_intensity, np.greater, order=order)[0])

    if len(maxima) == 0 or len(minima) == 0:
        return (np.nan, np.nan, np.nan)

    central_peak_idx = int(np.argmax(smooth_intensity)) # Find max on (potentially smoothed) curve

    left_min_candidates = minima[minima < central_peak_idx]
    right_min_candidates = minima[minima > central_peak_idx]

    if len(left_min_candidates) == 0 and len(right_min_candidates) == 0:
        return (np.nan, np.nan, np.nan)

    left_min_idx = left_min_candidates[-1] if len(left_min_candidates) > 0 else None
    right_min_idx = right_min_candidates[0] if len(right_min_candidates) > 0 else None

    # 【重要】从 *原始* (非平滑) series 中取值
    Imax = float(local_series[central_peak_idx])

    Imin_values = []
    if left_min_idx is not None:
        Imin_values.append(float(local_series[left_min_idx]))
    if right_min_idx is not None:
        Imin_values.append(float(local_series[right_min_idx]))

    if not Imin_values: # Check if list is empty
        return (np.nan, np.nan, np.nan)

    Imin = np.mean(Imin_values)

    if (Imax + Imin) == 0: # Avoid division by zero
        return (np.nan, np.nan, np.nan)

    visibility = (Imax - Imin) / (Imax + Imin)
    return (visibility, Imax, Imin)


def analyze_fringe_data(csv_filename, slit_separation_d, show_plots=True):
    """
    对单个杨氏双缝干涉数据CSV文件进行完整的高斯模型分析。
    返回包含所有关键结果的字典。
    """

    print(f"\n{'='*80}")
    print(f"--- 正在开始分析: {csv_filename} (d = {slit_separation_d*1e6:.1f} um) ---")
    print(f"{'='*80}")

    # [返回模板]
    results = {
        'd_m': slit_separation_d,
        'V_fit': np.nan,         # V (mu) from curve_fit
        'Lc_fit_m': np.nan,      # Lc from V_fit
        'V_measured': np.nan,    # V from Imax/Imin on fitted curve
        'Lc_measured_m': np.nan, # Lc from V_measured
        'R2_fit': np.nan
    }

    ##################################################################################
    # 读取观测强度分布（从 CSV）

    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file_path = os.path.join(script_dir, csv_filename)

    if not os.path.exists(csv_file_path):
        print(f"错误：找不到文件 {csv_file_path}")
        return results

    img_data = pd.read_csv(csv_file_path)
    pixels = np.array(img_data['Distance_(_)'])
    counts = np.array(img_data['Gray_Value'])
    norm_intensity = counts / np.linalg.norm(counts)
    central_idx = int(np.argmax(norm_intensity))

    # 图1：观测强度曲线（来自CSV）
    if show_plots:
        plt.figure(figsize=(10, 6))
        plt.plot(pixels, norm_intensity, c='k', label=f'Observed ({csv_filename})')
        plt.xlabel('Pixel Number'); plt.ylabel('Intensity (a.u.)')
        plt.title(f'Observed intensity profile ({csv_filename})')
        plt.grid(True, alpha=0.3); plt.legend(); plt.show()

    #################################################################################
    # 初始化系统参数并输出理想情况图
    def keV2m(keV):
        wl = 1.0 / (keV * 1000) * 4.1356 * (10 ** (-7)) * 2.9998
        return wl

    # --- 这些参数在所有文件中共享 ---
    ener = 0.0918  # keV
    I_0 = 1
    a = 1.1e-6  # slit width in m
    detec_pixel_size = 6.5e-6  # pixel size in m (fixed)
    # --- ---------------------- ---

    d = slit_separation_d # <-- 【参数化】使用传入的d
    L = 1.0  # slit to detector distance in m (initial guess; will be calibrated)

    # --- 【【【*** 此处已修复 ***】】】 ---
    # --- 原有的中心周期估算方法 ---
    def _estimate_pixel_period_px(series, smooth=True, order=6):
        if smooth:
            window_length = max(11, (len(series) // 50) * 2 + 1)
            window_length = min(window_length, len(series) - (1 - len(series) % 2))
            if window_length <= 3:
                window_length = 5
            if window_length % 2 == 0:
                window_length += 1
            sm = savgol_filter(series, window_length, polyorder=3)
        else:
            sm = series # <--- 【修复】加上这一行
        mins = np.sort(argrelextrema(sm, np.less, order=order)[0])
        if len(mins) == 0:
            return None
        c = int(np.argmax(sm))
        left = mins[mins < c]
        right = mins[mins > c]
        if len(left) == 0 or len(right) == 0:
            return None
        return int(right[0] - left[-1])

    # --- 基于边缘区域的周期估算方法 ---
    def _estimate_peripheral_period_px(series, smooth=True, order=6, exclude_margin_px=250):
        if smooth:
            window_length = max(11, (len(series) // 50) * 2 + 1)
            window_length = min(window_length, len(series) - (1 - len(series) % 2))
            if window_length <= 3:
                window_length = 5
            if window_length % 2 == 0:
                window_length += 1
            sm = savgol_filter(series, window_length, polyorder=3)
        else:
            sm = series # Also add here for consistency, though default is smooth=True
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
        return results

    # 采用“数据驱动”的x：与CSV等长、以观测中心峰为零点
    x = (np.arange(len(pixels)) - central_idx) * detec_pixel_size + 1e-9

    # 理想干涉图样辅助函数
    def coh_inter_patt(x_local, a_local, d_local, L_local):
        lam = keV2m(ener)
        sinq_part = ((np.sin((np.pi * x_local * a_local) / (lam * L_local)) /
                      ((np.pi * x_local * a_local) / (lam * L_local)))** 2)
        sinq_part = np.nan_to_num(sinq_part, nan=1)
        inter_pat = I_0 * (np.cos((np.pi * x_local * d_local) / (lam * L_local)) ** 2) * sinq_part
        return inter_pat

    # 图2：理想双缝干涉
    if show_plots:
        inter_pat = coh_inter_patt(x, a, d, L)
        max_vals = np.sort(argrelextrema(inter_pat, np.greater)[0])
        min_vals = np.sort(argrelextrema(inter_pat, np.less)[0])
        fig = plt.figure(figsize=(10, 6)); ax1 = fig.add_subplot(111)
        ax1.plot(x, inter_pat, color='tab:blue', label='Ideal interference (coherent)')
        ax1.plot(x[max_vals], inter_pat[max_vals], 'o', color='tab:orange', linestyle='none', label='Maxima')
        ax1.plot(x[min_vals], inter_pat[min_vals], 'o', color='tab:green', linestyle='none', label='Minima')
        ax1.set_xlabel('Position (m)'); ax1.set_ylabel('Intensity (a.u.)')
        ax1.set_title(f'Ideal double-slit interference (d={d*1e6:.1f} um)')
        ax1.grid(True, alpha=0.3); ax1.legend(); plt.show()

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
        # Ensure period_px is calculated based on the *current* d and L
        current_lam = keV2m(ener)
        if d == 0 or L == 0 or detec_pixel_size == 0:
             period_px = 100 # Default fallback if parameters are zero
        else:
             period_px = (current_lam * L / d) / detec_pixel_size

        K = 8
        half = int(max(10, K * abs(period_px))) # Use abs in case of numerical issues
        s = max(0, central_idx - half)
        e = min(len(norm_intensity), central_idx + half + 1) # Ensure e covers the index
        left_end = max(s, central_idx - exclude_margin_px)
        # Ensure right_start is at least left_end, and within bounds
        right_start = min(e, max(left_end, central_idx + exclude_margin_px))
        idx = np.arange(len(norm_intensity))
        in_window = (idx >= s) & (idx < e)
        # Exclude center: indices between left_end (inclusive) and right_start (exclusive)
        exclude_center = (idx >= left_end) & (idx < right_start)
        valid = in_window & (~exclude_center)
        return s, e, valid

    s, e, valid_mask = _compute_window_and_mask_for_fit()
    x_data_fit = x[valid_mask]; y_data_fit = norm_intensity[valid_mask]

    if len(y_data_fit) < 10:
        print("[错误] 排除中心伪影后，剩余数据点过少，无法拟合。")
        return results

    # --- 运行高斯拟合 ---
    print("\n--- 正在执行高斯模型 (NSRL) 拟合 ---")
    A_guess = np.max(y_data_fit) / 2.0 if len(y_data_fit) > 0 else 0.1
    mu_guess = 0.5
    B_guess = np.min(y_data_fit) if len(y_data_fit) > 0 else 0.0
    x_offset_guess = 0.0
    initial_guesses = [A_guess, mu_guess, B_guess, x_offset_guess]
    # Loosen bounds slightly for offset, ensure min B >= 0
    bounds = ([0, 0, 0, -detec_pixel_size*L*50], [np.inf, 1.0, np.inf, detec_pixel_size*L*50])

    try:
        popt, pcov = curve_fit(
            gaussian_model_fit_func, x_data_fit, y_data_fit,
            p0=initial_guesses, bounds=bounds, maxfev=10000
        )

        A_fit, mu_fit, B_fit, x_offset_fit = popt
        results['V_fit'] = mu_fit

        # --- 计算 Lc [方法1：直接用拟合参数 mu] ---
        if mu_fit <= 1e-9 or mu_fit >= 1: # Avoid log(0) or log(negative) issues
            print(f"  [警告/错误] 拟合的可见度 V(mu) = {mu_fit:.6f} 在 (0, 1) 范围边缘或之外。")
            results['Lc_fit_m'] = np.nan
        else:
            Lc_fit_m = np.sqrt( -d**2 / (2 * np.log(mu_fit)) )
            results['Lc_fit_m'] = Lc_fit_m

        # --- 计算 Lc [方法2：从拟合曲线上“重新测量” V] ---
        y_fit_full_gauss = gaussian_model_fit_func(x, A_fit, mu_fit, B_fit, x_offset_fit)
        (V_measured, Imax_m, Imin_m) = _calculate_visibility_from_series(y_fit_full_gauss, pixels)
        results['V_measured'] = V_measured

        if not np.isfinite(V_measured) or V_measured <= 1e-9 or V_measured >= 1:
            print(f"  [警告/错误] 重新测量的 V_measured = {V_measured:.6f} 无效或在 (0, 1) 范围边缘或之外。")
            results['Lc_measured_m'] = np.nan
        else:
            Lc_measured_m = np.sqrt( -d**2 / (2 * np.log(V_measured)) )
            results['Lc_measured_m'] = Lc_measured_m

        # --- 打印拟合结果 ---
        print("--- 高斯模型 (NSRL) 拟合与计算结果 ---")
        print(f"  A={A_fit:.6f}")
        print(f"  V(μ)={mu_fit:.6f} => Lc(fit)={results['Lc_fit_m']*1e6:.4f} μm")
        print(f"  B={B_fit:.6f}")
        print(f"  x_off={x_offset_fit*1e6:.3f} μm")
        print(" ---")
        print(f"  V_meas={V_measured:.6f} => Lc(meas)={results['Lc_measured_m']*1e6:.4f} μm")

        # --- 绘制高斯拟合结果图 ---
        if show_plots:
            ss_res = np.sum((y_data_fit - gaussian_model_fit_func(x_data_fit, *popt))**2)
            ss_tot = np.sum((y_data_fit - np.mean(y_data_fit))**2)
            R2_fit = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
            results['R2_fit'] = R2_fit

            plt.figure(figsize=(12, 7))
            plt.plot(pixels, norm_intensity, color='red', label='Observed', alpha=0.7)
            plt.plot(pixels, y_fit_full_gauss, color='k',
                     label=f'Gaussian Fit\nV(μ)={mu_fit:.4f}=>Lc={results["Lc_fit_m"]*1e6:.3f}μm\nV(m)={V_measured:.4f}=>Lc={results["Lc_measured_m"]*1e6:.3f}μm\nR²={R2_fit:.4f}')
            # Ensure indices are valid before plotting axvspan
            idx_start = central_idx - exclude_margin_px
            idx_end = central_idx + exclude_margin_px
            if 0 <= idx_start < len(pixels) and 0 <= idx_end < len(pixels) and idx_start < idx_end:
                 plt.axvspan(pixels[idx_start], pixels[idx_end],
                             color='gray', alpha=0.12, label='Excluded')
            plt.ylabel('Intensity'); plt.xlabel('Pixel')
            plt.title(f'Gaussian Fit vs Observed (d={d*1e6:.1f} um)')
            plt.grid(True, alpha=0.3); plt.legend(); plt.show()

        return results

    except RuntimeError as e:
        print(f"\n[!!!] 高斯模型拟合失败: {e}")
        return results


    ###############################################################################
    # 保留的诊断图 (仅用于显示，不参与计算)
    ###############################################################################

    # --- 诊断图函数定义 (为简洁省略，保留函数名和调用) ---
    def calculate_visibility(ni, use_smoothing=True):
        (v, _, _) = _calculate_visibility_from_series(ni, pixels, use_smoothing=use_smoothing)
        if show_plots and np.isfinite(v):
            # ... (假设绘图代码在此) ...
             pass
        return v

    def analyze_peripheral_period_and_envelope(s, order=6, smooth=True, exclude_margin_px=None):
        period_px_peripheral = None
        # ... (假设计算代码在此) ...
        if show_plots:
            # ... (假设绘图代码在此) ...
            pass
        return period_px_peripheral


    def plot_theoretical_envelope_comparison():
        # ... (假设计算和绘图代码在此) ...
        if show_plots:
           pass

    # --- 执行诊断图 ---
    if show_plots:
        print("\n--- 正在生成原始数据的诊断图 ---")
        V_obs_raw = calculate_visibility(norm_intensity)
        print(f'V (from raw data)={V_obs_raw}')
        analyze_peripheral_period_and_envelope(norm_intensity, exclude_margin_px=250)
        plot_theoretical_envelope_comparison()

    # L 标定总结
    def print_L_calculation_summary():
        lam=keV2m(ener); USE_PERI=bool(globals().get('USE_PERIPHERAL_FOR_L',False))
        pxc=globals().get('_px_period_center'); pxp=globals().get('_px_period_periph'); pxu=globals().get('_px_period')
        src='peripheral' if (USE_PERI and pxp) else 'central'; pxpu=pxu
        dxm=pxpu*detec_pixel_size if pxpu else None; print('\n[CalibSummary][L]')
        print(f' src={src}');
        if pxc: print(f' center={pxc}px');
        if pxp: print(f' periph={pxp}px')
        if dxm: print(f' Δx={dxm*1e6:.3f}μm'); print(f' L={L:.6f}m')
        else: print(' WARN: L undefined.')

    print_L_calculation_summary()
    print(f"\n--- 完成分析: {csv_filename} ---")
    return results

###############################################################################
# 主执行程序
###############################################################################

def gaussian_ccf_model(d_array, Lc):
    """ 高斯相干函数(CCF)的理论模型 V(d)=exp(-d^2/(2*Lc^2)) """
    # Add epsilon to Lc^2 to avoid division by zero if Lc is exactly 0
    return np.exp(-d_array**2 / (2 * (Lc**2 + 1e-15)))


def sinc_ccf_model(d_array, Lc):
    """ Sinc 相干函数(CCF)的理论模型 V(d)=|sinc(pi*d/(2*Lc))| """
    # Avoid division by zero if Lc is 0
    if Lc == 0:
        # Return 1 if d is 0, 0 otherwise (limit of sinc as Lc->0)
        return np.where(d_array == 0, 1.0, 0.0)
    arg = d_array / (2 * Lc)
    # np.sinc handles arg=0 correctly
    return np.abs(np.sinc(arg))


if __name__ == "__main__":
    JOBS = [{'file': 'roll-rock 5um_profile.csv', 'd_um': 5.0},
            {'file': 'roll-rock 10um_profile.csv', 'd_um': 10.0},
            {'file': 'roll-rock 15um_profile.csv', 'd_um': 15.0}]
    all_results = []
    SHOW_PLOTS_PER_FILE = False # <-- 改为 False 以便快速看到最终总结
    for job in JOBS:
        result_dict = analyze_fringe_data(csv_filename=job['file'],
                                          slit_separation_d=job['d_um'] * 1e-6,
                                          show_plots=SHOW_PLOTS_PER_FILE)
        all_results.append(result_dict)
    print(f"\n{'='*80}\n--- 最终总结 ---\n{'='*80}")
    d_vals=[]; V_fit_vals=[]; V_meas_vals=[]
    Lc_fit_um_list=[]; Lc_meas_um_list=[]
    print("  [单个文件拟合结果]"); print("  d(um)| V_fit(μ)| Lc_fit(um)| V_meas | Lc_meas(um)| R²_fit")
    print("  -----|---------|-----------|--------|------------|-------")
    for r in all_results:
        d_um=r['d_m']*1e6
        # Check for NaN before printing and appending
        vf = r['V_fit']
        lf = r['Lc_fit_m'] * 1e6 if np.isfinite(r['Lc_fit_m']) else np.nan
        vm = r['V_measured']
        lm = r['Lc_measured_m'] * 1e6 if np.isfinite(r['Lc_measured_m']) else np.nan
        r2 = r['R2_fit']

        vf_str = f"{vf:.4f}" if np.isfinite(vf) else "  NaN  "
        lf_str = f"{lf:.3f}" if np.isfinite(lf) else "   ---   "
        vm_str = f"{vm:.4f}" if np.isfinite(vm) else "  NaN  "
        lm_str = f"{lm:.3f}" if np.isfinite(lm) else "   ---   "
        r2_str = f"{r2:.4f}" if np.isfinite(r2) else "  NaN "

        print(f"  {d_um: >3.0f} | {vf_str: >7} | {lf_str: >9} | {vm_str: >6} | {lm_str: >10} | {r2_str}")

        if np.isfinite(vf) and np.isfinite(lf):
            d_vals.append(r['d_m']); V_fit_vals.append(vf)
            Lc_fit_um_list.append(lf)
        if np.isfinite(vm) and np.isfinite(lm):
             V_meas_vals.append(vm) # Keep V_meas_vals aligned with valid Lc_meas
             Lc_meas_um_list.append(lm)

    # --- 方法 A: 平均值法 ---
    print("\n  [方法 A: 平均值法 (NSRL)]")
    avg_Lc_fit=np.nan; std_Lc_fit=np.nan; rsd_Lc_fit=np.nan
    if len(Lc_fit_um_list)>0:
        avg_Lc_fit=np.nanmean(Lc_fit_um_list); std_Lc_fit=np.nanstd(Lc_fit_um_list) # Use nanmean/nanstd
        rsd_Lc_fit=(std_Lc_fit/avg_Lc_fit)*100 if avg_Lc_fit>0 else 0.0
        print(f"  A1 (基于 V_fit): 平均 Lc = {avg_Lc_fit:.4f} ± {std_Lc_fit:.4f} μm (RSD = {rsd_Lc_fit:.2f} %)")
        print(f"     Lc 列表 (μm): {[round(lc, 3) for lc in Lc_fit_um_list]}")
    else: print("  A1: 无有效数据.")
    avg_Lc_meas=np.nan; std_Lc_meas=np.nan; rsd_Lc_meas=np.nan
    if len(Lc_meas_um_list)>0:
        avg_Lc_meas=np.nanmean(Lc_meas_um_list); std_Lc_meas=np.nanstd(Lc_meas_um_list)
        rsd_Lc_meas=(std_Lc_meas/avg_Lc_meas)*100 if avg_Lc_meas>0 else 0.0
        print(f"  A2 (基于 V_meas): 平均 Lc = {avg_Lc_meas:.4f} ± {std_Lc_meas:.4f} μm (RSD = {rsd_Lc_meas:.2f} %)")
        print(f"     Lc 列表 (μm): {[round(lc, 3) for lc in Lc_meas_um_list]}")
    else: print("  A2: 无有效数据.")

    # --- 方法 B: 全局高斯 CCF 拟合法 ---
    print("\n  [方法 B: 全局高斯 CCF 拟合 (基于 V_fit)]")
    final_Lc_gauss_um=np.nan; R2_ccf_gauss=np.nan
    if len(d_vals)<2 or len(V_fit_vals) < 2: print("  无法拟合: 有效数据点 < 2.") # Check V_fit_vals too
    else:
        d_vals_arr=np.array(d_vals); V_fit_vals_arr=np.array(V_fit_vals)
        # Filter out potential NaNs that might have slipped through
        valid_fit_indices = np.isfinite(d_vals_arr) & np.isfinite(V_fit_vals_arr)
        d_vals_arr = d_vals_arr[valid_fit_indices]
        V_fit_vals_arr = V_fit_vals_arr[valid_fit_indices]

        if len(d_vals_arr) < 2: print("  无法拟合: 过滤 NaN 后数据点 < 2.")
        else:
            try:
                init_g=avg_Lc_fit*1e-6 if not np.isnan(avg_Lc_fit) else 6e-6
                popt_g,pcov_g=curve_fit(gaussian_ccf_model, d_vals_arr, V_fit_vals_arr, p0=[init_g], bounds=([1e-12],[np.inf])) # Ensure Lc > 0
                final_Lc_gauss_m=popt_g[0]; final_Lc_gauss_um=final_Lc_gauss_m*1e6
                V_pred_g=gaussian_ccf_model(d_vals_arr, final_Lc_gauss_m)
                ss_res=np.sum((V_fit_vals_arr-V_pred_g)**2); ss_tot=np.sum((V_fit_vals_arr-np.mean(V_fit_vals_arr))**2)
                R2_ccf_gauss=1-(ss_res/ss_tot) if ss_tot>0 else 0.0
                print(f"  高斯 CCF 拟合 Lc = {final_Lc_gauss_um:.4f} μm (R² = {R2_ccf_gauss:.6f})")
            except Exception as e: # Catch broader exceptions
                print(f"  高斯 CCF 拟合失败: {e}")

    # --- 方法 C: 全局 Sinc CCF 拟合法 ---
    print("\n  [方法 C: 全局 Sinc CCF 拟合 (基于 V_fit)]")
    final_Lc_sinc_um = np.nan; R2_ccf_sinc = np.nan
    if len(d_vals)<2 or len(V_fit_vals) < 2: print("  无法拟合: 有效数据点 < 2.")
    elif len(d_vals_arr) < 2: print("  无法拟合: 过滤 NaN 后数据点 < 2.") # Use filtered arrays
    else:
        # Sinc Lc calculation based on D needs λR/(2D), typically larger than Gaussian Lc.
        # Use Gaussian Lc * factor as guess. Factor might be around pi/(2*sqrt(ln(2))) ~ 1.88? Or just use Gaussian Lc.
        init_s = final_Lc_gauss_m if not np.isnan(final_Lc_gauss_um) else 7e-6
        try:
            popt_s, pcov_s = curve_fit(
                sinc_ccf_model, d_vals_arr, V_fit_vals_arr,
                p0=[init_s], bounds=([1e-12], [np.inf]) # Ensure Lc > 0
            )
            final_Lc_sinc_m = popt_s[0]
            final_Lc_sinc_um = final_Lc_sinc_m * 1e-6

            V_pred_s = sinc_ccf_model(d_vals_arr, final_Lc_sinc_m)
            ss_res_s = np.sum((V_fit_vals_arr - V_pred_s) ** 2)
            # ss_tot remains the same as for Gaussian fit
            ss_tot=np.sum((V_fit_vals_arr-np.mean(V_fit_vals_arr))**2) # Recalculate just in case
            R2_ccf_sinc = 1 - (ss_res_s / ss_tot) if ss_tot > 0 else 0.0

            print(f"  Sinc CCF 拟合 Lc = {final_Lc_sinc_um:.4f} μm (R² = {R2_ccf_sinc:.6f})")

        except Exception as e: # Catch broader exceptions
             print(f"  Sinc CCF 拟合失败: {e}")

    # --- 最终对比图 ---
    if len(d_vals_arr) >= 2: # Use filtered arrays for plotting
        plt.figure(figsize=(10, 6))
        # Plot V_fit data points (used for fitting)
        plt.plot(d_vals_arr * 1e6, V_fit_vals_arr, 'o', ms=8, color='blue',
                 label='Data points [V_fit (μ)]')
        # Plot V_measured data points (reference only) - ensure alignment if NaNs were filtered
        # We need to filter V_meas_vals based on the same valid_fit_indices used for d_vals_arr/V_fit_vals_arr
        V_meas_vals_arr = np.array(V_meas_vals)
        if len(V_meas_vals_arr) == len(valid_fit_indices): # Check if V_meas was collected correctly
             V_meas_plot = V_meas_vals_arr[valid_fit_indices]
             if len(V_meas_plot) == len(d_vals_arr): # Ensure alignment after filtering
                  plt.plot(d_vals_arr * 1e6, V_meas_plot, 'x', ms=8, color='red',
                           label='Data points [V_measured (Imax/Imin)]')

        d_smooth = np.linspace(0, np.max(d_vals_arr) * 1.1, 200)

        # Plot Gaussian fit curve (Method B)
        if not np.isnan(final_Lc_gauss_um):
            V_smooth_g = gaussian_ccf_model(d_smooth, final_Lc_gauss_m)
            plt.plot(d_smooth * 1e6, V_smooth_g, '-', color='k', lw=2,
                     label=f'B: Gaussian CCF Fit (to V_fit)\n'
                           f'$L_c = {final_Lc_gauss_um:.3f}$ μm (R² = {R2_ccf_gauss:.4f})')

        # Plot Sinc fit curve (Method C)
        if not np.isnan(final_Lc_sinc_um):
            V_smooth_s = sinc_ccf_model(d_smooth, final_Lc_sinc_m)
            plt.plot(d_smooth * 1e6, V_smooth_s, '--', color='purple', lw=2,
                     label=f'C: Sinc CCF Fit (to V_fit)\n'
                           f'$L_c = {final_Lc_sinc_um:.3f}$ μm (R² = {R2_ccf_sinc:.4f})')

        # Plot curve corresponding to average Lc (Method A1)
        if not np.isnan(avg_Lc_fit):
            V_avg_curve = gaussian_ccf_model(d_smooth, avg_Lc_fit * 1e-6)
            plt.plot(d_smooth * 1e6, V_avg_curve, ':', color='gray', lw=1.5,
                     label=f'A1: Averaging (from V_fit)\n$L_c = {avg_Lc_fit:.3f}$ μm (RSD = {rsd_Lc_fit:.1f}%)')

        plt.xlabel('Slit Separation d (μm)'); plt.ylabel('Visibility V')
        plt.title('Final CCF Fit Comparison (Gaussian vs Sinc)')
        plt.grid(True, alpha=0.3); plt.legend(); plt.ylim(bottom=0); # Ensure y-axis starts at 0
        plt.show()