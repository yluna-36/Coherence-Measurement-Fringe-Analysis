import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# --- 【【【*** 新增：解决中文乱码 ***】】】 ---
# 指定一个支持中文的字体，例如 'SimHei' (黑体)
plt.rcParams['font.sans-serif'] = ['SimHei']  
# 解决负号'-'在设置中文字体后显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False  
# --- 【【【************************】】】 ---


# --- Model from Script 1 (sinc.py) ---
def sinc_ccf_model(d_array, Lc):
    """
    Sinc 相干函数(CCF)的理论模型 V(d) = |sinc(pi * d / (2 * Lc))|
    """
    if Lc <= 1e-15:
        return np.where(np.abs(d_array) < 1e-15, 1.0, 0.0)
    arg = np.clip(d_array / (2 * Lc + 1e-15), -1e6, 1e6)
    return np.abs(np.sinc(arg))

# --- Model from Script 2 (mu_simple_three.py) ---
def gaussian_ccf_model(d_array, Lc):
    """
    高斯相干函数(CCF)的理论模型。
    V(d) = exp(-d^2 / (2*Lc^2))
    """
    return np.exp(-d_array**2 / (2 * Lc**2))

if __name__ == "__main__":

    # --- Data from Script 1 (Sinc) ---
    d_values_sinc_m = np.array([5e-6, 10e-6, 15e-6])
    V_values_sinc = np.array([0.751, 0.365, 0.065])
    d_values_sinc_um = d_values_sinc_m * 1e6

    # --- Data from Script 2 (Gaussian) ---
    # 【【【*** 已更新为您的 V_fit 结果 ***】】】
    V_values_gauss = np.array([0.7637, 0.3619, 0.0965]) 
    # 【【【***********************************】】】
    
    d_values_gauss_m = np.array([5e-6, 10e-6, 15e-6])
    d_values_gauss_um = d_values_gauss_m * 1e6
    
    print("="*40)
    print("已使用您提供的 V_fit 值为高斯模型加载数据:")
    print(f"V_values_gauss = {list(V_values_gauss)}")
    print("="*40)

    # --- 1. Perform Sinc Fit (from Script 1) ---
    final_Lc_sinc_m = np.nan
    R2_ccf_sinc = np.nan
    try:
        init_s = 7.5e-6
        popt_s, _ = curve_fit(
            sinc_ccf_model,
            d_values_sinc_m,
            V_values_sinc,
            p0=[init_s],
            bounds=([1e-12], [np.inf])
        )
        final_Lc_sinc_m = popt_s[0]
        final_Lc_sinc_um = final_Lc_sinc_m * 1e6
        
        V_pred_s = sinc_ccf_model(d_values_sinc_m, final_Lc_sinc_m)
        ss_res_s = np.sum((V_values_sinc - V_pred_s) ** 2)
        ss_tot_s = np.sum((V_values_sinc - np.mean(V_values_sinc)) ** 2)
        R2_ccf_sinc = 1 - (ss_res_s / ss_tot_s) if ss_tot_s > 0 else 0.0
        print(f"Sinc 拟合 (脚本 1) 结果: Lc = {final_Lc_sinc_um:.3f} μm, R² = {R2_ccf_sinc:.4f}")
    except Exception as e:
        print(f"Sinc 拟合失败: {e}")
        final_Lc_sinc_um = np.nan

    # --- 2. Perform Gaussian Fit (from Script 2) ---
    final_Lc_gauss_m = np.nan
    R2_ccf_gauss = np.nan
    try:
        # 使用来自您数据的 Lc_individual 平均值(6.809, 7.014, 6.936)作为猜测
        initial_Lc_guess = np.mean([6.809e-6, 7.014e-6, 6.936e-6])
        
        popt_g, _ = curve_fit(
            gaussian_ccf_model,
            d_values_gauss_m,
            V_values_gauss,
            p0=[initial_Lc_guess],
            bounds=([0], [np.inf])
        )
        final_Lc_gauss_m = popt_g[0]
        final_Lc_gauss_um = final_Lc_gauss_m * 1e6
        
        V_pred_g = gaussian_ccf_model(d_values_gauss_m, final_Lc_gauss_m)
        ss_res_g = np.sum((V_values_gauss - V_pred_g) ** 2)
        ss_tot_g = np.sum((V_values_gauss - np.mean(V_values_gauss)) ** 2)
        R2_ccf_gauss = 1 - (ss_res_g / ss_tot_g) if ss_tot_g > 0 else 0.0
        print(f"Gaussian 拟合 (脚本 2, 已更新数据) 结果: Lc = {final_Lc_gauss_um:.3f} μm, R² = {R2_ccf_gauss:.4f}")
    except Exception as e:
        print(f"Gaussian 拟合失败: {e}")
        final_Lc_gauss_um = np.nan

    # --- 3. Create Combined Plot ---
    plt.figure(figsize=(12, 8))

    d_smooth_m = np.linspace(0, np.max(d_values_sinc_m) * 1.1, 300)
    d_smooth_um = d_smooth_m * 1e6

    # --- Plot 1: Sinc Model (Color 1: Blue) ---
    color_sinc = 'blue'
    if not np.isnan(final_Lc_sinc_m):
        # Sinc Data Points
        plt.plot(d_values_sinc_um, V_values_sinc, 'o', ms=8, color=color_sinc,
                 label=f'Sinc 数据点 (脚本 1)\nV={list(np.round(V_values_sinc, 3))}')
        # Sinc Fitted Curve
        V_smooth_s = sinc_ccf_model(d_smooth_m, final_Lc_sinc_m)
        plt.plot(d_smooth_um, V_smooth_s, '--', color=color_sinc, lw=2,
                 label=f'Sinc CCF 拟合 (脚本 1)\n$L_c = {final_Lc_sinc_um:.3f}$ μm (R² = {R2_ccf_sinc:.4f})')
    else:
        # Plot just points if fit failed
        plt.plot(d_values_sinc_um, V_values_sinc, 'o', ms=8, color=color_sinc,
                 label=f'Sinc 数据点 (脚本 1) - 拟合失败')

    # --- Plot 2: Gaussian Model (Color 2: Red) ---
    color_gauss = 'red'
    if not np.isnan(final_Lc_gauss_m):
        # Gaussian Data Points
        plt.plot(d_values_gauss_um, V_values_gauss, 's', ms=8, color=color_gauss, # 's' for square marker
                 label=f'Gaussian 数据点 (脚本 2, 已更新)\nV={list(np.round(V_values_gauss, 3))}')
        # Gaussian Fitted Curve
        V_smooth_g = gaussian_ccf_model(d_smooth_m, final_Lc_gauss_m)
        plt.plot(d_smooth_um, V_smooth_g, '-', color=color_gauss, lw=2, # Solid line
                 label=f'Gaussian CCF 拟合 (脚本 2, 已更新)\n$L_c = {final_Lc_gauss_um:.3f}$ μm (R² = {R2_ccf_gauss:.4f})')
    else:
        # Plot just points if fit failed
        plt.plot(d_values_gauss_um, V_values_gauss, 's', ms=8, color=color_gauss,
                 label=f'Gaussian 数据点 (脚本 2, 已更新) - 拟合失败')
                 
    # --- Final Plot Formatting ---
    plt.xlabel('Slit Separation d (μm)')
    plt.ylabel('Visibility V')
    plt.title('Sinc vs. Gaussian CCF 拟合对比 (已更新数据)')
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.ylim(bottom=-0.05, top=1.05)
    
    # Save the plot
    plot_filename = 'combined_ccf_plot_updated_font_fix.png'
    plt.savefig(plot_filename)
    print(f"\n成功保存更新后的组合图表到: {plot_filename}")
    
    # Show the plot (for interactive running)
    plt.show()