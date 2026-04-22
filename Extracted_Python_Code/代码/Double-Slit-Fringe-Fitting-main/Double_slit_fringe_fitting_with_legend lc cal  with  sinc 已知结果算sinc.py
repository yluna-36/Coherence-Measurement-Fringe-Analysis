import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# --- Sinc CCF 模型函数 ---
def sinc_ccf_model(d_array, Lc):
    """
    Sinc 相干函数(CCF)的理论模型 V(d) = |sinc(pi * d / (2 * Lc))|
    使用 np.sinc(x) = sin(pi*x)/(pi*x) 定义
    """
    # 避免 Lc 为 0 导致的除零错误
    if Lc <= 1e-15:
        # 如果 Lc 基本为零，可见度在 d=0 时为 1，否则为 0
        return np.where(np.abs(d_array) < 1e-15, 1.0, 0.0)

    # np.sinc 的参数是 d / (2 * Lc)
    # 增加 clip 防止参数过大导致数值问题
    arg = np.clip(d_array / (2 * Lc + 1e-15), -1e6, 1e6)
    # np.sinc 已经处理了 arg=0 的情况
    return np.abs(np.sinc(arg))

if __name__ == "__main__":

    # --- 【【【*** 使用您提供的 V 值 ***】】】 ---
    # d 值，单位：米 (m)
    d_values_m = np.array([5e-6, 10e-6, 15e-6])
    # 对应的可见度 V 值
    V_values = np.array([0.751, 0.365, 0.065])

    print(f"\n{'='*80}\n--- 纯 Sinc CCF 拟合 ---\n{'='*80}")
    print("  [使用的数据点]")
    print(f"  d (um) | Visibility (V)")
    print("  -------|----------------")
    for d_m, v in zip(d_values_m, V_values):
        print(f"  {d_m*1e6: >5.0f} | {v: >14.4f}")

    # --- 执行全局 Sinc CCF 拟合 ---
    print("\n  [方法 C: 全局 Sinc CCF 拟合]")
    final_Lc_sinc_um = np.nan
    R2_ccf_sinc = np.nan

    if len(d_values_m) < 2:
        print("  无法拟合: 数据点 < 2.")
    else:
        try:
             # 为 Sinc 模型选择一个初始猜测值 Lc (例如 7.5 um)
             init_s = 7.5e-6
             popt_s, pcov_s = curve_fit(
                 sinc_ccf_model,
                 d_values_m,
                 V_values,
                 p0=[init_s],
                 bounds=([1e-12], [np.inf]) # Lc 必须 > 0
             )

             final_Lc_sinc_m = popt_s[0]
             # 【修正】单位转换错误修正：米转微米是 *1e6
             final_Lc_sinc_um = final_Lc_sinc_m * 1e6

             # 计算 R²
             V_pred_s = sinc_ccf_model(d_values_m, final_Lc_sinc_m)
             ss_res_s = np.sum((V_values - V_pred_s) ** 2)
             ss_tot = np.sum((V_values - np.mean(V_values)) ** 2)
             R2_ccf_sinc = 1 - (ss_res_s / ss_tot) if ss_tot > 0 else 0.0

             print(f"  拟合 {len(d_values_m)} 个 (d, V) 数据点")
             print(f"  最终 Sinc CCF 拟合 R²: {R2_ccf_sinc:.6f}")
             print(f"  =============================================")
             print(f"  最终 Sinc CCF 拟合相干长度 Lc = {final_Lc_sinc_um:.4f} μm")
             print(f"  =============================================")

        except RuntimeError as e:
            print(f"  Sinc CCF 拟合失败: {e}")
        except Exception as e:
            print(f"  发生错误: {e}")

    # --- 绘制最终 Sinc CCF 曲线 ---
    if len(d_values_m) >= 2 and not np.isnan(final_Lc_sinc_um):
        plt.figure(figsize=(10, 6))
        # 绘制 V_fit 数据点
        plt.plot(d_values_m * 1e6, V_values, 'o', ms=8, color='blue',
                 label=f'Data points [V]\n{list(np.round(V_values, 3))}')

        # 绘制 Sinc 拟合曲线
        d_smooth = np.linspace(0, np.max(d_values_m) * 1.1, 200)
        V_smooth_s = sinc_ccf_model(d_smooth, final_Lc_sinc_m)
        plt.plot(d_smooth * 1e6, V_smooth_s, '--', color='purple', lw=2,
                 label=f'Sinc CCF Fit\n$L_c = {final_Lc_sinc_um:.3f}$ μm (R² = {R2_ccf_sinc:.4f})')

        plt.xlabel('Slit Separation d (μm)')
        plt.ylabel('Visibility V')
        plt.title('Sinc Coherence Function (CCF) Fit (using V=[0.751, 0.365, 0.065])')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.ylim(bottom=-0.05, top=1.05) # Adjusted ylim slightly
        plt.show()
    elif len(d_values_m) >= 2:
         print("\n无法绘图，因为 Sinc CCF 拟合失败。")