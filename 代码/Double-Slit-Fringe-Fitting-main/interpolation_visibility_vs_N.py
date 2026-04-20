import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema, savgol_filter
from scipy.interpolate import UnivariateSpline, PchipInterpolator


# -------------------------------------------------------------
# 插值法：扫描源扩展 N ∈ [0, 300]，计算可见度 V(N)，
# 对三种双缝间距 d ∈ {5, 10, 15} μm 分别绘制散点并插值拟合
# 能量 0.0918 keV，L = 1.0 m，其余参数与现有文件保持一致
# -------------------------------------------------------------


def keV2m(keV: float) -> float:
    """将光子能量 keV 转为波长（米）。
    真空计算。
    """
    wl = 1.0 / (keV * 1000) * 4.1356e-7 * 2.9998
    return wl


# 固定参数（与现有脚本保持一致，除 L 改为 1.0 m）
ENERGY_KEV = 0.0918
I_0 = 1.0
SLIT_WIDTH_M = 1.1e-6  # a
L_M = 1.0              # 指定为 1 米
DETECTOR_PIXEL_M = 6.5e-6


def build_x_axis(num_points: int = 4096, span_periods: float = 30.0, d_m: float = 15e-6) -> np.ndarray:
    """构建用于理论条纹的空间坐标 x（米）。
    取若干个理论周期范围，确保可见度计算有足够峰谷。
    """
    lam = keV2m(ENERGY_KEV)
    # 理论空间周期 Δx = λ L / d
    period_m = lam * L_M / d_m
    half_span = span_periods * period_m / 2.0
    x = np.linspace(-half_span, half_span, num_points)
    return x


def coh_interference(x: np.ndarray, d_m: float) -> np.ndarray:
    """完全相干双缝条纹（含单缝衍射包络）。"""
    lam = keV2m(ENERGY_KEV)
    a = SLIT_WIDTH_M
    L = L_M
    sinc_arg = (np.pi * x * a) / (lam * L)
    sinc2 = (np.sinc(sinc_arg / np.pi)) ** 2  # np.sinc(z) = sin(pi z)/(pi z)
    inter = I_0 * (np.cos((np.pi * x * d_m) / (lam * L)) ** 2) * sinc2
    return inter


def coh_interference_shifted(x: np.ndarray, d_m: float, pixel_size_m: float, shift_pixels: float) -> np.ndarray:
    """将完全相干条纹按像素数平移，用于模拟源扩展叠加。"""
    return coh_interference(x + shift_pixels * pixel_size_m, d_m)


def blurred_fringes(x: np.ndarray, d_m: float, N: float, pixel_size_m: float = DETECTOR_PIXEL_M) -> np.ndarray:
    """源扩展 N 的模糊条纹。对称平移叠加，包含中心分量，归一化。"""
    extension = float(N)
    blur = coh_interference(x, d_m).astype(float)
    if extension > 0:
        # 与现有脚本保持近似粒度
        for s in np.arange(0, extension, 0.1):
            if s == 0:
                continue
            blur += coh_interference_shifted(x, d_m, pixel_size_m, s)
            blur += coh_interference_shifted(x, d_m, pixel_size_m, -s)
    norm = np.linalg.norm(blur)
    if norm > 0:
        blur = blur / norm
    return blur


def visibility_from_series(series: np.ndarray, order: int = 6, use_smoothing: bool = True) -> float:
    """基于中心主峰的可见度 V = (Imax - Imin)/(Imax + Imin)。"""
    y = np.asarray(series, dtype=float)
    if use_smoothing:
        window_len = max(11, (len(y) // 50) * 2 + 1)
        window_len = min(window_len, len(y) - (1 - len(y) % 2))
        if window_len <= 3:
            window_len = 5
        if window_len % 2 == 0:
            window_len += 1
        ys = savgol_filter(y, window_len, polyorder=3)
    else:
        ys = y

    minima = np.sort(argrelextrema(ys, np.less, order=order)[0])
    maxima = np.sort(argrelextrema(ys, np.greater, order=order)[0])
    if len(maxima) == 0:
        return 0.0
    c = int(np.argmax(ys))
    left_mins = minima[minima < c]
    right_mins = minima[minima > c]
    if len(left_mins) == 0 and len(right_mins) == 0:
        return 0.0
    Imax = float(y[c])
    if len(left_mins) > 0 and len(right_mins) > 0:
        Imin = float((y[left_mins[-1]] + y[right_mins[0]]) / 2.0)
    elif len(left_mins) > 0:
        Imin = float(y[left_mins[-1]])
    else:
        Imin = float(y[right_mins[0]])
    if (Imax + Imin) == 0:
        return 0.0
    return float((Imax - Imin) / (Imax + Imin))


def scan_visibility_vs_N(d_values_um=(5.0, 10.0, 15.0),
                         staged: bool = True,
                         stages=((0.0, 500.0, 10.0), (0.0, 100.0, 2.0), (0.0, 5.0, 0.1)),
                         N_min=0.0, N_max=300.0, N_step=1.0):
    """对每个缝距 d（μm），扫描 N，返回 {d: (Ns, Vs)}。
    - staged=True: 使用分段粗细扫描，默认合并三段 (0..500,10), (0..100,2), (0..5,0.1)
    - staged=False: 使用均匀步长 [N_min, N_max]，步长 N_step
    """
    results = {}
    for d_um in d_values_um:
        d_m = d_um * 1e-6
        x = build_x_axis(num_points=4096, span_periods=30.0, d_m=d_m)
        if staged:
            Ns_list = []
            for lo, hi, st in stages:
                Ns_list.append(np.arange(lo, hi + 1e-9, st, dtype=float))
            Ns = np.unique(np.concatenate(Ns_list))
        else:
            Ns = np.arange(N_min, N_max + 1e-9, N_step, dtype=float)
        Vs = []
        for N in Ns:
            patt = blurred_fringes(x, d_m, N)
            V = visibility_from_series(patt, order=6, use_smoothing=True)
            Vs.append(V)
        results[d_um] = (Ns, np.array(Vs, dtype=float))
    return results


def fit_visibility_curves(results: dict):
    """对每个 d 的 (N, V) 做拟合：仅使用 PCHIP 单调样条。
    返回 {d_um: {pchip}}。
    """
    fits = {}
    for d_um, (Ns, Vs) in results.items():
        pchip = PchipInterpolator(Ns, Vs, extrapolate=False)
        fits[d_um] = {'pchip': pchip}
    return fits


def plot_results(results: dict, fits: dict):
    """绘制三种 d 的散点与拟合曲线。"""
    plt.figure(figsize=(11, 7))
    colors = {5.0: 'tab:blue', 10.0: 'tab:orange', 15.0: 'tab:green'}
    max_N_overall = 0.0
    for d_um, (Ns, Vs) in results.items():
        c = colors.get(d_um, None)
        plt.scatter(Ns, Vs, s=14, alpha=0.55, color=c, label=f'd = {d_um:.0f} μm (data)')
        # 拟合曲线
        fine_N = np.linspace(Ns.min(), Ns.max(), 800)
        pchip = fits[d_um]['pchip']
        V_pchip = pchip(fine_N)
        plt.plot(fine_N, V_pchip, '-', color=c, lw=2.0, label=f'd = {d_um:.0f} μm (PCHIP)')
        if Ns.max() > max_N_overall:
            max_N_overall = float(Ns.max())

    plt.xlabel('Source extension N (pixel shifts)')
    plt.ylabel('Visibility V')
    plt.title('Visibility vs Source extension N (Interpolation method, L = 1 m, E = 0.0918 keV)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    # 将横轴范围固定到扫描的最大 N，便于肉眼确认
    try:
        plt.xlim(0, max_N_overall)
    except Exception:
        pass
    plt.tight_layout()
    plt.show()


def print_poly_formulas(fits: dict):
    """多项式输出已停用（仅保留 PCHIP）。"""
    return


# ----------------------- D 映射与理论 sinc -----------------------
def map_N_to_D_bending(N: np.ndarray, R_m: float, L_eff_m: float) -> np.ndarray:
    """弯铁光源：D = (R/L)*N*δx + D0，D0 = λ R / L_eff。"""
    lam = keV2m(ENERGY_KEV)
    delta_x = DETECTOR_PIXEL_M
    D0 = lam * (R_m / L_eff_m)
    slope = (R_m / L_M) * delta_x
    return D0 + slope * N


def theoretical_visibility_sinc(D_m: np.ndarray, d_m: float, R_m: float) -> np.ndarray:
    """V(D) = |sinc(π d D / (λ R))|，并截断到 [0, 1]。
    物理上 V 是可见度，不能为负。
    """
    lam = keV2m(ENERGY_KEV)
    arg = np.pi * d_m * D_m / (lam * R_m)
    v = np.abs(np.sinc(arg / np.pi))
    return np.clip(v, 0.0, 1.0)


def plot_visibility_vs_D(results: dict, fits: dict, R_m: float = 18.0, L_eff_m: float = 1.7,
                         pchip_points: int = 800, theory_points: int = 220):
    """将插值结果 V(N) 映射到 V(D)，并与理论 sinc 进行对比。"""
    plt.figure(figsize=(11, 7))
    colors = {5.0: 'tab:blue', 10.0: 'tab:orange', 15.0: 'tab:green'}
    # 调试打印映射参数
    lam = keV2m(ENERGY_KEV)
    D0 = lam * (R_m / L_eff_m)
    slope = (R_m / L_M) * DETECTOR_PIXEL_M
    print(f"[Debug][D mapping] λ={lam:.6e} m, R={R_m:.3f} m, L_eff={L_eff_m:.3f} m, L={L_M:.3f} m")
    print(f"[Debug][D mapping] D0 = λ*R/L_eff = {D0:.6e} m ({D0*1e6:.3f} μm), slope dD/dN = (R/L)*δx = {slope:.6e} m")

    for d_um, (Ns, Vs) in results.items():
        d_m = d_um * 1e-6
        pchip = fits[d_um]['pchip']
        # 用细网格的 N 来画平滑曲线
        N_fine = np.linspace(Ns.min(), Ns.max(), int(pchip_points))
        V_interp = pchip(N_fine)
        # 数值插值可能出现轻微负值或>1，进行物理截断
        V_interp = np.clip(V_interp, 0.0, 1.0)
        D_fine = map_N_to_D_bending(N_fine, R_m=R_m, L_eff_m=L_eff_m)
        # 理论曲线：直接用解析式在较稀疏的 D 栅格上画“点”
        D_min, D_max = float(D_fine.min()), float(D_fine.max())
        D_theory = np.linspace(D_min, D_max, int(theory_points))
        V_theory = theoretical_visibility_sinc(D_theory, d_m=d_m, R_m=R_m)

        c = colors.get(d_um, None)
        # 数据（散点映射到 D）
        D_scatter = map_N_to_D_bending(Ns, R_m=R_m, L_eff_m=L_eff_m)
        plt.scatter(D_scatter*1e6, np.clip(Vs, 0.0, 1.0), s=10, alpha=0.45, color=c, label=f'd={d_um:.0f} μm (data→D)')
        # 插值（PCHIP）
        plt.plot(D_fine*1e6, V_interp, '-', color=c, lw=2.0, label=f'd={d_um:.0f} μm (PCHIP→D)')
        # 理论 sinc（解析式点，不连线）
        plt.scatter(D_theory*1e6, V_theory, s=18, facecolors='none', edgecolors=c, alpha=0.85,
                    label=f'd={d_um:.0f} μm (theory sinc, points)')

    plt.xlabel('Source size D (μm)')
    plt.ylabel('Visibility V')
    plt.title('Visibility vs Source size D: Interpolation (PCHIP) vs Theory sinc')
    plt.grid(True, alpha=0.3)
    # 右上角参数标注
    text = (
        f"λ = {lam*1e9:.3f} nm\n"
        f"R = {R_m:.2f} m,  L = {L_M:.2f} m\n"
        f"L_eff = {L_eff_m:.2f} m\n"
        f"D0 = {D0*1e6:.3f} μm\n"
        f"dD/dN = {slope*1e6:.4f} μm/px"
    )
    ax = plt.gca()
    ax.text(
        0.98, 0.98, text,
        transform=ax.transAxes,
        ha='right', va='top',
        fontsize=9,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='lightgray')
    )
    plt.legend()
    plt.tight_layout()
    plt.show()


def estimate_N_from_visibility(fits: dict, d_um: float, V_target: float) -> float:
    """基于 PCHIP 拟合的 V(N) 关系，给定目标可见度 V，反解 N（数值反插）。
    若目标超出拟合范围，返回 np.nan。
    """
    Ns = np.linspace(0, 300, 3001)
    pchip = fits[d_um]['pchip']
    V_vals = pchip(Ns)
    # 单调性一般满足，做最近点匹配
    if np.any(np.isfinite(V_vals)):
        idx = np.nanargmin(np.abs(V_vals - V_target))
        if 0 <= idx < len(Ns):
            return float(Ns[idx])
    return float('nan')


def main():
    d_list_um = (5.0, 10.0, 15.0)
    # 三段式扫描：500/10, 100/2, 5/0.1
    results = scan_visibility_vs_N(d_values_um=d_list_um, staged=True,
                                   stages=((0.0, 500.0, 10.0), (0.0, 100.0, 2.0), (0.0, 5.0, 0.1)))
    # 调试输出：确认每个缝距的扫描范围与点数
    for d_um, (Ns, Vs) in results.items():
        print(f"[Debug] d = {d_um:.0f} μm -> N in [{Ns.min():.1f}, {Ns.max():.1f}], count = {len(Ns)}")
    fits = fit_visibility_curves(results)
    plot_results(results, fits)
    # 新图：将 N→D（弯铁光源），对比理论 sinc
    plot_visibility_vs_D(results, fits, R_m=18.0, L_eff_m=1.7)

    # 示例：给定一个目标可见度，估计 N（以 d=10 μm 为例）
    V_example = 0.5
    N_est = estimate_N_from_visibility(fits, d_um=10.0, V_target=V_example)
    print(f"[Inverse] For d=10 μm, V≈{V_example:.3f} -> estimated N≈{N_est:.2f}")


if __name__ == '__main__':
    main()


