import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ==============================================================================
# 1. 数据录入 (从你上传的图片中提取)
# ==============================================================================
# 假设 motor 位置 40.75, 43.25, 45.75 分别对应双缝间距 5, 10, 15 um
# 如果你的对应关系不同，请修改 d_exp 数组
d_exp = np.array([5, 10, 15])       # 双缝间距 [um]
v_exp = np.array([0.9752, 0.9253, 0.8216]) # 提取的可见度 [0~1]

# ==============================================================================
# 2. 核心算法: 高斯拟合与相干长度计算
# ==============================================================================

# 定义高斯相干函数 (归一化，中心为1)
# V(x) = exp( -x^2 / (2 * sigma^2) )
def coherence_func(d, sigma):
    return np.exp(-(d**2) / (2 * sigma**2))

# 执行拟合
# p0=[10] 是初始猜测 sigma=10um
popt, pcov = curve_fit(coherence_func, d_exp, v_exp, p0=[10])
sigma_fit = popt[0]

# --- 关键计算: 伯克利 ALS 定义的相干长度 Lc ---
# 根据 ALS 论文 Equation (5): Lc 是 |mu|^2 的积分
# 对于高斯函数，积分结果为 sqrt(pi) * sigma
Lc_als = np.sqrt(np.pi) * sigma_fit

# --- 关键计算: 不同定义的相干长度 ---
# 1. 0.95 可见度 (Full Coherence)
# 0.95 = exp(-d^2 / (2 * sigma^2)) => d = sigma * sqrt(2 * ln(1/0.95))
d_95 = sigma_fit * np.sqrt(2 * np.log(1/0.95))
v_95 = 0.95

# 2. 特征 sigma (Characteristic sigma)
# V = exp(-1/2) approx 0.6065
d_sigma = sigma_fit
v_sigma = np.exp(-0.5)

# 3. 标准 1/e (Standard 1/e)
# 1/e = exp(-d^2 / (2 * sigma^2)) => d = sigma * sqrt(2)
d_1e = sigma_fit * np.sqrt(2)
v_1e = np.exp(-1)

# 4. ALS 定义 Lc
# Lc = sqrt(pi) * sigma
v_als = coherence_func(Lc_als, sigma_fit) # exp(-pi/2) approx 0.2079

# 生成平滑曲线用于绘图
x_max = max(100, Lc_als * 1.5)
d_smooth = np.linspace(0, x_max, 500)
v_smooth = coherence_func(d_smooth, sigma_fit)

# ==============================================================================
# 3. 绘图 (增强版: 包含各定义对比与彩色标注)
# ==============================================================================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11

fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

# (1) 绘制拟合曲线
ax.plot(d_smooth, v_smooth, 'k-', linewidth=2, label='Gaussian Fit Curve')

# (2) 绘制实验数据点
ax.scatter(d_exp, v_exp, s=100, facecolors='none', edgecolors='k', linewidths=1.5, zorder=5, label='Experimental Data')

# (3) 标注各个定义的点
points = [
    (d_95, v_95, 'green', f'Full Coherence (0.95)\n$d = {d_95:.1f} \mu m$'),
    (d_sigma, v_sigma, 'blue', f'Characteristic $\sigma$ (0.61)\n$d = {d_sigma:.1f} \mu m$'),
    (d_1e, v_1e, 'orange', f'Standard $1/e$ (0.37)\n$d = {d_1e:.1f} \mu m$'),
    (Lc_als, v_als, 'red', f'ALS Definition $L_c$ ({v_als:.2f})\n$d = {Lc_als:.1f} \mu m$')
]

for d, v, color, label in points:
    # 画点
    ax.plot(d, v, marker='o', color=color, markersize=6, zorder=6)
    # 画虚线
    ax.axhline(y=v, xmin=0, xmax=d/x_max, color=color, linestyle='--', linewidth=1, alpha=0.7)
    ax.axvline(x=d, ymin=0, ymax=v/1.05, color=color, linestyle='--', linewidth=1, alpha=0.7)
    # 加标注
    ax.annotate(label, xy=(d, v), xytext=(d+3, v+0.02),
                fontsize=9, color=color, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=color, lw=0.5))

# (4) 装饰细节
ax.set_title('Comparison of Spatial Coherence Definitions', fontsize=16, pad=20)
ax.set_xlabel('Separation Distance $d$ [$\mu m$]', fontsize=14, weight='bold')
ax.set_ylabel('Visibility $\mu$', fontsize=14, weight='bold')

ax.set_xlim(0, x_max)
ax.set_ylim(0, 1.05)
ax.grid(True, linestyle=':', alpha=0.4)

# (5) 增加拟合信息框
textstr = f'Fit Results:\n$\sigma = {sigma_fit:.2f}\ \mu m$\n$L_c = {Lc_als:.2f}\ \mu m$'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.3)
ax.text(0.03, 0.05, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='bottom', bbox=props)

ax.legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.savefig('ALS_Enhanced_Comparison_Plot.png', dpi=300)
plt.show()

# ==============================================================================
# 4. 输出计算结果
# ==============================================================================
print(f"{'='*50}")
print(f"拟合结果报告 (增强型)")
print(f"{'='*50}")
print(f"1. 输入实验数据:")
for d, v in zip(d_exp, v_exp):
    print(f"   距离 {d:2d} um -> 测量可见度 {v:.4f}")
print(f"{'-'*50}")
print(f"2. 拟合参数:")
print(f"   Sigma (σ) = {sigma_fit:.2f} um")
print(f"3. 不同定义的相干长度对比:")
print(f"   - Full Coherence (0.95):  {d_95:.2f} um")
print(f"   - Characteristic σ (0.61): {d_sigma:.2f} um")
print(f"   - Standard 1/e (0.37):    {d_1e:.2f} um")
print(f"   - ALS Definition Lc:       {Lc_als:.2f} um (V ≈ {v_als:.4f})")
print(f"{'='*50}")