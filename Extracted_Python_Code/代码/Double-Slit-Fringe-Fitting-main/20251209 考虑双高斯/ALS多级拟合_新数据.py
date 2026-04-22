import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ==============================================================================
# 1. 录入您的实验数据 (基于您提供的图片结果)
# ==============================================================================
d_exp = np.array([23, 19, 9, 15, 7, 11, 13, 17, 5, 10])       # 双缝间距 [um]
v_exp = np.array([0.2403, 0.4032, 0.831, 0.5784, 0.845, 0.7035, 0.6086, 0.4782, 0.9861, 0.7848]) # 提取的可见度

# 为了绘图美观，把数据按横坐标排序
sort_idx = np.argsort(d_exp)
d_exp = d_exp[sort_idx]
v_exp = v_exp[sort_idx]

# ==============================================================================
# 2. 核心计算
# ==============================================================================

# 定义高斯相干函数模型
def gaussian_func(x, sigma):
    return np.exp(-(x**2) / (2 * sigma**2))

# 拟合 sigma
popt, pcov = curve_fit(gaussian_func, d_exp, v_exp, p0=[10])
sigma_fit = popt[0]

# 计算R^2
residuals = v_exp - gaussian_func(d_exp, sigma_fit)
ss_res = np.sum(residuals**2)
ss_tot = np.sum((v_exp - np.mean(v_exp))**2)
r_squared = 1 - (ss_res / ss_tot)

# --- 计算四大标准定义的距离 ---

# 1. 全相干 (Full Coherence): V = 0.95  <--- 【已修改】
# 更加严格的"完美"标准
V_full = 0.95
d_full = sigma_fit * np.sqrt(-2 * np.log(V_full))

# 2. 特征值 (Characteristic Value): V ≈ 0.61 (即 1*sigma)
# 数学拟合的基准
V_sigma = np.exp(-0.5)
d_sigma = sigma_fit 

# 3. 标准相干长度 (Std Coherence Length): V ≈ 0.37 (即 1/e)
# 物理学通用标准
V_1e = np.exp(-1)
d_1e = sigma_fit * np.sqrt(2)

# 4. 伯克利/ALS 定义 (Lc): V ≈ 0.21 (即 Lc积分)
# 您的导师觉得"条纹很弱"的标准
d_Lc = np.sqrt(np.pi) * sigma_fit
V_Lc = gaussian_func(d_Lc, sigma_fit)

# ==============================================================================
# 3. 绘图 (学术级标注)
# ==============================================================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 12

fig, ax = plt.subplots(figsize=(10, 7), dpi=150)

# 生成平滑曲线
x_smooth = np.linspace(0, 30, 500)
y_smooth = gaussian_func(x_smooth, sigma_fit)

# 绘制曲线和数据点
ax.plot(x_smooth, y_smooth, 'k-', linewidth=2, label='Gaussian Fit Curve')
ax.scatter(d_exp, v_exp, s=120, facecolors='white', edgecolors='black', linewidth=1.5, label='Experimental Data', zorder=10)

# --- 添加四个关键定义的辅助线与标注 ---

# 定义样式列表: (数值, 距离, 颜色, 标签名称, 垂直偏移)
markers = [
    (V_full,  d_full,  'green',  'Full Coherence (0.95)', 0.02),  # <--- 【已修改标签】
    (V_sigma, d_sigma, 'blue',   'Characteristic $\sigma$ (0.61)', 0.02),
    (V_1e,    d_1e,    'orange', 'Standard $1/e$ (0.37)', 0.02),
    (V_Lc,    d_Lc,    'red',    'ALS Definition $L_c$ (0.21)', 0.02)
]

for v, d, color, label, offset in markers:
    # 画虚线
    ax.hlines(v, 0, d, colors=color, linestyles='--', alpha=0.6)
    ax.vlines(d, 0, v, colors=color, linestyles='--', alpha=0.6)
    # 画实心点
    ax.plot(d, v, 'o', color=color, markersize=6)
    # 添加文字标注 (带箭头的标注更清晰)
    ax.annotate(f'{label}\n$d={d:.1f} \mu m$', 
                xy=(d, v), xytext=(d+1.5, v+offset),
                color=color, fontsize=10, weight='bold',
                arrowprops=dict(arrowstyle='->', color=color, alpha=0.6))

# 设置坐标轴
ax.set_xlabel('Separation Distance $d$ [$\mu m$]', fontsize=14, weight='bold')
ax.set_ylabel('Visibility $\mu$', fontsize=14, weight='bold')
ax.set_title('Comparison of Spatial Coherence Definitions', fontsize=16, pad=20)
ax.set_xlim(0, 30)
ax.set_ylim(0, 1.1)
ax.grid(True, linestyle=':', alpha=0.5)
ax.legend(loc='upper right', frameon=True, fontsize=11)

# 添加拟合结果信息框
info_text = (f"Fit Results:\n"
             f"$\sigma$ = {sigma_fit:.2f} $\mu m$\n"
             f"$R^2$ = {r_squared:.4f}")
ax.text(0.02, 0.05, info_text, transform=ax.transAxes, fontsize=12,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

plt.tight_layout()
plt.savefig('All_Definitions_Comparison_NewData.png', dpi=300)
plt.show()

# 打印最终计算结果供您参考
print(f"{'='*50}")
print(f"相干性定义计算结果汇总 (基于您的数据):")
print(f"{'-'*50}")
print(f"1. 全相干 (0.95) : {d_full:.2f} um (严格标准)") # <--- 【已修改】
print(f"2. 特征值 (0.61) : {d_sigma:.2f} um (拟合基准)")
print(f"3. 标准值 (0.37) : {d_1e:.2f} um (物理通用)")
print(f"4. ALS值 (0.21)  : {d_Lc:.2f} um (伯克利定义)")
print(f"拟合 R^2 值      : {r_squared:.4f}")
print(f"{'='*50}")
