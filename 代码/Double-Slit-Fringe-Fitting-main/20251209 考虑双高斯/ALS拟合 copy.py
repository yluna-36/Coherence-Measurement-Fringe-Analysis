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

# 生成平滑曲线用于绘图
d_smooth = np.linspace(0, 25, 200) # 从 0 画到 25 um
v_smooth = coherence_func(d_smooth, sigma_fit)

# ==============================================================================
# 3. 绘图 (完全复刻 ALS Figure 4 风格)
# ==============================================================================
plt.rcParams['font.family'] = 'Arial' # 论文常用字体
plt.rcParams['font.size'] = 12

fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)

# (1) 绘制拟合曲线 (黑色实线)
ax.plot(d_smooth, v_smooth, 'k-', linewidth=1.5, label='Gaussian Fit')

# (2) 绘制实验数据点 (空心圆圈，带边框)
# facecolors='none' 使得圆圈内部透明，edgecolors='k' 黑色边框
ax.scatter(d_exp, v_exp, s=80, facecolors='none', edgecolors='k', linewidths=1.5, label='Experimental Data')

# (3) 标注相干长度 Lc (放在图表中合适的位置)
# 这里自动定位在曲线右上方
text_x = 10
text_y = 0.8
ax.text(text_x, text_y, 
        f'$L_{{c}} = {Lc_als:.1f}\ \mu m$\n(ALS Definition)', 
        fontsize=14, color='black', verticalalignment='top')

# (4) 绘制 ALS 风格的辅助网格
ax.grid(True, which='major', linestyle='--', color='gray', alpha=0.5)

# (5) 坐标轴标签 (复刻论文原文描述)
ax.set_xlabel('Separation [$\mu m$]', fontsize=14, weight='bold')
ax.set_ylabel('Visibility $\mu$', fontsize=14, weight='bold')

# (6) 范围设置
ax.set_xlim(0, 20)
ax.set_ylim(0, 1.05)

# (7) 刻度设置
ax.tick_params(axis='both', which='major', direction='in', length=5, width=1)

# 保存与展示
plt.tight_layout()
plt.savefig('ALS_Style_Coherence_Plot.png', dpi=300)
plt.show()

# ==============================================================================
# 4. 输出计算结果
# ==============================================================================
print(f"{'='*40}")
print(f"拟合结果报告")
print(f"{'='*40}")
print(f"输入数据 (间距 -> 可见度):")
for d, v in zip(d_exp, v_exp):
    print(f"  {d:2d} um -> {v:.4f}")
print(f"{'-'*40}")
print(f"拟合特征值 sigma  = {sigma_fit:.2f} um")
print(f"ALS 定义相干长度 Lc = {Lc_als:.2f} um")
print(f"(对应可见度 V(Lc)   = {coherence_func(Lc_als, sigma_fit):.4f})")
print(f"{'='*40}")