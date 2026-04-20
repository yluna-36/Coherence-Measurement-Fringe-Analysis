import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

##################################################################################
# 确定观测强度分布

# 读取CSV文件 - 修改为你的文件名
img_data = pd.read_csv('roll-rock 5um_profile.csv')  # 从TIF转换的CSV文件

pixels = np.array(img_data['Distance_(_)'])
counts = np.array(img_data['Gray_Value'])

norm_intensity = counts / np.linalg.norm(counts)

plt.figure(figsize=(12,6))
plt.plot(pixels, norm_intensity, c='k', linewidth=1)
plt.ylabel('强度 (a.u.)', fontsize=12)
plt.xlabel('像素位置', fontsize=12)
plt.title('观测到的干涉条纹强度分布')
plt.grid(True, alpha=0.3)
plt.show()

#################################################################################
# 系统参数初始化和理论图样计算

def keV2m(keV):
    """将光子能量 [keV] 转换为波长 [m]
    注意：真空中的计算
    """
    wl = 1./(keV*1000)*4.1356*(10**(-7))*2.9998
    return wl

# 实验参数 - 请根据你的实验修改这些值
ener = 6.9                    # X射线能量 (keV) - 请修改为你的能量
I_0 = 1                       # 初始强度
a = 3.2e-6                    # 单缝宽度 (m) - 请修改为你的缝宽
d = 101e-6                    # 双缝间距 (m) - 请修改为你的缝间距
L = 6.0                       # 缝到探测器距离 (m) - 请修改为你的距离
detec_pixel_size = 0.72e-6    # 探测器像素尺寸 (m) - 请修改为你的像素尺寸

# 创建位置坐标数组，适应2046像素宽度
pixel_range = len(pixels)
center_pixel = pixel_range // 2
x_pixels = np.arange(-center_pixel, pixel_range-center_pixel)
x = x_pixels * detec_pixel_size

print(f"图像参数:")
print(f"  像素数量: {pixel_range}")
print(f"  中心像素: {center_pixel}")
print(f"  物理尺寸: {x.min()*1e6:.1f} 到 {x.max()*1e6:.1f} 微米")

def coh_inter_patt(x):
    """计算相干干涉图样"""
    lam = keV2m(ener)
    sinq_part = ((np.sin((np.pi*x*a)/(lam*L))/((np.pi*x*a)/(lam*L)))**2)
    sinq_part = np.nan_to_num(sinq_part, nan=1)
    inter_pat = I_0*(np.cos((np.pi*x*d)/(lam*L))**2)*sinq_part
    return inter_pat

def coh_inter_patt_sft(x, detec_pixel_size, sft=10):
    """计算带位移的干涉图样（用于模拟源扩展效应）"""
    lam = keV2m(ener)
    x_shifted = x + (sft * detec_pixel_size)
    sinq_part = ((np.sin((np.pi*x_shifted*a)/(lam*L))/((np.pi*x_shifted*a)/(lam*L)))**2)
    sinq_part = np.nan_to_num(sinq_part, nan=1)
    inter_pat = I_0*(np.cos((np.pi*x_shifted*d)/(lam*L))**2)*sinq_part
    return inter_pat

# 计算理论干涉图样
inter_pat = coh_inter_patt(x)
max_vals = np.sort(argrelextrema(inter_pat, np.greater)[0])
min_vals = np.sort(argrelextrema(inter_pat, np.less)[0])

fig = plt.figure(figsize=(12,6))
ax1 = fig.add_subplot(111)
ax1.plot(x_pixels, inter_pat, label='理论中心图样', color='blue')
ax1.plot(x_pixels[max_vals], inter_pat[max_vals], 'ro', label='理论极大值', markersize=4)
ax1.plot(x_pixels[min_vals], inter_pat[min_vals], 'go', label='理论极小值', markersize=4)
ax1.set_xlabel('像素位置')
ax1.set_ylabel('强度 (a.u.)')
ax1.set_title('理论干涉图样')
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.show()

##############################################################################
# 模糊图样和曲线拟合程序

# 初始扩展参数 - 从拟合优度计算开始，然后调整
extension = 7.8  
blur_patt = np.zeros_like(coh_inter_patt(x))

print("正在计算模糊图样...")
for i in np.arange(0, extension, 0.05):
    blur_patt += coh_inter_patt_sft(x, detec_pixel_size, sft=i)
    blur_patt += coh_inter_patt_sft(x, detec_pixel_size, sft=-i)

blur_patt = blur_patt/np.linalg.norm(blur_patt)

fig = plt.figure(figsize=(12,6))
ax1 = fig.add_subplot(111)
ax1.plot(pixels, norm_intensity, color='red', label='观测数据', linewidth=1.5)
ax1.plot(x_pixels, blur_patt, label='理论拟合', color='black', linewidth=1.5)
ax1.set_ylabel('强度 (a.u.)', fontsize=12)
ax1.set_xlabel('像素位置', fontsize=12)
ax1.set_title('观测数据与理论拟合对比')
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.show()

###############################################################################
# 拟合优度计算
# 计算一系列源扩展值的R²值

def Blurred_fringes(N):
    """计算给定扩展参数N下的模糊条纹"""
    extension = N
    blur_patt = np.zeros_like(coh_inter_patt(x))
    
    for i in np.arange(0, extension, 0.1):
        blur_patt += coh_inter_patt_sft(x, detec_pixel_size, sft=i)
        blur_patt += coh_inter_patt_sft(x, detec_pixel_size, sft=-i)
    
    blur_patt = blur_patt/np.linalg.norm(blur_patt)
    return blur_patt

def R_squared(N):
    """计算给定扩展参数N下的R²值"""
    fit = Blurred_fringes(N)
    
    # 选择拟合区域 - 根据你的数据调整范围
    fit_start = max(0, len(norm_intensity)//4)
    fit_end = min(len(norm_intensity), 3*len(norm_intensity)//4)
    
    obs_data = norm_intensity[fit_start:fit_end]
    fit_data = fit[fit_start:fit_end]
    
    ss_res = np.sum(np.square(obs_data - fit_data))
    data_mean = np.mean(obs_data)
    ss_tot = np.sum(np.square(obs_data - data_mean))
    
    if ss_tot == 0:
        return 0
    
    R2 = 1 - (ss_res / ss_tot)
    return R2

print("正在计算拟合优度...")
r2_scan = [R_squared(j) for j in np.arange(1, 30, 0.2)]
N_range = [j for j in np.arange(1, 30, 0.2)]

r2_arr = np.array(r2_scan)
r2_max = np.max(r2_arr)
best_N_index = np.argmax(r2_arr)
best_N = N_range[best_N_index]

print(f'最佳拟合发生在 N = {best_N:.1f}')
print(f'最佳拟合的 R² = {r2_max:.4f}')

plt.figure(figsize=(10, 6))
plt.plot(N_range, r2_scan, 'b-', linewidth=2)
plt.plot(best_N, r2_max, 'ro', markersize=8, label=f'最佳: N={best_N:.1f}, R²={r2_max:.4f}')
plt.xlabel('扩展参数 N')
plt.ylabel('R²')
plt.title('拟合优度 vs 扩展参数')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

###########################################################################
# 可见度计算

def calculate_visibility(norm_intensity, pixels):
    """计算条纹可见度"""
    # 使用更大的order值以适应可能更密集的条纹
    order = max(6, len(norm_intensity)//200)  # 自适应order值
    
    minima = np.sort(argrelextrema(norm_intensity, np.less, order=order)[0])
    maxima = np.sort(argrelextrema(norm_intensity, np.greater, order=order)[0])
    
    if len(maxima) == 0 or len(minima) == 0:
        print("警告：未找到足够的极值点，尝试减小order参数")
        order = 3
        minima = np.sort(argrelextrema(norm_intensity, np.less, order=order)[0])
        maxima = np.sort(argrelextrema(norm_intensity, np.greater, order=order)[0])
    
    central_index = len(norm_intensity) // 2
    
    if len(maxima) > 0 and len(minima) > 0:
        # 找到最接近中心的极值
        closest_max_idx = maxima[np.argmin(np.abs(maxima - central_index))]
        closest_min_idx = minima[np.argmin(np.abs(minima - central_index))]
        
        if abs(closest_max_idx - central_index) < abs(closest_min_idx - central_index):
            max_intensity = norm_intensity[closest_max_idx]
            nearby_minima = minima[np.abs(minima - closest_max_idx) <= len(norm_intensity)//10]
            if len(nearby_minima) > 0:
                closest_min_to_max = nearby_minima[np.argmin(np.abs(nearby_minima - closest_max_idx))]
                min_intensity = norm_intensity[closest_min_to_max]
            else:
                min_intensity = norm_intensity[minima[np.argmin(np.abs(minima - closest_max_idx))]]
        else:
            min_intensity = norm_intensity[closest_min_idx]
            nearby_maxima = maxima[np.abs(maxima - closest_min_idx) <= len(norm_intensity)//10]
            if len(nearby_maxima) > 0:
                closest_max_to_min = nearby_maxima[np.argmin(np.abs(nearby_maxima - closest_min_idx))]
                max_intensity = norm_intensity[closest_max_to_min]
            else:
                max_intensity = norm_intensity[maxima[np.argmin(np.abs(maxima - closest_min_idx))]]
        
        visibility = (max_intensity - min_intensity) / (max_intensity + min_intensity)
        
        plt.figure(figsize=(12, 6))
        plt.plot(pixels, norm_intensity, 'k-', linewidth=1, label='观测数据')
        plt.plot(pixels[maxima], norm_intensity[maxima], 'ro', label=f'极大值 ({len(maxima)}个)', markersize=4)
        plt.plot(pixels[minima], norm_intensity[minima], 'go', label=f'极小值 ({len(minima)}个)', markersize=4)
        plt.xlabel('像素位置')
        plt.ylabel('强度 (a.u.)')
        plt.title(f'条纹可见度分析 - V = {visibility:.4f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        return visibility
    else:
        print("错误：无法找到极值点进行可见度计算")
        return 0

V = calculate_visibility(norm_intensity, pixels)
print(f'条纹可见度为: {V:.4f}')

# 总结输出
print("\n" + "="*60)
print("双缝干涉分析结果总结:")
print("="*60)
print(f"最佳扩展参数: {best_N:.2f}")
print(f"最高拟合优度 R²: {r2_max:.4f}")
print(f"条纹可见度: {V:.4f}")
print(f"使用的实验参数:")
print(f"  X射线能量: {ener} keV")
print(f"  波长: {keV2m(ener)*1e10:.3f} Å")
print(f"  缝宽: {a*1e6:.1f} μm")
print(f"  缝间距: {d*1e6:.1f} μm") 
print(f"  探测距离: {L} m")
print(f"  像素尺寸: {detec_pixel_size*1e6:.2f} μm")
print("="*60)