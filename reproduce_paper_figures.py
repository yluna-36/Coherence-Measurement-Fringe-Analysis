#!/usr/bin/env python3
"""
复现论文图片的不对称双缝仿真
基于论文Figure S7, S8, S9的精确复现
"""

import numpy as np
import matplotlib.pyplot as plt
from diffractio import um, mm, nm
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.scalar_masks_XY import Scalar_mask_XY

def keV_to_wavelength(energy_kev):
    """将X射线能量(keV)转换为波长(μm)"""
    hc = 1.2398  # keV·μm
    wavelength_um = hc / energy_kev
    return wavelength_um

def create_figure_s7_masks(x, y, wavelength):
    """
    创建Figure S7中显示的掩模组合过程
    1: 理想双缝
    2: 1μm单缝
    1+2: 不对称双缝
    """
    # 1. 理想双缝 (3μm宽，10μm间距)
    mask1 = Scalar_mask_XY(x, y, wavelength)
    mask1.double_slit(x0=0*um, size=3*um, separation=10*um)
    
    # 2. 1μm单缝 (位置与右侧狭缝边缘对齐)
    mask2 = Scalar_mask_XY(x, y, wavelength)
    # 右侧狭缝中心在5μm，右边缘在6.5μm
    # 1μm单缝中心位置在6.5 + 0.5 = 7μm
    mask2.slit(x0=7*um, size=1*um)
    
    # 3. 不对称双缝 (1+2)
    mask_asymmetric = Scalar_mask_XY(x, y, wavelength)
    mask_asymmetric.u = mask1.u + mask2.u
    
    return mask1, mask2, mask_asymmetric

def create_equal_width_double_slit(x, y, wavelength):
    """创建等宽双缝 (Figure S8) - 两个狭缝宽度相等"""
    mask = Scalar_mask_XY(x, y, wavelength)
    mask.double_slit(x0=0*um, size=3*um, separation=10*um)
    return mask

def create_asymmetric_double_slit(x, y, wavelength):
    """创建不对称双缝 (Figure S9) - 基于Figure S7的不对称双缝"""
    # 使用Figure S7的不对称双缝
    _, _, mask_asymmetric = create_figure_s7_masks(x, y, wavelength)
    return mask_asymmetric

def plot_figure_s7():
    """复现Figure S7 - 不对称双缝构建过程"""
    print("复现Figure S7 - 不对称双缝构建过程...")
    
    # 参数设置
    energy_kev = 9.6
    wavelength = keV_to_wavelength(energy_kev) * um
    
    # 定义网格
    x = np.linspace(-100*um, 100*um, 512)
    y = np.linspace(-100*um, 100*um, 512)
    
    # 创建掩模
    mask1, mask2, mask_combined = create_figure_s7_masks(x, y, wavelength)
    
    # 绘制Figure S7
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. 理想双缝
    plt.subplot(1, 3, 1)
    plt.imshow(mask1.u.real, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('1')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    # 2. 1μm单缝
    plt.subplot(1, 3, 2)
    plt.imshow(mask2.u.real, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('2')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    # 3. 组合不对称双缝
    plt.subplot(1, 3, 3)
    plt.imshow(mask_combined.u.real, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('1+2')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    plt.suptitle('Figure S7: 不对称双缝构建过程', fontsize=16)
    plt.tight_layout()
    plt.savefig('figure_s7_reproduction.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return mask_combined

def plot_figure_s8():
    """复现Figure S8 - 等宽双缝干涉"""
    print("复现Figure S8 - 等宽双缝干涉...")
    
    # 参数设置
    energy_kev = 9.6
    wavelength = keV_to_wavelength(energy_kev) * um
    
    # 定义网格
    x = np.linspace(-100*um, 100*um, 1024)
    y = np.linspace(-100*um, 100*um, 1024)
    
    # 创建光源和掩模
    source = Scalar_source_XY(x, y, wavelength)
    source.plane_wave(A=1.0)
    
    mask = create_equal_width_double_slit(x, y, wavelength)
    
    # 计算衍射
    u0 = source * mask
    u1 = u0.RS(z=1000*mm)  # 1米传播
    
    # 绘制结果
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 双缝掩模
    plt.subplot(1, 3, 1)
    plt.imshow(mask.u.real, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('Double slit')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    # 干涉条纹
    plt.subplot(1, 3, 2)
    intensity = np.abs(u1.u)**2
    plt.imshow(intensity, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('Interference fringes')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    # 强度剖面
    plt.subplot(1, 3, 3)
    center_y = len(y) // 2
    profile = intensity[center_y, :]
    profile = profile / np.max(profile)
    plt.plot(x/um, profile, 'b-', linewidth=2)
    plt.xlabel('h [profile]')
    plt.ylabel('Intensity')
    plt.title('Intensity Profile')
    plt.grid(True, alpha=0.3)
    
    plt.suptitle('Figure S8: 等宽双缝干涉 (对称条纹)', fontsize=16)
    plt.tight_layout()
    plt.savefig('figure_s8_reproduction.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return u1

def plot_figure_s9():
    """复现Figure S9 - 不对称双缝干涉"""
    print("复现Figure S9 - 不对称双缝干涉...")
    
    # 参数设置
    energy_kev = 9.6
    wavelength = keV_to_wavelength(energy_kev) * um
    
    # 定义网格
    x = np.linspace(-100*um, 100*um, 1024)
    y = np.linspace(-100*um, 100*um, 1024)
    
    # 创建光源和掩模
    source = Scalar_source_XY(x, y, wavelength)
    source.plane_wave(A=1.0)
    
    mask = create_asymmetric_double_slit(x, y, wavelength)
    
    # 计算衍射
    u0 = source * mask
    u1 = u0.RS(z=1000*mm)  # 1米传播
    
    # 绘制结果
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 双缝掩模
    plt.subplot(1, 3, 1)
    plt.imshow(mask.u.real, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('Double slits')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    # 干涉条纹
    plt.subplot(1, 3, 2)
    intensity = np.abs(u1.u)**2
    plt.imshow(intensity, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('Interference fringes')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    # 强度剖面
    plt.subplot(1, 3, 3)
    center_y = len(y) // 2
    profile = intensity[center_y, :]
    profile = profile / np.max(profile)
    plt.plot(x/um, profile, 'b-', linewidth=2)
    plt.xlabel('h [profile]')
    plt.ylabel('Intensity')
    plt.title('Intensity Profile')
    plt.grid(True, alpha=0.3)
    
    plt.suptitle('Figure S9: 不对称双缝干涉 (强相位斜坡)', fontsize=16)
    plt.tight_layout()
    plt.savefig('figure_s9_reproduction.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return u1

def compare_asymmetric_vs_symmetric():
    """对比不对称双缝与对称双缝的结果"""
    print("对比分析不对称vs对称双缝...")
    
    # 参数设置
    energy_kev = 9.6
    wavelength = keV_to_wavelength(energy_kev) * um
    
    # 定义网格
    x = np.linspace(-100*um, 100*um, 1024)
    y = np.linspace(-100*um, 100*um, 1024)
    
    # 创建光源
    source = Scalar_source_XY(x, y, wavelength)
    source.plane_wave(A=1.0)
    
    # 创建掩模
    mask_asymmetric = create_asymmetric_double_slit(x, y, wavelength)
    mask_symmetric = create_equal_width_double_slit(x, y, wavelength)
    
    # 计算衍射
    u0_asym = source * mask_asymmetric
    u1_asym = u0_asym.RS(z=1000*mm)
    
    u0_sym = source * mask_symmetric
    u1_sym = u0_sym.RS(z=1000*mm)
    
    # 对比分析
    intensity_asym = np.abs(u1_asym.u)**2
    intensity_sym = np.abs(u1_sym.u)**2
    
    center_y = len(y) // 2
    profile_asym = intensity_asym[center_y, :] / np.max(intensity_asym[center_y, :])
    profile_sym = intensity_sym[center_y, :] / np.max(intensity_sym[center_y, :])
    
    # 绘制对比
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.imshow(mask_symmetric.u.real, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('对称双缝掩模')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    plt.subplot(2, 2, 2)
    plt.imshow(mask_asymmetric.u.real, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('不对称双缝掩模')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    plt.subplot(2, 2, 3)
    plt.imshow(intensity_sym, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('对称双缝干涉')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    plt.subplot(2, 2, 4)
    plt.imshow(intensity_asym, extent=[x[0]/um, x[-1]/um, y[0]/um, y[-1]/um], 
               cmap='hot', origin='lower')
    plt.colorbar()
    plt.title('不对称双缝干涉')
    plt.xlabel('x (μm)')
    plt.ylabel('y (μm)')
    
    plt.tight_layout()
    plt.savefig('comparison_asymmetric_vs_symmetric.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 强度剖面对比
    plt.figure(figsize=(10, 6))
    plt.plot(x/um, profile_sym, 'b-', label='对称双缝', linewidth=2)
    plt.plot(x/um, profile_asym, 'r-', label='不对称双缝', linewidth=2)
    plt.xlabel('x (μm)')
    plt.ylabel('归一化强度')
    plt.title('强度剖面对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('intensity_profile_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 计算不对称性
    total_sym = np.sum(profile_sym)
    total_asym = np.sum(profile_asym)
    
    centroid_sym = np.sum(x * profile_sym) / total_sym
    centroid_asym = np.sum(x * profile_asym) / total_asym
    
    asymmetry = centroid_asym - centroid_sym
    
    print(f"\n=== 对比分析结果 ===")
    print(f"对称双缝质心: {centroid_sym/um:.3f} μm")
    print(f"不对称双缝质心: {centroid_asym/um:.3f} μm")
    print(f"不对称性 (质心偏移): {asymmetry/um:.3f} μm")

def main():
    """主函数 - 复现所有论文图片"""
    print("=== 复现论文Figure S7, S8, S9 ===")
    print(f"X射线能量: 9.6 keV")
    print(f"波长: {keV_to_wavelength(9.6):.6f} μm")
    
    # 复现Figure S7 - 不对称双缝构建过程
    mask_asymmetric = plot_figure_s7()
    
    # 复现Figure S8 - 等宽双缝干涉
    u1_symmetric = plot_figure_s8()
    
    # 复现Figure S9 - 不对称双缝干涉
    u1_asymmetric = plot_figure_s9()
    
    # 对比分析
    compare_asymmetric_vs_symmetric()
    
    print("\n=== 复现完成！ ===")
    print("生成的文件:")
    print("  - figure_s7_reproduction.png: Figure S7复现")
    print("  - figure_s8_reproduction.png: Figure S8复现")
    print("  - figure_s9_reproduction.png: Figure S9复现")
    print("  - comparison_asymmetric_vs_symmetric.png: 对比分析")
    print("  - intensity_profile_comparison.png: 强度剖面对比")

if __name__ == "__main__":
    main()
