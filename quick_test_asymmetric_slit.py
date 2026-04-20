#!/usr/bin/env python3
"""
快速测试不对称双缝衍射仿真
用于验证基本功能和参数设置
"""

import numpy as np
import matplotlib.pyplot as plt
from diffractio import um, mm
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.scalar_masks_XY import Scalar_mask_XY

def keV_to_wavelength(energy_kev):
    """将X射线能量(keV)转换为波长(μm)"""
    hc = 1.2398  # keV·μm
    wavelength_um = hc / energy_kev
    return wavelength_um

def quick_test():
    """快速测试不对称双缝仿真"""
    
    # 参数设置
    energy_kev = 9.6
    wavelength = keV_to_wavelength(energy_kev) * um
    print(f"9.6 keV 对应波长: {wavelength/um:.6f} μm")
    
    # 简化的计算网格（用于快速测试）
    x = np.linspace(-500*um, 500*um, 512)  # 1mm视场
    y = np.linspace(-200*um, 200*um, 256)  # 0.4mm视场
    
    # 双缝参数
    slit_width = 3*um
    separation = 10*um
    extra_slit_width = 1*um
    
    # 传播距离（缩短用于快速测试）
    z_propagation = 1000*mm  # 1米
    
    print(f"测试参数:")
    print(f"  网格: {len(x)} x {len(y)}")
    print(f"  视场: {x[-1]-x[0]:.0f} μm x {y[-1]-y[0]:.0f} μm")
    print(f"  传播距离: {z_propagation/mm:.0f} mm")
    
    # 1. 创建光源
    source = Scalar_source_XY(x, y, wavelength)
    source.plane_wave(A=1.0)
    
    # 2. 创建不对称双缝
    # 理想双缝
    double_slit = Scalar_mask_XY(x, y, wavelength)
    double_slit.double_slit(x0=0*um, size=slit_width, separation=separation)
    
    # 额外单缝（与右侧狭缝边缘对齐）
    single_slit = Scalar_mask_XY(x, y, wavelength)
    single_slit_center = separation/2 + slit_width/2 + extra_slit_width/2  # 7μm
    single_slit.slit(x0=single_slit_center, size=extra_slit_width)
    
    # 叠加
    asymmetric_mask = Scalar_mask_XY(x, y, wavelength)
    asymmetric_mask.u = double_slit.u + single_slit.u
    
    # 3. 对称双缝（对比）
    symmetric_mask = Scalar_mask_XY(x, y, wavelength)
    symmetric_mask.double_slit(x0=0*um, size=slit_width, separation=separation)
    
    # 4. 计算衍射
    u0_asymmetric = source * asymmetric_mask
    u0_symmetric = source * symmetric_mask
    
    u1_asymmetric = u0_asymmetric.RS(z=z_propagation)
    u1_symmetric = u0_symmetric.RS(z=z_propagation)
    
    # 5. 简单可视化 - 分别绘制
    print("绘制掩模...")
    
    # 不对称双缝掩模
    plt.figure(figsize=(8, 6))
    asymmetric_mask.draw(kind='intensity', title='不对称双缝掩模')
    plt.savefig('asymmetric_mask.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 对称双缝掩模
    plt.figure(figsize=(8, 6))
    symmetric_mask.draw(kind='intensity', title='对称双缝掩模')
    plt.savefig('symmetric_mask.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 不对称双缝衍射
    plt.figure(figsize=(8, 6))
    u1_asymmetric.draw(kind='intensity', title='不对称双缝衍射')
    plt.savefig('asymmetric_diffraction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 对称双缝衍射
    plt.figure(figsize=(8, 6))
    u1_symmetric.draw(kind='intensity', title='对称双缝衍射')
    plt.savefig('symmetric_diffraction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 6. 强度剖面对比
    print("分析强度剖面...")
    center_y_idx = len(y) // 2
    intensity_asymmetric = np.abs(u1_asymmetric.u[center_y_idx, :])**2
    intensity_symmetric = np.abs(u1_symmetric.u[center_y_idx, :])**2
    
    # 归一化
    intensity_asymmetric /= np.max(intensity_asymmetric)
    intensity_symmetric /= np.max(intensity_symmetric)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x/um, intensity_asymmetric, 'r-', label='不对称双缝', linewidth=2)
    plt.plot(x/um, intensity_symmetric, 'b-', label='对称双缝', linewidth=2)
    plt.xlabel('x (μm)')
    plt.ylabel('归一化强度')
    plt.title('中心线强度剖面对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('intensity_profiles.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 7. 分析不对称性
    # 计算质心
    total_asymmetric = np.sum(intensity_asymmetric)
    total_symmetric = np.sum(intensity_symmetric)
    
    centroid_asymmetric = np.sum(x * intensity_asymmetric) / total_asymmetric
    centroid_symmetric = np.sum(x * intensity_symmetric) / total_symmetric
    
    asymmetry = centroid_asymmetric - centroid_symmetric
    
    print(f"\n分析结果:")
    print(f"  不对称双缝质心: {centroid_asymmetric/um:.2f} μm")
    print(f"  对称双缝质心: {centroid_symmetric/um:.2f} μm")
    print(f"  不对称性: {asymmetry/um:.2f} μm")
    
    # 8. 理论分析
    theoretical_angle = wavelength / separation  # 弧度
    theoretical_angle_mrad = theoretical_angle * 1000  # 毫弧度
    print(f"  理论衍射角: {theoretical_angle_mrad:.3f} mrad")
    
    return {
        'wavelength': wavelength,
        'asymmetry': asymmetry,
        'intensity_asymmetric': intensity_asymmetric,
        'intensity_symmetric': intensity_symmetric,
        'x': x,
        'theoretical_angle_mrad': theoretical_angle_mrad
    }

if __name__ == "__main__":
    result = quick_test()
    print("\n快速测试完成！")
    print("生成的文件:")
    print("  - asymmetric_mask.png: 不对称双缝掩模")
    print("  - symmetric_mask.png: 对称双缝掩模")
    print("  - asymmetric_diffraction.png: 不对称双缝衍射")
    print("  - symmetric_diffraction.png: 对称双缝衍射")
    print("  - intensity_profiles.png: 强度剖面对比")
