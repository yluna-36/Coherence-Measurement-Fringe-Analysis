#!/usr/bin/env python3
"""
不对称双缝衍射仿真 - 详细版本
复现论文中的结果：9.6 keV X射线，不对称双缝（理想双缝 + 单缝叠加）
包含详细的分析和多种可视化选项
"""

import numpy as np
import matplotlib.pyplot as plt
from diffractio import um, mm, nm
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.scalar_masks_XY import Scalar_mask_XY

def keV_to_wavelength(energy_kev):
    """将X射线能量(keV)转换为波长(μm)"""
    hc = 1.2398  # keV·μm
    wavelength_nm = hc / energy_kev * 1000
    wavelength_um = wavelength_nm / 1000
    return wavelength_um

def create_asymmetric_double_slit(x, y, wavelength, slit_width=3*um, separation=10*um, extra_slit_width=1*um):
    """
    创建不对称双缝掩模
    
    Args:
        x, y: 坐标网格
        wavelength: 波长
        slit_width: 双缝宽度 (默认3μm)
        separation: 双缝间距 (默认10μm)
        extra_slit_width: 额外单缝宽度 (默认1μm)
    
    Returns:
        不对称双缝掩模
    """
    mask = Scalar_mask_XY(x, y, wavelength)
    
    # 1. 创建理想双缝
    double_slit = Scalar_mask_XY(x, y, wavelength)
    double_slit.double_slit(x0=0*um, size=slit_width, separation=separation)
    
    # 2. 创建额外单缝
    single_slit = Scalar_mask_XY(x, y, wavelength)
    # 单缝位置：与双缝中右侧狭缝的边缘对齐
    # 双缝中心在0，右侧狭缝中心在 separation/2 = 5μm
    # 右侧狭缝右边缘在 5 + slit_width/2 = 6.5μm
    # 单缝中心应该在 6.5 + extra_slit_width/2 = 7μm
    single_slit_center = separation/2 + slit_width/2 + extra_slit_width/2
    single_slit.slit(x0=single_slit_center, size=extra_slit_width)
    
    # 3. 叠加两个掩模
    mask.u = double_slit.u + single_slit.u
    
    return mask, double_slit, single_slit

def analyze_diffraction_pattern(u, x, y, title="衍射图样分析"):
    """分析衍射图样的特征"""
    intensity = np.abs(u)**2
    
    # 找到强度最大值位置
    max_idx = np.unravel_index(np.argmax(intensity), intensity.shape)
    max_x = x[max_idx[1]]
    max_y = y[max_idx[0]]
    max_intensity = intensity[max_idx]
    
    # 计算质心
    total_intensity = np.sum(intensity)
    centroid_x = np.sum(x * np.sum(intensity, axis=0)) / total_intensity
    centroid_y = np.sum(y * np.sum(intensity, axis=1)) / total_intensity
    
    # 计算不对称性（质心偏移）
    asymmetry = centroid_x
    
    print(f"\n{title}:")
    print(f"  最大强度位置: ({max_x/um:.2f}, {max_y/um:.2f}) μm")
    print(f"  最大强度值: {max_intensity:.6f}")
    print(f"  质心位置: ({centroid_x/um:.2f}, {centroid_y/um:.2f}) μm")
    print(f"  不对称性 (质心x偏移): {asymmetry/um:.2f} μm")
    
    return {
        'max_position': (max_x, max_y),
        'max_intensity': max_intensity,
        'centroid': (centroid_x, centroid_y),
        'asymmetry': asymmetry
    }

def plot_intensity_profiles(u_asymmetric, u_symmetric, x, y, wavelength, z_propagation):
    """绘制强度剖面图"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 中心线剖面 (y=0)
    center_y_idx = len(y) // 2
    x_profile_asymmetric = np.abs(u_asymmetric.u[center_y_idx, :])**2
    x_profile_symmetric = np.abs(u_symmetric.u[center_y_idx, :])**2
    
    # 归一化
    x_profile_asymmetric /= np.max(x_profile_asymmetric)
    x_profile_symmetric /= np.max(x_profile_symmetric)
    
    axes[0,0].plot(x/um, x_profile_asymmetric, 'r-', label='不对称双缝', linewidth=2)
    axes[0,0].plot(x/um, x_profile_symmetric, 'b-', label='对称双缝', linewidth=2)
    axes[0,0].set_xlabel('x (μm)')
    axes[0,0].set_ylabel('归一化强度')
    axes[0,0].set_title('中心线强度剖面 (y=0)')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 对数强度剖面
    axes[0,1].semilogy(x/um, x_profile_asymmetric, 'r-', label='不对称双缝', linewidth=2)
    axes[0,1].semilogy(x/um, x_profile_symmetric, 'b-', label='对称双缝', linewidth=2)
    axes[0,1].set_xlabel('x (μm)')
    axes[0,1].set_ylabel('归一化强度 (对数)')
    axes[0,1].set_title('中心线强度剖面 (对数)')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 差异分析
    difference = x_profile_asymmetric - x_profile_symmetric
    axes[1,0].plot(x/um, difference, 'g-', linewidth=2)
    axes[1,0].set_xlabel('x (μm)')
    axes[1,0].set_ylabel('强度差异')
    axes[1,0].set_title('不对称 - 对称双缝强度差异')
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # 角度分布 (远场近似)
    # 在远场，角度 θ ≈ x/z
    angles_rad = x / z_propagation
    angles_mrad = angles_rad * 1000  # 转换为毫弧度
    
    axes[1,1].plot(angles_mrad, x_profile_asymmetric, 'r-', label='不对称双缝', linewidth=2)
    axes[1,1].plot(angles_mrad, x_profile_symmetric, 'b-', label='对称双缝', linewidth=2)
    axes[1,1].set_xlabel('角度 (mrad)')
    axes[1,1].set_ylabel('归一化强度')
    axes[1,1].set_title('角度分布')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('intensity_profiles_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    # 参数设置
    energy_kev = 9.6
    wavelength = keV_to_wavelength(energy_kev) * um
    print(f"=== 不对称双缝衍射仿真 ===")
    print(f"X射线能量: {energy_kev} keV")
    print(f"对应波长: {wavelength/um:.6f} μm")
    print(f"对应波长: {wavelength/nm:.2f} nm")
    
    # 双缝参数
    slit_width = 3*um
    separation = 10*um
    extra_slit_width = 1*um
    
    print(f"\n双缝参数:")
    print(f"  双缝宽度: {slit_width/um} μm")
    print(f"  双缝间距: {separation/um} μm")
    print(f"  额外单缝宽度: {extra_slit_width/um} μm")
    
    # 定义计算网格
    # 考虑到6米的传播距离和X射线的短波长，需要精细的采样
    x = np.linspace(-1000*um, 1000*um, 2048)  # 2mm视场
    y = np.linspace(-500*um, 500*um, 1024)    # 1mm视场
    
    # 传播距离
    z_propagation = 6 * 1000 * mm  # 6米
    
    print(f"\n计算参数:")
    print(f"  计算网格: {len(x)} x {len(y)} 像素")
    print(f"  视场大小: {x[-1]-x[0]:.1f} μm x {y[-1]-y[0]:.1f} μm")
    print(f"  传播距离: {z_propagation/mm:.1f} mm")
    print(f"  采样间隔: {(x[1]-x[0])/um:.3f} μm")
    
    # 1. 创建平面波光源
    print("\n1. 创建平面波光源...")
    source = Scalar_source_XY(x, y, wavelength)
    source.plane_wave(A=1.0)
    
    # 2. 创建掩模
    print("2. 创建掩模...")
    asymmetric_mask, double_slit, single_slit = create_asymmetric_double_slit(
        x, y, wavelength, slit_width, separation, extra_slit_width)
    
    # 创建对称双缝作为对比
    symmetric_mask = Scalar_mask_XY(x, y, wavelength)
    symmetric_mask.double_slit(x0=0*um, size=slit_width, separation=separation)
    
    # 3. 计算入射场
    print("3. 计算入射场...")
    u0_asymmetric = source * asymmetric_mask
    u0_symmetric = source * symmetric_mask
    
    # 4. 传播到6米处
    print("4. 传播到6米处...")
    u1_asymmetric = u0_asymmetric.RS(z=z_propagation)
    u1_symmetric = u0_symmetric.RS(z=z_propagation)
    
    # 5. 分析结果
    print("5. 分析衍射图样...")
    analysis_asymmetric = analyze_diffraction_pattern(
        u1_asymmetric.u, x, y, "不对称双缝衍射图样")
    analysis_symmetric = analyze_diffraction_pattern(
        u1_symmetric.u, x, y, "对称双缝衍射图样")
    
    # 6. 可视化结果
    print("6. 绘制结果...")
    
    # 主图：掩模和衍射图样
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'不对称双缝衍射仿真 (9.6 keV, λ={wavelength/um:.6f} μm, z={z_propagation/mm:.0f} mm)', 
                 fontsize=16)
    
    # 掩模
    double_slit.draw(kind='intensity', title='理想双缝掩模', ax=axes[0,0])
    single_slit.draw(kind='intensity', title='额外单缝掩模', ax=axes[0,1])
    asymmetric_mask.draw(kind='intensity', title='不对称双缝掩模', ax=axes[0,2])
    
    # 衍射图样
    u1_asymmetric.draw(kind='intensity', title='不对称双缝衍射', ax=axes[1,0])
    u1_symmetric.draw(kind='intensity', title='对称双缝衍射', ax=axes[1,1])
    
    # 强度剖面对比
    center_y_idx = len(y) // 2
    axes[1,2].plot(u1_asymmetric.x/um, np.abs(u1_asymmetric.u[center_y_idx, :])**2, 
                   'r-', label='不对称双缝', linewidth=2)
    axes[1,2].plot(u1_symmetric.x/um, np.abs(u1_symmetric.u[center_y_idx, :])**2, 
                   'b-', label='对称双缝', linewidth=2)
    axes[1,2].set_xlabel('x (μm)')
    axes[1,2].set_ylabel('强度')
    axes[1,2].set_title('中心线强度剖面对比')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('asymmetric_double_slit_main.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 7. 详细强度剖面分析
    print("7. 绘制详细强度剖面分析...")
    plot_intensity_profiles(u1_asymmetric, u1_symmetric, x, y, wavelength, z_propagation)
    
    # 8. 保存数据
    print("8. 保存数据...")
    np.savez('asymmetric_double_slit_detailed_data.npz',
             x=x, y=y,
             intensity_asymmetric=np.abs(u1_asymmetric.u)**2,
             intensity_symmetric=np.abs(u1_symmetric.u)**2,
             mask_asymmetric=asymmetric_mask.u,
             mask_symmetric=symmetric_mask.u,
             wavelength=wavelength,
             z_propagation=z_propagation,
             analysis_asymmetric=analysis_asymmetric,
             analysis_symmetric=analysis_symmetric,
             parameters={
                 'energy_kev': energy_kev,
                 'slit_width': slit_width,
                 'separation': separation,
                 'extra_slit_width': extra_slit_width
             })
    
    print("\n=== 仿真完成！ ===")
    print("结果文件:")
    print("  - asymmetric_double_slit_main.png: 主结果图")
    print("  - intensity_profiles_analysis.png: 强度剖面分析")
    print("  - asymmetric_double_slit_detailed_data.npz: 详细数据")
    
    # 9. 总结关键结果
    print(f"\n=== 关键结果总结 ===")
    asymmetry_diff = analysis_asymmetric['asymmetry'] - analysis_symmetric['asymmetry']
    print(f"不对称性差异: {asymmetry_diff/um:.3f} μm")
    print(f"质心偏移: {analysis_asymmetric['asymmetry']/um:.3f} μm")
    
    # 计算理论衍射角
    theoretical_angle = wavelength / separation  # 弧度
    theoretical_angle_mrad = theoretical_angle * 1000  # 毫弧度
    print(f"理论衍射角: {theoretical_angle_mrad:.3f} mrad")

if __name__ == "__main__":
    main()
