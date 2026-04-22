#!/usr/bin/env python3
"""
不对称双缝衍射仿真
复现论文中的结果：9.6 keV X射线，不对称双缝（理想双缝 + 单缝叠加）
"""

import numpy as np
import matplotlib.pyplot as plt
from diffractio import um, mm, nm
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.scalar_masks_XY import Scalar_mask_XY

def keV_to_wavelength(energy_kev):
    """将X射线能量(keV)转换为波长(μm)"""
    # E = hc/λ, 其中 hc ≈ 1.2398 keV·μm
    hc = 1.2398  # keV·μm
    wavelength_nm = hc / energy_kev * 1000  # 转换为nm
    wavelength_um = wavelength_nm / 1000    # 转换为μm
    return wavelength_um

def create_asymmetric_double_slit(x, y, wavelength):
    """
    创建不对称双缝掩模
    - 理想双缝：3μm宽，10μm间距
    - 单缝：1μm宽，与双缝中一个狭缝边缘对齐
    """
    mask = Scalar_mask_XY(x, y, wavelength)
    
    # 1. 创建理想双缝（3μm宽，10μm间距）
    double_slit = Scalar_mask_XY(x, y, wavelength)
    double_slit.double_slit(x0=0*um, size=3*um, separation=10*um)
    
    # 2. 创建单缝（1μm宽）
    single_slit = Scalar_mask_XY(x, y, wavelength)
    # 单缝中心位置：双缝中心 + 双缝间距/2 + 单缝宽度/2 = 0 + 5 + 0.5 = 5.5μm
    single_slit.slit(x0=5.5*um, size=1*um)
    
    # 3. 叠加两个掩模
    mask.u = double_slit.u + single_slit.u
    
    return mask

def create_symmetric_double_slit(x, y, wavelength):
    """创建对称双缝掩模作为对比"""
    mask = Scalar_mask_XY(x, y, wavelength)
    mask.double_slit(x0=0*um, size=3*um, separation=10*um)
    return mask

def main():
    # 参数设置
    energy_kev = 9.6
    wavelength = keV_to_wavelength(energy_kev) * um
    print(f"9.6 keV 对应的波长: {wavelength/um:.6f} μm")
    
    # 定义计算网格
    # 考虑到6米的传播距离，需要足够大的视场
    x = np.linspace(-2000*um, 2000*um, 2048)  # 4mm视场
    y = np.linspace(-1000*um, 1000*um, 1024)  # 2mm视场
    
    # 传播距离
    z_propagation = 6 * 1000 * mm  # 6米
    
    print(f"计算网格: {len(x)} x {len(y)} 像素")
    print(f"视场大小: {x[-1]-x[0]:.1f} μm x {y[-1]-y[0]:.1f} μm")
    print(f"传播距离: {z_propagation/mm:.1f} mm")
    
    # 1. 创建平面波光源
    print("创建平面波光源...")
    source = Scalar_source_XY(x, y, wavelength)
    source.plane_wave(A=1.0)
    
    # 2. 创建不对称双缝掩模
    print("创建不对称双缝掩模...")
    asymmetric_mask = create_asymmetric_double_slit(x, y, wavelength)
    
    # 3. 创建对称双缝掩模（对比）
    print("创建对称双缝掩模...")
    symmetric_mask = create_symmetric_double_slit(x, y, wavelength)
    
    # 4. 计算入射场
    print("计算入射场...")
    u0_asymmetric = source * asymmetric_mask
    u0_symmetric = source * symmetric_mask
    
    # 5. 传播到6米处
    print("传播到6米处...")
    u1_asymmetric = u0_asymmetric.RS(z=z_propagation)
    u1_symmetric = u0_symmetric.RS(z=z_propagation)
    
    # 6. 可视化结果
    print("绘制结果...")
    
    # 创建子图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'不对称双缝衍射仿真 (9.6 keV, λ={wavelength/um:.6f} μm)', fontsize=16)
    
    # 掩模
    asymmetric_mask.draw(kind='intensity', title='不对称双缝掩模', ax=axes[0,0])
    symmetric_mask.draw(kind='intensity', title='对称双缝掩模', ax=axes[0,1])
    
    # 入射场强度
    u0_asymmetric.draw(kind='intensity', title='不对称双缝入射场', ax=axes[0,2])
    
    # 远场衍射图样
    u1_asymmetric.draw(kind='intensity', title='不对称双缝衍射 (6m)', ax=axes[1,0])
    u1_symmetric.draw(kind='intensity', title='对称双缝衍射 (6m)', ax=axes[1,1])
    
    # 强度剖面对比
    axes[1,2].plot(u1_asymmetric.x/um, np.abs(u1_asymmetric.u[len(u1_asymmetric.y)//2, :])**2, 
                   'r-', label='不对称双缝', linewidth=2)
    axes[1,2].plot(u1_symmetric.x/um, np.abs(u1_symmetric.u[len(u1_symmetric.y)//2, :])**2, 
                   'b-', label='对称双缝', linewidth=2)
    axes[1,2].set_xlabel('x (μm)')
    axes[1,2].set_ylabel('强度')
    axes[1,2].set_title('中心线强度剖面对比')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('asymmetric_double_slit_simulation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 7. 保存数据
    print("保存数据...")
    np.savez('asymmetric_double_slit_data.npz',
             x=u1_asymmetric.x,
             y=u1_asymmetric.y,
             intensity_asymmetric=np.abs(u1_asymmetric.u)**2,
             intensity_symmetric=np.abs(u1_symmetric.u)**2,
             wavelength=wavelength,
             z_propagation=z_propagation)
    
    print("仿真完成！")
    print("结果已保存为 'asymmetric_double_slit_simulation.png' 和 'asymmetric_double_slit_data.npz'")

if __name__ == "__main__":
    main()
