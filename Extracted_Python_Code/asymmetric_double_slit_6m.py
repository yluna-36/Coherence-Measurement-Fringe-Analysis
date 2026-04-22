#!/usr/bin/env python3
"""
Asymmetric Double-Slit Diffraction Simulation
Reproducing the paper results: 9.6 keV X-ray, asymmetric double-slit
"""

import numpy as np
import matplotlib.pyplot as plt
from diffractio import um, mm, nm
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.scalar_masks_XY import Scalar_mask_XY

def keV_to_wavelength(energy_kev):
    """Convert X-ray energy (keV) to wavelength (μm)"""
    hc = 1.2398  # keV·μm
    wavelength_um = hc / energy_kev
    return wavelength_um

def create_asymmetric_double_slit(x, y, wavelength, slit_width=3*um, separation=10*um, extra_slit_width=1*um):
    """
    Create asymmetric double-slit mask
    
    Args:
        x, y: coordinate grids
        wavelength: wavelength
        slit_width: double-slit width (default 3μm)
        separation: double-slit separation (default 10μm)
        extra_slit_width: extra single-slit width (default 1μm)
    
    Returns:
        asymmetric double-slit mask
    """
    mask = Scalar_mask_XY(x, y, wavelength)
    
    # 1. Create ideal double-slit
    double_slit = Scalar_mask_XY(x, y, wavelength)
    double_slit.double_slit(x0=0*um, size=slit_width, separation=separation)
    
    # 2. Create extra single-slit
    single_slit = Scalar_mask_XY(x, y, wavelength)
    # Single-slit position: aligned with the edge of one slit in the double-slit
    # Double-slit center at 0, right slit center at separation/2 = 5μm
    # Right slit right edge at 5 + slit_width/2 = 6.5μm
    # Single-slit center should be at 6.5 + extra_slit_width/2 = 7μm
    single_slit_center = separation/2 + slit_width/2 + extra_slit_width/2
    single_slit.slit(x0=single_slit_center, size=extra_slit_width)
    
    # 3. Superimpose two masks
    mask.u = double_slit.u + single_slit.u
    
    return mask, double_slit, single_slit

def analyze_diffraction_pattern(u, x, y, title="Diffraction Pattern Analysis"):
    """Analyze diffraction pattern features"""
    intensity = np.abs(u)**2
    
    # Find maximum intensity position
    max_idx = np.unravel_index(np.argmax(intensity), intensity.shape)
    max_x = x[max_idx[1]]
    max_y = y[max_idx[0]]
    max_intensity = intensity[max_idx]
    
    # Calculate centroid
    total_intensity = np.sum(intensity)
    centroid_x = np.sum(x * np.sum(intensity, axis=0)) / total_intensity
    centroid_y = np.sum(y * np.sum(intensity, axis=1)) / total_intensity
    
    # Calculate asymmetry (centroid offset)
    asymmetry = centroid_x
    
    print(f"\n{title}:")
    print(f"  Max intensity position: ({max_x/um:.2f}, {max_y/um:.2f}) μm")
    print(f"  Max intensity value: {max_intensity:.6f}")
    print(f"  Centroid position: ({centroid_x/um:.2f}, {centroid_y/um:.2f}) μm")
    print(f"  Asymmetry (centroid x offset): {asymmetry/um:.2f} μm")
    
    return {
        'max_position': (max_x, max_y),
        'max_intensity': max_intensity,
        'centroid': (centroid_x, centroid_y),
        'asymmetry': asymmetry
    }

def main():
    # Parameters
    energy_kev = 9.6
    wavelength = keV_to_wavelength(energy_kev) * um
    print(f"=== Asymmetric Double-Slit Diffraction Simulation ===")
    print(f"X-ray energy: {energy_kev} keV")
    print(f"Wavelength: {wavelength/um:.6f} μm")
    print(f"Wavelength: {wavelength/nm:.2f} nm")
    
    # Double-slit parameters
    slit_width = 3*um
    separation = 10*um
    extra_slit_width = 1*um
    
    print(f"\nDouble-slit parameters:")
    print(f"  Double-slit width: {slit_width/um} μm")
    print(f"  Double-slit separation: {separation/um} μm")
    print(f"  Extra single-slit width: {extra_slit_width/um} μm")
    
    # Define computation grid
    # For 6m propagation distance, need fine sampling
    x = np.linspace(-2000*um, 2000*um, 2048)  # 4mm field
    y = np.linspace(-1000*um, 1000*um, 1024)  # 2mm field
    
    # Propagation distance
    z_propagation = 6 * 1000 * mm  # 6 meters
    
    print(f"\nComputation parameters:")
    print(f"  Grid: {len(x)} x {len(y)} pixels")
    print(f"  Field size: {x[-1]-x[0]:.1f} μm x {y[-1]-y[0]:.1f} μm")
    print(f"  Propagation distance: {z_propagation/mm:.1f} mm")
    print(f"  Sampling interval: {(x[1]-x[0])/um:.3f} μm")
    
    # 1. Create plane wave source
    print("\n1. Creating plane wave source...")
    source = Scalar_source_XY(x, y, wavelength)
    source.plane_wave(A=1.0)
    
    # 2. Create masks
    print("2. Creating masks...")
    asymmetric_mask, double_slit, single_slit = create_asymmetric_double_slit(
        x, y, wavelength, slit_width, separation, extra_slit_width)
    
    # Create symmetric double-slit for comparison
    symmetric_mask = Scalar_mask_XY(x, y, wavelength)
    symmetric_mask.double_slit(x0=0*um, size=slit_width, separation=separation)
    
    # 3. Calculate incident field
    print("3. Calculating incident field...")
    u0_asymmetric = source * asymmetric_mask
    u0_symmetric = source * symmetric_mask
    
    # 4. Propagate to 6m
    print("4. Propagating to 6m...")
    u1_asymmetric = u0_asymmetric.RS(z=z_propagation)
    u1_symmetric = u0_symmetric.RS(z=z_propagation)
    
    # 5. Analyze results
    print("5. Analyzing diffraction patterns...")
    analysis_asymmetric = analyze_diffraction_pattern(
        u1_asymmetric.u, x, y, "Asymmetric Double-Slit Diffraction")
    analysis_symmetric = analyze_diffraction_pattern(
        u1_symmetric.u, x, y, "Symmetric Double-Slit Diffraction")
    
    # 6. Visualize results
    print("6. Plotting results...")
    
    # Plot masks separately
    print("  Plotting masks...")
    double_slit.draw(kind='intensity', title='Ideal Double-Slit Mask')
    plt.savefig('ideal_double_slit_mask_6m.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    single_slit.draw(kind='intensity', title='Extra Single-Slit Mask')
    plt.savefig('extra_single_slit_mask_6m.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    asymmetric_mask.draw(kind='intensity', title='Asymmetric Double-Slit Mask')
    plt.savefig('asymmetric_mask_6m.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Plot diffraction patterns
    print("  Plotting diffraction patterns...")
    u1_asymmetric.draw(kind='intensity', title='Asymmetric Double-Slit Diffraction')
    plt.savefig('asymmetric_diffraction_6m.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    u1_symmetric.draw(kind='intensity', title='Symmetric Double-Slit Diffraction')
    plt.savefig('symmetric_diffraction_6m.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Intensity profile comparison
    print("  Plotting intensity profiles...")
    center_y_idx = len(y) // 2
    plt.figure(figsize=(12, 8))
    plt.plot(u1_asymmetric.x/um, np.abs(u1_asymmetric.u[center_y_idx, :])**2, 
             'r-', label='Asymmetric', linewidth=2)
    plt.plot(u1_symmetric.x/um, np.abs(u1_symmetric.u[center_y_idx, :])**2, 
             'b-', label='Symmetric', linewidth=2)
    plt.xlabel('x (μm)')
    plt.ylabel('Intensity')
    plt.title('Center Line Intensity Profile Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('intensity_profiles_6m.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 7. Detailed intensity profile analysis
    print("7. Plotting detailed intensity profile analysis...")
    
    # Center line profile (y=0)
    center_y_idx = len(y) // 2
    x_profile_asymmetric = np.abs(u1_asymmetric.u[center_y_idx, :])**2
    x_profile_symmetric = np.abs(u1_symmetric.u[center_y_idx, :])**2
    
    # Normalize
    x_profile_asymmetric /= np.max(x_profile_asymmetric)
    x_profile_symmetric /= np.max(x_profile_symmetric)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Linear intensity profile
    axes[0,0].plot(x/um, x_profile_asymmetric, 'r-', label='Asymmetric', linewidth=2)
    axes[0,0].plot(x/um, x_profile_symmetric, 'b-', label='Symmetric', linewidth=2)
    axes[0,0].set_xlabel('x (μm)')
    axes[0,0].set_ylabel('Normalized Intensity')
    axes[0,0].set_title('Center Line Intensity Profile (y=0)')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Log intensity profile
    axes[0,1].semilogy(x/um, x_profile_asymmetric, 'r-', label='Asymmetric', linewidth=2)
    axes[0,1].semilogy(x/um, x_profile_symmetric, 'b-', label='Symmetric', linewidth=2)
    axes[0,1].set_xlabel('x (μm)')
    axes[0,1].set_ylabel('Normalized Intensity (log)')
    axes[0,1].set_title('Center Line Intensity Profile (log)')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Difference analysis
    difference = x_profile_asymmetric - x_profile_symmetric
    axes[1,0].plot(x/um, difference, 'g-', linewidth=2)
    axes[1,0].set_xlabel('x (μm)')
    axes[1,0].set_ylabel('Intensity Difference')
    axes[1,0].set_title('Asymmetric - Symmetric Intensity Difference')
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Angular distribution (far-field approximation)
    # In far-field, angle θ ≈ x/z
    angles_rad = x / z_propagation
    angles_mrad = angles_rad * 1000  # Convert to milliradians
    
    axes[1,1].plot(angles_mrad, x_profile_asymmetric, 'r-', label='Asymmetric', linewidth=2)
    axes[1,1].plot(angles_mrad, x_profile_symmetric, 'b-', label='Symmetric', linewidth=2)
    axes[1,1].set_xlabel('Angle (mrad)')
    axes[1,1].set_ylabel('Normalized Intensity')
    axes[1,1].set_title('Angular Distribution')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('intensity_profiles_6m_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 8. Save data
    print("8. Saving data...")
    np.savez('asymmetric_double_slit_6m_data.npz',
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
    
    print("\n=== Simulation Complete! ===")
    print("Output files:")
    print("  - asymmetric_double_slit_6m_main.png: Main results")
    print("  - intensity_profiles_6m_analysis.png: Intensity profile analysis")
    print("  - asymmetric_double_slit_6m_data.npz: Numerical data")
    
    # 9. Summary of key results
    print(f"\n=== Key Results Summary ===")
    asymmetry_diff = analysis_asymmetric['asymmetry'] - analysis_symmetric['asymmetry']
    print(f"Asymmetry difference: {asymmetry_diff/um:.3f} μm")
    print(f"Centroid offset: {analysis_asymmetric['asymmetry']/um:.3f} μm")
    
    # Calculate theoretical diffraction angle
    theoretical_angle = wavelength / separation  # radians
    theoretical_angle_mrad = theoretical_angle * 1000  # milliradians
    print(f"Theoretical diffraction angle: {theoretical_angle_mrad:.3f} mrad")

if __name__ == "__main__":
    main()
