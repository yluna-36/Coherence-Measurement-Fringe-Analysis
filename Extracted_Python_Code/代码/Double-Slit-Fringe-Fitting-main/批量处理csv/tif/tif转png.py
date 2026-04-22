import os
import glob
import numpy as np
import tifffile
import matplotlib.pyplot as plt # 用于保存 PNG

# --- 【【【新增：解决中文乱码】】】 ---
# (以防万一有中文路径或文件名需要处理)
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
except Exception:
    print("未能设置中文字体。")
# --- 【【【************************】】】 ---

# --- 参数设置 ---
# 定义对比度拉伸的百分位数范围 (例如 [1, 99.9] 表示将 1% 到 99.9% 的强度范围映射到 0-255)
CONTRAST_PERCENTILES = [1, 99.9] # <-- ***可调整***

# --- List of TIF files to process ---
TIF_FILENAMES = [
    "5um 73.30.tif", "5um 73.40.tif", "5um 73.45.tif", "5um 73.55.tif",
    "5um 73.60.tif", "5um 73.65.tif", "5um 73.70.tif", "5um 73.75.tif",
    "5um 73.75单独_副本.tif", "5um 73.80.tif", "5um 73.85.tif",
    "5um 73.90.tif", "5um 74.00.tif", "5um 74.10.tif",
]

def convert_tif_to_png(tif_filename, script_dir, percentiles=[1, 99.9]):
    """
    Reads a TIF file, adjusts contrast based on percentiles,
    and saves it as a grayscale PNG file.

    Args:
        tif_filename (str): The base name of the TIF file.
        script_dir (str): The directory where the files are located.
        percentiles (list): The [min, max] percentile for contrast stretching.

    Returns:
        bool: True if conversion was successful, False otherwise.
    """
    full_path = os.path.join(script_dir, tif_filename)
    print(f"\n--- Converting: {tif_filename} ---")

    try:
        # 1. Read TIF file
        image_data = tifffile.imread(full_path)

        # Handle multi-frame TIFs
        if image_data.ndim > 2:
            print(f"  Multi-frame TIF ({image_data.shape}), using first frame.")
            image_data = image_data[0]

        if image_data.ndim != 2:
            print(f"  [ERROR] Not a 2D image (ndim={image_data.ndim}), skipping.")
            return False

        print(f"  Read image: {image_data.shape}, dtype: {image_data.dtype}")

        # 2. Adjust contrast using percentiles for scaling
        vmin, vmax = np.percentile(image_data, percentiles)
        print(f"  Intensity range for scaling ({percentiles}%): {vmin:.2f} - {vmax:.2f}")

        # Clip data to the percentile range and scale to 0-1
        scaled_image = np.clip(image_data, vmin, vmax)
        if vmax > vmin:
            scaled_image = (scaled_image - vmin) / (vmax - vmin)
        else: # Handle case where image is constant
            scaled_image = np.zeros_like(image_data) if vmin == 0 else np.ones_like(image_data)

        # Convert to uint8 (0-255) as expected by many PNG viewers
        # scaled_image_uint8 = (scaled_image * 255).astype(np.uint8)
        # Note: plt.imsave handles the scaling to 0-255 automatically if input is float [0,1]

        # 3. Save as PNG
        base_name = os.path.splitext(tif_filename)[0]
        png_filename = os.path.join(script_dir, f"{base_name}.png") # Output PNG filename

        plt.imsave(png_filename, scaled_image, cmap='gray', format='png') # Use grayscale colormap

        print(f"  Successfully saved PNG to: {os.path.basename(png_filename)}")
        return True

    except FileNotFoundError:
        print(f"  [ERROR] File not found: {full_path}")
        return False
    except Exception as e:
        print(f"  [ERROR] An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":

    try:
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        current_script_dir = os.getcwd()

    success_count = 0
    fail_count = 0

    print(f"--- TIF to PNG Converter ---")
    print(f"--- Script in directory: {current_script_dir} ---")
    print(f"--- Will process {len(TIF_FILENAMES)} specified TIF files ---")
    print(f"--- Contrast Percentiles: {CONTRAST_PERCENTILES} ---")


    # --- Loop through TIF files ---
    for filename in TIF_FILENAMES:
        full_file_path = os.path.join(current_script_dir, filename)
        if os.path.exists(full_file_path):
            if convert_tif_to_png(
                filename,
                current_script_dir,
                percentiles=CONTRAST_PERCENTILES
            ):
                success_count += 1
            else:
                fail_count += 1
        else:
            print(f"\n[WARNING] Specified file not found, skipping: {filename}")
            fail_count += 1

    # --- Final Summary ---
    print(f"\n{'='*80}")
    print("--- Script Finished ---")
    print(f"  Processed {success_count + fail_count} files in total.")
    print(f"    (Success: {success_count}, Failed/Skipped: {fail_count})")
    if success_count > 0:
         print(f"  PNG files saved in the same directory.")
    print(f"{'='*80}")