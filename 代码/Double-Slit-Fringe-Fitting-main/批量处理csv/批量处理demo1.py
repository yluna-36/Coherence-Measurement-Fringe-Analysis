import os
import numpy as np
import pandas as pd
import tifffile   # Using the library from your reference script
import matplotlib.pyplot as plt # For optional previews

# --- 【【【新增：解决中文乱码】】】 ---
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
except Exception:
    print("未能设置中文字体，预览图可能乱码。")
# --- 【【【************************】】】 ---

# --- Parameters ---
SHOW_PREVIEW_PLOTS = True # Set to False to disable preview pop-ups
SAVE_PREVIEW_PLOTS = True # Set to False to disable saving PNG previews

# --- List of TIF files to process (based on image_52744c.png, excluding 'other') ---
TIF_FILENAMES = [
    "5um 73.30.tif",
    "5um 73.40.tif",
    "5um 73.45.tif",
    "5um 73.55.tif",
    "5um 73.60.tif",
    "5um 73.65.tif",
    "5um 73.70.tif",
    "5um 73.75.tif",
    "5um 73.75单独_副本.tif", # Assuming this filename based on image
    "5um 73.80.tif",
    "5um 73.85.tif",
    "5um 73.90.tif",
    "5um 74.00.tif",
    "5um 74.10.tif",
]

def process_tif_to_vertical_profile(tif_filename, script_dir, show_preview=True, save_preview=True):
    """
    Reads a TIF file, calculates the average vertical intensity profile,
    and saves it as a CSV file.

    Args:
        tif_filename (str): The base name of the TIF file (e.g., "Sum 73.30.tif").
        script_dir (str): The directory where the script and TIF files are located.
        show_preview (bool): Whether to display preview plots.
        save_preview (bool): Whether to save preview plots as PNG.

    Returns:
        bool: True if processing was successful, False otherwise.
    """
    full_path = os.path.join(script_dir, tif_filename)
    print(f"\n--- Processing: {tif_filename} ---")

    try:
        # 1. Read TIF file (using tifffile.imread as in your reference)
        image_data = tifffile.imread(full_path)
        
        # Handle multi-frame TIFs by taking the first frame
        if image_data.ndim > 2:
            print(f"  Multi-frame TIF detected ({image_data.shape}), using first frame.")
            image_data = image_data[0]
            
        if image_data.ndim != 2:
            print(f"  [ERROR] File '{tif_filename}' is not a 2D image (ndim={image_data.ndim}), skipping.")
            return False
            
        print(f"  Successfully read image, dimensions: {image_data.shape}, dtype: {image_data.dtype}")

        # 2. Calculate vertical profile (average along horizontal axis=1)
        # This preserves the Y-axis position information.
        profile_v_avg = np.mean(image_data, axis=1)
        pixels_y = np.arange(image_data.shape[0]) # Y-pixel coordinates [0, 1, 2, ..., height-1]
        print(f"  Calculated vertical profile (horizontal average), length: {len(profile_v_avg)}")

        # 3. Save to CSV
        base_name = os.path.splitext(tif_filename)[0]
        csv_filename = os.path.join(script_dir, f"{base_name}_profile_v_avg.csv")
        df_v_avg = pd.DataFrame({'Pixel_Y': pixels_y, 'Average_Intensity': profile_v_avg})
        df_v_avg.to_csv(csv_filename, index=False)
        print(f"  Saved vertical profile to: {os.path.basename(csv_filename)}")

        # --- 4. Optional Preview Plot ---
        if show_preview or save_preview:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [1, 1]})

            # Left: Original Image
            vmin, vmax = np.percentile(image_data, [1, 99.9]) # Adjust contrast
            im = ax1.imshow(image_data, cmap='gray', aspect='auto', vmin=vmin, vmax=vmax)
            ax1.set_title(f"Original Image: {tif_filename}")
            ax1.set_xlabel("X Pixel")
            ax1.set_ylabel("Y Pixel")

            # Right: Vertical Profile Plot
            ax2.plot(profile_v_avg, pixels_y) # Intensity on X, Pixel Y on Y
            ax2.set_ylim(max(pixels_y), min(pixels_y)) # Invert Y-axis
            ax2.set_xlabel("Average Intensity")
            ax2.set_ylabel("Y Pixel")
            ax2.set_title("Vertical Profile (Avg. Intensity)")
            ax2.grid(True, axis='y', linestyle='--', alpha=0.6)
            ax2.xaxis.tick_top()
            ax2.xaxis.set_label_position('top')

            plt.tight_layout()

            if save_preview:
                png_filename = os.path.join(script_dir, f"{base_name}_preview_v_avg.png")
                plt.savefig(png_filename)
                print(f"  Saved preview plot to: {os.path.basename(png_filename)}")
            if show_preview:
                plt.show()
            else:
                plt.close(fig) # Close figure if not shown

        return True

    except FileNotFoundError:
        print(f"  [ERROR] File not found: {full_path}")
        return False
    except Exception as e:
        print(f"  [ERROR] An unexpected error occurred while processing {tif_filename}: {e}")
        import traceback
        traceback.print_exc() # Print detailed error traceback
        return False


if __name__ == "__main__":
    
    # --- Get script directory ---
    try:
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        current_script_dir = os.getcwd() # Fallback for interactive environments

    print(f"--- TIF to Vertical Profile CSV Converter ---")
    print(f"--- Script running in directory: {current_script_dir} ---")
    print(f"--- Will process {len(TIF_FILENAMES)} specified TIF files ---")

    success_count = 0
    fail_count = 0

    # --- Loop through the specified TIF files ---
    for filename in TIF_FILENAMES:
        # Check if the specific file exists before trying to process
        if os.path.exists(os.path.join(current_script_dir, filename)):
            if process_tif_to_vertical_profile(
                filename, 
                current_script_dir, 
                show_preview=SHOW_PREVIEW_PLOTS, 
                save_preview=SAVE_PREVIEW_PLOTS
            ):
                success_count += 1
            else:
                fail_count += 1
        else:
            print(f"\n[WARNING] Specified file not found, skipping: {filename}")
            fail_count += 1
            
    # --- Summary ---
    print(f"\n{'='*80}")
    print("--- Batch Processing Summary ---")
    print(f"  Successfully processed: {success_count} files")
    print(f"  Failed or skipped:     {fail_count} files")
    print(f"  CSV files saved with '_profile_v_avg.csv' suffix.")
    if SAVE_PREVIEW_PLOTS and success_count > 0:
        print(f"  Preview plots saved with '_preview_v_avg.png' suffix.")
    print(f"{'='*80}")