import os
import glob
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import imageio # <-- 用于创建 GIF
import shutil # <-- 用于删除临时文件夹
import re # <-- 用于从文件名提取数字

# --- 【【【新增：解决中文乱码】】】 ---
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
except Exception:
    print("未能设置中文字体，预览图/GIF 可能乱码。")
# --- 【【【************************】】】 ---

# --- 参数设置 ---
SHOW_PREVIEW_PLOTS = False # 是否显示每个文件的单独预览图
SAVE_PREVIEW_PLOTS = False # 是否保存每个文件的单独预览图

# --- 平滑参数 ---
POLYORDER = 3
SMOOTHING_WINDOW_LENGTH = 51 # <-- ***可调整***

# --- 对比图/GIF 归一化 ---
NORMALIZE_FOR_COMPARISON = False # <-- ***改为 False 以使用绝对强度***

# --- GIF 参数 ---
if NORMALIZE_FOR_COMPARISON:
    GIF_FILENAME = "profile_animation_normalized.gif"
else:
    GIF_FILENAME = "profile_animation_absolute.gif"
GIF_FPS = 2
TEMP_FRAME_DIR = "_gif_frames"

# --- 合并 CSV 文件名 ---
COMBINED_CSV_RAW_FILENAME = "combined_vertical_profiles_raw.csv" # 原始数据
COMBINED_CSV_SMOOTHED_FILENAME = "combined_vertical_profiles_smoothed.csv" # 平滑数据

# --- 【【【*** NEW: 静态对比图文件名 ***】】】 ---
STATIC_COMPARISON_PLOT_FILENAME = "comparison_smoothed_profiles_static.png"
# --- 【【【*** END OF NEW BLOCK ***】】】 ---


# --- List of TIF files to process ---
TIF_FILENAMES = [
    "5um 73.30.tif", "5um 73.40.tif", "5um 73.45.tif", "5um 73.55.tif",
    "5um 73.60.tif", "5um 73.65.tif", "5um 73.70.tif", "5um 73.75.tif",
    "5um 73.75单独_副本.tif", "5um 73.80.tif", "5um 73.85.tif",
    "5um 73.90.tif", "5um 74.00.tif", "5um 74.10.tif",
]

def process_tif_to_vertical_profile(tif_filename, script_dir,
                                    smoothing_window=51, polyorder=3,
                                    show_preview=False, save_preview=False):
    """
    读取 TIF，计算平均垂直剖面，进行平滑，
    并返回原始剖面、平滑剖面及唯一标识符。
    """
    full_path = os.path.join(script_dir, tif_filename)
    print(f"\n--- Processing TIF for profile: {tif_filename} ---")
    profile_data = None

    try:
        # 1. Read TIF
        image_data = tifffile.imread(full_path)
        if image_data.ndim > 2: image_data = image_data[0]
        if image_data.ndim != 2:
            print(f"  [ERROR] Not a 2D image, skipping.")
            return None
        print(f"  Read image: {image_data.shape}, dtype: {image_data.dtype}")

        # 2. Calculate vertical profile (average)
        profile_v_avg = np.mean(image_data, axis=1)
        pixels_y = np.arange(image_data.shape[0])

        # 3. Smooth the profile
        window = max(polyorder + 1, smoothing_window)
        if window % 2 == 0: window += 1
        smoothed_profile = profile_v_avg
        if window <= len(profile_v_avg):
             smoothed_profile = savgol_filter(profile_v_avg, window, polyorder)
             print(f"  Smoothed profile (w={window}, p={polyorder})")
        else:
             print(f"  [Warning] Smoothing window too large, using raw average profile for smoothing.")

        # --- 提取唯一标识符 ---
        match = re.search(r'(\d+\.\d+)', tif_filename)
        if match:
            profile_id = match.group(1)
        else:
             match_special = re.search(r'(\d+\.\d+)单独_副本', tif_filename)
             if match_special: profile_id = match_special.group(1) + "_special"
             else: profile_id = os.path.splitext(tif_filename)[0]
        print(f"  Profile ID: {profile_id}")

        # --- 4. Optional Preview Plot ---
        if show_preview or save_preview:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [1, 1]})
            vmin, vmax = np.percentile(image_data, [1, 99.9])
            im = ax1.imshow(image_data, cmap='gray', aspect='auto', vmin=vmin, vmax=vmax)
            ax1.set_title(f"Original Image: {tif_filename}")
            ax1.set_xlabel("X Pixel"); ax1.set_ylabel("Y Pixel")
            ax2.plot(profile_v_avg, pixels_y, label='原始平均剖面', alpha=0.5)
            ax2.plot(smoothed_profile, pixels_y, label=f'平滑后 (w={window})', color='red')
            ax2.set_ylim(max(pixels_y), min(pixels_y))
            ax2.set_xlabel("平均强度"); ax2.set_ylabel("Y Pixel")
            ax2.set_title("垂直剖面: 原始 vs 平滑")
            ax2.grid(True, axis='y', linestyle='--', alpha=0.6)
            ax2.xaxis.tick_top(); ax2.xaxis.set_label_position('top')
            ax2.legend()
            plt.tight_layout()
            if save_preview:
                base_name = os.path.splitext(tif_filename)[0]
                png_filename = os.path.join(script_dir, f"{base_name}_preview_smoothed.png")
                plt.savefig(png_filename)
                print(f"  Saved preview plot to: {os.path.basename(png_filename)}")
            if show_preview: plt.show()
            else: plt.close(fig)

        profile_data = {
            'id': profile_id, 'filename': tif_filename, 'pixels_y': pixels_y,
            'profile_raw': profile_v_avg, 'profile_smoothed': smoothed_profile
        }
        return profile_data

    except FileNotFoundError: print(f"  [ERROR] File not found: {full_path}"); return None
    except Exception as e: print(f"  [ERROR] Unexpected error: {e}"); import traceback; traceback.print_exc(); return None

if __name__ == "__main__":

    try: current_script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError: current_script_dir = os.getcwd()

    success_count = 0; fail_count = 0
    all_profiles_data = []

    print(f"--- TIF to Combined CSV, Static Plot & GIF Converter ---") # <-- 更新标题
    print(f"--- Script in directory: {current_script_dir} ---")
    print(f"--- Will process {len(TIF_FILENAMES)} specified TIF files ---")
    print(f"--- Smoothing: window={SMOOTHING_WINDOW_LENGTH}, polyorder={POLYORDER} ---")
    print(f"--- Output Normalization: {NORMALIZE_FOR_COMPARISON} ---") # <-- 统一称呼

    # --- 1. Process all TIF files ---
    for filename in TIF_FILENAMES:
        full_file_path = os.path.join(current_script_dir, filename)
        if os.path.exists(full_file_path):
            result = process_tif_to_vertical_profile(
                filename, current_script_dir,
                smoothing_window=SMOOTHING_WINDOW_LENGTH, polyorder=POLYORDER,
                show_preview=SHOW_PREVIEW_PLOTS, save_preview=SAVE_PREVIEW_PLOTS
            )
            if result: success_count += 1; all_profiles_data.append(result)
            else: fail_count += 1
        else: print(f"\n[WARNING] File not found, skipping: {filename}"); fail_count += 1

    if not all_profiles_data:
        print("\n[!!!] No TIF files were successfully processed.")
    else:
        # --- 2. Create Combined RAW CSV ---
        print(f"\n--- Creating Combined RAW CSV: {COMBINED_CSV_RAW_FILENAME} ---")
        try:
            first_len = len(all_profiles_data[0]['pixels_y'])
            if not all(len(p['pixels_y']) == first_len for p in all_profiles_data): print("  [WARNING] RAW profiles length mismatch!")
            combined_df_raw = pd.DataFrame({'Pixel_Y': all_profiles_data[0]['pixels_y']})
            for data in all_profiles_data: combined_df_raw[f"Intensity_{data['id']}"] = data['profile_raw']
            csv_path_raw = os.path.join(current_script_dir, COMBINED_CSV_RAW_FILENAME)
            combined_df_raw.to_csv(csv_path_raw, index=False)
            print(f"  Saved: {COMBINED_CSV_RAW_FILENAME}")
        except Exception as e: print(f"  [ERROR] Failed: {e}")

        # --- 3. Create Combined SMOOTHED CSV ---
        print(f"\n--- Creating Combined SMOOTHED CSV: {COMBINED_CSV_SMOOTHED_FILENAME} ---")
        try:
            first_len = len(all_profiles_data[0]['pixels_y']) # Assume length matches raw
            if not all(len(p['profile_smoothed']) == first_len for p in all_profiles_data): print("  [WARNING] SMOOTHED profiles length mismatch!")
            combined_df_smoothed = pd.DataFrame({'Pixel_Y': all_profiles_data[0]['pixels_y']})
            for data in all_profiles_data: combined_df_smoothed[f"Smoothed_Intensity_{data['id']}"] = data['profile_smoothed']
            csv_path_smoothed = os.path.join(current_script_dir, COMBINED_CSV_SMOOTHED_FILENAME)
            combined_df_smoothed.to_csv(csv_path_smoothed, index=False)
            print(f"  Saved: {COMBINED_CSV_SMOOTHED_FILENAME}")
        except Exception as e: print(f"  [ERROR] Failed: {e}")

        # --- 4. Prepare data for plots/GIF (Sort, Colors, Limits, Normalize) ---
        def sort_key(data):
            try: match = re.search(r'(\d+\.\d+)', data['id']); return float(match.group(1)) if match else float('inf')
            except: return float('inf')
        all_profiles_data.sort(key=sort_key)
        print("\n--- Profiles sorted for plotting ---")

        unique_ids_sorted = [p['id'] for p in all_profiles_data]
        num_unique_lines = len(unique_ids_sorted)
        if num_unique_lines <= 20: colors = plt.cm.tab20(np.linspace(0, 1, num_unique_lines))
        else: colors = plt.cm.viridis(np.linspace(0, 1, num_unique_lines))
        color_map = {uid: colors[i] for i, uid in enumerate(unique_ids_sorted)}
        print(f"--- Created fixed color map ---")

        min_pixel = min(p['pixels_y'][0] for p in all_profiles_data)
        max_pixel = max(p['pixels_y'][-1] for p in all_profiles_data)
        global_min_intensity = float('inf'); global_max_intensity = float('-inf')
        processed_profiles_for_plot = []

        for data in all_profiles_data:
            profile = data['profile_smoothed'].copy() # Use copy to avoid modifying original
            if NORMALIZE_FOR_COMPARISON:
                min_val = np.min(profile); profile -= min_val
                max_val = np.max(profile)
                if max_val > 1e-9: profile /= max_val
            global_min_intensity = min(global_min_intensity, np.min(profile))
            global_max_intensity = max(global_max_intensity, np.max(profile))
            processed_profiles_for_plot.append(profile)

        y_range = global_max_intensity - global_min_intensity
        if y_range < 1e-9: y_range = max(1.0, abs(global_max_intensity * 0.2))
        ylim_bottom = global_min_intensity - 0.05 * y_range
        ylim_top = global_max_intensity + 0.05 * y_range
        if ylim_bottom >= ylim_top: ylim_bottom, ylim_top = global_min_intensity - 0.1 * y_range, global_max_intensity + 0.1 * y_range
        if abs(ylim_bottom - ylim_top) < 1e-9: ylim_bottom -= 0.1; ylim_top += 0.1

        # --- 【【【*** NEW: 5. Generate Static Comparison Plot ***】】】 ---
        print(f"\n--- Generating Static Comparison Plot: {STATIC_COMPARISON_PLOT_FILENAME} ---")
        try:
            fig_static, ax_static = plt.subplots(figsize=(12, 8)) # Wider figure for legend
            for i, data in enumerate(all_profiles_data):
                profile_to_plot = processed_profiles_for_plot[i]
                label = f"T={data['id']}"
                color = color_map[data['id']]
                ax_static.plot(data['pixels_y'], profile_to_plot, label=label, lw=1.5, color=color)

            ax_static.set_xlabel("Y Pixel"); ax_static.set_xlim(min_pixel, max_pixel)
            ax_static.set_ylim(ylim_bottom, ylim_top)
            if NORMALIZE_FOR_COMPARISON:
                 ax_static.set_ylabel("归一化平均强度")
                 ax_static.set_title("所有平滑垂直剖面对比 (静态, 归一化)")
            else:
                 ax_static.set_ylabel("平均强度")
                 ax_static.set_title("所有平滑垂直剖面对比 (静态, 绝对强度)")
            ax_static.grid(True, linestyle='--', alpha=0.6)
            ax_static.legend(fontsize='small', loc='center left', bbox_to_anchor=(1, 0.5))
            fig_static.tight_layout(rect=[0, 0, 0.85, 1]) # Make room for legend

            static_plot_path = os.path.join(current_script_dir, STATIC_COMPARISON_PLOT_FILENAME)
            fig_static.savefig(static_plot_path, dpi=150)
            print(f"  Saved: {STATIC_COMPARISON_PLOT_FILENAME}")
            plt.close(fig_static) # Close the static plot figure
        except Exception as e:
            print(f"  [ERROR] Failed to generate static plot: {e}")
            if 'fig_static' in locals(): plt.close(fig_static) # Ensure figure is closed on error
        # --- 【【【*** END OF NEW BLOCK ***】】】 ---


        # --- 6. Create temporary directory for GIF frames ---
        frame_dir = os.path.join(current_script_dir, TEMP_FRAME_DIR)
        if os.path.exists(frame_dir): shutil.rmtree(frame_dir)
        os.makedirs(frame_dir)
        print(f"\n--- Created temporary frame directory for GIF: {frame_dir} ---")
        frame_filenames = []

        # --- 7. Generate frames for GIF ---
        num_frames = len(all_profiles_data)
        print(f"--- Generating {num_frames} animation frames... ---")
        for k in range(num_frames):
            fig, ax = plt.subplots(figsize=(10, 6))
            for i in range(k + 1):
                data = all_profiles_data[i]
                profile_to_plot = processed_profiles_for_plot[i]
                label = f"T={data['id']}"
                color = color_map[data['id']]
                ax.plot(data['pixels_y'], profile_to_plot, label=label, lw=1.5, color=color)

            ax.set_xlabel("Y Pixel"); ax.set_xlim(min_pixel, max_pixel)
            ax.set_ylim(ylim_bottom, ylim_top)
            title_norm_suffix = "(归一化)" if NORMALIZE_FOR_COMPARISON else "(绝对强度)"
            ax.set_ylabel("平均强度" if not NORMALIZE_FOR_COMPARISON else "归一化平均强度")
            ax.set_title(f"平滑垂直剖面对比 {title_norm_suffix}\n(帧 {k+1}/{num_frames}, 已添加 T={all_profiles_data[k]['id']})") # Updated title
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.legend(fontsize='x-small', loc='center left', bbox_to_anchor=(1, 0.5))
            fig.tight_layout(rect=[0, 0, 0.85, 1])

            frame_path = os.path.join(frame_dir, f"frame_{k:03d}.png")
            fig.savefig(frame_path, dpi=150)
            frame_filenames.append(frame_path)
            plt.close(fig)
            print(f"  Generated frame {k+1}/{num_frames}")

        # --- 8. Create GIF ---
        gif_path = os.path.join(current_script_dir, GIF_FILENAME)
        print(f"\n--- Creating GIF animation: {gif_path} ---")
        try:
            with imageio.get_writer(gif_path, mode='I', fps=GIF_FPS) as writer:
                for frame_file in frame_filenames:
                    image = imageio.v2.imread(frame_file)
                    writer.append_data(image)
            print(f"  Successfully created GIF with {len(frame_filenames)} frames.")
        except Exception as e: print(f"  [ERROR] Failed to create GIF: {e}")

        # --- 9. Clean up temporary frames ---
        try:
            print(f"--- Cleaning up temporary frame directory: {frame_dir} ---")
            shutil.rmtree(frame_dir); print("  Cleanup successful.")
        except Exception as e: print(f"  [Warning] Failed to remove temporary frame directory: {e}")

    # --- Final Summary ---
    print(f"\n{'='*80}")
    print("--- Script Finished ---")
    print(f"  Processed {success_count + fail_count} files in total.")
    print(f"    (Success: {success_count}, Failed/Skipped: {fail_count})")
    if success_count > 0:
         print(f"  Combined raw profiles saved as: {COMBINED_CSV_RAW_FILENAME}")
         print(f"  Combined smoothed profiles saved as: {COMBINED_CSV_SMOOTHED_FILENAME}") # <-- 更新总结
         if all_profiles_data:
             print(f"  Static comparison plot saved as: {STATIC_COMPARISON_PLOT_FILENAME}") # <-- 更新总结
             print(f"  GIF animation saved as: {GIF_FILENAME} (using {len(all_profiles_data)} profiles)")
    print(f"{'='*80}")