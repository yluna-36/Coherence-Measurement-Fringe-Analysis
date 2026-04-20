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
SHOW_PREVIEW_PLOTS = False # 是否显示每个文件的单独预览图 (建议设为 False 避免弹出过多窗口)
SAVE_PREVIEW_PLOTS = False # 是否保存每个文件的单独预览图

# --- 平滑参数 ---
POLYORDER = 3
SMOOTHING_WINDOW_LENGTH = 51 # <-- ***可调整***

# --- 对比图/GIF 归一化 ---
NORMALIZE_FOR_COMPARISON = True # <-- ***可调整*** (True/False)

# --- GIF 参数 ---
GIF_FILENAME = "profile_animation.gif" # 输出 GIF 文件名
GIF_FPS = 2 # GIF 帧率 (每秒帧数)，值越大越快 <-- ***可调整***
TEMP_FRAME_DIR = "_gif_frames" # 存放动画帧的临时文件夹名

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
    读取 TIF，计算平均垂直剖面，进行平滑，保存原始平均剖面为 CSV，
    并返回平滑后的剖面数据及唯一标识符。
    """
    full_path = os.path.join(script_dir, tif_filename)
    print(f"\n--- Processing TIF for profile: {tif_filename} ---")
    profile_data = None # 初始化返回值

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
        smoothed_profile = profile_v_avg # 默认不平滑
        if window <= len(profile_v_avg):
             smoothed_profile = savgol_filter(profile_v_avg, window, polyorder)
             print(f"  Smoothed profile (w={window}, p={polyorder})")
        else:
             print(f"  [Warning] Smoothing window too large, using raw average profile.")


        # --- 提取唯一标识符 (例如文件名中的数字) ---
        match = re.search(r'(\d+\.\d+)', tif_filename) # 查找像 73.30 这样的数字
        if match:
            profile_id = match.group(1)
        else: # 处理特殊文件名 "单独_副本"
             match_special = re.search(r'(\d+\.\d+)单独_副本', tif_filename)
             if match_special:
                 profile_id = match_special.group(1) + "_special" # 加个标记
             else:
                profile_id = os.path.splitext(tif_filename)[0] # 备用：使用无后缀文件名
        print(f"  Profile ID: {profile_id}")
        # ---------------------------------------------

        # 4. Save ORIGINAL average profile to CSV
        base_name = os.path.splitext(tif_filename)[0]
        csv_filename = os.path.join(script_dir, f"{base_name}_profile_v_avg.csv")
        df_v_avg = pd.DataFrame({'Pixel_Y': pixels_y, 'Average_Intensity': profile_v_avg})
        df_v_avg.to_csv(csv_filename, index=False)
        print(f"  Saved ORIGINAL average profile to: {os.path.basename(csv_filename)}")

        # --- 5. Optional Preview Plot (Shows Raw vs Smoothed) ---
        if show_preview or save_preview:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [1, 1]})
            # Left: Original Image
            vmin, vmax = np.percentile(image_data, [1, 99.9])
            im = ax1.imshow(image_data, cmap='gray', aspect='auto', vmin=vmin, vmax=vmax)
            ax1.set_title(f"Original Image: {tif_filename}")
            ax1.set_xlabel("X Pixel"); ax1.set_ylabel("Y Pixel")
            # Right: Vertical Profile Plot (Raw vs Smoothed)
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
                png_filename = os.path.join(script_dir, f"{base_name}_preview_smoothed.png")
                plt.savefig(png_filename)
                print(f"  Saved preview plot to: {os.path.basename(png_filename)}")
            if show_preview: plt.show()
            else: plt.close(fig)

        # 返回需要的数据
        profile_data = {
            'id': profile_id,
            'filename': tif_filename,
            'pixels_y': pixels_y,
            'profile_smoothed': smoothed_profile
        }
        return profile_data

    except FileNotFoundError:
        print(f"  [ERROR] File not found: {full_path}")
        return None
    except Exception as e:
        print(f"  [ERROR] Unexpected error processing {tif_filename}: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":

    try:
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        current_script_dir = os.getcwd()

    # --- 【【【*** CORRECTED: Initialize counters here ***】】】 ---
    success_count = 0
    fail_count = 0
    all_profiles_data = [] # 存储处理结果
    # --- 【【【*** END OF CORRECTION ***】】】 ---


    print(f"--- TIF to Smoothed Profile GIF Converter ---")
    print(f"--- Script in directory: {current_script_dir} ---")
    print(f"--- Will process {len(TIF_FILENAMES)} specified TIF files ---")
    print(f"--- Smoothing: window={SMOOTHING_WINDOW_LENGTH}, polyorder={POLYORDER} ---")
    print(f"--- GIF Normalization: {NORMALIZE_FOR_COMPARISON} ---")


    # --- 1. Process all TIF files first ---
    # (Removed duplicate initialization of all_profiles_data)
    for filename in TIF_FILENAMES:
        full_file_path = os.path.join(current_script_dir, filename)
        if os.path.exists(full_file_path):
            result = process_tif_to_vertical_profile(
                filename,
                current_script_dir,
                smoothing_window=SMOOTHING_WINDOW_LENGTH,
                polyorder=POLYORDER,
                show_preview=SHOW_PREVIEW_PLOTS,
                save_preview=SAVE_PREVIEW_PLOTS
            )
            if result:
                success_count += 1 # <-- Increment counter
                all_profiles_data.append(result)
            else:
                fail_count += 1 # <-- Increment counter
        else:
            print(f"\n[WARNING] Specified file not found, skipping: {filename}")
            fail_count += 1 # <-- Increment counter

    if not all_profiles_data:
        print("\n[!!!] No TIF files were successfully processed. Cannot create GIF.")
    else:
        # --- 2. Sort profiles based on the numeric ID ---
        def sort_key(data):
            try:
                 # 提取数字部分，忽略 "单独_副本" 等
                 match = re.search(r'(\d+\.\d+)', data['id'])
                 return float(match.group(1)) if match else float('inf') # 无法提取数字的排最后
            except:
                 return float('inf') # 出错也排最后

        all_profiles_data.sort(key=sort_key)
        print("\n--- Profiles sorted numerically by ID ---")


        # --- 3. Create fixed color map ---
        unique_ids_sorted = [p['id'] for p in all_profiles_data] # 获取排序后的 ID 列表
        num_unique_lines = len(unique_ids_sorted)
        if num_unique_lines <= 20:
             colors = plt.cm.tab20(np.linspace(0, 1, num_unique_lines))
        else:
             colors = plt.cm.viridis(np.linspace(0, 1, num_unique_lines))
        # 直接按排序后的顺序映射颜色
        color_map = {uid: colors[i] for i, uid in enumerate(unique_ids_sorted)}
        print(f"--- Created fixed color map for {num_unique_lines} profiles ---")


        # --- 4. Determine global axis limits ---
        min_pixel = min(p['pixels_y'][0] for p in all_profiles_data)
        max_pixel = max(p['pixels_y'][-1] for p in all_profiles_data)
        global_min_intensity = float('inf')
        global_max_intensity = float('-inf')

        processed_profiles_for_gif = [] # 存储处理后的 (可能归一化的) 剖面

        for data in all_profiles_data:
            profile = data['profile_smoothed']
            if NORMALIZE_FOR_COMPARISON:
                min_val = np.min(profile)
                profile = profile - min_val
                max_val = np.max(profile)
                if max_val > 1e-9: profile = profile / max_val
            global_min_intensity = min(global_min_intensity, np.min(profile))
            global_max_intensity = max(global_max_intensity, np.max(profile))
            processed_profiles_for_gif.append(profile) # 存储处理后的

        # 添加一点边距
        y_range = global_max_intensity - global_min_intensity
        # 处理 y_range 可能为 0 的情况
        if y_range < 1e-9: y_range = 1.0 # 如果范围是0，设置一个默认范围
        ylim_bottom = global_min_intensity - 0.05 * y_range
        ylim_top = global_max_intensity + 0.05 * y_range
        if ylim_bottom >= ylim_top:
            ylim_bottom = global_min_intensity - 0.1
            ylim_top = global_max_intensity + 0.1
        if abs(ylim_bottom - ylim_top) < 1e-9:
             ylim_bottom -= 0.1
             ylim_top += 0.1


        # --- 5. Create temporary directory for frames ---
        frame_dir = os.path.join(current_script_dir, TEMP_FRAME_DIR)
        if os.path.exists(frame_dir):
            shutil.rmtree(frame_dir) # 清理旧帧
        os.makedirs(frame_dir)
        print(f"--- Created temporary frame directory: {frame_dir} ---")
        frame_filenames = []


        # --- 6. Generate frames ---
        num_frames = len(all_profiles_data)
        print(f"--- Generating {num_frames} animation frames... ---")
        for k in range(num_frames):
            fig, ax = plt.subplots(figsize=(10, 6)) # 单独的图窗用于动画帧

            # 绘制从第 0 条到第 k 条曲线
            for i in range(k + 1):
                data = all_profiles_data[i]
                profile_to_plot = processed_profiles_for_gif[i] # 使用预处理/归一化后的数据
                label = f"T={data['id']}" # 简洁标签
                color = color_map[data['id']] # 获取固定颜色

                ax.plot(data['pixels_y'], profile_to_plot, label=label, lw=1.5, color=color)

            # 设置固定的坐标轴范围和标签
            ax.set_xlabel("Y Pixel")
            ax.set_xlim(min_pixel, max_pixel)
            ax.set_ylim(ylim_bottom, ylim_top)

            if NORMALIZE_FOR_COMPARISON:
                 ax.set_ylabel("归一化平均强度")
                 ax.set_title(f"平滑垂直剖面对比 (帧 {k+1}/{num_frames}, 已添加 T={all_profiles_data[k]['id']})")
            else:
                 ax.set_ylabel("平均强度")
                 ax.set_title(f"平滑垂直剖面对比 (帧 {k+1}/{num_frames}, 已添加 T={all_profiles_data[k]['id']})")

            ax.grid(True, linestyle='--', alpha=0.6)
            # 图例放到图外右侧
            ax.legend(fontsize='x-small', loc='center left', bbox_to_anchor=(1, 0.5))
            fig.tight_layout(rect=[0, 0, 0.85, 1]) # 为图例留空间

            # 保存帧
            frame_path = os.path.join(frame_dir, f"frame_{k:03d}.png")
            fig.savefig(frame_path, dpi=150) # 使用适中的 dpi
            frame_filenames.append(frame_path)
            plt.close(fig) # 关闭图窗释放内存
            print(f"  Generated frame {k+1}/{num_frames}")

        # --- 7. Create GIF ---
        gif_path = os.path.join(current_script_dir, GIF_FILENAME)
        print(f"\n--- Creating GIF animation: {gif_path} ---")
        try:
            with imageio.get_writer(gif_path, mode='I', fps=GIF_FPS) as writer:
                for frame_file in frame_filenames:
                    image = imageio.imread(frame_file)
                    writer.append_data(image)
            print(f"  Successfully created GIF with {len(frame_filenames)} frames.")
        except Exception as e:
            print(f"  [ERROR] Failed to create GIF: {e}")

        # --- 8. Clean up temporary frames ---
        try:
            print(f"--- Cleaning up temporary frame directory: {frame_dir} ---")
            shutil.rmtree(frame_dir)
            print("  Cleanup successful.")
        except Exception as e:
            print(f"  [Warning] Failed to remove temporary frame directory: {e}")


    # --- Final Summary ---
    print(f"\n{'='*80}")
    print("--- Script Finished ---")
    # --- 【【【*** CORRECTED: Use the counters here ***】】】 ---
    print(f"  Processed {success_count + fail_count} files in total.")
    print(f"    (Success: {success_count}, Failed/Skipped: {fail_count})") # <-- 更详细信息
    # --- 【【【*** END OF CORRECTION ***】】】 ---
    if all_profiles_data:
         print(f"  GIF animation saved as: {GIF_FILENAME} (using {len(all_profiles_data)} profiles)")
    print(f"{'='*80}")