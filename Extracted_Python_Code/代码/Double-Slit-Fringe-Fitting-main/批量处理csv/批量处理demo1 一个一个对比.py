import os
import glob
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter # <-- 引入 Savitzky-Golay 滤波器

# --- 【【【新增：解决中文乱码】】】 ---
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
except Exception:
    print("未能设置中文字体，预览图可能乱码。")
# --- 【【【************************】】】 ---

# --- 参数设置 ---
SHOW_PREVIEW_PLOTS = True # 是否显示每个文件的单独预览图
SAVE_PREVIEW_PLOTS = True # 是否保存每个文件的单独预览图
SHOW_COMPARISON_PLOT = True # 是否显示最终的对比图
SAVE_COMPARISON_PLOT = True # 是否保存最终的对比图

# --- 平滑参数 ---
POLYORDER = 3 # Savitzky-Golay 滤波器多项式阶数
# 窗口长度，必须是奇数且 > POLYORDER。值越大越平滑。
# 可以根据需要调整，例如 21, 51, 101 等。
SMOOTHING_WINDOW_LENGTH = 51 # <-- ***可调整***

# --- 对比图归一化 ---
# 是否将所有曲线归一化到 [0, 1] 以便比较形状？
NORMALIZE_FOR_COMPARISON = True # <-- ***可调整*** (True/False)

# --- List of TIF files to process ---
TIF_FILENAMES = [
    "5um 73.30.tif", "5um 73.40.tif", "5um 73.45.tif", "5um 73.55.tif",
    "5um 73.60.tif", "5um 73.65.tif", "5um 73.70.tif", "5um 73.75.tif",
    "5um 73.75单独_副本.tif", "5um 73.80.tif", "5um 73.85.tif",
    "5um 73.90.tif", "5um 74.00.tif", "5um 74.10.tif",
]

def process_tif_to_vertical_profile(tif_filename, script_dir,
                                    smoothing_window=51, polyorder=3,
                                    show_preview=True, save_preview=True):
    """
    读取 TIF，计算平均垂直剖面，进行平滑，保存原始平均剖面为 CSV，
    并返回平滑后的剖面数据。
    """
    full_path = os.path.join(script_dir, tif_filename)
    print(f"\n--- Processing: {tif_filename} ---")

    try:
        # 1. Read TIF
        image_data = tifffile.imread(full_path)
        if image_data.ndim > 2:
            image_data = image_data[0]
        if image_data.ndim != 2:
            print(f"  [ERROR] Not a 2D image, skipping.")
            return None # 返回 None 表示失败
        print(f"  Read image: {image_data.shape}, dtype: {image_data.dtype}")

        # 2. Calculate vertical profile (average)
        profile_v_avg = np.mean(image_data, axis=1)
        pixels_y = np.arange(image_data.shape[0])

        # 3. Smooth the profile
        # 确保窗口长度有效
        window = max(polyorder + 1, smoothing_window)
        if window % 2 == 0: window += 1 # 保证是奇数
        if window > len(profile_v_avg):
             print(f"  [警告] 平滑窗口 ({window}) 大于数据长度 ({len(profile_v_avg)})，跳过平滑。")
             smoothed_profile = profile_v_avg # 不平滑
        else:
             smoothed_profile = savgol_filter(profile_v_avg, window, polyorder)
             print(f"  Smoothed profile using window={window}, polyorder={polyorder}")

        # 4. Save ORIGINAL average profile to CSV
        base_name = os.path.splitext(tif_filename)[0]
        csv_filename = os.path.join(script_dir, f"{base_name}_profile_v_avg.csv")
        df_v_avg = pd.DataFrame({'Pixel_Y': pixels_y, 'Average_Intensity': profile_v_avg})
        df_v_avg.to_csv(csv_filename, index=False)
        print(f"  Saved ORIGINAL average profile to: {os.path.basename(csv_filename)}")

        # --- 5. Optional Preview Plot (Now shows Raw vs Smoothed) ---
        if show_preview or save_preview:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [1, 1]})

            # Left: Original Image
            vmin, vmax = np.percentile(image_data, [1, 99.9])
            im = ax1.imshow(image_data, cmap='gray', aspect='auto', vmin=vmin, vmax=vmax)
            ax1.set_title(f"Original Image: {tif_filename}")
            ax1.set_xlabel("X Pixel"); ax1.set_ylabel("Y Pixel")

            # Right: Vertical Profile Plot (Raw vs Smoothed)
            ax2.plot(profile_v_avg, pixels_y, label='原始平均剖面', alpha=0.5)
            ax2.plot(smoothed_profile, pixels_y, label=f'平滑后 (w={window})', color='red') # 平滑曲线用红色
            ax2.set_ylim(max(pixels_y), min(pixels_y))
            ax2.set_xlabel("平均强度"); ax2.set_ylabel("Y Pixel")
            ax2.set_title("垂直剖面: 原始 vs 平滑")
            ax2.grid(True, axis='y', linestyle='--', alpha=0.6)
            ax2.xaxis.tick_top(); ax2.xaxis.set_label_position('top')
            ax2.legend() # 显示图例

            plt.tight_layout()

            if save_preview:
                png_filename = os.path.join(script_dir, f"{base_name}_preview_smoothed.png")
                plt.savefig(png_filename)
                print(f"  Saved preview plot to: {os.path.basename(png_filename)}")
            if show_preview:
                plt.show()
            else:
                plt.close(fig)

        # 返回平滑后的数据用于最终对比图
        return (pixels_y, smoothed_profile)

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

    print(f"--- TIF to Smoothed Vertical Profile Converter ---")
    print(f"--- Script in directory: {current_script_dir} ---")
    print(f"--- Will process {len(TIF_FILENAMES)} specified TIF files ---")
    print(f"--- Smoothing: window={SMOOTHING_WINDOW_LENGTH}, polyorder={POLYORDER} ---")
    print(f"--- Comparison Plot Normalization: {NORMALIZE_FOR_COMPARISON} ---")


    success_count = 0
    fail_count = 0
    all_smoothed_profiles = [] # <-- 收集平滑数据

    # --- Loop through TIF files ---
    for filename in TIF_FILENAMES:
        if os.path.exists(os.path.join(current_script_dir, filename)):
            result = process_tif_to_vertical_profile(
                filename,
                current_script_dir,
                smoothing_window=SMOOTHING_WINDOW_LENGTH,
                polyorder=POLYORDER,
                show_preview=SHOW_PREVIEW_PLOTS,
                save_preview=SAVE_PREVIEW_PLOTS
            )
            if result:
                success_count += 1
                pixels, smoothed = result
                all_smoothed_profiles.append({ # <-- 存储结果
                    'filename': filename,
                    'pixels_y': pixels,
                    'profile': smoothed
                })
            else:
                fail_count += 1
        else:
            print(f"\n[WARNING] Specified file not found, skipping: {filename}")
            fail_count += 1

# --- Final Comparison Plot ---
        if all_smoothed_profiles and (SHOW_COMPARISON_PLOT or SAVE_COMPARISON_PLOT):
            print(f"\n--- Generating Comparison Plot for {len(all_smoothed_profiles)} profiles ---")
            plt.figure(figsize=(12, 8))

            max_intensity_overall = 0

            # --- 【【【*** NEW: 使用颜色映射 ***】】】 ---
            # 获取一个包含多种颜色的颜色映射 (例如 'tab20' 有 20 种, 'viridis' 也不错)
            num_lines = len(all_smoothed_profiles)
            # 使用 'viridis' 颜色映射，生成 num_lines 个颜色
            # colors = plt.cm.viridis(np.linspace(0, 1, num_lines)) 
            # 或者使用 'tab20' (如果线条 <= 20)
            if num_lines <= 20:
                 colors = plt.cm.tab20(np.linspace(0, 1, num_lines))
            else: # 如果超过20条线，viridis可能更合适
                 colors = plt.cm.viridis(np.linspace(0, 1, num_lines))
            # --- 【【【*** END OF NEW BLOCK ***】】】 ---


            # --- MODIFIED: 在循环中使用索引来获取颜色 ---
            for i, data in enumerate(all_smoothed_profiles):
                profile_to_plot = data['profile']
                # 尝试只保留文件名中的数字部分作为标签，可能更简洁
                try:
                    label_num = data['filename'].split(' ')[1].replace('.tif','')
                    label = f"T={label_num}" 
                except:
                    label = os.path.splitext(data['filename'])[0] # 保留原始标签作为备用

                # --- 可选：归一化 ---
                if NORMALIZE_FOR_COMPARISON:
                    min_val = np.min(profile_to_plot)
                    profile_to_plot = profile_to_plot - min_val
                    max_val = np.max(profile_to_plot)
                    if max_val > 1e-9:
                        profile_to_plot = profile_to_plot / max_val
                        label += " (Norm)" # 简化标签
                        max_intensity_overall = max(max_intensity_overall, 1.05)
                    else:
                         max_intensity_overall = max(max_intensity_overall, 0.05)
                else:
                    max_intensity_overall = max(max_intensity_overall, np.max(profile_to_plot) * 1.05)

                # --- MODIFIED: 指定颜色 ---
                plt.plot(data['pixels_y'], profile_to_plot, label=label, lw=1.5, color=colors[i]) # 使用 color=colors[i]

            # --- 调整绘图 ---
            plt.xlabel("Y Pixel")
            if NORMALIZE_FOR_COMPARISON:
                 plt.ylabel("归一化平均强度 (Normalized Avg. Intensity)")
                 plt.title("所有平滑垂直剖面对比 (归一化到 [0,1])")
                 plt.ylim(bottom=-0.05, top=max_intensity_overall)
            else:
                 plt.ylabel("平均强度 (Average Intensity)")
                 plt.title("所有平滑垂直剖面对比")
                 plt.ylim(bottom=-0.05 * max_intensity_overall, top=max_intensity_overall)

            # --- Y 轴不再反转 ---
            plt.grid(True, linestyle='--', alpha=0.6)
            # --- MODIFIED: 调整图例位置和大小 ---
            plt.legend(fontsize='x-small', loc='center left', bbox_to_anchor=(1, 0.5)) # 图例放到图的右边
            plt.tight_layout(rect=[0, 0, 0.85, 1]) # 为右侧图例留出空间
            # --- END OF MODIFIED BLOCK ---

            # ... (保存和显示部分不变) ...
            if SAVE_COMPARISON_PLOT:
                comp_filename = "comparison_smoothed_profiles_standard_axis_colors.png" # 改个名
                plt.savefig(os.path.join(current_script_dir, comp_filename))
                print(f"  Comparison plot saved to: {comp_filename}")
            if SHOW_COMPARISON_PLOT:
                plt.show()
            else:
                plt.close()