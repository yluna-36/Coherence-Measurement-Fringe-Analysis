import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import tkinter as tk
from tkinter import filedialog

# ================= 配置区域 =================

# 1. 切片方向 (根据你的图片旋转情况修改)
# 'X' = 横向提取 (针对被旋转90度的图，光斑是上下长的，横着切)
# 'Y' = 竖向提取 (针对正常图，光斑是左右长的，竖着切)
CUT_DIRECTION = 'X'  

# 2. 积分半宽 (取中心线 ±N 像素平均)
integration_width = 2  

# ============================================

def read_image_safe(path):
    """解决中文路径读取问题"""
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
        return img
    except Exception as e:
        print(f"❌ 读取错误: {e}")
        return None

def select_files_gui():
    """多文件选择窗口"""
    root = tk.Tk()
    root.withdraw()
    print(f"⏳ 请选择 TIF 图片 (当前模式: {CUT_DIRECTION}轴提取)...")
    file_paths = filedialog.askopenfilenames(
        title=f"请选择 TIF 图片 (支持多选 | 模式:{CUT_DIRECTION})",
        filetypes=[("TIF Images", "*.tif;*.tiff"), ("All Files", "*.*")]
    )
    root.destroy()
    return file_paths

def process_single_file(file_path, output_root):
    filename = os.path.basename(file_path)
    name_no_ext = os.path.splitext(filename)[0]

    try:
        # 1. 读取
        img = read_image_safe(file_path)
        if img is None: return False

        # 2. 找中心
        img_float = img.astype(float)
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        (minVal, maxVal, minLoc, maxLoc) = cv2.minMaxLoc(blurred)
        cx, cy = maxLoc

        # 3. 提取数据
        if CUT_DIRECTION == 'Y':
            # --- 竖向 (垂直切) ---
            x_s = max(0, cx - integration_width)
            x_e = min(img.shape[1], cx + integration_width + 1)
            strip = img_float[:, x_s:x_e]
            profile = np.mean(strip, axis=1)
            axis_label = "Pixel Y"
            cut_fixed = (x_s, x_e) # 用于画红线
            is_vertical_cut = True
        else:
            # --- 横向 (水平切) ---
            y_s = max(0, cy - integration_width)
            y_e = min(img.shape[0], cy + integration_width + 1)
            strip = img_float[y_s:y_e, :]
            profile = np.mean(strip, axis=0)
            axis_label = "Pixel X"
            cut_fixed = (y_s, y_e)
            is_vertical_cut = False

        # 4. 保存 CSV
        csv_filename = f"{name_no_ext}_data.csv"
        csv_path = os.path.join(output_root, csv_filename)
        
        df = pd.DataFrame({
            axis_label: np.arange(len(profile)),
            'Intensity': profile
        })
        df.to_csv(csv_path, index=False)

        # 5. 生成并保存 PNG 预览图 (不显示，直接存)
        plt.figure(figsize=(10, 8))
        plt.suptitle(f"Analysis: {filename} ({CUT_DIRECTION}-Cut)")

        # 子图1：原图 + 切线
        plt.subplot(2, 1, 1)
        disp_img = img_float / (np.max(img_float) + 1e-6) * 255
        plt.imshow(disp_img, cmap='gray', aspect='auto')
        plt.title(f"Sampling Region (Center: {cx}, {cy})")
        
        if is_vertical_cut:
            plt.axvline(cut_fixed[0], color='red', alpha=0.8)
            plt.axvline(cut_fixed[1], color='red', alpha=0.8)
        else:
            plt.axhline(cut_fixed[0], color='red', alpha=0.8)
            plt.axhline(cut_fixed[1], color='red', alpha=0.8)

        # 子图2：曲线
        plt.subplot(2, 1, 2)
        plt.plot(profile, 'r-', linewidth=1)
        plt.title("Extracted Intensity Profile")
        plt.xlabel(axis_label)
        plt.ylabel("Intensity")
        plt.grid(True, alpha=0.3)

        # 保存图片
        png_filename = f"{name_no_ext}_check.png"
        png_path = os.path.join(output_root, png_filename)
        plt.tight_layout()
        plt.savefig(png_path)
        plt.close() # 关掉画布，防止内存溢出

        print(f"✅ [完成] {filename}")
        return True

    except Exception as e:
        print(f"❌ [失败] {filename}: {e}")
        return False

# --- 主程序 ---
if __name__ == "__main__":
    # 1. 选择文件
    files = select_files_gui()
    
    if not files:
        print("⚠️ 未选择文件。")
    else:
        # 2. 创建统一的输出文件夹
        first_dir = os.path.dirname(files[0])
        output_dir = os.path.join(first_dir, "extracted_data")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        print(f"📂 结果将保存在: {output_dir}")
        print(f"🔄 模式: {CUT_DIRECTION} 轴提取")
        print(f"🚀 开始处理 {len(files)} 个文件...\n")
        
        count = 0
        for f in files:
            if process_single_file(f, output_dir):
                count += 1
                
        print(f"\n🎉 全部处理完毕! 成功: {count} / 总数: {len(files)}")