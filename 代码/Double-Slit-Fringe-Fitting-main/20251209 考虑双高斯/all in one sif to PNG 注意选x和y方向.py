import os
import numpy as np
import pandas as pd
import sif_parser
import tifffile
import cv2
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
from PIL import Image

# ==============================================================================
# 🎛️ 【用户配置区域】
# ==============================================================================

# 1. 切片方向
# 'X' = 横向切片 (适用于光斑是上下拉长的，或者旋转了90度的图)
# 'Y' = 竖向切片 (适用于正常图，光斑是左右拉长的)
CUT_DIRECTION = 'Y'     

# 2. 积分宽度
# 取中心线 ±N 像素平均，设为 0 就是只取单行/单列
INTEGRATION_WIDTH = 2   

# 3. 绘图设置 (防止中文乱码)
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False   

# ==============================================================================
# 🛠️ 核心工具函数
# ==============================================================================

def normalize_to_8bit(data):
    """将16bit数据拉伸到8bit用于预览"""
    data = data.astype(np.float32)
    p_min, p_max = np.min(data), np.max(data)
    if p_max == p_min: return np.zeros(data.shape, dtype=np.uint8)
    norm = (data - p_min) / (p_max - p_min) * 255.0
    return norm.astype(np.uint8)

# ==============================================================================
# 🚀 单个文件处理流程
# ==============================================================================
def process_extraction_pipeline(file_path, output_root):
    filename = os.path.basename(file_path)
    name_no_ext = os.path.splitext(filename)[0]
    print(f"\n🔵 正在处理: {filename}")

    # 定义子文件夹
    dir_tif = os.path.join(output_root, "01_Converted_TIF")
    dir_png = os.path.join(output_root, "02_Preview_PNG")
    dir_csv = os.path.join(output_root, "03_Extracted_Data")
    dir_plot = os.path.join(output_root, "04_Profile_Check") # 存放检查图

    try:
        # ---------------------------------------------------------
        # 1. SIF 转 TIF (16-bit 原始数据)
        # ---------------------------------------------------------
        data, info = sif_parser.np_open(file_path)
        # 降维处理
        if data.ndim == 3 and data.shape[0] == 1:
            data = np.squeeze(data, axis=0)
        
        # 防溢出 (0-65535)
        data = np.clip(data, 0, 65535).astype(np.uint16)
        
        tifffile.imwrite(os.path.join(dir_tif, name_no_ext + ".tif"), data)
        print(f"  ✅ [1/4] TIF 转换完成")

        # ---------------------------------------------------------
        # 2. 生成 PNG 预览 (8-bit 可视化)
        # ---------------------------------------------------------
        img_8bit = normalize_to_8bit(data)
        Image.fromarray(img_8bit).save(os.path.join(dir_png, name_no_ext + "_preview.png"))
        print(f"  ✅ [2/4] PNG 预览生成")

        # ---------------------------------------------------------
        # 3. 智能寻找中心 & 提取数据
        # ---------------------------------------------------------
        img_float = data.astype(float)
        # 高斯模糊找最亮点，防止噪点干扰
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        minVal, maxVal, minLoc, maxLoc = cv2.minMaxLoc(blurred)
        cx, cy = maxLoc # 自动定位到的中心 (x, y)

        # 根据配置切割
        if CUT_DIRECTION == 'X':
            # --- 横向切 (Horizontal Cut) ---
            # 逻辑：以 cy 为中心，取上下一定宽度，计算每一列的平均值
            y_s = max(0, cy - INTEGRATION_WIDTH)
            y_e = min(data.shape[0], cy + INTEGRATION_WIDTH + 1)
            strip = img_float[y_s:y_e, :]
            profile = np.mean(strip, axis=0) 
            axis_label = "像素索引 Pixel X"
            cut_line_coords = (y_s, y_e) # 用于画图
            is_vertical_draw = False # 画线方向

        else:
            # --- 竖向切 (Vertical Cut) ---
            # 逻辑：以 cx 为中心，取左右一定宽度，计算每一行的平均值
            x_s = max(0, cx - INTEGRATION_WIDTH)
            x_e = min(data.shape[1], cx + INTEGRATION_WIDTH + 1)
            strip = img_float[:, x_s:x_e]
            profile = np.mean(strip, axis=1)
            axis_label = "像素索引 Pixel Y"
            cut_line_coords = (x_s, x_e)
            is_vertical_draw = True

        # 保存为 CSV
        df = pd.DataFrame({'Pixel': np.arange(len(profile)), 'Intensity': profile})
        df.to_csv(os.path.join(dir_csv, name_no_ext + ".csv"), index=False)
        print(f"  ✅ [3/4] 数据提取完成 (CSV)")

        # ---------------------------------------------------------
        # 4. 生成诊断图 (Profile Plot)
        # ---------------------------------------------------------
        # 这里的目的不是拟合，而是让你看一眼提取的数据对不对
        plt.figure(figsize=(10, 8))
        plt.suptitle(f"光斑分析: {filename} ({CUT_DIRECTION}-轴切片)")

        # 子图1：原图 + 取样位置标记
        plt.subplot(2, 1, 1)
        # 为了显示清晰，做一个对比度增强
        disp_img = normalize_to_8bit(data)
        plt.imshow(disp_img, cmap='gray', aspect='auto')
        plt.title(f"取样位置 (自动中心: {cx}, {cy})")
        
        # 画出红色的取样线
        if is_vertical_draw:
            plt.axvline(cut_line_coords[0], color='red', alpha=0.8, lw=1)
            plt.axvline(cut_line_coords[1], color='red', alpha=0.8, lw=1)
        else:
            plt.axhline(cut_line_coords[0], color='red', alpha=0.8, lw=1)
            plt.axhline(cut_line_coords[1], color='red', alpha=0.8, lw=1)
        plt.xlabel("X")
        plt.ylabel("Y")

        # 子图2：光强分布曲线
        plt.subplot(2, 1, 2)
        plt.plot(profile, 'r-', linewidth=1.5)
        plt.title("提取的光强分布曲线")
        plt.xlabel(axis_label)
        plt.ylabel("光强 (Intensity)")
        plt.grid(True, alpha=0.3)
        plt.xlim(0, len(profile))

        # 保存诊断图
        plot_path = os.path.join(dir_plot, name_no_ext + "_check.png")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()

        print(f"  ✅ [4/4] 诊断图已保存")
        return True

    except Exception as e:
        print(f"❌ 处理文件 {filename} 时发生错误: {e}")
        return False

# ==============================================================================
# 主程序
# ==============================================================================
if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"🚀 SIF 通用数据提取流水线 (无拟合版)")
    print(f"   当前切片方向: {CUT_DIRECTION} 轴")
    print(f"{'='*60}\n")

    # 1. 选择文件
    root = tk.Tk()
    root.withdraw()
    files = filedialog.askopenfilenames(
        title="请选择 SIF 文件 (支持多选)", 
        filetypes=[("Andor SIF", "*.sif"), ("All Files", "*.*")]
    )
    root.destroy()

    if not files:
        print("⚠️ 未选择文件。")
    else:
        # 2. 创建文件夹结构
        base_dir = os.path.dirname(files[0])
        result_root = os.path.join(base_dir, "Spot_Analysis_Results")
        
        # 不同的文件夹用于存放不同产物
        sub_dirs = [
            "01_Converted_TIF",  # 原始数据备份
            "02_Preview_PNG",    # 快速看图
            "03_Extracted_Data", # 拿去Origin作图的数据
            "04_Profile_Check"   # 检查切片切得对不对的图
        ]
        for sd in sub_dirs:
            os.makedirs(os.path.join(result_root, sd), exist_ok=True)
            
        print(f"📂 结果将保存在: {result_root}")
        print(f"📋 共选中 {len(files)} 个文件，开始处理...\n")

        # 3. 批量处理
        count = 0
        for f in files:
            if process_extraction_pipeline(f, result_root):
                count += 1
        
        print(f"\n{'='*60}")
        print(f"🎉 处理完毕! 成功: {count} / {len(files)}")
        print(f"📁 结果目录: {result_root}")
        os.startfile(result_root) # 仅限 Windows 自动打开文件夹