import os
import glob
import numpy as np
import tifffile
import tkinter as tk
from tkinter import filedialog
from PIL import Image

# =========================================================
# TIF 转 PNG (自动拉伸对比度版)
# =========================================================
# 功能：
# 1. 批量读取 TIF 文件
# 2. 自动检测每张图的最小/最大值
# 3. 将像素值线性拉伸到 0-255 (8-bit)
# 4. 导出 PNG 用于快速预览/PPT展示
# =========================================================

def select_folder():
    """弹出窗口选择文件夹"""
    root = tk.Tk()
    root.withdraw() 
    print("⏳ 请选择包含 TIF 文件的文件夹...")
    folder_path = filedialog.askdirectory(title="请选择包含 TIF 文件的文件夹")
    root.destroy()
    return folder_path

def normalize_to_8bit(data):
    """
    核心算法：将 16-bit 数据线性拉伸到 8-bit (0-255)
    公式：(x - min) / (max - min) * 255
    """
    # 确保数据是 float 类型以免计算截断
    data = data.astype(np.float32)
    
    # 获取该图的动态范围
    p_min = np.min(data)
    p_max = np.max(data)
    
    # 如果是一张纯色图 (max == min)，直接返回全黑，防止除以0报错
    if p_max == p_min:
        return np.zeros(data.shape, dtype=np.uint8)
    
    # 归一化处理：把[min, max] 映射到 [0, 255]
    # 这一步会让原本很暗的 4000 变成 255 (纯白)，细节就出来了
    norm_data = (data - p_min) / (p_max - p_min) * 255.0
    
    # 转回 8-bit 整数
    return norm_data.astype(np.uint8)

def batch_convert_tif_to_png():
    # 1. 选择文件夹
    folder_path = select_folder()
    
    if not folder_path:
        print("⚠️ 未选择文件夹。")
        return

    # 2. 搜索 TIF 文件
    files = glob.glob(os.path.join(folder_path, "*.tif"))
    if not files:
        print(f"⚠️ 没找到 TIF 文件：{folder_path}")
        return

    print(f"🚀 选中文件夹：{os.path.basename(folder_path)}")
    print(f"📄 发现 {len(files)} 个 TIF 文件，开始生成预览 PNG...\n")
    
    # 创建输出文件夹 png_preview
    output_dir = os.path.join(folder_path, "png_preview")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    count = 0
    for file_path in files:
        try:
            filename = os.path.basename(file_path)
            name_no_ext = os.path.splitext(filename)[0]
            output_path = os.path.join(output_dir, name_no_ext + ".png")
            
            # 读取 TIF (16-bit)
            img_data = tifffile.imread(file_path)
            
            # 【关键】转成 8-bit 并自动拉伸对比度
            img_8bit = normalize_to_8bit(img_data)
            
            # 保存为 PNG
            image_pil = Image.fromarray(img_8bit)
            image_pil.save(output_path)
            
            print(f"✅ [转换] {filename} -> (Min:{np.min(img_data)} Max:{np.max(img_data)}) -> PNG")
            count += 1
            
        except Exception as e:
            print(f"❌ [出错] {filename}: {e}")

    print(f"\n🎉 转换完成！共生成 {count} 张 PNG 图片。")
    print(f"📁 图片保存在：{output_dir}")
    print("------------------------------------------------------")
    print("⚠️ 注意：生成的 PNG 仅供预览！")
    print("   它丢失了原始的光强数值关系，做定量分析请依然使用 TIF。")

if __name__ == "__main__":
    batch_convert_tif_to_png()