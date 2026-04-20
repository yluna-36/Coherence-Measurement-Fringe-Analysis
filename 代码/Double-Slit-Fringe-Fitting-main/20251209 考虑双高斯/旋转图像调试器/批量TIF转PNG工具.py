import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox

def convert_tif_to_png():
    # 初始化Tkinter并隐藏主窗口
    root = tk.Tk()
    root.withdraw()

    # 弹出文件夹选择对话框
    folder_path = filedialog.askdirectory(title="请选择包含TIF文件的文件夹")
    
    if not folder_path:
        print("未选择文件夹，程序退出。")
        return

    # 创建输出文件夹
    output_folder = os.path.join(folder_path, "Converted_PNGs")
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 获取所有tif文件
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.tif', '.tiff'))]
    
    if not files:
        messagebox.showinfo("提示", "该文件夹下没有找到TIF文件。")
        return

    count = 0
    for filename in files:
        file_path = os.path.join(folder_path, filename)
        
        # 读取TIF文件 (IMREAD_UNCHANGED 保留位深，处理16位图像的关键)
        img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
        
        if img is None:
            print(f"无法读取文件: {filename}")
            continue

        # 转换为 float32 进行计算
        img_float = img.astype(np.float32)
        
        # --- 核心亮度拉伸逻辑 ---
        # 很多实验图像背景是黑的，光斑很亮但动态范围只有一部分。
        # 这里使用线性拉伸：将当前图像的 [min, max] 映射到 [0, 255]
        min_val = np.min(img_float)
        max_val = np.max(img_float)
        
        if max_val > min_val:
            # 线性拉伸，让图像对比度最大化，确保能看清光斑
            img_norm = (img_float - min_val) * (255.0 / (max_val - min_val))
        else:
            img_norm = np.zeros_like(img_float)
            
        img_8bit = img_norm.astype(np.uint8)

        # 构造保存路径
        base_name = os.path.splitext(filename)[0]
        save_path = os.path.join(output_folder, base_name + ".png")
        
        # 保存为PNG
        cv2.imwrite(save_path, img_8bit)
        count += 1
        print(f"已转换: {filename} -> {base_name}.png (亮度已自动优化)")

    messagebox.showinfo("完成", f"批量转换完成！\n\n共转换: {count} 张图片。\n保存位置: {output_folder}\n\n所有PNG都已进行了亮度自动拉伸，现在你应该能看清光斑了。")
    print(f"\n全部处理完成。保存目录: {output_folder}")

if __name__ == "__main__":
    convert_tif_to_png()
