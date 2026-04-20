import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import tkinter as tk
from tkinter import filedialog

# ================= 配置区域 =================
# 1. 积分半宽 (Integration Half-Width)
# 范围越宽，噪点越少，但如果光斑倾斜，可能会导致峰值变宽。通常 2-5 之间合适。
integration_width = 2  
# ===========================================

def read_image_safe(path):
    """ 安全读取带中文路径的图片 """
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
        return img
    except Exception as e:
        print(f"读取异常: {e}")
        return None

def select_file_gui():
    """ 打开文件选择窗口 """
    root = tk.Tk()
    root.withdraw() 
    file_path = filedialog.askopenfilename(
        title="请选择 TIF 图片",
        filetypes=[("TIF Images", "*.tif;*.tiff"), ("All Files", "*.*")]
    )
    root.destroy()
    return file_path

def extract_and_verify(full_path, width=2):
    print(f"\n{'='*40}")
    print(f"正在处理: {os.path.basename(full_path)}")
    
    # 1. 读取图片
    img = read_image_safe(full_path)
    if img is None:
        print("错误：无法读取图片")
        return

    # 2. 预处理与找中心
    img_float = img.astype(float)
    # 高斯模糊仅用于找中心，不影响后续数据提取
    blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
    (minVal, maxVal, minLoc, maxLoc) = cv2.minMaxLoc(blurred)
    center_x, center_y = maxLoc
    
    print(f"锁定光斑中心: X={center_x}, Y={center_y}")

    # 3. 核心提取算法 (Slicing & Averaging)
    # 确保不超出图片边界
    x_start = max(0, center_x - width)
    x_end = min(img.shape[1], center_x + width + 1)
    
    # 提取窄带：[所有行, 选定的列]
    strip_data = img_float[:, x_start:x_end]
    
    # 降维：沿水平方向(axis=1)求平均，得到每一行的强度
    profile_y = np.mean(strip_data, axis=1)

    # 4. 保存 CSV
    file_dir = os.path.dirname(full_path)
    file_basename = os.path.splitext(os.path.basename(full_path))[0]
    csv_name = f"{file_basename}_profile_Y.csv"
    csv_path = os.path.join(file_dir, csv_name)
    
    df = pd.DataFrame({'Pixel_Y': np.arange(len(profile_y)), 'Intensity': profile_y})
    df.to_csv(csv_path, index=False)
    print(f"CSV 保存成功: {csv_name}")

    # ========================================================
    # 5. 可视化检查 (这是你要求的重点)
    # ========================================================
    print("正在生成校验图表...")
    
    fig = plt.figure(figsize=(14, 8))
    fig.canvas.manager.set_window_title(f"检查结果: {file_basename}")

    # --- 左图：原始图片与取样位置 ---
    ax1 = plt.subplot(1, 2, 1)
    # 增强对比度以便观察
    disp_img = img_float / (np.max(img_float) + 1e-6) * 255
    ax1.imshow(disp_img, cmap='gray', aspect='auto')
    
    # 画出取样区域（两条红线夹着的区域）
    ax1.axvline(x_start, color='red', linewidth=1, linestyle='--')
    ax1.axvline(x_end, color='red', linewidth=1, linestyle='--')
    ax1.scatter([center_x], [center_y], color='yellow', marker='x', s=100, label='Auto Center')
    
    ax1.set_title(f"原始图片 (红线为取样范围)\nWidth={width*2+1}px", fontsize=12)
    ax1.set_xlabel("X (Pixel)")
    ax1.set_ylabel("Y (Pixel)")
    ax1.legend()

    # --- 右图：提取出的强度曲线 ---
    ax2 = plt.subplot(1, 2, 2)
    y_axis = np.arange(len(profile_y))
    
    # 绘制曲线
    ax2.plot(profile_y, y_axis, color='blue', linewidth=1.5, label='Intensity Profile')
    
    # 标记最大强度的位置
    max_idx = np.argmax(profile_y)
    max_val = profile_y[max_idx]
    ax2.scatter([max_val], [max_idx], color='red', zorder=5)
    ax2.text(max_val, max_idx, f" Peak: {max_val:.1f}", color='red', fontsize=10)

    # 设置坐标轴（注意：我们将Y轴设为Pixel Y，使其与左图对应）
    ax2.set_ylim(len(profile_y), 0) # 翻转Y轴，让图片和曲线上下对应
    ax2.set_title("提取的强度曲线 (CSV数据预览)", fontsize=12)
    ax2.set_xlabel("Intensity (a.u.)")
    ax2.set_ylabel("Pixel Y (Height)")
    ax2.grid(True, which='both', linestyle='--', alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    print("请检查弹出的窗口。关闭窗口后程序结束。")
    plt.show()

if __name__ == "__main__":
    path = select_file_gui()
    if path:
        extract_and_verify(path, integration_width)
    else:
        print("未选择文件")