import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import math
import tkinter as tk
from tkinter import filedialog

# ================= 配置区域 =================
# 积分半宽 (Integration Half-Width)
integration_width = 2
# 是否开启自动旋转矫正
enable_auto_rotation = True 
# ===========================================

def select_file_gui():
    """弹出窗口让用户选择文件"""
    root = tk.Tk()
    root.withdraw() # 隐藏主窗口
    print("正在弹出文件选择窗口，请选择您的 tif 文件...")
    file_path = filedialog.askopenfilename(
        title="请选择您的衍射图片 (tif/png/jpg)",
        filetypes=[("Image files", "*.tif *.tiff *.png *.jpg *.jpeg"), ("All files", "*.*")]
    )
    return file_path

def read_image_safe(path):
    """Windows 中文路径安全读取"""
    try:
        # 使用 numpy 读取文件流，再解码
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
        return img
    except Exception as e:
        print(f"读取异常: {e}")
        return None

def calculate_orientation(img):
    """计算图像倾斜角度"""
    data = img.astype(np.float32)
    threshold = np.percentile(data, 80)
    data[data < threshold] = 0
    moments = cv2.moments(data)
    mu20 = moments['mu20']
    mu02 = moments['mu02']
    mu11 = moments['mu11']
    theta = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
    degree = math.degrees(theta)
    
    correction_angle = 0
    if abs(degree) < 45: 
        correction_angle = 90 - degree
    else:
        correction_angle = 90 - degree
        
    rotation_needed = 90 - degree
    if abs(rotation_needed) > 45:
        rotation_needed = rotation_needed - 90 * np.sign(rotation_needed)

    return rotation_needed, degree

def rotate_image(img, angle):
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated

def main_process():
    # 1. 弹出窗口选择文件
    full_path = select_file_gui()
    
    if not full_path:
        print("未选择文件，程序结束。")
        return

    print(f"已选择文件: {full_path}")
    
    # 获取文件所在目录，用于保存结果
    save_dir = os.path.dirname(full_path)

    # 2. 读取
    img = read_image_safe(full_path)
    if img is None: 
        print("读取失败！请检查文件路径或格式。")
        return
        
    img_float = img.astype(float)
    processed_img = img_float
    rotation_angle = 0

    # 3. 自动旋转矫正
    if enable_auto_rotation:
        rotation_angle, raw_angle = calculate_orientation(img)
        print(f"检测角度: {raw_angle:.2f}°, 修正角度: {rotation_angle:.2f}°")
        if abs(rotation_angle) > 0.1:
            processed_img = rotate_image(img_float, rotation_angle)
    
    # 4. 找中心
    blurred = cv2.GaussianBlur(processed_img, (5, 5), 0)
    (minVal, maxVal, minLoc, maxLoc) = cv2.minMaxLoc(blurred)
    center_x, center_y = maxLoc
    print(f"光斑中心: x={center_x}, y={center_y}")

    # 5. 提取 Y 方向
    x_start = max(0, center_x - integration_width)
    x_end = min(processed_img.shape[1], center_x + integration_width + 1)
    
    strip_y = processed_img[:, x_start:x_end]
    profile_y = np.mean(strip_y, axis=1)
    
    # 6. 保存 CSV
    output_csv = "profile_Y_corrected.csv"
    csv_path = os.path.join(save_dir, output_csv) # 保存在图片旁边
    
    df_y = pd.DataFrame({'Pixel': np.arange(len(profile_y)), 'Intensity': profile_y})
    df_y.to_csv(csv_path, index=False)
    
    print(f"\n✅ 成功！CSV 已保存在图片所在的文件夹:")
    print(f"路径: {csv_path}")

    # 7. 绘图
    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.imshow(processed_img / np.max(processed_img), cmap='gray', aspect='auto')
    plt.axvline(center_x, color='red', alpha=0.6)
    plt.axvline(x_start, color='red', linestyle='--', alpha=0.3)
    plt.axvline(x_end, color='red', linestyle='--', alpha=0.3)
    plt.title(f"Processed Image (Rotated {rotation_angle:.1f} deg)")
    
    plt.subplot(2, 1, 2)
    plt.plot(profile_y, color='red')
    plt.title("Extracted Profile")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main_process()