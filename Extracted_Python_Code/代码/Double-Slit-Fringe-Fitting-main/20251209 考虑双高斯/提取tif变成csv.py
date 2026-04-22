import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

# ================= 配置区域 (User Configuration) =================
# 1. 请确保图片和本脚本在【同一个文件夹】内
# 2. 这里填入您的文件名 (包含后缀)
target_filename = '5um 73.75单独底噪.tif'

# 3. 积分半宽 (Integration Half-Width)
# 设置为 2，表示取中心线 ±2 像素（共5像素宽）取平均。
# 这样即使在波谷光斑变窄，也不会引入背景噪音。
integration_width = 2  
# ==============================================================

def read_image_safe(path):
    """
    专门解决 Windows 下 OpenCV 无法读取带有中文或特殊字符路径的问题
    """
    try:
        # 使用 numpy 读取文件流，再解码，完美避开路径字符集问题
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
        return img
    except Exception as e:
        print(f"读取异常: {e}")
        return None

def extract_profile_auto(filename, width=2):
    # 获取脚本所在的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 拼接出图片的完整绝对路径
    full_path = os.path.join(script_dir, filename)

    print(f"--- 开始处理 ---")
    print(f"正在寻找文件: {full_path}")

    if not os.path.exists(full_path):
        print(f"错误：找不到文件！请确认 '{filename}' 是否与本代码在同一文件夹内。")
        return

    # 1. 读取图片
    img = read_image_safe(full_path)
    
    if img is None:
        print("错误：无法读取图片数据。可能文件已损坏或格式不支持。")
        return

    print(f"读取成功!")
    print(f"图片尺寸: {img.shape}")
    print(f"数据位深: {img.dtype}")

    # 2. 自动寻找光斑最亮得点 (确定中心)
    # 做轻微模糊以防热噪点误导
    img_float = img.astype(float)
    blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
    (minVal, maxVal, minLoc, maxLoc) = cv2.minMaxLoc(blurred)
    center_x, center_y = maxLoc
    
    print(f"自动锁定光斑中心: x={center_x}, y={center_y}")

    # ========================================================
    # 3. 提取 Y 方向数据 (双缝干涉方向) - 使用极窄平均
    # ========================================================
    x_start = max(0, center_x - width)
    x_end = min(img.shape[1], center_x + width + 1)
    
    # 提取这一窄条 (所有行, x范围内的列)
    strip_y = img_float[:, x_start:x_end]
    # 求平均，压缩成一维数组
    profile_y = np.mean(strip_y, axis=1)
    
    # ========================================================
    # 4. 保存 CSV
    # ========================================================
    # 生成的 CSV 将保存在同一目录下
    output_csv_name = "profile_Y_direction.csv"
    csv_path = os.path.join(script_dir, output_csv_name)
    
    df_y = pd.DataFrame({
        'Pixel': np.arange(len(profile_y)),
        'Intensity': profile_y
    })
    df_y.to_csv(csv_path, index=False)
    
    print(f"-" * 30)
    print(f"✅ 成功! CSV 文件已生成: {output_csv_name}")
    print(f"请使用这个 CSV 文件进行后续拟合。")
    print(f"-" * 30)

    # ========================================================
    # 5. 绘图检查 (Diagnostic Plots)
    # ========================================================
    plt.figure(figsize=(12, 8))

    # 子图1：原始图片 + 取样框
    plt.subplot(2, 2, 1)
    # 显示调整对比度，方便人眼观察
    display_img = img_float / np.max(img_float) * 255
    plt.imshow(display_img, cmap='gray', aspect='auto')
    plt.title(f"Raw Image & Sampling Area (Width={width*2+1}px)")
    # 画出取样范围（细红线）
    plt.axvline(x_start, color='red', linewidth=1, alpha=0.8)
    plt.axvline(x_end, color='red', linewidth=1, alpha=0.8)
    plt.xlabel("X (Diffraction / Slit Axis)")
    plt.ylabel("Y (Interference Axis)")

    # 子图2：提取出的曲线 (CSV里的样子)
    plt.subplot(2, 2, 2)
    plt.plot(profile_y, color='red', label='Extracted Profile')
    plt.title("Extracted Intensity Profile (Saved to CSV)")
    plt.xlabel("Pixel Y")
    plt.ylabel("Intensity")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 子图3：垂直截面诊断 (检查中心最亮处的光斑宽度)
    plt.subplot(2, 1, 2)
    # 取最亮的一行（横向切片），看看光斑横向有多宽
    horizontal_profile = img_float[center_y, :]
    plt.plot(horizontal_profile, color='green')
    plt.title(f"Horizontal Cross-section at Center (y={center_y})")
    plt.xlabel("Pixel X")
    plt.ylabel("Intensity")
    # 画出我们的取样宽度，让你确认是否包含了光斑，或者是否取多了
    plt.axvline(x_start, color='red', linestyle='--', label='Sampling Start')
    plt.axvline(x_end, color='red', linestyle='--', label='Sampling End')
    plt.legend()
    plt.xlim(max(0, center_x - 100), min(img.shape[1], center_x + 100)) # 只看中心附近
    
    plt.tight_layout()
    plt.show()

# --- 运行入口 ---
if __name__ == "__main__":
    extract_profile_auto(target_filename, integration_width)