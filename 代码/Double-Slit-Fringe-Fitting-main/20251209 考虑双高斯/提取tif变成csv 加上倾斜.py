import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import math

# ================= 配置区域 (User Configuration) =================
# 1. 文件名
target_filename = '5um 73.75单独底噪.tif'

# 2. 积分半宽 (Integration Half-Width)
integration_width = 2

# 3. 是否开启自动旋转矫正？(True=开启, False=关闭)
# 如果您觉得自动矫正的不对，可以改为 False 回到旧模式
enable_auto_rotation = True 
# ==============================================================

def read_image_safe(path):
    """Windows 中文路径安全读取"""
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
        return img
    except Exception as e:
        print(f"读取异常: {e}")
        return None

def calculate_orientation(img):
    """
    计算图像中光斑的倾斜角度 (PCA/Moments 方法)
    返回: 旋转角度 (度)
    """
    # 转为 float 并归一化，方便计算
    data = img.astype(np.float32)
    
    # 简单的阈值处理，只保留亮斑部分参与计算角度，排除背景噪声干扰
    # 取最亮的前 20% 像素
    threshold = np.percentile(data, 80)
    data[data < threshold] = 0
    
    # 计算图像矩
    moments = cv2.moments(data)
    
    # 中心矩
    mu20 = moments['mu20']
    mu02 = moments['mu02']
    mu11 = moments['mu11']
    
    # 计算主轴角度
    # 公式: theta = 0.5 * arctan(2*mu11 / (mu20 - mu02))
    theta = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
    degree = math.degrees(theta)
    
    # 我们希望条纹是竖直的。如果计算出来是横向的(接近0度)，说明条纹本身是竖的
    # 如果条纹是竖直的，主轴应该是接近 90 度或者 -90 度
    # 这个算法算出的角度是光斑长轴与 X 轴的夹角
    
    # 修正逻辑：我们希望把长轴旋转到垂直方向 (90度)
    # 所以需要旋转的角度 = 90 - 当前角度
    # 但OpenCV的旋转正方向是逆时针
    
    # 这里做一个简单的判断：如果长轴接近水平，说明是横条纹；接近垂直，是竖条纹。
    # 假设您的条纹大概是竖着的，但歪了。
    
    correction_angle = 0
    if abs(degree) < 45: 
        # 主要是横向分布，若要转成竖直，需转 90-degree
        correction_angle = 90 - degree
    else:
        # 主要是竖向分布 (比如 85度)，若要转正，需转 90-degree
        correction_angle = 90 - degree
        
    # 微调：如果是竖条纹，degree 接近 90。比如 85 度。
    # 我们希望它变成 90 度。也就是逆时针转 5 度。
    # Rotate 函数正数是逆时针。
    rotation_needed = 90 - degree
    
    # 如果偏差特别大（比如接近水平），可能判别错了单缝方向，
    # 但根据您的描述，我们假设它是大致竖直的。
    
    # 限制：如果只是稍微歪了一点点，就用这个角度。
    # 如果算出需要转 80 多度，说明可能算成了横轴，要做个取模修正。
    if abs(rotation_needed) > 45:
        rotation_needed = rotation_needed - 90 * np.sign(rotation_needed)

    return rotation_needed, degree

def rotate_image(img, angle):
    """
    旋转图像，保持尺寸，背景填充0
    """
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    
    # 获取旋转矩阵
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    # 执行旋转
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated

def extract_profile_smart(filename, width=2, auto_rotate=True):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(script_dir, filename)

    print(f"--- 智能提取 (带旋转矫正) ---")
    
    if not os.path.exists(full_path):
        print(f"错误：找不到文件 {filename}")
        return

    # 1. 读取
    img = read_image_safe(full_path)
    if img is None: return
    img_float = img.astype(float)

    rotation_angle = 0
    processed_img = img_float

    # 2. 自动旋转矫正
    if auto_rotate:
        rotation_angle, raw_angle = calculate_orientation(img)
        print(f"检测到光斑主轴角度: {raw_angle:.2f}°")
        
        # 只有当倾斜超过 0.1 度时才旋转，避免插值损失
        if abs(rotation_angle) > 0.1:
            print(f"检测到倾斜！正在旋转矫正: {rotation_angle:.2f}° ...")
            processed_img = rotate_image(img_float, rotation_angle)
        else:
            print(f"倾斜极小，无需旋转。")
    
    # 3. 在(旋转后的)图上找中心
    # 再次模糊找中心，确保准心在旋转后的图上
    blurred = cv2.GaussianBlur(processed_img, (5, 5), 0)
    (minVal, maxVal, minLoc, maxLoc) = cv2.minMaxLoc(blurred)
    center_x, center_y = maxLoc
    
    print(f"最终采样中心: x={center_x}, y={center_y}")

    # 4. 提取 Y 方向 (垂直方向)
    x_start = max(0, center_x - width)
    x_end = min(processed_img.shape[1], center_x + width + 1)
    
    strip_y = processed_img[:, x_start:x_end]
    profile_y = np.mean(strip_y, axis=1)
    
    # 5. 保存
    output_csv = "profile_Y_corrected.csv"
    csv_path = os.path.join(script_dir, output_csv)
    df_y = pd.DataFrame({'Pixel': np.arange(len(profile_y)), 'Intensity': profile_y})
    df_y.to_csv(csv_path, index=False)
    print(f"✅ 数据已保存: {output_csv}")

    # 6. 绘图对比 (原图 vs 矫正图)
    plt.figure(figsize=(12, 10))

    # 原图
    plt.subplot(2, 2, 1)
    plt.imshow(img_float / np.max(img_float), cmap='gray', aspect='auto')
    plt.title(f"Original Image (Raw Angle: {calculate_orientation(img)[1]:.1f}°)")
    plt.axis('off')

    # 矫正后的图
    plt.subplot(2, 2, 2)
    plt.imshow(processed_img / np.max(processed_img), cmap='gray', aspect='auto')
    plt.title(f"Rotated Correction ({rotation_angle:.1f}°)")
    # 画出取样线
    plt.axvline(center_x, color='red', alpha=0.6, linewidth=1)
    plt.axvline(x_start, color='red', linestyle='--', alpha=0.3)
    plt.axvline(x_end, color='red', linestyle='--', alpha=0.3)
    plt.axis('off')

    # 提取结果
    plt.subplot(2, 1, 2)
    plt.plot(profile_y, color='red', linewidth=1.5, label='Corrected Profile')
    plt.title("Extracted Profile (From Corrected Image)")
    plt.xlabel("Pixel Y")
    plt.ylabel("Intensity")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    extract_profile_smart(target_filename, integration_width, enable_auto_rotation)
    