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
import time
import shutil

# ==============================================================================
# 🎛️ 【用户配置区域】 (在这里快速调整!)
# ==============================================================================

# 1. 🔄 坐标逻辑反转开关 (NEW!)
# False = 第一组数据的逻辑 (X>0 是水平, X<0 是竖直)
# True  = 第二组数据的逻辑 (X>0 是竖直, X<0 是水平) -> 【现在请把这个设为 True】
REVERSE_X_AXIS_RULE = True 

# 2. 图像修正：旋转角度
ROTATION_ANGLE = 3  

# 3. 积分宽度
INTEGRATION_WIDTH = 2   

# 4. 绘图设置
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

def rotate_image(image, angle):
    """旋转图像"""
    if abs(angle) < 0.01: return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), 
                             flags=cv2.INTER_LINEAR, 
                             borderMode=cv2.BORDER_CONSTANT, 
                             borderValue=0)
    return rotated

def parse_filename_rules(filename, exposure_time):
    """
    🧠 核心逻辑：根据文件名(位置X) 和 曝光时间 进行分类
    支持 REVERSE_X_AXIS_RULE 反转逻辑
    """
    name_only = os.path.splitext(filename)[0]
    parts = name_only.split() # 按空格分割
    
    # 默认值
    cut_direction = 'X' 
    direction_name = "水平"
    pos_sign = "未知" # 用于标记文件夹名 (X正/X负)
    
    try:
        if len(parts) >= 2:
            position_val = float(parts[1])
            is_positive = position_val > 0
            pos_sign = "X正" if is_positive else "X负"
            
            # --- ⚖️ 逻辑判断核心 ---
            if REVERSE_X_AXIS_RULE:
                # 【反转模式】 (你的第二组数据)
                # X > 0 -> 竖直 (Y)
                # X < 0 -> 水平 (X)
                if is_positive:
                    cut_direction = 'Y'
                    direction_name = "竖直"
                else:
                    cut_direction = 'X'
                    direction_name = "水平"
            else:
                # 【正常模式】 (你的第一组数据)
                # X > 0 -> 水平 (X)
                # X < 0 -> 竖直 (Y)
                if is_positive:
                    cut_direction = 'X'
                    direction_name = "水平"
                else:
                    cut_direction = 'Y'
                    direction_name = "竖直"

            print(f"  🔍 [解析] 位置 {position_val} ({pos_sign}) -> 判定为【{direction_name}】 (反转模式: {REVERSE_X_AXIS_RULE})")
        else:
            print(f"  ⚠️ [警告] 文件名格式异常，默认使用水平模式。")
            
    except ValueError:
        print(f"  ⚠️ [警告] 无法解析位置参数，默认使用水平模式。")

    # --- 2. 判断光栅 ---
    if exposure_time > 1.0:
        grating_label = "1400线"
        grating_folder = "1400lines"
    else:
        grating_label = "300线"
        grating_folder = "300lines"

    # --- 3. 生成动态文件夹名称 ---
    # 格式: "01_300线_水平_(X正)"
    # 为了保证文件夹排序整齐，我们手动映射一下前缀
    
    prefix = "00"
    if grating_folder == "300lines":
        if direction_name == "水平": prefix = "01"
        else: prefix = "02"
    else: # 1400lines
        if direction_name == "水平": prefix = "03"
        else: prefix = "04"
        
    category_folder = f"{prefix}_{grating_label}_{direction_name}_({pos_sign})"
        
    return cut_direction, grating_label, category_folder

def save_metadata(info, save_path):
    try:
        exposure = info.get('ExposureTime', 0.0)
        try: exposure = float(exposure)
        except: exposure = 0.0
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(f"⏱️ Exposure: {exposure}s\n" + "-"*20 + "\n")
            for k, v in info.items(): f.write(f"{k}: {v}\n")
    except: pass

# ==============================================================================
# 🚀 批量处理主流程
# ==============================================================================
def process_file(file_path, base_output_root):
    filename = os.path.basename(file_path)
    print(f"\n🔵 正在处理: {filename}")

    try:
        # 1. 读取 SIF
        data, info = sif_parser.np_open(file_path)
        exposure_val = float(info.get('ExposureTime', 0.0))

        # 2. 🧠 调用分类逻辑
        cut_dir, grating_label, category_folder = parse_filename_rules(filename, exposure_val)
        
        # 3. 创建路径
        category_root = os.path.join(base_output_root, category_folder)
        dirs = {
            'tif': os.path.join(category_root, "01_TIF"),
            'png': os.path.join(category_root, "02_PNG"),
            'csv': os.path.join(category_root, "03_CSV"),
            'plot': os.path.join(category_root, "04_Check"),
            'meta': os.path.join(category_root, "05_Info")
        }
        for d in dirs.values(): os.makedirs(d, exist_ok=True)

        name_no_ext = os.path.splitext(filename)[0]
        save_metadata(info, os.path.join(dirs['meta'], name_no_ext + "_info.txt"))

        # 4. 图像处理
        if data.ndim == 3 and data.shape[0] == 1: data = np.squeeze(data, axis=0)
        data = np.clip(data, 0, 65535).astype(np.uint16)
        if ROTATION_ANGLE != 0: data = rotate_image(data, ROTATION_ANGLE)
        
        tifffile.imwrite(os.path.join(dirs['tif'], name_no_ext + ".tif"), data)
        Image.fromarray(normalize_to_8bit(data)).save(os.path.join(dirs['png'], name_no_ext + ".png"))

        # 5. 提取数据
        img_float = data.astype(float)
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        cx, cy = cv2.minMaxLoc(blurred)[3]

        if cut_dir == 'X': # 横切
            y_s, y_e = max(0, cy-INTEGRATION_WIDTH), min(data.shape[0], cy+INTEGRATION_WIDTH+1)
            profile = np.mean(img_float[y_s:y_e, :], axis=0)
            axis_lbl, cut_coords, is_vert = "Pixel X", (y_s, y_e), False
        else: # 竖切
            x_s, x_e = max(0, cx-INTEGRATION_WIDTH), min(data.shape[1], cx+INTEGRATION_WIDTH+1)
            profile = np.mean(img_float[:, x_s:x_e], axis=1)
            axis_lbl, cut_coords, is_vert = "Pixel Y", (x_s, x_e), True

        pd.DataFrame({'Pixel': np.arange(len(profile)), 'Intensity': profile}).to_csv(
            os.path.join(dirs['csv'], name_no_ext + ".csv"), index=False)

        # 6. 绘图
        plt.figure(figsize=(10, 8))
        dir_str = f"方向:{'水平' if cut_dir=='X' else '竖直'}"
        plt.suptitle(f"{filename}\n[{grating_label}] [{dir_str}] (Exp:{exposure_val}s)\n反转模式: {REVERSE_X_AXIS_RULE}", fontweight='bold')
        
        plt.subplot(2,1,1)
        plt.imshow(normalize_to_8bit(data), cmap='gray', aspect='auto')
        if is_vert:
            plt.axvline(cut_coords[0], c='r'); plt.axvline(cut_coords[1], c='r')
        else:
            plt.axhline(cut_coords[0], c='r'); plt.axhline(cut_coords[1], c='r')
        
        plt.subplot(2,1,2)
        plt.plot(profile, 'r-', lw=1, label=grating_label)
        plt.legend()
        plt.xlabel(axis_lbl)
        
        plt.tight_layout()
        plt.savefig(os.path.join(dirs['plot'], name_no_ext + "_check.png"), dpi=150)
        plt.close()
        return True

    except Exception as e:
        print(f"❌ 错误: {e}")
        return False

# ==============================================================================
# 主程序
# ==============================================================================
if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"🚀 SIF 智能分拣 (带反转开关)")
    print(f"   🔄 反转模式 (REVERSE_X_AXIS_RULE): {REVERSE_X_AXIS_RULE}")
    if REVERSE_X_AXIS_RULE:
        print(f"   ⚠️ 当前逻辑: X > 0 -> 竖直(Y) | X < 0 -> 水平(X)")
    else:
        print(f"   ✅ 当前逻辑: X > 0 -> 水平(X) | X < 0 -> 竖直(Y)")
    print(f"{'='*60}\n")

    root = tk.Tk(); root.withdraw()
    files = filedialog.askopenfilenames(title="请选择 SIF 文件", filetypes=[("Andor SIF", "*.sif")])
    root.destroy()

    if files:
        base_dir = os.path.dirname(files[0])
        # 结果文件夹加上后缀，防止和上一组搞混
        folder_suffix = "Reversed" if REVERSE_X_AXIS_RULE else "Normal"
        result_root = os.path.join(base_dir, f"Spot_Analysis_{folder_suffix}")
        
        for f in files: process_file(f, result_root)
        os.startfile(result_root)