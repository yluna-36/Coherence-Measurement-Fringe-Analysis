import cv2
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog

def highlight_fringes(image_path, output_path, distance=44):
    # 1. 载入图像
    data = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None: return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 定位中心噪点
    _, _, _, max_loc = cv2.minMaxLoc(gray)
    cx, cy = max_loc

    # 颜色：高饱和暗红色
    stronger_red = (50, 50, 210) 
    
    # 2. 局部识别策略
    roi_size = 40 
    exclusion_zone = 75 
    
    found_count = 0
    for direction in [-1, 1]:
        for i in range(1, 30):
            target_y = cy + direction * i * distance
            if target_y < roi_size or target_y > img.shape[0] - roi_size: continue
            if abs(target_y - cy) < exclusion_zone: continue
            
            y1, y2 = target_y - roi_size, target_y + roi_size
            x1, x2 = cx - roi_size, cx + roi_size
            roi = gray[y1:y2, x1:x2]
            
            # 预处理：模糊以消除噪点干扰
            roi_blurred = cv2.GaussianBlur(roi, (7, 7), 0)
            _, l_max, _, _ = cv2.minMaxLoc(roi_blurred)
            
            if l_max > 1.5:
                # 局部阈值分割
                _, local_thresh = cv2.threshold(roi_blurred, l_max * 0.4, 255, cv2.THRESH_BINARY)
                l_cnts, _ = cv2.findContours(local_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if l_cnts:
                    best_cnt = max(l_cnts, key=cv2.contourArea)
                    # 拟合前提：至少需要5个点
                    if len(best_cnt) >= 5 and 50 < cv2.contourArea(best_cnt) < 5000:
                        # --- 核心改进：椭圆拟合 ---
                        # 拟合出一个最接近斑点形状的旋转椭圆
                        ellipse = cv2.fitEllipse(best_cnt)
                        
                        # 坐标偏移修正（将 ROI 局部坐标转为原图坐标）
                        (ex, ey), (ew, eh), angle = ellipse
                        ellipse_final = ((ex + x1, ey + y1), (ew, eh), angle)
                        
                        # 绘制【圆润实线】椭圆 (1px 粗细)
                        cv2.ellipse(img, ellipse_final, stronger_red, 1, cv2.LINE_AA)
                        found_count += 1

    # 3. 保存
    _, img_encode = cv2.imencode('.png', img)
    img_encode.tofile(output_path)
    print(f"标注完成，共拟合圆润椭圆: {found_count} 处。")

if __name__ == "__main__":
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    f = filedialog.askopenfilename(title="选择条纹图片", filetypes=[("Images", "*.png *.jpg *.tif")])
    root.destroy()
    if f:
        highlight_fringes(f, os.path.splitext(f)[0] + "_圆润椭圆版.png", distance=44)
