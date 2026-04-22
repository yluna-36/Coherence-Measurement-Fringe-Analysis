import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.ndimage import rotate
from PIL import Image
import sif_parser
import os

# --- 新增：引入文件选择对话框库 ---
import tkinter as tk
from tkinter import filedialog

def select_file():
    """弹出文件选择窗口"""
    # 初始化 tkinter (但不显示主窗口)
    root = tk.Tk()
    root.withdraw()
    
    print("⏳ 正在等待您选择文件...")
    
    # 弹出对话框
    file_path = filedialog.askopenfilename(
        title="请选择要矫正的图片 (SIF, TIF, PNG)",
        filetypes=[
            ("所有支持格式", "*.sif *.tif *.tiff *.png *.jpg *.bmp"),
            ("Andor SIF文件", "*.sif"),
            ("图片文件", "*.tif *.tiff *.png *.jpg")
        ]
    )
    
    # 销毁 tkinter 实例
    root.destroy()
    return file_path

def load_data(path):
    """读取 SIF 或普通图片，返回 numpy 数组"""
    print(f"📂 正在读取: {os.path.basename(path)} ...")
    try:
        if path.lower().endswith('.sif'):
            data, _ = sif_parser.np_open(path)
            # SIF 通常是 3D (Frames, H, W)，取第一帧
            if data.ndim == 3: 
                data = data[0, :, :]
        else:
            # 读取普通图片 (png, tif)
            img = Image.open(path).convert('L') # 转灰度
            data = np.array(img)
        return data
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return None

# ================= 主程序逻辑 =================

# 1. 弹出窗口选择文件
file_path = select_file()

# 如果用户点击了取消，或者没选文件
if not file_path:
    print("⚠️ 未选择文件，程序退出。")
    exit()

# 2. 加载数据
original_data = load_data(file_path)

if original_data is None:
    print("无法读取数据，请检查文件格式。")
    exit()

# 3. 创建画布
fig, (ax_img, ax_plot) = plt.subplots(1, 2, figsize=(14, 7))
plt.subplots_adjust(bottom=0.25) # 留出底部给滑块

# 初始参数
angle_init = 0.0
rotated_img = original_data

# 初始积分 (沿着垂直轴 axis=0 求和，获得横向分布)
# 注意：如果您的条纹是竖直的（像您发的图），我们要看的是横向的强度分布，所以通常应该把竖直方向加起来。
profile = np.sum(rotated_img, axis=0) 

# 左图：显示热力图
img_display = ax_img.imshow(rotated_img, cmap='jet', aspect='auto')
ax_img.set_title(f"原始文件: {os.path.basename(file_path)}")
# 画一条参考线
ref_line = ax_img.axvline(x=rotated_img.shape[1]/2, color='white', linestyle='--', alpha=0.5)

# 右图：显示强度曲线
line_plot, = ax_plot.plot(profile, color='blue', linewidth=1.5)
ax_plot.set_title("积分强度分布 (Integrated Intensity)")
ax_plot.set_xlabel("Pixel Position (Horizontal)")
ax_plot.set_ylabel("Summed Counts")
ax_plot.grid(True, linestyle=':', alpha=0.6)

# 4. 添加滑块
ax_slider = plt.axes([0.25, 0.1, 0.5, 0.03])
slider_angle = Slider(ax_slider, '旋转角度', -10.0, 10.0, valinit=angle_init)

def update(val):
    angle = slider_angle.val
    
    # 旋转图像 (reshape=False 保持尺寸不变, order=1 双线性插值速度快)
    rot = rotate(original_data, angle, reshape=False, order=1)
    
    # 重新计算积分
    # 逻辑：把图转正了，然后把每一列的所有像素加起来，得到这一列的总强度
    prof = np.sum(rot, axis=0)
    
    # 更新数据
    img_display.set_data(rot)
    line_plot.set_ydata(prof)
    
    # 自动调整 Y 轴范围以适应新的峰值
    ax_plot.set_ylim(min(prof), max(prof)*1.05)
    
    fig.canvas.draw_idle()

slider_angle.on_changed(update)

print("\n✅ 窗口已加载！")
print("👉 1. 拖动下方滑块，让左图的条纹完全变直。")
print("👉 2. 观察右图，当条纹最直时，波峰会变得最尖锐。")
print("👉 3. 满意后，可以直接点击绘图窗口上方的保存按钮。")

plt.show()