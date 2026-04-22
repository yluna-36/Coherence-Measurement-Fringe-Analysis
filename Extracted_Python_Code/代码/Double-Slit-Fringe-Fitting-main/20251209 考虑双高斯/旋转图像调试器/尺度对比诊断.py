import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy import ndimage
import tkinter as tk
from tkinter import filedialog
import sif_parser as sif_reader
import sys

# ==============================================================================
# 配置参数 (当前认为的参数)
# ==============================================================================
pixel_size_mm = 0.0065     # 你认为的像素大小 (6.5 um)
aperture_size = 0.5        # 你认为的方孔大小 (0.5 mm)

# ==============================================================================
# 1. 读取文件与元数据
# ==============================================================================
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)

print("请选择 SIF 文件进行诊断...")
file_path = filedialog.askopenfilename(
    title="选择 SIF 文件进行尺度对齐诊断",
    filetypes=[("Andor SIF Images", "*.sif"), ("All Files", "*.*")]
)

if not file_path:
    sys.exit()

raw_data, info = sif_reader.np_open(file_path)
data = np.squeeze(raw_data).astype(np.float64)

# 打印关键元数据，检查是否有 Binning
print("\n" + "="*50)
print("🔍 关键元数据诊断 (Metadata Info):")
print("-" * 50)
for key in ['ExposureTime', 'DetectorDimensions', 'ImageArea', 'PixelSize', 'Format']:
    if key in info:
        print(f"  {key}: {info[key]}")

# 检查是否有 Binning 信息 (通常在 Format 或 ImageArea 里)
if 'ImageArea' in info:
    print(f"  提示: 检查 ImageArea 是否显示了像元合并，比如 (1,1,2048,2048) 表示没合并")
print("="*50 + "\n")

# ==============================================================================
# 2. 图像处理与质心定位
# ==============================================================================
# 简单去噪声
bg = np.percentile(data, 10)
clean = data - bg
clean[clean < 0] = 0
clean /= np.max(clean)

# 寻找质心（用于缩放显示中央区域）
blurred = ndimage.gaussian_filter(clean, sigma=5)
center_y, center_x = ndimage.center_of_mass(blurred > (np.max(blurred)*0.2))

# ==============================================================================
# 3. 结果可视化：直观展示“脚”和“鞋”的矛盾
# ==============================================================================
fig, ax = plt.subplots(figsize=(10, 8))

# 计算全图的物理跨度 (mm)
height_mm = data.shape[0] * pixel_size_mm
width_mm = data.shape[1] * pixel_size_mm

# 显示图像，坐标轴标注为物理尺寸 (mm)
extent = [
    (0 - center_x) * pixel_size_mm, 
    (data.shape[1] - center_x) * pixel_size_mm,
    (0 - center_y) * pixel_size_mm, 
    (data.shape[0] - center_y) * pixel_size_mm
]
# 注意：extent 是 [left, right, bottom, top]
# 为了符合 origin='upper'，y 轴需要反过来
extent_plot = [extent[0], extent[1], extent[3], extent[2]]

im = ax.imshow(clean, cmap='gray', extent=extent_plot)
ax.set_xlabel("X (mm)")
ax.set_ylabel("Y (mm)")

# --- 关键：画出那个 2.0 mm 的“理论方孔鞋” ---
# 如果物理参数正确，实验光斑（脚）必须大于等于这个框
rect = patches.Rectangle(
    (-aperture_size/2, -aperture_size/2), 
    aperture_size, aperture_size,
    linewidth=3, edgecolor='red', facecolor='none', 
    linestyle='--', label=f'理论 0.5x0.5mm 方孔 (Aperture)'
)
ax.add_patch(rect)

# 放大显示中心区域
view_radius = 4.0 # 显示前后 4mm 的范围
ax.set_xlim(-view_radius, view_radius)
ax.set_ylim(-view_radius, view_radius)

plt.title(f"尺度对齐诊断\n红框是 0.5mm 孔的投影 | 灰影是你的 CCD 照片\n(如果灰影比红框小，说明参数错了！)", 
          fontsize=12, fontweight='bold', color='darkred')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.colorbar(im, label="归一化光强")

print("👉 图像已弹出。观察灰白色光斑是否躲在红色虚线框内？")
print("   - 如果光斑比框小：说明 pixel_size 设小了，或者开了 Binning。")
print("   - 如果光斑刚满框：说明发散角极小。")
print("   - 如果光斑大出框：说明发散角让它扩散了。")

plt.show()
