import os
import re
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
import numpy as np

# ================= 配置区域 =================
FOLDER_PATH = r"E:\11月实验\11月14日记录"
IMAGE_ZOOM = 0.15
EXTENSIONS = ('.tif', '.tiff', '.jpg', '.png', '.bmp')

# --- 字体设置 ---
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
except Exception:
    pass
# ===========================================

def parse_filename(filename):
    """提取 Y, X 坐标"""
    pattern = r"^([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)"
    match = re.search(pattern, filename)
    if match:
        try:
            return float(match.group(1)), float(match.group(2))
        except ValueError:
            return None
    return None

def load_image_for_plot(path, zoom):
    """读取图片"""
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            image_data = np.array(img)
        return OffsetImage(image_data, zoom=zoom)
    except Exception:
        return None

def create_interactive_plot(fig_id, x_data, y_data, paths, names, title):
    """
    通用绘图函数
    """
    if not x_data:
        print(f"提示：[{title}] 区域内没有数据点，跳过绘图。")
        return

    # 创建窗口
    fig = plt.figure(num=fig_id, figsize=(10, 7))
    ax = fig.add_subplot(111)
    
    # 绘制散点
    sc = ax.scatter(x_data, y_data, c='blue', alpha=0.6, edgecolors='w', s=60)
    
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("X 轴位移 (Stage X)", fontsize=12)
    ax.set_ylabel("Y 轴位移 (Stage Y)", fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.5)

    # --- 关键修改区域 ---
    
    # 1. Y 轴保持反转（符合你之前的要求：台动 vs 视野动）
    ax.invert_yaxis()
    
    # 2. X 轴不再反转（因为样品装反了，负负得正，恢复标准方向）
    # ax.invert_xaxis()  <-- 这行代码被注释掉了，现在 X 轴是从左(小)到右(大)
    
    # -------------------

    # --- 鼠标悬停逻辑 ---
    dummy_img = np.zeros((10, 10, 3), dtype=np.uint8)
    imagebox = OffsetImage(dummy_img, zoom=IMAGE_ZOOM)
    imagebox.image.axes = ax
    
    offset = (40, 40) 
    ab = AnnotationBbox(imagebox, (0,0), xybox=offset, xycoords='data',
                        boxcoords="offset points", pad=0.5,
                        arrowprops=dict(arrowstyle="->", connectionstyle="angle,angleA=0,angleB=90,rad=3"))
    ax.add_artist(ab)
    ab.set_visible(False)

    def hover(event):
        if event.inaxes != ax: return
        cont, ind = sc.contains(event)
        if cont:
            idx = ind["ind"][0]
            pos_x, pos_y = x_data[idx], y_data[idx]
            
            ab.xy = (pos_x, pos_y)
            new_img_box = load_image_for_plot(paths[idx], IMAGE_ZOOM)
            if new_img_box:
                ab.offsetbox = new_img_box
                ab.set_visible(True)
                ax.set_title(f"[{title}] 当前: {names[idx]}", fontsize=12, color='red')
            fig.canvas.draw_idle()
        else:
            if ab.get_visible():
                ab.set_visible(False)
                ax.set_title(title, fontsize=14, color='black')
                fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", hover)


# --- 主程序逻辑 ---

# 1. 读取所有数据
all_x, all_y, all_names, all_paths = [], [], [], []

if os.path.exists(FOLDER_PATH):
    for fname in os.listdir(FOLDER_PATH):
        if fname.lower().endswith(EXTENSIONS):
            coords = parse_filename(fname)
            if coords:
                y, x = coords
                all_y.append(y)
                all_x.append(x)
                all_names.append(fname)
                all_paths.append(os.path.join(FOLDER_PATH, fname))
else:
    print("文件夹路径不存在")

# 2. 准备【局部放大】的数据 (Y: 72.5-77.5, X: 10-20)
focus_x, focus_y, focus_names, focus_paths = [], [], [], []

for i in range(len(all_x)):
    y_val = all_y[i]
    x_val = all_x[i]
    if (72.5 <= y_val <= 77.5) and (10 <= x_val <= 20):
        focus_x.append(x_val)
        focus_y.append(y_val)
        focus_names.append(all_names[i])
        focus_paths.append(all_paths[i])

# 3. 生成图表

# 图 1：全景图
create_interactive_plot(
    fig_id="Global_View",
    x_data=all_x, 
    y_data=all_y, 
    paths=all_paths, 
    names=all_names, 
    title=f"【全景图】位移台扫描分布 - 共 {len(all_x)} 张"
)

# 图 2：局部放大图
create_interactive_plot(
    fig_id="Focus_View",
    x_data=focus_x, 
    y_data=focus_y, 
    paths=focus_paths, 
    names=focus_names, 
    title=f"【局部放大】重点区域 (Y:72.5~77.5, X:10~20)"
)

plt.show()