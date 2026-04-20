import os
import re
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
import numpy as np

# ================= 配置区域 =================
FOLDER_PATH = r"E:\11月实验\11月14日记录"
IMAGE_ZOOM = 0.15
EXTENSIONS = ('.tif', '.tiff', '.jpg', '.png', '.bmp')

# --- 核心：样品物理参数映射 ---
ANCHOR_X = 12.35 
ANCHOR_Y = 73.6  
PITCH_X = 2.5
PITCH_Y = 2.5

SAMPLE_INFO = [
    [ # Row 1 (Top, Y=73.6)
        "R1-C1: 间距6um (漏光) | 缝长200um", 
        "R1-C2: 只有膜/空? | 缝长300um", 
        "R1-C3: 只有膜 (无缝) | 缝长100um"
    ],
    [ # Row 2 (Mid, Y=76.1)
        "R2-C1: 间距8um | 缝长200um", 
        "R2-C2: 间距9um | 缝长300um", 
        "R2-C3: 空 (预留) | 缝长100um"
    ],
    [ # Row 3 (Bot, Y=78.6)
        "R3-C1: 间距12um | 缝长200um", 
        "R3-C2: 间距13um | 缝长300um", 
        "R3-C3: 空 (预留) | 缝长100um"
    ]
]
# ===========================================

# --- 字体设置 ---
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
except Exception:
    pass

def parse_filename(filename):
    pattern = r"^([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)"
    match = re.search(pattern, filename)
    if match:
        try:
            return float(match.group(1)), float(match.group(2))
        except ValueError:
            return None
    return None

def load_image_for_plot(path, zoom):
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            image_data = np.array(img)
        return OffsetImage(image_data, zoom=zoom)
    except Exception:
        return None

def get_sample_description(x, y):
    tolerance = 1.0 
    col_idx = int(round((x - ANCHOR_X) / PITCH_X))
    row_idx = int(round((y - ANCHOR_Y) / PITCH_Y))
    
    if 0 <= row_idx < 3 and 0 <= col_idx < 3:
        theoretical_x = ANCHOR_X + col_idx * PITCH_X
        theoretical_y = ANCHOR_Y + row_idx * PITCH_Y
        if abs(x - theoretical_x) < tolerance and abs(y - theoretical_y) < tolerance:
            return row_idx, col_idx, SAMPLE_INFO[row_idx][col_idx]
    return None, None, "非标准点位"

def create_interactive_plot(fig_id, x_data, y_data, paths, names, title):
    if not x_data: return

    fig = plt.figure(num=fig_id, figsize=(11, 8))
    ax = fig.add_subplot(111)
    
    # 绘制实验数据点
    sc = ax.scatter(x_data, y_data, c='royalblue', alpha=0.8, edgecolors='w', s=90, zorder=5)
    
    # --- 绘制理论网格 ---
    for r in range(3):
        for c in range(3):
            cx = ANCHOR_X + c * PITCH_X
            cy = ANCHOR_Y + r * PITCH_Y 
            ax.plot(cx, cy, 'r+', markersize=20, markeredgewidth=1.5, alpha=0.4)
            ax.text(cx, cy, f"R{r+1}C{c+1}", color='red', fontsize=8, alpha=0.5, ha='left', va='bottom')

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("X Axis (mm)", fontsize=12)
    ax.set_ylabel("Y Axis (mm)", fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.3)

    # 坐标轴设置
    ax.invert_yaxis() 
    
    # --- 鼠标悬停逻辑 ---
    dummy_img = np.zeros((10, 10, 3), dtype=np.uint8)
    imagebox = OffsetImage(dummy_img, zoom=IMAGE_ZOOM)
    imagebox.image.axes = ax
    
    # 初始位置（会被动态覆盖）
    ab = AnnotationBbox(imagebox, (0,0), xybox=(40,40), xycoords='data',
                        boxcoords="offset points", pad=0.4,
                        arrowprops=dict(arrowstyle="->", connectionstyle="angle,angleA=0,angleB=90,rad=3"))
    ax.add_artist(ab)
    ab.set_visible(False)

    def hover(event):
        if event.inaxes != ax: return
        cont, ind = sc.contains(event)
        if cont:
            idx = ind["ind"][0]
            pos_x, pos_y = x_data[idx], y_data[idx]
            
            # --- 【关键修改】智能避让逻辑 ---
            # 因为Y轴反转了，73(小)在上面，76(大)在下面
            # 我们设定一个阈值，比如 75.0
            if pos_y < 75.0:
                # 如果是上面的点 (第一行) -> 弹窗向下移动 (y偏移为负)
                # xybox=(水平偏移, 垂直偏移)
                ab.xybox = (50, -120)  # 往右50，往下120
            else:
                # 如果是下面的点 -> 弹窗向上移动 (正常情况)
                ab.xybox = (50, 50)    # 往右50，往上50

            # -------------------------------

            # 1. 显示图片
            ab.xy = (pos_x, pos_y)
            new_img_box = load_image_for_plot(paths[idx], IMAGE_ZOOM)
            if new_img_box:
                ab.offsetbox = new_img_box
                ab.set_visible(True)
            
            # 2. 智能识别信息
            r_idx, c_idx, description = get_sample_description(pos_x, pos_y)
            file_name = names[idx]
            
            if r_idx is not None:
                title_color = 'darkblue'
                header = f"【第{r_idx+1}行, 第{c_idx+1}列】"
            else:
                title_color = 'gray'
                header = "【离群点】"
                
            ax.set_title(f"{header} {description}\n文件: {file_name}", fontsize=13, color=title_color, weight='bold')
            fig.canvas.draw_idle()
        else:
            if ab.get_visible():
                ab.set_visible(False)
                ax.set_title(title, fontsize=14, color='black')
                fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", hover)

# --- 主程序 ---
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

focus_x, focus_y, focus_names, focus_paths = [], [], [], []
for i in range(len(all_x)):
    y_val = all_y[i]
    x_val = all_x[i]
    if (72.5 <= y_val <= 77.5): 
        focus_x.append(x_val)
        focus_y.append(y_val)
        focus_names.append(all_names[i])
        focus_paths.append(all_paths[i])

create_interactive_plot(
    fig_id="Final_Map_AutoLayout",
    x_data=focus_x, 
    y_data=focus_y, 
    paths=focus_paths, 
    names=focus_names, 
    title=f"样品布局智能映射 (智能避让版)"
)

plt.show()