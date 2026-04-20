import os
import re
import base64
from io import BytesIO
from PIL import Image
import numpy as np

from bokeh.plotting import figure, output_file, save
from bokeh.models import ColumnDataSource, HoverTool, Label

# ================= 配置区域 =================
FOLDER_PATH = r"E:\11月实验\11月14日记录"
OUTPUT_FILENAME = "11月14日实验_对照组检查(修正版).html"  # 改个名，方便区分
IMAGE_THUMBNAIL_SIZE = (200, 200) 
EXTENSIONS = ('.tif', '.tiff', '.jpg', '.png', '.bmp')

# --- 物理参数 ---
ANCHOR_X = 12.35 
ANCHOR_Y = 73.6  
PITCH_X = 2.5
PITCH_Y = 2.5

# --- 【关键修正】样品信息矩阵 ---
# 根据你的反馈：R1C1=空, R1C2=漏光, R1C3=空
SAMPLE_INFO = [
    [ # Row 1 (Top, Y≈73.6)
        "R1-C1: 空 (Empty) | 对照", 
        "R1-C2: 漏光 (Leakage) | 缺陷", 
        "R1-C3: 空 (Empty) | 对照"
    ],
    [ # Row 2 (Mid, Y≈76.1) - 既然没测双缝，这些点可能是背景
        "R2-C1: 空/背景 (未测双缝)", 
        "R2-C2: 空/背景 (未测双缝)", 
        "R2-C3: 空/背景 (未测双缝)"
    ],
    [ # Row 3 (Bot, Y≈78.6)
        "R3-C1: 空/背景 (未测双缝)", 
        "R3-C2: 空/背景 (未测双缝)", 
        "R3-C3: 空/背景 (未测双缝)"
    ]
]
# ===========================================

def parse_filename(filename):
    pattern = r"^([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)"
    match = re.search(pattern, filename)
    if match:
        try:
            return float(match.group(1)), float(match.group(2))
        except ValueError:
            return None
    return None

def image_to_base64(path):
    """图片转Base64字符串，嵌入HTML"""
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail(IMAGE_THUMBNAIL_SIZE)
            buffer = BytesIO()
            img.save(buffer, format="PNG")
            img_str = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/png;base64,{img_str}"
    except Exception as e:
        print(f"Error: {e}")
        return ""

def get_sample_info(x, y):
    col_idx = int(round((x - ANCHOR_X) / PITCH_X))
    row_idx = int(round((y - ANCHOR_Y) / PITCH_Y))
    
    if 0 <= row_idx < 3 and 0 <= col_idx < 3:
         return SAMPLE_INFO[row_idx][col_idx]
    return "非标准位置"

# --- 主逻辑 ---
print("正在生成修正后的汇报网页...")

data = {
    'x': [], 'y': [], 'desc': [], 'img': [], 'name': [], 'color': []
}

files = [f for f in os.listdir(FOLDER_PATH) if f.lower().endswith(EXTENSIONS)]

for fname in files:
    coords = parse_filename(fname)
    if coords:
        y, x = coords
        # 依然只筛选重点区域
        if 72.5 <= y <= 77.5:
            full_path = os.path.join(FOLDER_PATH, fname)
            
            data['x'].append(x)
            data['y'].append(y)
            data['name'].append(fname)
            
            # 获取描述
            desc = get_sample_info(x, y)
            data['desc'].append(desc)
            data['img'].append(image_to_base64(full_path))
            
            # 颜色标记：如果有 "漏光" 字样，标为红色，"空" 标为绿色，其他蓝色
            if "漏光" in desc:
                data['color'].append('firebrick') # 红色警告
            elif "空" in desc:
                data['color'].append('mediumseagreen') # 绿色正常
            else:
                data['color'].append('navy')

source = ColumnDataSource(data=data)

# --- Bokeh 绘图 ---
p = figure(width=900, height=650, 
           title="11月14日实验 - 漏光/空窗检查结果",
           tools="pan,wheel_zoom,reset",
           x_axis_label="X Axis (mm)", y_axis_label="Y Axis (mm)")

p.y_range.flipped = True

# 绘制散点
p.circle('x', 'y', size=18, source=source, 
         color='color', alpha=0.8, line_color='white', line_width=2)

# --- 绘制辅助网格 ---
for r in range(3):
    for c in range(3):
        cx = ANCHOR_X + c * PITCH_X
        cy = ANCHOR_Y + r * PITCH_Y
        # 画十字
        p.cross(x=cx, y=cy, size=25, color="gray", alpha=0.3, line_width=2)
        # 标签
        info_txt = SAMPLE_INFO[r][c].split(":")[0] # 只要冒号前面的简短代号
        my_label = Label(x=cx, y=cy, text=info_txt, 
                         text_color="gray", text_alpha=0.6, 
                         text_font_size="9pt", x_offset=5, y_offset=5)
        p.add_layout(my_label)

# --- 悬停提示框 ---
hover = HoverTool(tooltips="""
    <div style="width: 220px; background-color: #f9f9f9; padding: 12px; border: 1px solid #ddd; border-radius: 6px; font-family: sans-serif;">
        <div style="margin-bottom: 8px; border-bottom: 1px solid #eee; padding-bottom: 5px;">
            <span style="font-size: 14px; font-weight: bold; color: #333;">@desc</span>
        </div>
        <div>
            <img src="@img" style="display: block; margin: 0 auto 10px auto; border: 1px solid #ccc; max-width: 100%;" width="180">
        </div>
        <div style="font-size: 11px; color: #777;">
            <b>文件:</b> @name <br>
            <b>坐标:</b> (@x{0.00}, @y{0.00})
        </div>
    </div>
""")

p.add_tools(hover)

output_path = os.path.join(FOLDER_PATH, OUTPUT_FILENAME)
output_file(output_path)
save(p)

print(f"完成！请查看生成的文件: {OUTPUT_FILENAME}")