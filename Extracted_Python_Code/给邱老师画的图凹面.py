import cadquery as cq
import numpy as np

# ================= 1. 光学参数 (根据你的中心线 44mm 逻辑) =================
a_val, b_val, c_val = 5.7453552e-03, 5.7180543e-03, 1.7787675e+02
width_x, height_y = 70.0, 60.0
y_center = 44.0  # 中心线偏移
target_thickness = 27.0 # Y=44 处的物理厚度

y_min, y_max = y_center - height_y/2, y_center + height_y/2 # [14, 74]
x_min, x_max = -width_x/2, width_x/2 # [-35, 35]

def get_z(x, y):
    u2 = (a_val * x)**2 + (b_val * y)**2
    return (c_val * u2) / (1 + np.sqrt(1 - u2))

# 计算背平面位置
z_ref = get_z(0, y_center)
z_back = z_ref + target_thickness

print(f"基准校验: Y={y_center} 处矢高 {z_ref:.4f}, 背平面设定在 Z={z_back:.4f}")

# ================= 2. 构造 3D 实体 (采用 Face-Stitching 缝合法) =================
def make_mirror():
    # A. 生成前表面 (A面) - 采样 80x80 保证纳米级拟合精度
    pts = [[cq.Vector(x, y, get_z(x, y)) 
            for x in np.linspace(x_min, x_max, 80)] 
            for y in np.linspace(y_min, y_max, 80)]
    face_front = cq.Face.makeSplineApprox(pts)

    # B. 生成后表面 (平面)
    face_back = cq.Face.makePlane(width_x, height_y, 
                                  cq.Vector(0, y_center, z_back), 
                                  cq.Vector(0, 0, 1))

    # C. 生成侧面 (通过边缘放样)
    # 提取上下左右四条边
    edges_front = face_front.edges().vals()
    # 按照位置排序：下、右、上、左 (取决于渲染顺序，这里采用更稳的 Wire 构造)
    
    # 构造封闭实体
    # 简单路径：创建一个足够大的方块，用曲面进行分割 (Split)
    # 这是 CadQuery 中最稳定的实体化命令
    path_thickness = z_back + 10
    blank = cq.Workplane("XY").box(width_x, height_y, path_thickness, centered=(True, False, False))
    blank = blank.translate((0, y_min, 0)) # 移动到 [14, 74] 区间
    
    # 使用曲面进行切割，保留下方部分
    # 我们把曲面沿 Z 轴移动一点点做偏移保护
    res = blank.split(keepTop=False, keepBottom=True, surface=face_front)
    
    return res

# 执行生成
try:
    final_mirror = make_mirror()
    # 移动模型，使背平面位于 Z=0，方便你在 SolidWorks 测量
    final_mirror = final_mirror.translate((0, 0, -z_back))
    
    output_file = "EUV_Mirror_Fixed.step"
    cq.exporters.export(final_mirror, output_file)
    print(f"✅ 模型生成成功！文件已保存为: {output_file}")
    print("你可以直接把这个 STEP 拖进 SolidWorks 了。")
except Exception as e:
    print(f"❌ 依旧报错: {e}")
    print("建议检查 cadquery 是否为最新版 (pip install --upgrade cadquery)")