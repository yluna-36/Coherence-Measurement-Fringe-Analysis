import cadquery as cq

# 1. 建立长方体基底 (宽70, 高60, 厚50)
base_block = cq.Workplane("XY").box(70, 60, 50)

# 2. 定义双锥面数学方程 z = f(x,y)
def biconic_surface(x, y):
    a = 5.7453552e-3
    
    b = 5.7180543e-3
    c = 1.7787675e-2 # 以图纸实际数量级为准
    u2 = (a*x)**2 + (b*y)**2
    z = (c * u2) / (1 + (1 - u2)**0.5)
    return z

# 3. 利用 cadquery 的曲面生成和布尔切除功能 (伪代码逻辑)
# mirror = base_block.cut(biconic_surface)
# mirror = mirror.chamfer(2.0) # 添加 2x45° 倒角

# 为解决 IDE 报错，临时定义 mirror 变量（如果在实际运行中请替换为真实切除逻辑）
mirror = base_block

# 4. 一键导出 STEP
cq.exporters.export(mirror, "Biconic_Mirror.step")
