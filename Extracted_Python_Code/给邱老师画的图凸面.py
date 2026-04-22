import math

# ================= 核心光学参数 =================
a = 0.0057453552
b = 0.0057180543
c = 177.87675

def calculate_z(x, y):
    """根据输入的 X 和 Y 坐标，计算椭球面下陷深度 Z"""
    u2 = (a * x)**2 + (b * y)**2
    
    # 数学域检查：如果 u^2 >= 1，说明该坐标超出了椭球面的物理边界
    if u2 >= 1.0:
        return "超出面型边界 (u^2 >= 1)"
        
    z = (c * u2) / (1 + math.sqrt(1 - u2))
    return z

print("========================================")
print("  EUV 双锥面 Z 坐标极速计算器已启动")
print("  (随时输入 'q' 退出程序)")
print("========================================")

while True:
    try:
        x_str = input("\n👉 请输入 X 坐标 (mm): ")
        if x_str.lower() == 'q':
            print("程序已退出。")
            break
            
        y_str = input("👉 请输入 Y 坐标 (mm): ")
        if y_str.lower() == 'q':
            print("程序已退出。")
            break
            
        x_val = float(x_str)
        y_val = float(y_str)
        
        z_val = calculate_z(x_val, y_val)
        
        if isinstance(z_val, str):
            print(f"❌ 结果: {z_val}")
        else:
            print(f"✅ 计算结果: 当 X={x_val}, Y={y_val} 时，Z = {z_val:.4f} mm")
            
    except ValueError:
        print("⚠️ 输入错误：请输入有效的数字！")0