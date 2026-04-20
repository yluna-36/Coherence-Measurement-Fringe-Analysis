import tkinter as tk
from tkinter import filedialog, Scale, Label, messagebox
import numpy as np
import sif_parser
import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os

# ==============================================================================
# 🛠️ 核心工具函数 (保持不变)
# ==============================================================================
def normalize_to_8bit(data):
    """将16bit数据拉伸到8bit用于预览"""
    data = data.astype(np.float32)
    p_min, p_max = np.min(data), np.max(data)
    if p_max == p_min: return np.zeros(data.shape, dtype=np.uint8)
    norm = (data - p_min) / (p_max - p_min) * 255.0
    return norm.astype(np.uint8)

def rotate_image(image, angle):
    """旋转图像的核心函数"""
    if abs(angle) < 0.001: return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    # 获取旋转矩阵
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    # 执行旋转 (使用线性插值以保持平滑，边界填充黑色)
    # 注意：必须对原始16位数据进行旋转，以保证精度
    rotated = cv2.warpAffine(image, M, (w, h), 
                             flags=cv2.INTER_LINEAR, 
                             borderMode=cv2.BORDER_CONSTANT, 
                             borderValue=0)
    return rotated

# ==============================================================================
# 🖥️ GUI 应用程序类
# ==============================================================================
class SifRotationTester:
    def __init__(self, root):
        self.root = root
        self.root.title("SIF 动态旋转调试器")
        self.root.geometry("1000x800")

        # 用于存储原始的16位数据
        self.raw_data = None 

        # --- 顶部控制区域 ---
        control_frame = tk.Frame(root, bg='#E0E0E0', pady=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        # 加载按钮
        btn_load = tk.Button(control_frame, text="📂 加载单个 SIF 文件", command=self.load_sif, 
                             font=("Arial", 12, 'bold'), bg='white', padx=10)
        btn_load.pack(side=tk.LEFT, padx=20)

        # 显示当前角度的标签
        self.angle_label = Label(control_frame, text="当前角度: 0.0°", font=("Arial", 14, 'bold'), 
                                 bg='#E0E0E0', width=18, fg='blue')
        self.angle_label.pack(side=tk.LEFT, padx=20)

        # --- 滑动条区域 ---
        slider_frame = tk.Frame(root, pady=5)
        slider_frame.pack(side=tk.TOP, fill=tk.X, padx=20)
        
        # 滑动条：范围 -10 到 +10 度，精度 0.1 度
        self.slider = Scale(slider_frame, from_=-10.0, to=10.0, orient=tk.HORIZONTAL, 
                            resolution=0.1, length=800, command=self.on_slider_change,
                            font=("Arial", 10), label="拖动调整旋转角度 (±10°)")
        self.slider.set(0.0)
        self.slider.pack(side=tk.TOP, fill=tk.X)
        
        # 提示标签
        help_label = Label(slider_frame, text="← 负值 (顺时针) | 正值 (逆时针) →", font=("Arial", 10), fg="gray")
        help_label.pack(side=tk.TOP)

        # --- 图像显示区域 (Matplotlib Canvas) ---
        plot_frame = tk.Frame(root, bg='black') # 设置个黑色背景框
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=20, pady=20)

        self.fig, self.ax = plt.subplots()
        self.fig.patch.set_facecolor('#303030') # 设置 matplotlib 画布背景色为深灰
        self.ax.set_facecolor('black') # 设置坐标轴背景为黑
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # 初始化显示
        self.initial_setup()

    def initial_setup(self):
        """初始状态的提示画面"""
        self.ax.clear()
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.text(0.5, 0.5, "请点击左上角加载一个 SIF 文件\n开始动态调试", 
                     ha='center', va='center', color='white', fontsize=16)
        self.canvas.draw()

    def load_sif(self):
        """加载文件的回调函数"""
        file_path = filedialog.askopenfilename(
            title="选择一个 SIF 文件进行调试",
            filetypes=[("Andor SIF", "*.sif"), ("All Files", "*.*")]
        )
        if not file_path:
            return

        try:
            # 1. 读取数据
            data, _ = sif_parser.np_open(file_path)
            # 处理可能的维度问题 (例如 [1, H, W] -> [H, W])
            if data.ndim == 3 and data.shape[0] == 1:
                data = np.squeeze(data, axis=0)
            
            # 2. 确保数据是 uint16 类型并保存为原始数据
            self.raw_data = np.clip(data, 0, 65535).astype(np.uint16)
            
            # 3. 重置状态
            self.slider.set(0.0) # 滑块归零
            self.update_display(0.0) # 显示原始图像
            self.root.title(f"SIF 动态旋转调试器 - 当前文件: {os.path.basename(file_path)}")
            
        except Exception as e:
            messagebox.showerror("错误", f"加载 SIF 文件失败:\n{e}")

    def on_slider_change(self, val):
        """滑动条移动时的回调函数"""
        angle = float(val)
        # 更新数字显示
        self.angle_label.config(text=f"当前角度: {angle:.1f}°")
        
        # 只有当数据加载后才更新图像
        if self.raw_data is not None:
            # 使用 after 方法稍微延迟更新，避免滑动过快时卡顿
            # 取消注释下面两行可以使用防抖动功能，但在大多数电脑上直接更新也没问题
            # if hasattr(self, '_after_id'): self.root.after_cancel(self._after_id)
            # self._after_id = self.root.after(10, lambda: self.update_display(angle))
            self.update_display(angle)

    def update_display(self, angle):
        """核心：根据角度旋转并更新显示"""
        # 1. 重要：每次都从【原始数据】开始旋转，避免误差累积
        rotated_16bit = rotate_image(self.raw_data, angle)
        
        # 2. 将旋转后的16位数据转为8位用于显示
        display_img = normalize_to_8bit(rotated_16bit)
        
        # 3. 绘图
        self.ax.clear()
        self.ax.imshow(display_img, cmap='gray', aspect='auto')
        
        # 4. 添加辅助基准线 (红色虚线十字)
        h, w = display_img.shape
        cx, cy = w // 2, h // 2
        self.ax.axhline(cy, color='red', linestyle='--', alpha=0.6, linewidth=1)
        self.ax.axvline(cx, color='red', linestyle='--', alpha=0.6, linewidth=1)
        
        # 清除坐标刻度
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        
        self.canvas.draw()

# ==============================================================================
# 主程序
# ==============================================================================
if __name__ == "__main__":
    # 创建主窗口
    root = tk.Tk()
    # 设置窗口图标 (可选)
    # root.iconbitmap('icon.ico') 
    
    # 启动应用
    app = SifRotationTester(root)
    
    # 进入主循环
    root.mainloop()