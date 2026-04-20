import os
import numpy as np
import sif_parser
import tifffile
import tkinter as tk
from tkinter import filedialog

# =========================================================
# SIF 转 TIF 最终版 (支持多选 + 强制16bit + 安全防溢出)
# =========================================================

def select_files():
    """弹出窗口选择多个文件"""
    # 创建一个隐藏的主窗口
    root = tk.Tk()
    root.withdraw() 
    
    print("⏳ 请在弹出的窗口中选择文件 (支持按住 Ctrl 多选)...")
    
    # 弹出文件选择框
    file_paths = filedialog.askopenfilenames(
        title="请选择要转换的 SIF 文件",
        filetypes=[("Andor SIF", "*.sif"), ("All Files", "*.*")]
    )
    
    root.destroy()
    return file_paths

def batch_convert_16bit():
    # 1. 选择文件
    files = select_files()

    if not files:
        print("⚠️ 未选择任何文件，程序结束。")
        return

    print(f"🚀 选中了 {len(files)} 个文件，开始转换为 16-bit TIF...\n")
    
    success_count = 0
    
    for file_path in files:
        try:
            # 准备文件路径
            input_dir = os.path.dirname(file_path)
            filename = os.path.basename(file_path)
            name_no_ext = os.path.splitext(filename)[0]
            
            # 创建输出文件夹 converted_tif
            output_dir = os.path.join(input_dir, "converted_tif")
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            output_path = os.path.join(output_dir, name_no_ext + ".tif")

            # 2. 读取数据
            # sif_parser 读出来的数据可能是 float32 或者是 int
            data, info = sif_parser.np_open(file_path)
            
            # 如果是多帧堆叠 (Frames, H, W) 且只有1帧，降维成 (H, W)
            if data.ndim == 3 and data.shape[0] == 1:
                data = np.squeeze(data, axis=0)

            # 3. 【核心步骤】转换为 16-bit
            # 先做安全限制：把 <0 的变成0，把 >65535 的变成 65535
            # 这一步非常重要，否则负数强转 uint16 会变成巨大的亮噪点
            data = np.clip(data, 0, 65535)
            
            # 强制转换为 uint16 (0-65535)
            data_16bit = data.astype(np.uint16)

            # 4. 保存
            tifffile.imwrite(output_path, data_16bit)
            
            print(f"✅ [成功] {filename}")
            success_count += 1
            
        except Exception as e:
            print(f"❌ [失败] {filename}: {e}")

    print(f"\n🎉 处理完毕！成功: {success_count} / 总数: {len(files)}")
    print(f"📁 TIF 文件保存在原目录下的 'converted_tif' 文件夹中。")
    print("------------------------------------------------------")
    print("💡 提示：如果在终端看到红色的 'SharedMemory' 报错，请直接忽略，")
    print("   那是 Windows 的一个小 Bug，不影响您的 TIF 文件生成。")

if __name__ == "__main__":
    batch_convert_16bit()