import sif_parser as sif_reader
import tkinter as tk
from tkinter import filedialog
import pprint
import sys

# 该程序唯一的目的：像照妖镜一样翻出 SIF 文件的所有物理底细
def dump_sif_metadata():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    print("请选择一张你觉得“失败”的 SIF 图像...")
    file_path = filedialog.askopenfilename(
        title="选择 SIF 文件提取元数据",
        filetypes=[("Andor SIF Images", "*.sif"), ("All Files", "*.*")]
    )

    if not file_path:
        sys.exit()

    # 读取文件
    data, info = sif_reader.np_open(file_path)

    print("\n" + "="*60)
    print(f"📁 文件名: {file_path}")
    print("="*60)

    # 1. 查找是否有像元合并 (Binning)
    # 在 Andor SIF 中，Format 通常记录了 (left, top, right, bottom, h_bin, v_bin)
    if 'Format' in info:
        print(f"📊 图像格式 [Format]: {info['Format']}")
        # 典型的 Format 可能是 '0, 0, 2048, 2048, 1, 1'，最后两个 1 代表没合并
    
    # 2. 查找物理像素大小
    if 'PixelSize' in info:
        print(f"📏 物理像素大小 [PixelSize]: {info['PixelSize']}")
    
    # 3. 查找曝光时间
    if 'ExposureTime' in info:
        print(f"⏱️ 曝光时间 [ExposureTime]: {info['ExposureTime']} 秒")

    # 4. 打印完整的所有元数据，供深度排查
    print("\n📜 完整的元数据列表 (All Metadata):")
    print("-" * 60)
    pprint.pprint(info)
    print("-" * 60)
    print("\n请检查上面的 'Format'。如果最后两个数字不是 1，就说明光斑尺寸被缩放了。")

if __name__ == "__main__":
    dump_sif_metadata()
