import os
import shutil

def extract_py_files():
    source_dir = r"c:\Users\Administrator\OneDrive\a每日更新\相干性测量\论文\英文 论文引用\干涉条纹分析"
    dest_dir = os.path.join(source_dir, "Extracted_Python_Code")

    print(f"开始提取 Python 文件...\n源目录: {source_dir}\n目标目录: {dest_dir}")

    # 如果目标文件夹不存在，则创建
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    copied_count = 0

        # 遍历源目录
    for root, dirs, files in os.walk(source_dir):
        # 排除目标文件夹自己，或者隐藏文件夹等（这里主要是排除目标文件夹以免无限循环）
        if os.path.abspath(root).startswith(os.path.abspath(dest_dir)):
            continue
        
        # 排除 .git 等无关的隐藏文件夹，加快速度
        exclude_dirs = ['.git', '__pycache__', '.venv', 'venv', 'env', 'node_modules', '.idea', '.vscode']
        for d in exclude_dirs:
            if d in dirs:
                dirs.remove(d)

        for file in files:
            if file.endswith(".py"):
                source_file = os.path.join(root, file)
                # 计算相对路径以便在目标文件夹中保持层级结构
                rel_path = os.path.relpath(source_file, source_dir)
                dest_file = os.path.join(dest_dir, rel_path)
                
                # 在目标目录中创建对应的子文件夹
                os.makedirs(os.path.dirname(dest_file), exist_ok=True)
                
                # 复制文件 (可以保留元数据)
                shutil.copy2(source_file, dest_file)
                print(f"已提取: {rel_path}")
                copied_count += 1

    print(f"\n提取完成！共提取了 {copied_count} 个 .py 文件至目录: {dest_dir}")

if __name__ == "__main__":
    extract_py_files()
