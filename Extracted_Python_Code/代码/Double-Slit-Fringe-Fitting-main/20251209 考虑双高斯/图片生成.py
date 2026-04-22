import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# ==========================================
# 设置中文字体 (Windows通常用SimHei, Mac用Arial Unicode MS)
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

def create_slide_future_plan_v2():
    # 1. 创建画布
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    # 2. 定义配色
    title_color = '#1f3b86'
    exp_color = '#2980b9'  # 实验蓝
    paper_color = '#8e44ad' # 论文紫
    text_color = '#333333'
    box_bg = '#f8f9fa'

    # ==========================
    # 顶部标题
    # ==========================
    plt.text(0.5, 0.93, "2026 年度计划：实验精细化与学位论文", 
             ha='center', va='center', fontsize=32, fontweight='bold', color=title_color)
    # 去掉了英文副标题
    ax.plot([0.1, 0.9], [0.86, 0.86], color='#dddddd', linewidth=2)

    # ==========================
    # 左栏：实验计划 (梯度细化)
    # ==========================
    plt.text(0.27, 0.78, "实验补充：双缝梯度细化", 
             ha='center', va='center', fontsize=22, fontweight='bold', color=exp_color)
    
    # 画一个大框
    rect_left = patches.FancyBboxPatch((0.05, 0.25), 0.44, 0.45, boxstyle="round,pad=0.02", ec=exp_color, fc=box_bg, lw=2)
    ax.add_patch(rect_left)

    # 1. 现状
    plt.text(0.10, 0.62, "2025 现状 (点数稀疏):", ha='left', va='center', fontsize=16, fontweight='bold', color='#7f8c8d')
    plt.text(0.10, 0.57, "d = 5, 10, 15 μm (仅3个数据点)", ha='left', va='center', fontsize=14, color='#7f8c8d')
    
    # 绘制旧方案示意 (三个孤立点) - 灰色直线
    ax.plot([0.1, 0.45], [0.52, 0.52], color='#bdc3c7', lw=1, linestyle='--')
    old_points = [0.15, 0.275, 0.4] 
    ax.plot(old_points, [0.52]*3, 'o', color='#95a5a6', markersize=9)

    # 箭头向下
    ax.arrow(0.27, 0.48, 0, -0.04, head_width=0.015, head_length=0.02, fc=exp_color, ec=exp_color)

    # 2. 计划
    plt.text(0.10, 0.38, "2026 计划 (曲线描绘):", ha='left', va='center', fontsize=16, fontweight='bold', color=exp_color)
    plt.text(0.10, 0.33, "范围: 5 - 20 μm  |  步长: 2 μm", ha='left', va='center', fontsize=15, color=text_color, fontweight='bold')
    
    # 绘制新方案示意 (直线 + 密集点)
    # 蓝色的直线轴 (现在是平直的直线！)
    ax.plot([0.1, 0.45], [0.28, 0.28], color=exp_color, lw=2)
    
    # 生成密集点 (模拟 5, 7, ..., 19)
    new_points_x = np.linspace(0.1, 0.45, 8) 
    ax.plot(new_points_x, [0.28]*len(new_points_x), 'o', color=exp_color, markersize=8)
    
    # 加一点刻度线，让它看起来更像一个精细的标尺
    for x in new_points_x:
        ax.plot([x, x], [0.28, 0.27], color=exp_color, lw=1)
        
    # 标注首尾
    plt.text(0.1, 0.25, "5μm", fontsize=10, color=exp_color, ha='center')
    plt.text(0.45, 0.25, "19μm", fontsize=10, color=exp_color, ha='center')

    # 核心目的
    plt.text(0.27, 0.18, "目的：完整描绘相干函数曲线\n增加实验结果的科学性与说服力", 
             ha='center', va='center', fontsize=15, color=text_color, fontweight='bold', linespacing=1.6)

    # ==========================
    # 右栏：论文写作 (时间轴)
    # ==========================
    plt.text(0.73, 0.78, "学术产出：学位论文与答辩", 
             ha='center', va='center', fontsize=22, fontweight='bold', color=paper_color)

    # 画一个大框
    rect_right = patches.FancyBboxPatch((0.51, 0.25), 0.44, 0.45, boxstyle="round,pad=0.02", ec=paper_color, fc=box_bg, lw=2)
    ax.add_patch(rect_right)

    # 时间节点 (去掉了 Draft, Blind Review 等英文)
    milestones = [
        (0.62, "2026.03", "完成补充实验与数据分析"),
        (0.52, "2026.04", "完成学位论文初稿"),
        (0.42, "2026.05", "论文盲审"),
        (0.32, "2026.06", "正式答辩")
    ]

    # 绘制垂直时间线
    ax.plot([0.60, 0.60], [0.30, 0.65], color='#bdc3c7', lw=3)

    for y, date, task in milestones:
        # 节点圆圈
        circle = patches.Circle((0.60, y), 0.012, fc='white', ec=paper_color, lw=3)
        ax.add_patch(circle)
        # 日期
        plt.text(0.63, y, f"{date}", ha='left', va='center', fontsize=16, fontweight='bold', color=paper_color)
        # 任务
        plt.text(0.78, y, f"{task}", ha='left', va='center', fontsize=16, color=text_color)

    # ==========================
    # 底部：Slogan
    # ==========================
    plt.text(0.5, 0.10, "展望：用更丰富的数据支撑结论，确保学位论文高质量完成。", 
             ha='center', va='center', fontsize=20, fontweight='bold', color='#555555')

    # 装饰
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    
    plt.tight_layout()
    plt.show()

# 运行
create_slide_future_plan_v2()