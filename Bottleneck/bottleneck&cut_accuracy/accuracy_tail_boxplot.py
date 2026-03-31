import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# 定义切割方法顺序（仅用于参考）
methods = ['split_2_height', 'split_2_weight', 'split_3_height',
           'split_3_weight', 'split_4_height', 'split_4_weight', 'split_4_grid']

# 准确率数据
scheme_accs = {
    '7-8':  [0.7520, 0.7540, 0.7480, 0.7480, 0.7520, 0.7520, 0.7520],
    '7-9':  [0.7520, 0.7540, 0.7460, 0.7460, 0.7460, 0.7460, 0.7520],
    '7-10': [0.7500, 0.7560, 0.7460, 0.7520, 0.7420, 0.7500, 0.7540],
    '7-11': [0.7500, 0.7560, 0.7480, 0.7520, 0.7420, 0.7500, 0.7540],
    '7-12': [0.7520, 0.7560, 0.7480, 0.7500, 0.7500, 0.7440, 0.7480],
    '7-13': [0.7440, 0.7540, 0.7520, 0.7500, 0.7520, 0.7400, 0.7500],
    '7-14': [0.7420, 0.7540, 0.7460, 0.7520, 0.7500, 0.7460, 0.7500],
    '7-15': [0.7440, 0.7540, 0.7540, 0.7380, 0.7480, 0.7340, 0.7540],
    '7-16': [0.7500, 0.7480, 0.7480, 0.7360, 0.7360, 0.7380, 0.7500],
    '7-17': [0.7480, 0.7440, 0.7520, 0.7380, 0.7380, 0.7380, 0.7420],
    '51-52': [0.7520, 0.7480, 0.7620, 0.7620, 0.7500, 0.7540, 0.7540],
    '50-52': [0.7520, 0.7520, 0.7520, 0.7600, 0.7480, 0.7580, 0.7560],
    '49-52': [0.7520, 0.7520, 0.7460, 0.7620, 0.7420, 0.7560, 0.7540],
    '48-52': [0.7580, 0.7520, 0.7500, 0.7500, 0.7400, 0.7480, 0.7500],
    '47-52': [0.7580, 0.7560, 0.7560, 0.7520, 0.7440, 0.7440, 0.7540],
    '46-52': [0.7600, 0.7500, 0.7460, 0.7520, 0.7400, 0.7480, 0.7540],
    '45-52': [0.7580, 0.7520, 0.7480, 0.7620, 0.7340, 0.7540, 0.7460],
    '44-52': [0.7640, 0.7500, 0.7500, 0.7640, 0.7300, 0.7520, 0.7500],
    '43-52': [0.7580, 0.7480, 0.7500, 0.7540, 0.7280, 0.7400, 0.7500],
}

# 设置全局字体大小为20
plt.rcParams.update({'font.size': 26})

def plot_scheme_boxplot(scheme_accs):
    # 手动指定顺序：前部7-8到7-17，后部51-52到43-52
    front_schemes = [f'7-{i}' for i in range(8, 18)]
    rear_schemes = [f'{i}-52' for i in range(51, 42, -1)]
    schemes = front_schemes + rear_schemes
    split_idx = len(front_schemes)

    # 提取每个方案对应的7个准确率
    data = [scheme_accs[name] for name in schemes]
    positions = np.arange(len(schemes))

    # 创建图形
    fig, ax = plt.subplots(figsize=(20, 8))

    # 绘制箱线图（填充颜色，加粗线条）
    box = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                     boxprops=dict(linewidth=2, color='#333333'),
                     whiskerprops=dict(linewidth=2, color='#333333'),
                     capprops=dict(linewidth=2, color='#333333'),
                     medianprops=dict(linewidth=2, color='#d62728'),  # 中位数线红色加粗
                     flierprops=dict(marker='o', markerfacecolor='#1f77b4', markersize=8,
                                     markeredgecolor='gray', markeredgewidth=1))

    # 为每个箱子设置填充颜色（前部蓝色系，后部橙色系）
    for i, patch in enumerate(box['boxes']):
        if i < split_idx:
            patch.set_facecolor('#a6cee3')  # 浅蓝
            patch.set_alpha(0.7)
        else:
            patch.set_facecolor('#fdbf6f')  # 浅橙
            patch.set_alpha(0.7)

    # 添加前后分隔线（垂直虚线）
    ax.axvline(x=split_idx - 0.5, linestyle='--', color='gray', linewidth=2, alpha=0.7)

    # 创建两个图例元素列表
    legend_elements_front_rear = [
        Patch(facecolor='#a6cee3', alpha=0.7, label='Front blocks (7-8 to 7-17)'),
        Patch(facecolor='#fdbf6f', alpha=0.7, label='Rear blocks (51-52 to 43-52)')
    ]

    legend_elements_median_outliers = [
        Line2D([0], [0], color='#d62728', linewidth=2, label='Median'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1f77b4',
               markersize=8, markeredgecolor='gray', label='Outliers')
    ]

    # 第一个图例：Front/Rear 放在左上角
    first_legend = ax.legend(handles=legend_elements_front_rear, loc='upper left',
                             fontsize=26, frameon=True, fancybox=True, shadow=True,
                             facecolor='#f0f0f0')

    # 第二个图例：Median/Outliers 放在左下角，微调垂直偏移避免与x轴标签重叠
    second_legend = ax.legend(handles=legend_elements_median_outliers, loc='lower left',
                              bbox_to_anchor=(0, 0.02), fontsize=26, frameon=True,
                              fancybox=True, shadow=True, facecolor='#f0f0f0')

    # 将第二个图例添加到图像中（避免覆盖第一个）
    ax.add_artist(first_legend)

    ax.add_artist(second_legend)

    # 设置x轴刻度
    ax.set_xticks(positions)
    ax.set_xticklabels(schemes, rotation=45, ha='right')

    ax.set_xlabel('Scheme (block range)')
    ax.set_ylabel('Accuracy')

    # 网格线
    ax.grid(True, linestyle='--', alpha=0.5, axis='y')

    # 隐藏上、右 spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig('scheme_boxplot.pdf')
    plt.show()

if __name__ == '__main__':
    plot_scheme_boxplot(scheme_accs)