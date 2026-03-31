import matplotlib.pyplot as plt
import numpy as np


def plot_model_comparison_dual(data, left_models, right_models, method_names=None):
    """
    绘制四个模型六种方案的延迟、吞吐量、能耗对比图（双 y 轴，无数值标签）。

    参数:
        data: dict, 格式为 {'模型名': [(d1,t1,e1), (d2,t2,e2), ...]}
              每个模型对应6个方案的(delay, throughput, energy)元组
        left_models: list, 使用左 y 轴的模型名称列表
        right_models: list, 使用右 y 轴的模型名称列表
        method_names: list, 六种方案的名称，默认为原代码中的列表
    """
    if method_names is None:
        method_names = ['Best_D', 'Best_T', 'Best_E',
                        'Latency-optimation', 'MOPAR', 'EDP-AMP']

    # 提取模型名称（按 data 的顺序，但确保 left+right 覆盖全部）
    all_models = list(data.keys())
    if set(left_models + right_models) != set(all_models):
        raise ValueError("left_models + right_models 必须覆盖所有模型")
    left_indices = [all_models.index(m) for m in left_models if m in all_models]
    right_indices = [all_models.index(m) for m in right_models if m in all_models]

    n_models = len(all_models)
    n_methods = len(method_names)

    # 提取各指标的矩阵
    delays, throughputs, energies = [], [], []
    for model_data in data.values():
        model_delays = [d for d, t, e in model_data]
        model_throughputs = [t for d, t, e in model_data]
        model_energies = [e  for d, t, e in model_data]
        delays.append(model_delays)
        throughputs.append(model_throughputs)
        energies.append(model_energies)

    delays = np.array(delays)  # shape (n_models, n_methods)
    throughputs = np.array(throughputs)
    energies = np.array(energies)

    # 绘图设置
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c',
              '#d62728', '#9467bd', '#8c564b']
    hatches = ['//', '\\\\', 'o', '.', '*', 'xx']
    plt.rcParams.update({'font.size': 24})

    def draw_metric(values, ylabel, filename):
        fig, ax1 = plt.subplots(figsize=(14, 7))
        ax2 = ax1.twinx()

        x = np.arange(n_models)
        width = 0.12
        offsets = np.linspace(-2.5 * width, 2.5 * width, n_methods)

        legend_handles = []

        for i in range(n_methods):
            bar_positions = x + offsets[i]
            # 左轴绘制 left_indices 对应的模型
            bars_left = []
            for idx in left_indices:
                bar = ax1.bar(bar_positions[idx], values[idx, i], width,
                              color=colors[i], edgecolor='black',
                              linewidth=1.5, hatch=hatches[i])[0]
                bars_left.append(bar)
            # 右轴绘制 right_indices 对应的模型
            bars_right = []
            for idx in right_indices:
                bar = ax2.bar(bar_positions[idx], values[idx, i], width,
                              color=colors[i], edgecolor='black',
                              linewidth=1.5, hatch=hatches[i])[0]
                bars_right.append(bar)
            # 记录图例句柄（取左轴第一个柱，若左轴无则取右轴第一个）
            if bars_left:
                legend_handles.append(bars_left[0])
            else:
                legend_handles.append(bars_right[0])

        # 设置轴标签和刻度
        ax1.set_xlabel('Model', fontsize=24)
        ax1.set_ylabel(f'{ylabel}{", ".join(left_models)})', fontsize=24, color='blue')
        ax2.set_ylabel(f'{ylabel}{", ".join(right_models)})', fontsize=24, color='red')
        ax1.set_xticks(x)
        ax1.set_xticklabels(all_models, fontsize=24)
        ax1.tick_params(axis='y', labelcolor='blue')
        ax2.tick_params(axis='y', labelcolor='red')
        ax1.grid(True, alpha=0.3, linestyle='--')

        # 添加图例
        fig.legend(legend_handles, method_names, loc='upper left',
                   bbox_to_anchor=(0.15, 0.9), fontsize=24, ncol=2)

        plt.tight_layout()
        plt.savefig(filename)
        plt.show()


    # 分别绘制三张图
    draw_metric(delays, 'Delay (seconds)', 'delay.pdf')
    draw_metric(throughputs, 'Throughput', 'throughput.pdf')
    draw_metric(energies, 'Energy', 'energy.pdf')
# 构造数据字典
data = {
    'MobileNet': [
        (0.0005586472672228496, 0.00022315657072175983, 4.600621141159348),
        (0.0005765163102518576,   0.00017358103231578724, 4.4415104760818425),
        (0.0005765163102518576,  0.00017358103231578724, 4.4415104760818425),
        (0.0005609866615591832,  0.0003801950706175575, 3.197196357406764),
        (0.0008360159549052417,  0.00023396754930936727, 5.487121353957617),
        (0.0017836507546910994,   0.0005352106666666667,  4.39581853750477)
    ],
    'EfficientNet': [
        (0.0009267374028328639, 0.00033960826396550004, 8.02208278277511),
        (0.0009267374028328639, 0.00033960826396550004, 8.02208278277511),
        (0.0009267374028328639, 0.00033960826396550004, 8.02208278277511),
        (0.0011425543230178927, 0.000578410276292525, 7.448060828162107),
        (0.0016271138707416241, 0.00024251233488147656, 11.050851731489267),
        (0.003115280259042089, 0.001211264, 7.874219086589152)
    ],
    'Resnet': [
        (0.02586933319802624, 0.01711128474958993, 229.9016761632133),
        (0.027754264237480567, 0.00965112801482649, 223.86259597744606),
        (0.026762260189105547, 0.012095569552238807, 215.49077496844944),
        (0.026753270820914714, 0.023661725582088917, 221.01224717380197),
        (0.033044028476177385, 0.017440069394797947, 232.0804653827856),
        (0.044343778550246155,  0.008390421677353386, 230.36120282001283)
    ],
    'Vgg': [
        (0.04417511069717741, 0.031747122629572036, 378.924705349045),
        (0.05214567796137427,  0.017258999402985076, 376.3737471466689),
        (0.05414837366426941, 0.017258999402985076, 373.02646411652324),
        (0.04203156620795858, 0.041575171113904096, 375.9370197939178),
        (0.07148418258769161, 0.015763011175255096, 424.40187009585844),
        (0.07806961647351009, 0.013793777133970985, 393.9294475608273)
    ]

}

left_models = ['MobileNet', 'EfficientNet']
right_models = ['Resnet', 'Vgg']
plot_model_comparison_dual(data, left_models, right_models)