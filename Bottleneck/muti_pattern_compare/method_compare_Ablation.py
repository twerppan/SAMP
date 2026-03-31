import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import json

np.random.seed(42)
# 全局字体设置 - 统一为 38 号
plt.rcParams.update({
    'font.size': 38,
    'axes.labelsize': 38,
    'axes.titlesize': 38,
    'xtick.labelsize': 38,
    'ytick.labelsize': 38,
    'legend.fontsize': 38,
    'figure.titlesize': 38
})


class PipelineSimulator:
    def __init__(self, methods_config: Dict):
        """
        Initialize simulator
        Args:
            methods_config: Method configuration dictionary
        """
        self.methods_config = methods_config
        self.results = {}
        self.arrival_results = {}

    def simulate_single_request(self, method_name: str) -> float:
        """Simulate single request response time"""
        return self.methods_config[method_name]['single_time']

    def simulate_arrival_events(self, method_name: str, events: List[Tuple[float, int]]) -> Dict:
        """
        模拟事件到达，返回包含响应时间和能耗的指标
        """
        segment_times = self.methods_config[method_name]['segment_times']
        segment_energies = self.methods_config[method_name]['segment_energies']
        num_segments = len(segment_times)

        # 生成所有请求并按到达时间排序
        requests = []
        for arrival_time, count in events:
            for i in range(count):
                requests.append({'arrival': arrival_time})
        requests.sort(key=lambda x: x['arrival'])

        num_requests = len(requests)
        if num_requests == 0:
            return {
                'total_completion_time': 0,
                'avg_response_time': 0,
                'max_response_time': 0,
                'num_requests': 0,
                'response_times': [],
                'completion_times': [],
                'total_energy': 0,
                'avg_energy_per_request': 0
            }

        # 设备时间线
        device_times = [0.0] * num_segments
        completion_times = []
        response_times = []

        for req in requests:
            arrival = req['arrival']
            for seg_idx in range(num_segments):
                if seg_idx == 0:
                    start_time = max(device_times[seg_idx], arrival)
                else:
                    start_time = max(device_times[seg_idx], device_times[seg_idx - 1])
                device_times[seg_idx] = start_time + segment_times[seg_idx]
                if seg_idx == num_segments - 1:
                    completion = device_times[seg_idx]
                    completion_times.append(completion)
                    response_times.append(completion - arrival)

        total_completion_time = max(completion_times) if completion_times else 0
        avg_response = np.mean(response_times) if response_times else 0
        max_response = np.max(response_times) if response_times else 0

        # 计算能耗
        energy_per_request = sum(segment_energies)
        total_energy = num_requests * energy_per_request
        avg_energy_per_request = energy_per_request

        return {
            'total_completion_time': total_completion_time,
            'avg_response_time': avg_response,
            'max_response_time': max_response,
            'num_requests': num_requests,
            'response_times': response_times,
            'completion_times': completion_times,
            'total_energy': total_energy,
            'avg_energy_per_request': avg_energy_per_request
        }

    def run_arrival_experiments(self, arrival_patterns: Dict[str, List[Tuple[float, int]]]):
        """Run experiments for arrival patterns"""
        print("\n" + "=" * 80)
        print("Starting event-based arrival simulation")
        print("=" * 80)

        results = {}
        for pattern_name, events in arrival_patterns.items():
            print(f"\n--- Arrival Pattern: {pattern_name} ---")
            total_requests = sum(count for _, count in events)
            print(f"Total requests: {total_requests}")
            pattern_results = {}
            for method_name in self.methods_config.keys():
                sim_result = self.simulate_arrival_events(method_name, events)
                pattern_results[method_name] = sim_result
                print(f"  {method_name}:")
                print(f"    Average response time: {sim_result['avg_response_time']:.6f}")
                print(f"    Max response time: {sim_result['max_response_time']:.6f}")
            results[pattern_name] = pattern_results

        self.arrival_results = results
        return results

    # ========== 核心：四张子图拼接绘制函数 ==========
    def plot_four_subplots_combined(self, arrival_patterns: Dict[str, List[Tuple[float, int]]]):
        """
        绘制四张子图拼接在一起：
        1. 三种方法的single_time和max_segment柱状图对比
        2. 重尾模式的请求样式图
        3. 平均响应时间的箱型图
        4. 平均响应时间的累计分布图
        """
        if not self.arrival_results:
            print("Please run run_arrival_experiments() first")
            return

        methods = list(self.methods_config.keys())
        n_methods = len(methods)

        # ========== 用户指定的颜色方案（Tensor_para 改为 #32CD32） ==========
        method_colors_dict = {
            'Without_sema': '#6A4C9C',  # 紫色
            'Tensor_para': '#32CD32',   # 亮绿色
            'SAMP': '#FF4500'           # 鲜红色
        }
        method_colors = [method_colors_dict[m] for m in methods]

        # 创建2x2的子图布局，增大画布尺寸以适应 38 号字体
        fig, axes = plt.subplots(2, 2, figsize=(30, 20))

        # 去掉总标题
        # fig.suptitle(...) 已删除

        # ========== 子图1: single_time和max_segment柱状图对比 ==========
        ax1 = axes[0, 0]

        # 准备数据
        single_times = [self.methods_config[m]['single_time'] for m in methods]
        max_segments = [self.methods_config[m]['max_segment'] for m in methods]

        x = np.arange(n_methods)
        width = 0.35

        # 使用 bar 绘制，设置 hatch 实现填充样式
        bars1 = ax1.bar(x - width/2, single_times, width, label='Single Time',
                        color=method_colors, edgecolor='black', linewidth=2.5,
                        hatch='*', alpha=0.85)
        bars2 = ax1.bar(x + width/2, max_segments, width, label='Max Segment',
                        color=method_colors, edgecolor='black', linewidth=2.5,
                        hatch='o', alpha=0.7)

        ax1.set_ylabel('Time (s)', fontsize=38)
        ax1.set_title('Inference Time Comparison', fontsize=38, pad=15,y=0.98)
        ax1.set_xticks(x)
        ax1.set_xticklabels(methods, fontsize=38, rotation=0)  # 水平标签
        ax1.legend(fontsize=38, loc='upper right', framealpha=0.9, edgecolor='black', fancybox=True)
        ax1.grid(True, axis='y', alpha=0.4, linestyle='--', linewidth=1.5)
        ax1.tick_params(axis='both', labelsize=38, width=2, length=8)
        ax1.set_axisbelow(True)

        # 设置y轴科学计数法
        ax1.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        ax1.yaxis.get_offset_text().set_fontsize(38)
        ax1.set_ylim(0, 0.05)
        # 在柱子上添加数值标签
        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
            height1 = bar1.get_height()
            ax1.annotate(f'{height1:.4f}',
                         xy=(bar1.get_x() + bar1.get_width() / 2, height1),
                         xytext=(0, 5), textcoords='offset points',
                         ha='center', va='bottom', fontsize=36,
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                   edgecolor='black', alpha=0.8))
            height2 = bar2.get_height()
            ax1.annotate(f'{height2:.4f}',
                         xy=(bar2.get_x() + bar2.get_width() / 2, height2),
                         xytext=(0, 5), textcoords='offset points',
                         ha='center', va='bottom', fontsize=36,
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                   edgecolor='black', alpha=0.8))

        # ========== 子图2: 重尾模式请求样式图（去掉颜色条） ==========
        ax2 = axes[0, 1]

        # 获取重尾模式的事件数据
        pattern_name = list(arrival_patterns.keys())[0]  # 只有一个重尾模式
        events = arrival_patterns[pattern_name]
        times = [e[0] for e in events]
        counts = [e[1] for e in events]

        # 绘制竖线（表示事件爆发）
        for t, c in zip(times, counts):
            ax2.vlines(x=t, ymin=0, ymax=c, colors='#FF6B35',
                       linewidth=2.5, alpha=0.8)

        # 散点图 - 大小表示请求数量
        scatter = ax2.scatter(times, counts, c=counts, cmap='Reds',
                              s=np.array(counts) * 15, zorder=3,
                              edgecolors='darkred', linewidths=2,
                              alpha=0.9, marker='o')

        ax2.set_xlabel('Time (s)', fontsize=38)
        ax2.set_ylabel('Number of Requests', fontsize=38)
        ax2.set_title('Heavy-tailed Arrival Pattern Visualization', fontsize=38, pad=15)
        ax2.legend(['Request Burst', 'Event Point'], fontsize=38, loc='upper right',
                   framealpha=0.9, edgecolor='black', fancybox=True)
        ax2.grid(True, alpha=0.4, linestyle='--', linewidth=1.5)
        ax2.tick_params(axis='both', labelsize=38, width=2, length=8)
        ax2.set_axisbelow(True)

        if times:
            ax2.set_xlim(min(times) - 3, max(times) + 3)
        if counts:
            ax2.set_ylim(0, max(counts) * 1.2)

        # 移除颜色条（注释掉 cbar 相关代码）

        # ========== 子图3: 平均响应时间箱型图 ==========
        ax3 = axes[1, 0]

        # 获取响应时间数据
        response_data = [self.arrival_results[pattern_name][m]['response_times']
                         for m in methods]

        bp = ax3.boxplot(response_data, labels=methods, patch_artist=True,
                         showmeans=True, meanline=True, widths=0.65)

        # 设置箱体颜色
        for i, box in enumerate(bp['boxes']):
            box.set_facecolor(method_colors[i])
            box.set_edgecolor('black')
            box.set_linewidth(2.5)
            box.set_alpha(0.85)

        # 设置中位数线
        for median in bp['medians']:
            median.set_color('black')
            median.set_linewidth(3.5)

        # 设置均值线
        for mean in bp['means']:
            mean.set_color('white')
            mean.set_linewidth(3.5)
            mean.set_linestyle('--')

        # 设置须线
        for whisker in bp['whiskers']:
            whisker.set_color('black')
            whisker.set_linewidth(2)

        # 设置帽线
        for cap in bp['caps']:
            cap.set_color('black')
            cap.set_linewidth(2)

        ax3.set_ylabel('Response Time (s)', fontsize=38)
        ax3.set_title('Response Time Boxplot', fontsize=38, pad=15)
        ax3.set_xticklabels(methods, fontsize=38, rotation=0)  # 水平标签
        ax3.grid(True, axis='y', alpha=0.4, linestyle='--', linewidth=1.5)
        ax3.tick_params(axis='both', labelsize=38, width=2, length=8)
        ax3.set_axisbelow(True)

        # 添加图例说明
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='#FF6B35', linewidth=2.5, label='Request Burst'),  # 竖线样式
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#FF6B35',
                   markersize=10, markeredgecolor='darkred', label='Event Point')  # 圆圈样式
        ]
        ax2.legend(handles=legend_elements, fontsize=38, loc='upper right',
                   framealpha=0.9, edgecolor='black', fancybox=True)

        # ========== 子图4: 累计分布图(CDF) ==========
        ax4 = axes[1, 1]

        # 线型样式
        line_styles = ['-', '--', '-.']

        for i, method in enumerate(methods):
            times = np.sort(self.arrival_results[pattern_name][method]['response_times'])
            y = np.arange(1, len(times) + 1) / len(times)
            ax4.plot(times, y, linewidth=3.5, color=method_colors[i],
                     label=method, linestyle=line_styles[i % len(line_styles)])

        ax4.set_xlabel('Response Time (s)', fontsize=38)
        ax4.set_ylabel('Cumulative Probability', fontsize=38)
        ax4.set_title('Response Time Cumulative Distribution', fontsize=38, pad=15)
        ax4.legend(fontsize=38, loc='lower right', framealpha=0.9,
                   edgecolor='black', fancybox=True)
        ax4.grid(True, alpha=0.4, linestyle='--', linewidth=1.5)
        ax4.tick_params(axis='both', labelsize=38, width=2, length=8)
        ax4.set_axisbelow(True)
        ax4.set_xlim(left=0)
        ax4.set_ylim(0, 1.02)

        # 添加辅助线
        ax4.axhline(y=0.5, color='gray', linestyle=':', linewidth=2, alpha=0.5)
        ax4.axhline(y=0.9, color='gray', linestyle=':', linewidth=2, alpha=0.5)

        # 调整子图间距
        plt.tight_layout(rect=[0, 0.015, 1, 0.975])

        # 保存和显示
        plt.savefig('four_subplots_combined_heavytailed.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('four_subplots_combined_heavytailed.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("\nFour subplots combined figure saved to 'four_subplots_combined_heavytailed.pdf'")
        return fig


# ================= 方法配置（3种方法） =================
methods_config = {
    'Without_sema': {
        'segment_times': [
            0.0028344059380176623,
            0.021286427896072542,
            0.0031786733930348263,
            0.001431218654174829,
            0.0011044567693266584,
            1.2837227961087155e-05
        ],
        'segment_energies': [
            2.839136588083671,
            186.83229966955042,
            21.30442581286489,
            4.683488445346513,
            4.4128541676353645,
            0.051544653875279955
        ],
        'single_time': 0.02984801987858761,
        'max_segment': 0.021286427896072542
    },
    'Tensor_para': {
        'segment_times': [
            0.019338737368983386,
            0.009578416636815922,
            0.01385094727159889,
            1.0294147214347468e-05
        ],
        'segment_energies': [
            27.385357510064956,
            66.27081476211555,
            124.37809529332792,
            0.04133355399725889
        ],
        'single_time': 0.04277839542461254,
        'max_segment': 0.019338737368983386
    },
    'SAMP': {
        'segment_times': [
            0.005086964032850824,
            0.010593755144278609,
            0.009918733348159824,
            0.0022080276655206386
        ],
        'segment_energies': [
            53.100998076277826,
            73.7115249926053,
            86.78844868350377,
            8.865800422478387
        ],
        'single_time': 0.027807480190809895,
        'max_segment': 0.010593755144278609
    }
}


# ================= 重尾模式生成函数 =================
def generate_heavy_tailed_bursts(duration=100, alpha=1.7, scale=1.5,
                                 idle_alpha=20, idle_scale=8):
    """
    生成重尾分布的ON/OFF流量模式
    Burst size = floor(Pareto * scale) + 1
    Idle time = Pareto * idle_scale
    """
    events = []
    t = 0.0
    while t < duration:
        burst_size = int(np.random.pareto(alpha) * scale) + 1
        idle = np.random.pareto(idle_alpha) * idle_scale
        if t < duration:
            events.append((t, burst_size))
        t += idle
    return events


# ================= 主程序 =================
if __name__ == "__main__":
    # 使用指定参数的重尾模式
    arrival_patterns = {
        'Heavy-tailed': generate_heavy_tailed_bursts(
            duration=100,
            alpha=1.7,
            scale=1.5,
            idle_alpha=20,
            idle_scale=8
        )
    }

    print(f"Number of arrival patterns: {len(arrival_patterns)}")
    print(f"Pattern names: {list(arrival_patterns.keys())}")
    print(f"Number of methods: {len(methods_config)}")
    print(f"Method names: {list(methods_config.keys())}")

    simulator = PipelineSimulator(methods_config)

    # 运行到达模式实验
    arrival_results = simulator.run_arrival_experiments(arrival_patterns)

    # 绘制四张子图拼接在一起
    simulator.plot_four_subplots_combined(arrival_patterns)

    # 打印详细结果
    print("\n" + "=" * 80)
    print("Detailed Arrival Experiment Results")
    print("=" * 80)
    for pattern_name, results in arrival_results.items():
        print(f"\nPattern: {pattern_name}")
        print("-" * 60)
        sorted_methods = sorted(results.items(), key=lambda x: x[1]['avg_response_time'])
        best_method = sorted_methods[0][0]
        best_avg = sorted_methods[0][1]['avg_response_time']
        for method, res in sorted_methods:
            improvement = ""
            if method != best_method:
                improvement = f" (slower by {((res['avg_response_time'] / best_avg) - 1) * 100:.1f}%)"
            print(f"{method}:")
            print(f"  Average response time: {res['avg_response_time']:.6f}{improvement}")
            print(f"  Max response time: {res['max_response_time']:.6f}")
            print(f"  Total requests: {res['num_requests']}")

    # 保存结果到JSON
    with open('arrival_simulation_results_heavytailed.json', 'w') as f:
        def convert_to_serializable(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            else:
                return obj

        serializable_results = convert_to_serializable(arrival_results)
        json.dump(serializable_results, f, indent=2)

    print("\nSimulation results saved to 'arrival_simulation_results_heavytailed.json'")