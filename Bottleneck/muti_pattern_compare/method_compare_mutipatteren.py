import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import itertools
import json


np.random.seed(42)
plt.rcParams.update({'font.size': 22})

class PipelineSimulator:
    def __init__(self, methods_config: Dict):
        """
        Initialize simulator
        Args:
            methods_config: Method configuration dictionary
        """
        self.methods_config = methods_config
        self.results = {}          # original simple experiment results (unused in new experiments)
        self.arrival_results = {}   # new: arrival pattern experiment results

    def simulate_single_request(self, method_name: str) -> float:
        """Simulate single request response time (kept for compatibility)"""
        return self.methods_config[method_name]['single_time']

    def simulate_continuous_requests(self, method_name: str, num_requests: int) -> float:
        """
        Simulate continuous requests in pipeline (kept for compatibility)
        """
        segment_times = self.methods_config[method_name]['segment_times']
        num_segments = len(segment_times)
        if num_requests == 0:
            return 0
        device_times = [0] * num_segments
        request_completion_times = [0] * num_requests
        for req_idx in range(num_requests):
            for seg_idx in range(num_segments):
                if seg_idx == 0:
                    start_time = device_times[seg_idx]
                else:
                    start_time = max(device_times[seg_idx], device_times[seg_idx - 1])
                device_times[seg_idx] = start_time + segment_times[seg_idx]
                if seg_idx == num_segments - 1:
                    request_completion_times[req_idx] = device_times[seg_idx]
        return request_completion_times[-1]

    def simulate_mixed_workload(self, method_name: str,
                                single_request_ratio: float,
                                total_requests: int = 2000,
                                batch_size: int = 10) -> Dict:
        """Original mixed workload simulation (kept for compatibility)"""
        # Original code omitted for brevity (unchanged)
        pass

    # ================= New: event‑based arrival simulation =================
    def simulate_arrival_events(self, method_name: str, events: List[Tuple[float, int]]) -> Dict:
        """
        模拟事件到达，返回包含响应时间和能耗的指标
        """
        segment_times = self.methods_config[method_name]['segment_times']
        segment_energies = self.methods_config[method_name]['segment_energies']  # 新增能耗列表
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
        energy_per_request = sum(segment_energies)  # 单请求能耗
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
        """
        Run experiments for multiple arrival patterns.
        Args:
            arrival_patterns: dict with pattern names as keys and event lists as values
        """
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
                print(f"    Total completion time: {sim_result['total_completion_time']:.6f}")
                print(f"    Average response time: {sim_result['avg_response_time']:.6f}")
                print(f"    Max response time: {sim_result['max_response_time']:.6f}")
            results[pattern_name] = pattern_results

        self.arrival_results = results
        return results

    def plot_avg_response_comparison(self):
        """
        Plot only the average response time comparison bar chart.
        (Original total completion time subplot removed)
        """
        if not self.arrival_results:
            print("Please run run_arrival_experiments() first")
            return

        patterns = list(self.arrival_results.keys())
        methods = list(self.methods_config.keys())

        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(patterns))
        width = 0.2

        for i, method in enumerate(methods):
            avg_times = [self.arrival_results[p][method]['avg_response_time'] for p in patterns]
            ax.bar(x + (i - 1.5) * width, avg_times, width, label=method)

        ax.set_xlabel('Arrival Pattern')
        ax.set_ylabel('Average Response Time')
        # ax.set_title('Average Response Time Comparison under Different Arrival Patterns')
        ax.set_xticks(x)
        ax.set_xticklabels(patterns, rotation=15)
        ax.legend()
        ax.grid(True, axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig('avg_response_comparison_mutipattern.pdf')
        plt.show()
        return fig

    # ---------- 新函数：绘制四种请求模式的到达过程 ----------
    def plot_arrival_patterns_visualization(self, arrival_patterns: Dict[str, List[Tuple[float, int]]]):
        patterns = list(arrival_patterns.keys())
        n_patterns = len(patterns)
        if n_patterns == 0:
            print("No arrival patterns to plot.")
            return

        cols = 2
        rows = (n_patterns + cols - 1) // cols  # 向上取整
        fig, axes = plt.subplots(rows, cols, figsize=(14, 5 * rows))
        axes = axes.flatten()

        for idx, (pattern_name, events) in enumerate(arrival_patterns.items()):
            ax = axes[idx]
            times = [e[0] for e in events]
            counts = [e[1] for e in events]
            ax.vlines(x=times, ymin=0, ymax=counts, colors='steelblue', linewidth=1.5, alpha=0.7)
            ax.scatter(times, counts, color='red', s=10, zorder=3)
            ax.set_xlabel(f'{pattern_name} Time')
            ax.set_ylabel('Number of Requests')
            ax.grid(True, alpha=0.3)
            if times:
                ax.set_xlim(min(times) - 1, max(times) + 1)
            if counts:
                ax.set_ylim(0, max(counts) * 1.1)

        # 隐藏多余的子图
        for j in range(idx + 1, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.savefig('arrival_patterns_visualization_mutipattern.pdf', dpi=150)
        plt.show()

    def plot_boxplot_and_cdf_per_pattern(self):
        if not self.arrival_results:
            print("Please run run_arrival_experiments() first")
            return

        patterns = list(self.arrival_results.keys())
        methods = list(self.methods_config.keys())
        n_patterns = len(patterns)
        cols = 2
        rows = (n_patterns + cols - 1) // cols

        # 方法颜色
        cmap = plt.cm.tab10
        method_colors = [cmap(i) for i in range(len(methods))]

        # 创建统一的图例句柄
        from matplotlib.patches import Patch
        legend_handles = [Patch(color=method_colors[i], label=methods[i]) for i in range(len(methods))]

        # ----- 箱线图大图 -----
        fig_box, axes_box = plt.subplots(rows, cols, figsize=(14, 5 * rows))
        axes_box = axes_box.flatten()

        for idx, pattern in enumerate(patterns):
            ax = axes_box[idx]
            response_data = [self.arrival_results[pattern][m]['response_times'] for m in methods]
            bp = ax.boxplot(response_data, labels=methods, patch_artist=True,
                            showmeans=True, meanline=True)
            for i, box in enumerate(bp['boxes']):
                box.set_facecolor(method_colors[i])
            ax.set_ylabel('Response Time')
            ax.grid(True, axis='y', alpha=0.3)
            # 去掉x轴标签和刻度标签
            ax.set_xlabel('')
            ax.set_xticklabels([])
            # 在子图内部偏上方添加模式名称（仿图例样式）
            ax.text(0.5, 0.95, pattern, transform=ax.transAxes,
                    ha='center', va='top', fontsize=22,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", edgecolor="gray", alpha=0.9))

        # 隐藏多余的子图
        for j in range(idx + 1, len(axes_box)):
            fig_box.delaxes(axes_box[j])

        # 添加图例并调整距离
        fig_box.legend(handles=legend_handles, loc='lower center', ncol=len(methods),
                       bbox_to_anchor=(0.5, -0.02), fontsize=22)
        plt.tight_layout(rect=[0, 0.03, 1, 0.98])
        fig_box.savefig('boxplots_all_patterns_mutipattern.pdf', dpi=150, bbox_inches='tight')
        plt.show()

        # ----- CDF 大图 -----
        fig_cdf, axes_cdf = plt.subplots(rows, cols, figsize=(14, 5 * rows))
        axes_cdf = axes_cdf.flatten()

        for idx, pattern in enumerate(patterns):
            ax = axes_cdf[idx]
            for i, method in enumerate(methods):
                times = np.sort(self.arrival_results[pattern][method]['response_times'])
                y = np.arange(1, len(times) + 1) / len(times)
                ax.plot(times, y, label=method, linewidth=2, color=method_colors[i])
            ax.set_xlabel('Response Time')
            ax.set_ylabel('Cumulative Probability')
            ax.grid(True, alpha=0.3)
            # 在子图内部偏下方添加模式名称（仿图例样式）
            ax.text(0.5, 0.05, pattern, transform=ax.transAxes,
                    ha='center', va='bottom', fontsize=22,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", edgecolor="gray", alpha=0.9))

        for j in range(idx + 1, len(axes_cdf)):
            fig_cdf.delaxes(axes_cdf[j])

        fig_cdf.legend(handles=legend_handles, loc='lower center', ncol=len(methods),
                       bbox_to_anchor=(0.5, -0.02), fontsize=22)
        plt.tight_layout(rect=[0, 0.03, 1, 0.98])
        fig_cdf.savefig('cdfs_all_patterns_mutipattern.pdf', dpi=150, bbox_inches='tight')
        plt.show()
        # ================= 新增能耗可视化函数 =================

    def plot_energy_comparison(self):
        """
        绘制四种方法在不同到达模式下的总能耗对比柱状图
        """
        if not self.arrival_results:
            print("Please run run_arrival_experiments() first")
            return

        patterns = list(self.arrival_results.keys())
        methods = list(self.methods_config.keys())

        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(patterns))
        width = 0.2

        for i, method in enumerate(methods):
            energies = [self.arrival_results[p][method]['total_energy'] for p in patterns]
            ax.bar(x + (i - 1.5) * width, energies, width, label=method)

        ax.set_xlabel('Arrival Pattern')
        ax.set_ylabel('Total Energy (J)')
        ax.set_xticks(x)
        ax.set_xticklabels(patterns, rotation=15)
        ax.legend()
        ax.grid(True, axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig('energy_comparison_mutipattern.pdf')
        plt.show()

    def print_arrival_detailed(self):
        """打印详细结果，包含能耗"""
        if not self.arrival_results:
            return
        print("\n" + "=" * 80)
        print("Detailed Arrival Experiment Results (with Energy)")
        print("=" * 80)
        for pattern_name, results in self.arrival_results.items():
            print(f"\nPattern: {pattern_name}")
            print("-" * 60)
            # 按平均响应时间排序
            sorted_methods = sorted(results.items(), key=lambda x: x[1]['avg_response_time'])
            best_method = sorted_methods[0][0]
            best_avg = sorted_methods[0][1]['avg_response_time']
            for method, res in sorted_methods:
                improvement = ""
                if method != best_method:
                    improvement = f" (slower than {best_method} by {((res['avg_response_time'] / best_avg) - 1) * 100:.1f}%)"
                print(f"{method}:")
                print(f"  Average response time: {res['avg_response_time']:.6f}{improvement}")
                print(f"  Total completion time: {res['total_completion_time']:.6f}")
                print(f"  Max response time: {res['max_response_time']:.6f}")
                print(f"  Total energy: {res['total_energy']:.2f} J")
                print(f"  Avg energy per request: {res['avg_energy_per_request']:.2f} J")
                print(f"  Total requests: {res['num_requests']}")

# ================= Method configurations (unchanged) =================
# ================= 重新构建 methods_config =================
# methods_config = {
#     'DP': {
#         # 按 block_num 升序的总时间列表 (compute+comm)
#         'segment_times': [
#             0.0003385000000000001,  # block 0: 0.00031750333024976873 + 2.0906666666666668e-05
#             9.745236565265278e-05,  # block 1: 7.654569898598611e-05 + 2.0906666666666668e-05
#             4.062984739730985e-05,  # block 2: 3.806984739730985e-05 + 2.56e-06
#             2.56e-06,  # block 3: 0.0 + 2.56e-06
#             1.063494207703687e-05,  # block 4: 7.221608406403536e-06 + 3.4133333333333334e-06
#             6.81372966527553e-06  # block 5: 6.8137296652755305e-06 + 0
#         ],
#         # 对应能耗列表
#         'segment_energies': [
#             2.8521936551336253,  # block 0 energy
#             0.559502086054153,  # block 1 energy
#             0.15285972991397287,  # block 2 energy
#             0.0,  # block 3 energy
#             0.028996746164087466,  # block 4 energy
#             0.027358814399397583  # block 5 energy
#         ],
#         'single_time': 0.0004965008813714103,  # 总时间，应与 sum(segment_times) 一致
#         'max_segment': 0.00031750333024976873  # 原最大计算时间（保留）
#     },
#     'EDP-AMP': {
#         'segment_times': [
#             0.0005945064677057604,  # block 0: 5.9295801039093774e-05 + 0.0005352106666666667
#             0.0003239648194832977,  # block 1: 0.0001232608194832977 + 0.000200704
#             0.0002558576338741782,  # block 2: 0.00010532963387417818 + 0.000150528
#             0.0002258440674031692,  # block 3: 0.0001422173804031692 + 8.362666666666667e-05
#             0.00020349729473761666,  # block 4: 0.00014495862805094997 + 5.853866666666667e-05
#             0.00014790720291671416  # block 5: 0.00014790720291671416 + 0
#         ],
#         # 对应能耗列表
#         'segment_energies': [
#             0.23924375376362458,  # block 0 energy
#             0.4958166904504215,  # block 1 energy
#             0.42349494672012455,  # block 2 energy
#             0.5714597069135419,  # block 3 energy
#             1.3023909882730444,  # block 4 energy
#             1.0810120904731748  # block 5 energy
#         ],
#         'single_time': 0.001751577465767403,  # 总时间，应与 sum(segment_times) 一致
#         'max_segment': 0.0005352106666666667  # 原最大计算时间（保留）
#     },
#     'MOPAR': {
#         # 按 block_num 升序的总时间列表 (compute+comm)
#         'segment_times': [
#             0.00012111263347385212,  # block 0: 0.00012092063347385212 + 1.92e-07
#             0.00010082309394429776,  # block 1: 0.00010056709394429776 + 2.56e-07
#             0.00022529136522223828,  # block 2: 0.00022433136522223828 + 9.6e-07
#             0.00010259356720984842,  # block 3: 0.00010259356720984842 + 0
#             0.00024164754930936727,  # block 4: 0.00023396754930936727 + 7.68e-06
#             2.1456339841235785e-05  # block 5: 1.3456339841235786e-05 + 8e-06
#         ],
#         # 对应能耗列表
#         'segment_energies': [
#             0.8837633294000868,  # block 0 energy
#             0.40379231717415676,  # block 1 energy
#             2.0150426139146687,  # block 2 energy
#             0.9215408578686952,  # block 3 energy
#             0.9394368398701719,  # block 4 energy
#             0.12087189592040189  # block 5 energy
#         ],
#         'single_time': 0.0008129245490008396,  # 总时间，应与 sum(segment_times) 一致
#         'max_segment': 0.00023396754930936727  # 原最大计算时间（保留）
#     },
#     'Our Method': {
#         'segment_times': [
#             0.00018613293301333873,  # block 0: 0.00015828517701333873 + 2.7875555555555556e-05
#             0.000166344759032511,  # block 1: 4.0904759032511005e-05 + 0.00012544
#             0.00024669225958869993,  # block 2: 0.00015888425958869993 + 8.7808e-05
#             0.00011152621624700925  # block 3: 0.00011152621624700925 + 0
#         ],
#         # 对应能耗列表
#         'segment_energies': [
#             1.7715907134239073,  # block 0 energy
#             0.16442666354142796,  # block 1 energy
#             1.4276771143412772,  # block 2 energy
#             0.8151137049033172  # block 3 energy
#         ],
#         'single_time': 0.0007107239674371145,  # 总时间，应与 sum(segment_times) 一致
#         'max_segment': 0.00015888425958869993  # 原最大计算时间（保留）
#     }
# }
methods_config = {
    'Latency-Optimal': {
        # 按 block_num 升序的总时间列表 (compute+comm)
        'segment_times': [
            0.000401408,  # block 0: 0.0 + 0.000401...
            0.02392933091542225,  # block 1: 0.023661... + 0.000267...
            0.000777380855721393,  # block 2: 0.000509... + 0.000267...
            0.0013663434156462996,  # block 3: 0.001098... + 0.000267...
            0.0002679002156765948,  # block 4: 0.00000029... + 0.000267...
            1.0907418448173068e-05  # block 5: 0.0000109... + 0
        ],
        # 对应能耗列表 (顺序同上)
        'segment_energies': [
            0.0,  # block 0
            212.8141438543227,  # block 1
            3.7307517563649077,  # block 2
            4.422368686234667,  # block 3
            0.001186886788360059,  # block 4
            0.04379599009133182  # block 5
        ],
        'single_time': 0.026753270820914714,  # 总时间 (与输入元组第一个值一致)
        'max_segment': 0.02392933091542225  # 最大值 (对应 block 1)
    },
    'EDP-AMP': {
        'segment_times': [
            0.007285529416120148,  # block 0: 0.006215... + 0.001070...
            0.007942510391602314,  # block 1: 0.006872... + 0.001070...
            0.008042244696517414,  # block 2: 0.007507... + 0.000535...
            0.006965120161483188,  # block 3: 0.006429... + 0.000535...
            0.008925632344020053,  # block 4: 0.008390... + 0.000535...
            0.005182741540503046  # block 5: 0.005182... + 0
        ],
        # 对应能耗列表 (顺序同上)
        'segment_energies': [
            25.198711944869565,  # block 0
            27.862327250771237,  # block 1
            55.01331401035474,  # block 2
            25.94351795805789,  # block 3
            75.53302741489316,  # block 4
            20.810304241066234  # block 5
        ],
        'single_time': 0.044343778550246155,  # 总时间 (与输入元组第一个值一致)
        'max_segment': 0.008925632344020053  # 最大值 (对应 block 4)
    },
    'MOPAR': {
        'segment_times': [
            0.006930679924241511,  # block 0: 0.006127... + 0.000802...
            0.004141251820895523,  # block 1: 0.003338... + 0.000802...
            0.018242885394797948,  # block 2: 0.017440... + 0.000802...
            0.0022557136191911475,  # block 3: 0.002255... + 0
            0.0014545129498339154,  # block 4: 0.001438... + 0.000016...
            1.8984767217335337e-05  # block 5: 0.000010... + 0.000008...
        ],
        # 对应能耗列表 (顺序同上)
        'segment_energies': [
            24.66487355430948,  # block 0
            24.432085736636033,  # block 1
            156.842920133951,  # block 2
            20.267318394808488,  # block 3
            5.774596627636566,  # block 4
            0.09867093544406073  # block 5
        ],
        'single_time': 0.033044028476177385,  # 总时间 (与输入元组第一个值一致)
        'max_segment': 0.018242885394797948  # 最大值 (对应 block 2)
    },
    'SAMP': {
        'segment_times': [
            0.005086964032850824,  # block 0: 0.004730... + 0.000356...
            0.010593755144278609,  # block 1: 0.010058... + 0.000535...
            0.009918733348159824,  # block 2: 0.009651... + 0.000267...
            0.0022080276655206386  # block 3: 0.002208... + 0
        ],
        # 对应能耗列表 (顺序同上)
        'segment_energies': [
            53.100998076277826,  # block 0
            73.7115249926053,  # block 1
            86.78844868350377,  # block 2
            8.865800422478387  # block 3
        ],
        'single_time': 0.027807480190809895,  # 总时间 (与输入元组第一个值一致)
        'max_segment': 0.010593755144278609  # 最大值 (对应 block 1)
    }
}
# ================= 生成函数（用于四种模式） =================
def generate_random_bursts(duration=50, num_events=40, min_count=1, max_count=30):
    """Generate random burst events: times uniform in [0,duration], counts uniform in [min_count, max_count]"""
    times = np.random.uniform(0, duration, num_events)
    times.sort()
    counts = np.random.randint(min_count, max_count+1, num_events)
    return [(t, int(c)) for t, c in zip(times, counts)]

def generate_poisson_variable_rate(duration=60, dt=0.1, rates=[(0,15,5), (15,35,20), (35,50,10), (50,60,2)]):
    """Generate Poisson process with time‑varying rate (list of (start, end, rate))"""
    events = []
    t = 0.0
    while t < duration:
        rate = 0
        for low, high, r in rates:
            if low <= t < high:
                rate = r
                break
        count = np.random.poisson(rate * dt)
        if count > 0:
            events.append((t, int(count)))
        t += dt
    return events

def generate_heavy_tailed_bursts(duration=100, alpha=1.5, scale=2.0, idle_alpha=1.2, idle_scale=5.0):
    """
    Generate ON/OFF traffic with Pareto burst sizes and Pareto idle times.
    Burst size = floor(Pareto * scale) + 1, idle time = Pareto * idle_scale.
    """
    events = []
    t = 0.0
    while t < duration:
        burst_size = int(np.random.pareto(alpha) * scale) + 1   # at least 1
        idle = np.random.pareto(idle_alpha) * idle_scale
        if t < duration:
            events.append((t, burst_size))
        t += idle
    return events

def generate_mixed_traffic(duration=80):
    """
    Mix of constant low‑rate traffic (1 request every 0.5s) and random large bursts.
    """
    events = []
    # Constant low rate
    for t in np.arange(0, duration, 0.5):
        events.append((t, 1))
    # Random bursts
    num_bursts = np.random.randint(10, 30)
    burst_times = np.random.uniform(0, duration, num_bursts)
    burst_times.sort()
    burst_sizes = np.random.randint(10, 30, num_bursts)
    for t, c in zip(burst_times, burst_sizes):
        events.append((t, int(c)))
    events.sort(key=lambda x: x[0])
    return events
def generate_periodic_bursts(duration=100, period=10, burst_duration=1, base_rate=5, burst_factor=10):
    """
    生成周期性突发流量。
    每个周期内：大部分时间以 base_rate 的速率产生请求（泊松），
    在 burst_duration 时间段内以 base_rate * burst_factor 的高速率产生请求。

    参数：
        duration: 总时间长度
        period: 周期长度（例如 10 秒）
        burst_duration: 每个周期内突发持续的时间（例如 1 秒）
        base_rate: 基础速率（请求数/秒）
        burst_factor: 突发时的速率倍数
    """
    events = []
    dt = 0.1  # 时间步长
    t = 0.0
    while t < duration:
        # 判断当前时间是否处于突发窗口
        mod = t % period
        if mod < burst_duration:
            rate = base_rate * burst_factor
        else:
            rate = base_rate
        # 泊松采样
        count = np.random.poisson(rate * dt)
        if count > 0:
            events.append((t, int(count)))
        t += dt
    return events


def generate_trend_increase(duration=100, start_rate=2, end_rate=20, trend_type='linear'):
    """
    生成趋势增长模式，请求速率随时间逐渐增加。

    参数：
        duration: 总时间长度
        start_rate: 起始速率（请求数/秒）
        end_rate: 结束速率
        trend_type: 'linear' 线性增长，'exponential' 指数增长
    """
    events = []
    dt = 0.1
    t = 0.0
    while t < duration:
        if trend_type == 'linear':
            rate = start_rate + (end_rate - start_rate) * (t / duration)
        elif trend_type == 'exponential':
            rate = start_rate * (end_rate / start_rate) ** (t / duration)
        else:
            raise ValueError("trend_type must be 'linear' or 'exponential'")
        count = np.random.poisson(rate * dt)
        if count > 0:
            events.append((t, int(count)))
        t += dt
    return events
def generate_long_range_dependent(duration=100, num_segments=40):
    """
    Approximate long‑range dependence by segmenting time.
    Each segment has a random length (exponential) and a random rate (gamma),
    and within each segment we generate Poisson arrivals.
    """
    events = []
    t = 0.0
    dt = 0.2
    while t < duration:
        seg_len = np.random.exponential(3)          # average segment length 5s
        rate = np.random.gamma(2, 5)                # average rate 10
        seg_end = min(t + seg_len, duration)
        while t < seg_end:
            count = np.random.poisson(rate * dt)
            if count > 0:
                events.append((t, int(count)))
            t += dt
        # ensure we don't overshoot due to floating point
        t = min(t, seg_end)
    return events

# 只保留 Pattern 2 ~ 5
# arrival_patterns = {
#     # 'Pattern 1: Random Bursts': generate_random_bursts(duration=50, num_events=40, min_count=1, max_count=30),  # 已移除
#     'Pattern 2: Poisson Variable Rate': generate_poisson_variable_rate(duration=60, rates=[(0,15,5), (15,35,20), (35,50,10), (50,60,2)]),
#     'Pattern 3: Heavy-tailed Bursts': generate_heavy_tailed_bursts(duration=100, alpha=1.5, scale=2, idle_alpha=1.2, idle_scale=5),
#     'Pattern 4: Mixed Traffic': generate_mixed_traffic(duration=80),
#     'Pattern 5: Long-range Dependent': generate_long_range_dependent(duration=120, num_segments=40)
# }
arrival_patterns = {
    'Poisson Variable Rate': generate_poisson_variable_rate(
        duration=10, dt=0.05,
        rates=[(0,2,35), (2,5,10), (5,7,30), (7,10,50)]
    ),
    'Mixed Traffic': generate_mixed_traffic(duration=50),
    'Long-range Dependent': generate_long_range_dependent(duration=80, num_segments=20),
    'Heavy-tailed (longer idle)': generate_heavy_tailed_bursts(
        duration=100, alpha=1.7, scale=1.5, idle_alpha=15, idle_scale=10.0
    ),
    'Periodic Bursts': generate_periodic_bursts(
        duration=100, period=20, burst_duration=2, base_rate=5, burst_factor=15
    ),
    'Trend Increase (Linear)': generate_trend_increase(
        duration=80, start_rate=1, end_rate=50, trend_type='linear'
    )
}
if __name__ == "__main__":
    simulator = PipelineSimulator(methods_config)

    # 运行到达模式实验
    arrival_results = simulator.run_arrival_experiments(arrival_patterns)

    # 绘制到达模式可视化
    simulator.plot_arrival_patterns_visualization(arrival_patterns)

    # 平均响应时间对比图
    simulator.plot_avg_response_comparison()

    # 箱线图和CDF图
    simulator.plot_boxplot_and_cdf_per_pattern()

    # 新增：能耗对比图
    simulator.plot_energy_comparison()

    # 打印详细结果
    simulator.print_arrival_detailed()

    # 保存结果到JSON（能耗已包含）
    with open('arrival_simulation_results.json', 'w') as f:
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

    print("\nNew simulation results saved to arrival_simulation_results.json")