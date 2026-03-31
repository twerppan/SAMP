import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import itertools


class PipelineSimulator:
    def __init__(self, methods_config: Dict):
        """
        Initialize simulator

        Args:
            methods_config: Method configuration dictionary
        """
        self.methods_config = methods_config
        self.results = {}

    def simulate_single_request(self, method_name: str) -> float:
        """Simulate single request response time"""
        return self.methods_config[method_name]['single_time']

    def simulate_continuous_requests(self, method_name: str, num_requests: int) -> float:
        """
        Simulate continuous requests in pipeline

        Args:
            method_name: Method name
            num_requests: Number of continuous requests
        Returns:
            total_time: Total time to complete all requests
        """
        segment_times = self.methods_config[method_name]['segment_times']
        num_segments = len(segment_times)

        if num_requests == 0:
            return 0

        # Initialize device timelines
        device_times = [0] * num_segments
        # Initialize request completion times
        request_completion_times = [0] * num_requests

        # Simulate execution of each request
        for req_idx in range(num_requests):
            for seg_idx in range(num_segments):
                # Start time for current segment: max(device available time, previous segment completion time)
                if seg_idx == 0:
                    start_time = device_times[seg_idx]
                else:
                    start_time = max(device_times[seg_idx], device_times[seg_idx - 1])

                # Update device timeline
                device_times[seg_idx] = start_time + segment_times[seg_idx]

                # If it's the last segment, record request completion time
                if seg_idx == num_segments - 1:
                    request_completion_times[req_idx] = device_times[seg_idx]

        # Total completion time is the completion time of the last request
        return request_completion_times[-1]

    def simulate_mixed_workload(self, method_name: str,
                                single_request_ratio: float,
                                total_requests: int = 2000,
                                batch_size: int = 10) -> Dict:
        """
        Simulate mixed workload

        Args:
            method_name: Method name
            single_request_ratio: Ratio of single requests
            total_requests: Total number of requests
            batch_size: Batch size for continuous requests
        Returns:
            Dictionary containing various metrics
        """
        # Calculate number of each request type
        num_single_requests = int(total_requests * single_request_ratio)
        num_batches = int((total_requests - num_single_requests) / batch_size)
        num_continuous_requests = num_batches * batch_size

        # Simulate single requests
        single_total_time = 0
        for _ in range(num_single_requests):
            single_total_time += self.simulate_single_request(method_name)

        # Simulate continuous requests
        continuous_total_time = 0
        for _ in range(num_batches):
            continuous_total_time += self.simulate_continuous_requests(method_name, batch_size)

        # Total time and average response time
        total_time = single_total_time + continuous_total_time
        avg_response_time = total_time / total_requests

        return {
            'total_time': total_time,
            'avg_response_time': avg_response_time,
            'single_total_time': single_total_time,
            'continuous_total_time': continuous_total_time,
            'num_single': num_single_requests,
            'num_continuous': num_continuous_requests,
            'num_batches': num_batches
        }

    def run_experiments(self, total_requests: int = 2000, batch_size: int = 10):
        """
        Run all experiment scenarios

        Args:
            total_requests: Total number of requests
            batch_size: Batch size for continuous requests
        """
        # Define different mixed ratio scenarios
        schemes = [
            ('80% Single, 20% Continuous', 0.8),
            ('60% Single, 40% Continuous', 0.6),
            ('50% Single, 50% Continuous', 0.5),
            ('40% Single, 60% Continuous', 0.4),
            ('20% Single, 80% Continuous', 0.2)
        ]

        results = {}

        for scheme_name, single_ratio in schemes:
            print(f"\n{'=' * 50}")
            print(f"Scenario: {scheme_name}")
            print(f"Total requests: {total_requests}")
            print(f"Single request ratio: {single_ratio * 100:.0f}%")
            print(f"Continuous request ratio: {(1 - single_ratio) * 100:.0f}%")
            print(f"Continuous request batch size: {batch_size}")
            print('=' * 50)

            scheme_results = {}

            for method_name in self.methods_config.keys():
                # Run simulation
                sim_result = self.simulate_mixed_workload(
                    method_name, single_ratio, total_requests, batch_size
                )

                scheme_results[method_name] = sim_result

                # Print results
                print(f"\nMethod: {method_name}")
                print(f"  Total completion time: {sim_result['total_time']:.4f}")
                print(f"  Average response time: {sim_result['avg_response_time']:.6f}")
                print(
                    f"  Single request time proportion: {sim_result['single_total_time'] / sim_result['total_time'] * 100:.1f}%")
                print(
                    f"  Continuous request time proportion: {sim_result['continuous_total_time'] / sim_result['total_time'] * 100:.1f}%")

            # Use scheme name as key
            results[scheme_name] = {
                'results': scheme_results,
                'single_ratio': single_ratio
            }

        self.results = results
        return results

    def plot_results(self):
        plt.rcParams.update({'font.size': 20, 'lines.linewidth': 2.5})

        if not self.results:
            print("Please run experiments first")
            return

        schemes_info = [
            ('80% Single, 20% Continuous', 0.8),
            ('60% Single, 40% Continuous', 0.6),
            ('50% Single, 50% Continuous', 0.5),
            ('40% Single, 60% Continuous', 0.4),
            ('20% Single, 80% Continuous', 0.2)
        ]
        schemes = [info[0] for info in schemes_info]
        x_positions = range(len(schemes))
        xtick_labels = [f"{int(info[1] * 100)}%" for info in schemes_info]

        methods = list(self.methods_config.keys())

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        linestyles = ['-', '--', '-.', ':']
        markers = ['o', 's', '^', 'D', 'v']

        fig, ax = plt.subplots(figsize=(10, 5))

        for i, method in enumerate(methods):
            y_values = [self.results[scheme]['results'][method]['total_time'] for scheme in schemes]
            line, = ax.plot(x_positions, y_values,
                            marker=markers[i % len(markers)],
                            linestyle=linestyles[i % len(linestyles)],
                            color=colors[i % len(colors)],
                            markersize=10,
                            linewidth=3,
                            alpha=0.9,
                            label=method)
            # 添加数据标签
            for x, y in zip(x_positions, y_values):
                ax.text(x, y + (max(y_values) - min(y_values)) * 0.02,
                        f'{y:.2f}',
                        ha='center', va='bottom',
                        fontsize=18, color=line.get_color(), alpha=0.8)

        ax.set_xlabel('Single request ratio', fontsize=22)
        ax.set_ylabel('Total Completion Time (s)', fontsize=22)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(xtick_labels, fontsize=18)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)

        # 图例放在图内左上角
        ax.legend(loc='upper right', fontsize=18, frameon=True)

        # 自动调整y轴范围，留出空间给数据标签
        all_times = [self.results[scheme]['results'][method]['total_time']
                     for scheme in schemes for method in methods]
        y_min, y_max = min(all_times), max(all_times)
        margin = (y_max - y_min) * 0.15
        ax.set_ylim(y_min - margin * 0.5, y_max + margin)

        # ax.set_title('Total Completion Time under Different Mixed Ratios', fontsize=24, pad=20)

        plt.tight_layout()
        plt.savefig('Request_compare_results.pdf', bbox_inches='tight')
        plt.show()
        return fig
    def print_detailed_comparison(self):
        """Print detailed comparison results"""
        print("\n" + "=" * 80)
        print("Detailed Performance Comparison")
        print("=" * 80)

        # Get scheme list, ensure consistent order
        schemes = [
            '80% Single, 20% Continuous',
            '60% Single, 40% Continuous',
            '50% Single, 50% Continuous',
            '40% Single, 60% Continuous',
            '20% Single, 80% Continuous'
        ]

        for scheme_name in schemes:
            print(f"\nScenario: {scheme_name}")
            print("-" * 50)

            scheme_data = self.results[scheme_name]['results']

            # Find the best method
            best_method = min(scheme_data.items(),
                              key=lambda x: x[1]['total_time'])[0]

            for method, result in scheme_data.items():
                improvement = ""
                if method != best_method:
                    best_time = scheme_data[best_method]['total_time']
                    method_time = result['total_time']
                    improvement = f" (slower than {best_method} by {((method_time / best_time) - 1) * 100:.1f}%)"

                print(f"{method}:")
                print(f"  Total time: {result['total_time']:.2f}{improvement}")
                print(f"  Average response: {result['avg_response_time']:.6f}")
                print(f"  Number of single requests: {result['num_single']}")
                print(f"  Number of continuous requests: {result['num_continuous']} ({result['num_batches']} batches)")


# Define method configuration
methods_config = {
    'Latency-Optimal': {
        'segment_times': [1.05646e-8, 0.0198, 0.019760058065893402,
                          0.0004981012737837531, 0.0010987380823129663,
                          2.9488234326147773e-07, 1.0907418448173068e-05],
        'single_time': 0.022839929056114892,
        'max_segment': 0.019760058065893402
    },
    'EDP-AMP': {
        'segment_times': [0.007029076325339785, 0.006857936014441883,
                          0.005824076313772251, 0.00549936506021674,
                          0.006429909494816521, 0.007335698812806199],
        'single_time': 0.04165211535472672,
        'max_segment': 0.007335698812806199
    },
    'MOPAR': {
        'segment_times': [0.0061278639242415105, 0.0032619830921727247,
                          0.014564313271187648, 0.0022557136191911475,
                          0.0014381289498339154, 1.0984767217335336e-05],
        'single_time': 0.030091819623844288,
        'max_segment': 0.014564313271187648
    },
    'SAMP': {
        'segment_times': [0.004730156921739713, 0.008830964566480576,
                          0.008838262463530918, 0.0022080276655206386],
        'single_time': 0.025767034728382956,
        'max_segment': 0.008838262463530918
    }
}

# Run simulation experiment
print("Starting simulation experiment...")
simulator = PipelineSimulator(methods_config)
results = simulator.run_experiments(total_requests=2000, batch_size=10)

# Plot results
fig = simulator.plot_results()

# Print detailed comparison
simulator.print_detailed_comparison()

# Save results to file
import json

with open('simulation_results.json', 'w') as f:
    # Convert numpy types to Python native types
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


    serializable_results = convert_to_serializable(results)
    json.dump(serializable_results, f, indent=2)

print("\nSimulation results saved to simulation_results.json")