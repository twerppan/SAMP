import time
from torchvision.models import resnet152,ResNet50_Weights
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import pandas as pd
from collections import defaultdict, deque
from torch.fx.passes.shape_prop import ShapeProp
import os
from torchvision import transforms
from PIL import Image
from torch.fx import symbolic_trace, GraphModule
import random
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import concurrent.futures
import multiprocessing
from functools import partial
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp
import pandas as pd
from collections import defaultdict
import time
from scipy.optimize import linear_sum_assignment
from torchvision.models import resnet50, ResNet50_Weights,mobilenet_v3_large,efficientnet_b0,vgg19


from total_method_1_2 import (
    profile_and_tabulate,
    build_logic_blocks,
    find_bottleneck_segments,
    preprocess_blocks
)

# 权重参数（可根据需要调整）
WEIGHTS = {
    'delay': 1,  # 流水线时长权重
    'throughput': 0,  # 总通信量权重
    'total_energy': 0,  # 内存占用标准差权重
}

# 归一化因子（根据实际情况调整）
NORMALIZATION = {
    'delay': 1.0,  # 假设典型延迟为1秒
    'throughput': 100e6,  # 假设典型通信量为100MB
    'total_energy': 0.5,  # 假设典型内存占用标准差为0.5
}

# 设备性能数据（与原文一致）
device_flops = {
    'b01_1': 472e9,
    'b01_2': 472e9,
    'b01_3': 472e9,
    'b01_4': 472e9,
    'orin_nano': 1280e9,
    'orin_nx': 1570e9,
}

device_load_dict = {
    'b01_1': 0.285,
    'b01_2': 0.245,
    'b01_3': 0.208,
    'b01_4': 0.221,
    'orin_nano': 0.302,
    'orin_nx': 0.412,
}
device_bandwidth_dict = {
    ('rpi5_1', 'rpi5_2'): 102.1,
    ('rpi5_1', 'rpi5_3'): 94.5,
    ('rpi5_1', 'jetson1'): 55.6,
    ('rpi5_1', 'jetson2'): 57.8,
    ('rpi5_1', 'jetson3'): 55.5,
    ('rpi5_1', 'pc_cpu'): 66.7,
    ('rpi5_2', 'rpi5_1'): 102.1,
    ('rpi5_2', 'rpi5_3'): 103.9,
    ('rpi5_2', 'jetson1'): 49.3,
    ('rpi5_2', 'jetson2'): 49.9,
    ('rpi5_2', 'jetson3'): 59.9,
    ('rpi5_2', 'pc_cpu'): 87.5,
    ('rpi5_3', 'rpi5_1'): 94.5,
    ('rpi5_3', 'rpi5_2'): 103.9,
    ('rpi5_3', 'jetson1'): 54.9,
    ('rpi5_3', 'jetson2'): 41.3,
    ('rpi5_3', 'jetson3'): 50.1,
    ('rpi5_3', 'pc_cpu'): 85.5,
    ('jetson1', 'rpi5_1'): 55.6,
    ('jetson1', 'rpi5_2'): 49.3,
    ('jetson1', 'rpi5_3'): 54.9,
    ('jetson1', 'jetson2'): 207.5,
    ('jetson1', 'jetson3'): 214.1,
    ('jetson1', 'pc_cpu'): 170.0,
    ('jetson2', 'rpi5_1'): 57.8,
    ('jetson2', 'rpi5_2'): 49.9,
    ('jetson2', 'rpi5_3'): 41.3,
    ('jetson2', 'jetson1'): 207.5,
    ('jetson2', 'jetson3'): 207.7,
    ('jetson2', 'pc_cpu'): 178.5,
    ('jetson3', 'rpi5_1'): 55.5,
    ('jetson3', 'rpi5_2'): 59.9,
    ('jetson3', 'rpi5_3'): 50.1,
    ('jetson3', 'jetson1'): 214.1,
    ('jetson3', 'jetson2'): 207.7,
    ('jetson3', 'pc_cpu'): 152.3,
    ('pc_cpu', 'rpi5_1'): 66.7,
    ('pc_cpu', 'rpi5_2'): 87.5,
    ('pc_cpu', 'rpi5_3'): 85.5,
    ('pc_cpu', 'jetson1'): 170.0,
    ('pc_cpu', 'jetson2'): 178.5,
    ('pc_cpu', 'jetson3'): 152.3
}
# 内存限制 - 4GB
mem_limit = 4 * 1024 ** 3  # 修正：应该是3次方，不是4次方


# 将带宽字典转换为设备到设备的矩阵形式
def create_bw_matrix(device_bandwidth_dict, devices):
    bw_matrix = {}
    for d1 in devices:
        bw_matrix[d1] = {}
        for d2 in devices:
            if d1 == d2:
                # 同一设备间传输，假设带宽极高（1000 GB/s）
                bw_matrix[d1][d2] = 1000 * 1024 ** 3  # 字节/秒
            else:
                # 查找设备对之间的带宽
                key = (d1, d2)
                if key in device_bandwidth_dict:
                    # 将MB/s转换为字节/秒 (1 MB = 1024*1024 字节)
                    bw_matrix[d1][d2] = device_bandwidth_dict[key] * 1024 ** 2
                else:
                    # 如果找不到对应带宽，使用默认值（10 MB/s）
                    bw_matrix[d1][d2] = 10 * 1024 ** 2
    return bw_matrix


def compute_segment_delay(seg, block_info, device):
    """
    计算一个段落在指定设备上的延迟
    """
    total_flops = 0
    for idx in seg:
        total_flops += block_info[idx]['flops']

    effective_flops = device_flops[device] * (1 - device_load_dict[device])
    return total_flops / effective_flops if effective_flops > 0 else float('inf')


def compute_segment_memory(seg, block_info):
    """
    计算一个段落的内存需求
    """
    total_memory = 0
    for idx in seg:
        total_memory += block_info[idx]['total_memory']
    return total_memory


def compute_objective_value(metrics):
    """
    计算加权目标函数值
    metrics: 包含四个指标的字典
    """
    # 归一化并加权
    normalized_delay = metrics['delay'] / NORMALIZATION['delay']
    normalized_throughput = metrics['throughput'] / NORMALIZATION['throughput']
    normalized_energy = metrics['total_energy'] / NORMALIZATION['total_energy']

    return (WEIGHTS['delay'] * normalized_delay +
            WEIGHTS['throughput'] * normalized_throughput +
            WEIGHTS['total_energy'] * normalized_energy)


def compute_segment_metrics(seg, block_info, device, prev_seg_device=None, prev_output_size=0, bw_matrix=None):
    """
    计算一个段落的各项指标
    """
    # 计算基本指标
    comp_time = compute_segment_delay(seg, block_info, device)
    memory_usage = compute_segment_memory(seg, block_info)

    # 计算通信时间和通信量
    comm_time = 0.0
    if prev_seg_device is not None and prev_seg_device != device:
        # 获取带宽
        # bw = bw_matrix[prev_seg_device][device]
        bw = 1e9
        comm_time = prev_output_size*8 / bw if bw > 0 else float('inf')

    # 获取当前段的输出大小（最后一个块的输出）
    output_size = block_info[seg[-1]]['output_size'] if seg else 0

    return {
        'comp_time': comp_time,
        'memory_usage': memory_usage,
        'comm_time': comm_time,
        'output_size': output_size,
        'device': device
    }


def find_optimal_partition(block_info, mem_limit, num_segments, device_bandwidth_dict):
    n_blocks = len(block_info) - 3
    devices = list(device_flops.keys())
    n_devices = len(devices)

    # 确保段数不超过设备数
    if num_segments > n_devices:
        print(f"警告: 请求的段数({num_segments})超过设备数({n_devices})，将段数限制为设备数")
        num_segments = n_devices

    # 创建带宽矩阵
    bw_matrix = create_bw_matrix(device_bandwidth_dict, devices)

    # DP表: dp[i][j][mask] = 最小总目标值对于前i块分成j段且使用的设备掩码为mask
    dp = [[[float('inf')] * (1 << n_devices) for _ in range(num_segments + 1)] for _ in range(n_blocks + 1)]
    # 回溯信息: (k, prev_mask, device_idx, prev_device_mask)
    prev = [[[None] * (1 << n_devices) for _ in range(num_segments + 1)] for _ in range(n_blocks + 1)]

    # 存储每个状态的统计信息
    stats = [[[{
        'delay': 0.0,
        'throughput': 0.0,
        'total_energy': 0.0
    } for _ in range(1 << n_devices)] for _ in range(num_segments + 1)] for _ in range(n_blocks + 1)]

    # 初始化
    dp[0][0][0] = 0.0
    stats[0][0][0] = {
        'delay': 0.0,
        'throughput': 0.0,
        'total_energy': 0.0
    }

    # 预计算所有可能段落的指标
    segment_metrics_cache = {}
    for start in range(n_blocks):
        for end in range(start + 1, n_blocks + 1):
            seg = list(range(start, end))
            seg_memory = compute_segment_memory(seg, block_info)
            if seg_memory <= mem_limit:
                for d_idx, d in enumerate(devices):
                    # 计算该段在设备d上的指标（不考虑通信）
                    comp_time = compute_segment_delay(seg, block_info, d)
                    memory_usage = seg_memory
                    output_size = block_info[end - 1]['output_size'] if seg else 0

                    segment_metrics_cache[(start, end, d_idx)] = {
                        'comp_time': comp_time,
                        'memory_usage': memory_usage,
                        'output_size': output_size,
                        'device': d
                    }

    # 动态规划
    for i in range(1, n_blocks + 1):
        for j in range(1, min(i, num_segments) + 1):
            for mask in range(1 << n_devices):
                # 如果当前掩码中1的个数不等于j-1，跳过
                if bin(mask).count('1') != j - 1:
                    continue

                # 尝试所有k从j-1到i-1
                for k in range(j - 1, i):
                    # 检查前一个状态是否有效
                    if dp[k][j - 1][mask] == float('inf'):
                        continue

                    seg = list(range(k, i))
                    seg_key = (k, i)

                    # 尝试所有设备
                    for d_idx, d in enumerate(devices):
                        # 检查设备是否已被使用
                        if mask & (1 << d_idx):
                            continue

                        new_mask = mask | (1 << d_idx)

                        # 获取当前段的指标
                        if (k, i, d_idx) in segment_metrics_cache:
                            seg_metrics = segment_metrics_cache[(k, i, d_idx)]
                        else:
                            # 内存超限，跳过
                            continue

                        # 获取前一个状态的统计信息
                        prev_stats = stats[k][j - 1][mask]

                        # 计算通信时间
                        comm_time = 0.0
                        if j > 1:
                            # 需要找到前一段的设备
                            # 从mask中提取前一段的设备
                            prev_device_idx = None
                            for idx in range(n_devices):
                                if mask & (1 << idx):
                                    prev_device_idx = idx
                                    break

                            if prev_device_idx is not None:
                                prev_device = devices[prev_device_idx]
                                prev_output_size = block_info[k - 1]['output_size'] if k > 0 else 0
                                if prev_device != d:
                                    # 使用固定的带宽1e9
                                    bw = 1e9
                                    comm_time = prev_output_size * 8 / bw if bw > 0 else float('inf')

                        # 更新统计信息
                        new_delay = max(prev_stats['delay'], 0) + seg_metrics['comp_time'] + comm_time
                        new_throughput = max(prev_stats['throughput'], 0) + seg_metrics['output_size']  # 累计通信量
                        new_energy = max(prev_stats['total_energy'], 0) + seg_metrics['comp_time'] * 1e5

                        # 计算目标函数值
                        metrics = {
                            'delay': new_delay,
                            'throughput': new_throughput,
                            'total_energy': new_energy,
                        }
                        objective_value = compute_objective_value(metrics)

                        if objective_value < dp[i][j][new_mask]:
                            dp[i][j][new_mask] = objective_value
                            # 存储完整的前驱信息
                            prev[i][j][new_mask] = {
                                'prev_i': k,
                                'prev_j': j - 1,
                                'prev_mask': mask,
                                'device_idx': d_idx,
                                'segment_start': k,
                                'segment_end': i - 1
                            }
                            stats[i][j][new_mask] = {
                                'delay': new_delay,
                                'throughput': new_throughput,
                                'total_energy': new_energy,
                            }

    # 找到最小目标值
    min_value = float('inf')
    best_mask = None
    best_i = n_blocks
    best_j = num_segments

    for mask in range(1 << n_devices):
        if bin(mask).count('1') == num_segments:
            if dp[n_blocks][num_segments][mask] < min_value:
                min_value = dp[n_blocks][num_segments][mask]
                best_mask = mask

    if min_value == float('inf'):
        return None, None, min_value, None

    # 回溯找到切割点和设备分配
    segments = []
    devices_assigned = []
    current_i = n_blocks
    current_j = num_segments
    current_mask = best_mask

    # 临时存储回溯结果
    temp_results = []

    while current_j > 0:
        prev_info = prev[current_i][current_j][current_mask]
        if prev_info is None:
            break

        # 提取当前段的信息
        seg_start = prev_info['segment_start']
        seg_end = prev_info['segment_end']
        device_idx = prev_info['device_idx']

        # 将结果添加到临时列表（反向添加）
        temp_results.append({
            'segment': list(range(seg_start, seg_end + 1)),
            'device': devices[device_idx]
        })

        # 更新状态
        current_i = prev_info['prev_i']
        current_j = prev_info['prev_j']
        current_mask = prev_info['prev_mask']

    # 反转结果得到正确的顺序
    temp_results.reverse()

    # 提取最终的片段和设备分配
    for result in temp_results:
        segments.append(result['segment'])
        devices_assigned.append(result['device'])

    # 获取最终统计信息
    final_stats = stats[n_blocks][num_segments][best_mask]

    return segments, devices_assigned, min_value, final_stats


def dp_optimize_exact_segments(logic_blocks, df, mem_limit, num_segments, device_bandwidth_dict):
    block_info = preprocess_blocks(logic_blocks, df)  # 确保block_info包含output_size
    n_blocks = len(block_info)

    print(f"优化问题: {n_blocks}个块, 切割为{num_segments}个段落, 内存限制: {mem_limit / (1024 ** 3):.2f}GB")
    # print("各块内存需求:")
    # for i, info in enumerate(block_info):
    #     print(f"  块 {i}: {info['total_memory'] / (1024 ** 3):.4f}GB")

    # 找到最优的切割方式和设备分配
    segments, devices_assigned, objective_value, stats = find_optimal_partition(
        block_info, mem_limit, num_segments, device_bandwidth_dict
    )
    print(f'devices_assigned: {devices_assigned}')
    # if segments is None:
    #     print("无法找到满足约束的切割方式")
    #     return [], float('inf'), [], None
    #
    # print(f"找到 {len(segments)} 个段落，目标函数值: {objective_value:.6f}")
    # if stats:
    #     print(f"延迟: {stats['delay']:.6f}s, 吞吐量: {stats['throughput']:.2f}MB, "
    #           f"总能耗: {np.std(stats['total_energy']):.4f}.")

    # 格式化输出
    result = []
    for seg, device in zip(segments, devices_assigned):
        result.append((seg[0], seg[-1] + 1, device))

    return result, objective_value, list(zip(segments, devices_assigned)), stats


if __name__ == "__main__":
    # 加载模型和逻辑块（与原文一致）
    model = vgg19()
    fx = symbolic_trace(model)
    ShapeProp(fx).propagate(torch.randn(1, 3, 224, 224))
    logical_layers = build_logic_blocks(fx)
    print(len(logical_layers))
    df = profile_and_tabulate(model)


    # 运行DP优化，切割为7个段落
    dp_result, objective_value, assignments, stats = dp_optimize_exact_segments(
        logical_layers, df, mem_limit, 6, device_bandwidth_dict
    )
    print(f'dp_result:{dp_result}')
    print(f'objective_value:{objective_value}')
    print(f'assignments:{assignments}')
    print(f'stats:{stats}')
