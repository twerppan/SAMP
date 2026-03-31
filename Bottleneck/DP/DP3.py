import statistics
import time
from torchvision.models import resnet50,ResNet50_Weights,resnet152,ResNet152_Weights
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
from torchvision.models import resnet50, ResNet50_Weights
import operator


def flops_module(mod, out_shape):
    elems = int(torch.tensor(out_shape).prod())
    if isinstance(mod, nn.Conv2d):
        Cin, Cout = mod.in_channels, mod.out_channels
        Kh, Kw = mod.kernel_size
        H, W = out_shape[2], out_shape[3]
        g = mod.groups
        return 2 * (Cin // g) * Kh * Kw * Cout * H * W
    if isinstance(mod, nn.Linear):
        return 2 * mod.in_features * mod.out_features
    if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
        return 2 * elems
    if isinstance(mod, (nn.ReLU, nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
        return elems
    return 0


def flops_function(fn, out_shape):
    elems = int(torch.tensor(out_shape).prod())
    if fn in (F.relu,): return elems
    if fn in (torch.add,): return elems
    return 0


def remove_residual_connections(fx_net):
    """
    移除计算图中的残差连接（跳过连接）
    """
    nodes_to_remove = []
    for node in fx_net.graph.nodes:
        if node.op == 'call_function' and (
                node.target == torch.add or
                node.target == operator.add
        ):
            args = node.args
            if len(args) == 2:
                nodes_to_remove.append(node)

    for node in nodes_to_remove:
        node.replace_all_uses_with(node.args[0])
        fx_net.graph.erase_node(node)

    fx_net.recompile()
    return fx_net


def profile_and_tabulate(model, input_shape=(1, 3, 224, 224)):
    fx_net = symbolic_trace(model)

    fx_net = remove_residual_connections(fx_net)

    input_tensor = torch.randn(input_shape)
    ShapeProp(fx_net).propagate(input_tensor)

    weight_memory = {}
    bias_memory = {}
    for name, module in fx_net.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm1d, nn.BatchNorm2d)):
            weight_memory[name] = module.weight.numel() * 4
            if module.bias is not None:
                bias_memory[name] = module.bias.numel() * 4
            else:
                bias_memory[name] = 0

    rows, nodes = [], list(fx_net.graph.nodes)
    total_flops = 0
    total_memory = 0
    for idx, node in enumerate(nodes):
        tm = node.meta.get('tensor_meta')
        shape = tuple(tm.shape) if tm else None
        if node.op == 'call_module':
            mod = fx_net.get_submodule(node.target)
            f = flops_module(mod, shape) if shape else 0
            weight_mem = weight_memory.get(node.target, 0)
            bias_mem = bias_memory.get(node.target, 0)
        elif node.op == 'call_function':
            f = flops_function(node.target, shape) if shape else 0
            weight_mem = 0
            bias_mem = 0
        else:
            f = 0
            weight_mem = 0
            bias_mem = 0

        next_edge = (node.name, nodes[idx + 1].name) if idx + 1 < len(nodes) else None
        activation_mem = int(torch.tensor(shape).prod()) * 4 if shape else 0

        rows.append({
            'idx': idx,
            'node': node.name,
            'shape': shape,
            'size': activation_mem,
            'flops': f,
            'edge_to_next': next_edge,
            'weight_memory': weight_mem,
            'bias_memory': bias_mem,
            'total_memory':activation_mem+weight_mem+bias_mem
        })
        total_flops += f
        total_memory += activation_mem+weight_mem+bias_mem
    print(total_flops, total_memory)
    df = pd.DataFrame(rows)
    return df[
        ['idx', 'node', 'shape', 'size', 'weight_memory', 'bias_memory', 'total_memory', 'flops',
         'edge_to_next']]


def create_bw_matrix(device_bandwidth_dict, devices):
    bw_matrix = {}
    for d1 in devices:
        bw_matrix[d1] = {}
        for d2 in devices:
            if d1 == d2:
                bw_matrix[d1][d2] = 1000 * 1024 ** 3
            else:
                key = (d1, d2)
                if key in device_bandwidth_dict:
                    bw_matrix[d1][d2] = (device_bandwidth_dict[key] * 1024 ** 2) / 8
                else:
                    bw_matrix[d1][d2] = 10 * 1024 ** 2
    return bw_matrix


def find_optimal_cut_minimize_bottleneck(df, device_flops, device_load_dict, device_bandwidth_dict):
    L = len(df)
    num_devices = 6  # 现在只有5个设备
    if L < num_devices:
        raise ValueError(f"Model has fewer than {num_devices} layers, cannot split into {num_devices} parts.")

    # Precompute cumulative FLOPs
    cum_flops = [0] * (L + 1)
    for i in range(1, L + 1):
        cum_flops[i] = cum_flops[i - 1] + df.iloc[i - 1]['flops']

    # Precompute cumulative memory usage for segments
    cum_memory = [0] * (L + 1)
    for i in range(1, L + 1):
        cum_memory[i] = cum_memory[i - 1] + df.iloc[i - 1]['total_memory']

    size_arr = df['size'].values

    devices = list(device_flops.keys())
    device_to_index = {dev: idx for idx, dev in enumerate(devices)}
    index_to_device = {idx: dev for dev, idx in device_to_index.items()}

    # Precompute available FLOPs for each device
    available_flops = []
    for d in devices:
        af = device_flops[d] * (1 - device_load_dict[d])
        available_flops.append(af)

    # Build bandwidth matrix (bytes/sec)
    bandwidth_matrix = np.zeros((num_devices, num_devices))
    for (d1, d2), bw in device_bandwidth_dict.items():
        i1 = device_to_index[d1]
        i2 = device_to_index[d2]
        # Convert MB/s to bytes/sec
        bandwidth_matrix[i1, i2] = bw * 1024 * 1024 / 8

    # 修改：新的DP状态定义 - 最小化瓶颈时间
    # dp[i][k][mask][d_idx] = 处理前i层，使用k个片段，设备掩码为mask，最后片段在设备d_idx时的最小瓶颈时间
    INF = float('inf')
    dp = [[[{} for _ in range(num_devices)] for _ in range(num_devices + 1)] for _ in range(L + 1)]
    prev = [[[{} for _ in range(num_devices)] for _ in range(num_devices + 1)] for _ in range(L + 1)]

    # Memory constraint
    MAX_MEMORY_PER_DEVICE = 70 * 1024 * 1024  # 200MB in bytes

    # Initialize for k=1 (第一个片段)
    for d_idx in range(num_devices):
        mask = 1 << d_idx
        for i in range(1, L + 1):
            # Check memory constraint for the first segment
            segment_memory = cum_memory[i] - cum_memory[0]
            if segment_memory > MAX_MEMORY_PER_DEVICE:
                continue  # Skip if memory exceeds constraint

            comp_time = cum_flops[i] / available_flops[d_idx]
            # 对于第一个片段，瓶颈时间就是计算时间（没有通信）
            dp[i][1][d_idx][mask] = comp_time
            prev[i][1][d_idx][mask] = (0, -1, 0)  # (j, prev_d_idx, prev_mask)

    # Iterate for k=2 to num_devices
    for k in range(2, num_devices + 1):
        for i in range(k, L + 1):
            for d_idx in range(num_devices):
                for j in range(k - 1, i):
                    for prev_d_idx in range(num_devices):
                        for prev_mask, prev_bottleneck in dp[j][k - 1][prev_d_idx].items():
                            if prev_bottleneck == INF:
                                continue

                            # Check if current device is already used
                            if prev_mask & (1 << d_idx):
                                continue

                            # Check memory constraint for current segment [j, i)
                            segment_memory = cum_memory[i] - cum_memory[j]
                            if segment_memory > MAX_MEMORY_PER_DEVICE:
                                continue  # Skip if memory exceeds constraint

                            # Calculate transmission time
                            size_data = size_arr[j - 1]*8  # bytes
                            # bw = bandwidth_matrix[prev_d_idx][d_idx]  # bytes/sec
                            bw = 1e9
                            trans_time = size_data / bw if bw > 0 else 0

                            # Calculate computation time for the segment
                            flops_segment = cum_flops[i] - cum_flops[j]
                            comp_time_segment = flops_segment / available_flops[d_idx]

                            # 修改：新的状态转移 - 最小化瓶颈时间
                            # 当前片段的总时间 = 计算时间 + 通信时间
                            current_segment_time = comp_time_segment + trans_time
                            # 新的瓶颈时间是之前瓶颈时间和当前片段时间的最大值
                            new_bottleneck = max(prev_bottleneck, current_segment_time)

                            # Update mask
                            new_mask = prev_mask | (1 << d_idx)

                            # Update dp if this gives a better bottleneck
                            if new_mask not in dp[i][k][d_idx] or new_bottleneck < dp[i][k][d_idx][new_mask]:
                                dp[i][k][d_idx][new_mask] = new_bottleneck
                                prev[i][k][d_idx][new_mask] = (j, prev_d_idx, prev_mask)

    # Find minimum bottleneck time for k=num_devices and i=L with all devices used
    min_bottleneck = INF
    best_d_idx = None
    best_mask = None
    all_devices_mask = (1 << num_devices) - 1

    for d_idx in range(num_devices):
        for mask, bottleneck_val in dp[L][num_devices][d_idx].items():
            if mask == all_devices_mask and bottleneck_val < min_bottleneck:
                min_bottleneck = bottleneck_val
                best_d_idx = d_idx
                best_mask = mask

    if min_bottleneck == INF:
        raise ValueError(
            "No valid solution found. Check if model has enough layers, devices are sufficient, and memory constraints can be satisfied.")

    # Backtrack to get cut points and device assignment
    current_i = L
    current_k = num_devices
    current_d = best_d_idx
    current_mask = best_mask
    cut_points = []  # Layer indices after which to cut (0-indexed)
    device_assignment = [current_d]  # Device indices for segments

    while current_k > 1:
        j, prev_d, prev_mask = prev[current_i][current_k][current_d][current_mask]
        cut_points.append(j - 1)
        device_assignment.append(prev_d)
        current_i = j
        current_k -= 1
        current_d = prev_d
        current_mask = prev_mask

    cut_points.reverse()
    device_assignment.reverse()
    device_names = [index_to_device[idx] for idx in device_assignment]

    return cut_points, device_names, min_bottleneck


def calculate_segment_info(df, cut_points, device_names, device_flops, device_load_dict, device_bandwidth_dict):
    """
    计算切割后每个片段的详细信息

    参数:
        df: 包含模型层信息的DataFrame
        cut_points: 切割点列表（层索引，0-indexed）
        device_names: 设备分配列表

    返回:
        segments: 字典列表，每个字典包含一个片段的详细信息
    """
    # 确保切割点和设备数量匹配（5个片段需要4个切割点）
    num_segments = len(cut_points) + 1
    if len(device_names) != num_segments:
        raise ValueError(f"设备数量({len(device_names)})与片段数量({num_segments})不匹配")

    segments = []
    total_layers = len(df)

    # 确定每个片段的起始和结束层索引
    segment_boundaries = [0] + [cp + 1 for cp in cut_points] + [total_layers]
    total_time = 0
    total_comm = 0
    segment_times = []  # 记录每个片段的时间用于计算瓶颈

    MAX_MEMORY_PER_DEVICE = 70 * 1024 * 1024  # 1000MB in bytes
    for i in range(num_segments):
        start_idx = segment_boundaries[i]
        end_idx = segment_boundaries[i + 1] - 1  # 包含结束层

        # 提取该片段的所有层
        segment_layers = df.iloc[start_idx:end_idx + 1]

        # 计算总内存占用（所有层的总内存需求之和）
        total_memory_usage = segment_layers['weight_memory'].sum() + segment_layers['bias_memory'].sum() + \
                             segment_layers['size'].max()

        # 检查内存约束
        if total_memory_usage > MAX_MEMORY_PER_DEVICE:
            print(f"警告: 片段 {i + 1} 内存占用 {total_memory_usage / (1024 * 1024):.2f}MB 超过限制")

        # 获取输入和输出张量大小
        if i == 0:
            # 第一个片段的输入是模型的输入
            input_tensor_size = df.iloc[0]['size'] if not df.empty else 0
        else:
            # 其他片段的输入是前一个片段的输出
            input_tensor_size = df.iloc[segment_boundaries[i] - 1]['size']

        # 输出张量大小是该片段最后一层的输出
        output_tensor_size = df.iloc[end_idx]['size']

        # 计算该片段的FLOPs总量
        total_flops = segment_layers['flops'].sum()

        # 获取分配的设备
        assigned_device = device_names[i]
        # 计算处理时间
        effective_flops = device_flops[assigned_device] * (1 - device_load_dict[assigned_device])
        compute_time = total_flops / effective_flops if effective_flops > 0 else float('inf')

        # 计算通信时间
        if i == num_segments - 1:
            comm_time = 0
        else:
            to_dev = device_names[i + 1]
            bw_mbps = device_bandwidth_dict.get((assigned_device, to_dev), 0)
            # comm_time = output_tensor_size * 8 / (bw_mbps * 1e6*4) if bw_mbps > 0 else 0
            comm_time = output_tensor_size * 8 / 1e9 if bw_mbps > 0 else 0

            total_comm += output_tensor_size

        segment_total_time = compute_time + comm_time
        segment_times.append(compute_time)
        segment_times.append(comm_time)

        total_time += segment_total_time

        # 创建片段信息字典
        segment_info = {
            'segment_id': i + 1,
            'start_layer': start_idx,
            'end_layer': end_idx,
            'num_layers': len(segment_layers),
            'total_flops': total_flops,
            'total_memory_usage': total_memory_usage,  # 字节
            'input_tensor_size': input_tensor_size,  # 字节
            'output_tensor_size': output_tensor_size,  # 字节
            'assigned_device': assigned_device,
            'compute_time': compute_time,
            'comm_time': comm_time,
            'total_time': segment_total_time,
            'memory_usage_mb': total_memory_usage / (1024 * 1024),  # 添加MB单位的内存使用
        }

        segments.append(segment_info)

    # 计算瓶颈时间（最慢片段的时间）
    bottleneck_time = max(segment_times) if segment_times else 0
    memory_ratios = []
    for stats in segments:
        memory_ratio = stats['total_memory_usage'] / (70 * 1024 ** 2)
        memory_ratios.append(memory_ratio)
    print(f'memory_ratios{memory_ratios}')
    mem_over = np.std(memory_ratios) if memory_ratios else 0

    # 负载均衡（计算时间方差）
    compute_times = [stats['compute_time'] for stats in segments]
    if len(compute_times) > 1:
        compute_var = np.std(compute_times)
    else:
        compute_var = 0

    return total_time, bottleneck_time, total_comm, mem_over, compute_var, segments


if __name__ == "__main__":
    device_flops = {
        'b01_1': 472e9,
        'b01_2': 472e9,
        'b01_3': 472e9,
        'b01_4': 472e9,
        'orin_nano': 1310e9,
        'orin_nx': 1880e9,
    }

    model = resnet152()
    fx = symbolic_trace(model)
    ShapeProp(fx).propagate(torch.randn(1, 3, 224, 224))
    df = profile_and_tabulate(model)

    print(f"Model has {len(df)} layers")
    delay = []
    bottleneck_times = []
    comm = []
    memory = []
    compute = []
    device_data = []

    for period in range(0, 1):
        data1 = pd.read_csv('bandwidth_load/device_load_table_100_periods.csv', index_col=0)
        row_data = data1.iloc[period]

        # 构造字典
        device_load_dict = row_data.to_dict()
        data2 = pd.read_csv('bandwidth_load/device_bandwidth_table_100_periods.csv')

        # 过滤对应 period 的数据
        period_df = data2[data2['period'] == period]
        device_bandwidth_dict = {}
        for _, row in period_df.iterrows():
            key = row['from_device'], row['to_device']
            device_bandwidth_dict[key] = float(row['bandwidth_mbps'])

        start_time = time.time()
        # 使用新的最小化瓶颈时间的函数
        cut_points, device_names, min_bottleneck = find_optimal_cut_minimize_bottleneck(
            df, device_flops, device_load_dict, device_bandwidth_dict)
        end_time = time.time()

        print(f'运行DP花费{end_time - start_time}秒')
        print("Cut points (layer indices):", cut_points)
        print("Device assignment:", device_names)
        print("Estimated minimum bottleneck time:", min_bottleneck, "seconds")

    #     total_time, bottleneck_time, total_comm, mem_over, compute_var, segments_info = calculate_segment_info(
    #         df, cut_points, device_names, device_flops, device_load_dict, device_bandwidth_dict)
    #
    #     delay.append(total_time)
    #     bottleneck_times.append(bottleneck_time)
    #     comm.append(total_comm)
    #     memory.append(mem_over)
    #     compute.append(compute_var)
    #     device_data.append(segments_info)
    #
    #     print(
    #         f"Total time: {total_time}, Bottleneck: {bottleneck_time}, Comm: {total_comm}, Mem std: {mem_over}, Compute std: {compute_var}")
    #     # print(f'Segments info: {segments_info}')
    #
    # periods = len(delay)
    # print(f"Average - Total time: {sum(delay) / periods}, Bottleneck: {sum(bottleneck_times) / periods}, "
    #       f"Comm: {sum(comm) / periods}, Mem std: {sum(memory) / periods}, Compute std: {sum(compute) / periods}")
    # print(device_data)