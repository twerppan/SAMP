import statistics
import time
from torchvision.models import resnet50, ResNet50_Weights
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

WEIGHTS = {
    'delay': 0.3,  # 流水线时长权重
    'comm': 0.2,  # 总通信量权重
    'mem_over': 0.3,  # 内存占用标准差权重
    'compute_var': 0.2  # 计算时间方差权重
}

# 设备内存限制 (4GB)
MEMORY_LIMIT = 4 * 1024 ** 3  # 字节


def normalize_metrics(delay, comm, mem_std, compute_std):
    """归一化四个指标到[0,1]范围"""
    # 延迟：假设最大延迟为10秒（可以根据实际情况调整）
    max_delay = 0.15
    norm_delay = min(delay / max_delay, 1.0)

    # 通信量：假设最大通信量为1GB
    max_comm = 5 * 1024 ** 2  # 1GB
    norm_comm = min(comm / max_comm, 1.0)

    # 内存标准差：假设最大为0.5（内存使用率标准差）
    max_mem_std = 0.01
    norm_mem_std = min(mem_std / max_mem_std, 1.0)

    # 计算时间标准差：假设最大为2秒
    max_compute_std = 0.01
    norm_compute_std = min(compute_std / max_compute_std, 1.0)

    return norm_delay, norm_comm, norm_mem_std, norm_compute_std


def calculate_weighted_sum(state, normalize=True):
    """计算加权和目标函数值，可选择是否归一化"""
    # 计算内存使用标准差
    mem_usage = [m for m in state['mem_usage'] if m > 0]
    mem_std = np.std(mem_usage) if mem_usage else 0

    # 计算计算时间标准差
    compute_times = [t for t in state['compute_times'] if t > 0]
    compute_std = np.std(compute_times) if compute_times else 0

    if normalize:
        # 归一化指标
        norm_delay, norm_comm, norm_mem_std, norm_compute_std = normalize_metrics(
            state['total_delay'], state['total_comm'], mem_std, compute_std
        )

        # 使用归一化后的值计算加权和
        weighted_sum = (
                WEIGHTS['delay'] * norm_delay +
                WEIGHTS['comm'] * norm_comm +
                WEIGHTS['mem_over'] * norm_mem_std +
                WEIGHTS['compute_var'] * norm_compute_std
        )

        # 保存归一化前的原始值，便于后续展示
        state['original_metrics'] = {
            'delay': state['total_delay'],
            'comm': state['total_comm'],
            'mem_std': mem_std,
            'compute_std': compute_std
        }
    else:
        # 不使用归一化（保持原有逻辑）
        weighted_sum = (
                WEIGHTS['delay'] * state['total_delay'] +
                WEIGHTS['comm'] * state['total_comm'] +
                WEIGHTS['mem_over'] * mem_std +
                WEIGHTS['compute_var'] * compute_std
        )

    state['weighted_sum'] = weighted_sum
    return state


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
            'bias_memory': bias_mem
        })

    df = pd.DataFrame(rows)
    df['total_memory'] = df['size'] + df['weight_memory'] + df['bias_memory']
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


def find_optimal_cut_multi_objective(df, device_flops, device_load_dict, device_bandwidth_dict):
    L = len(df)
    if L < 7:
        raise ValueError("Model has fewer than 7 layers, cannot split into 7 parts.")

    # 预计算累积FLOPs和内存使用
    cum_flops = [0] * (L + 1)
    cum_memory = [0] * (L + 1)
    for i in range(1, L + 1):
        cum_flops[i] = cum_flops[i - 1] + df.iloc[i - 1]['flops']
        cum_memory[i] = cum_memory[i - 1] + df.iloc[i - 1]['total_memory']

    size_arr = df['size'].values  # 输出大小（字节）

    devices = list(device_flops.keys())
    num_devices = len(devices)
    device_to_index = {dev: idx for idx, dev in enumerate(devices)}
    index_to_device = {idx: dev for dev, idx in device_to_index.items()}

    # 预计算每个设备的可用FLOPs
    available_flops = []
    for d in devices:
        af = device_flops[d] * (1 - device_load_dict[d])
        available_flops.append(af)

    # 构建带宽矩阵（字节/秒）
    bandwidth_matrix = np.zeros((num_devices, num_devices))
    for (d1, d2), bw in device_bandwidth_dict.items():
        i1 = device_to_index[d1]
        i2 = device_to_index[d2]
        bandwidth_matrix[i1, i2] = bw * 1024 * 1024  # 从MB/s转换为字节/秒

    # 初始化动态规划状态
    INF = float('inf')

    # 使用新的状态结构
    # dp[i][mask] = 字典，键为已使用的片段数k，值为状态信息
    dp = [defaultdict(dict) for _ in range(L + 1)]

    # 初始化k=1的状态 - 修正：第一个片段不应该有切割点
    for d_idx in range(num_devices):
        mask = 1 << d_idx
        for i in range(1, L + 1):
            # 计算内存使用
            mem_usage = cum_memory[i] - cum_memory[0]

            # 检查内存限制
            if mem_usage > MEMORY_LIMIT:
                continue

            # 计算计算时间
            comp_time = cum_flops[i] / available_flops[d_idx]

            # 初始化状态 - 修正：第一个片段没有切割点
            state = {
                'k': 1,
                'weighted_sum': 0,
                'total_delay': comp_time,
                'total_comm': 0,
                'mem_usage': [0] * num_devices,
                'compute_times': [0] * num_devices,
                'device_order': [d_idx],  # 记录设备分配顺序
                'cut_points': [],  # 第一个片段没有切割点，空列表
                'prev_i': 0,
                'prev_mask': 0
            }
            state['mem_usage'][d_idx] = mem_usage
            state['compute_times'][d_idx] = comp_time

            # 计算加权和
            state = calculate_weighted_sum(state, normalize=True)
            dp[i][mask] = {1: state}

    # 迭代k=2到7
    for k in range(2, 8):
        for i in range(k, L + 1):
            for j in range(k - 1, i):
                for prev_mask, prev_states in dp[j].items():
                    if k - 1 not in prev_states:
                        continue
                    prev_state = prev_states[k - 1]
                    if prev_state['weighted_sum'] == INF:
                        continue

                    for d_idx in range(num_devices):
                        # 检查设备是否已被使用
                        if prev_mask & (1 << d_idx):
                            continue

                        # 计算当前片段的内存使用
                        segment_memory = cum_memory[i] - cum_memory[j]

                        # 检查内存限制
                        if segment_memory > MEMORY_LIMIT:
                            continue

                        # 更新内存使用
                        new_mem_usage = prev_state['mem_usage'].copy()
                        new_mem_usage[d_idx] = segment_memory

                        # 计算计算时间
                        comp_time = (cum_flops[i] - cum_flops[j]) / available_flops[d_idx]

                        # 更新计算时间
                        new_compute_times = prev_state['compute_times'].copy()
                        new_compute_times[d_idx] = comp_time

                        # 计算通信时间和通信量
                        comm_data = size_arr[j - 1]  # 字节
                        # 找到前一个片段的设备索引（最后一个分配的设备）
                        prev_d_idx = prev_state['device_order'][-1] if prev_state['device_order'] else -1

                        if prev_d_idx >= 0:
                            bw = bandwidth_matrix[prev_d_idx][d_idx]  # 字节/秒
                            comm_time = comm_data / bw if bw > 0 else 0
                        else:
                            comm_time = 0

                        # 更新总时间和总通信量
                        total_delay = prev_state['total_delay'] + comp_time + comm_time
                        total_comm = prev_state['total_comm'] + comm_data

                        # 创建新状态 - 修正：添加切割点j（从第j层开始新的片段）
                        new_mask = prev_mask | (1 << d_idx)
                        new_state = {
                            'k': k,
                            'weighted_sum': INF,
                            'total_delay': total_delay,
                            'total_comm': total_comm,
                            'mem_usage': new_mem_usage,
                            'compute_times': new_compute_times,
                            'device_order': prev_state['device_order'] + [d_idx],  # 添加新设备
                            'cut_points': prev_state['cut_points'] + [j],  # 添加新切割点（从j开始新片段）
                            'prev_i': j,
                            'prev_mask': prev_mask
                        }

                        # 计算加权和
                        new_state = calculate_weighted_sum(new_state, normalize=True)

                        # 更新动态规划状态
                        if new_mask not in dp[i]:
                            dp[i][new_mask] = {}

                        if k not in dp[i][new_mask] or new_state['weighted_sum'] < dp[i][new_mask][k]['weighted_sum']:
                            dp[i][new_mask][k] = new_state

    # 找到最佳解（k=7，使用所有设备）
    best_state = None
    best_value = INF
    all_devices_mask = (1 << num_devices) - 1

    for mask, states in dp[L].items():
        if mask == all_devices_mask and 7 in states:
            state = states[7]
            if state['weighted_sum'] < best_value:
                best_value = state['weighted_sum']
                best_state = state

    if best_state is None:
        # 如果找不到使用所有7个设备的解，尝试使用6个设备
        for mask, states in dp[L].items():
            if bin(mask).count("1") == 6 and 6 in states:  # 使用6个设备
                state = states[6]
                if state['weighted_sum'] < best_value:
                    best_value = state['weighted_sum']
                    best_state = state

        if best_state is None:
            raise ValueError("No valid solution found. Check if model has enough layers and devices are sufficient.")

    # 直接从最佳状态获取切割点和设备分配
    cut_points = best_state['cut_points']
    device_assignment = best_state['device_order']

    # 修正：确保切割点从第一层开始，过滤掉0（如果有的话）
    # 切割点应该表示每个新片段的开始层索引
    cut_points = [cp for cp in cut_points if cp > 0]  # 移除0切割点
    device_names = [index_to_device[idx] for idx in device_assignment]

    return cut_points, device_names, best_state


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
    # 确保切割点和设备数量匹配（7个片段需要6个切割点）
    num_segments = len(cut_points) + 1
    if len(device_names) != num_segments:
        raise ValueError(f"设备数量({len(device_names)})与片段数量({num_segments})不匹配")

    segments = []
    total_layers = len(df)

    # 确定每个片段的起始和结束层索引
    segment_boundaries = [0] + [cp + 1 for cp in cut_points] + [total_layers]
    total_time = 0
    total_comm = 0
    for i in range(num_segments):
        start_idx = segment_boundaries[i]
        end_idx = segment_boundaries[i + 1] - 1  # 包含结束层

        # 提取该片段的所有层
        segment_layers = df.iloc[start_idx:end_idx + 1]

        # 计算总内存占用（所有层的总内存需求之和）
        total_memory_usage = segment_layers['total_memory'].sum()

        # 获取输入和输出张量大小
        # 输入张量大小是前一个片段的输出，或者是第一个片段的输入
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
        total_time += compute_time
        # 计算通信时间
        if i == num_segments - 1:
            comm_time = 0
        else:
            to_dev = device_names[i + 1]
            bw_mbps = device_bandwidth_dict.get((assigned_device, to_dev), 0)
            comm_time = output_tensor_size * 8 / (bw_mbps * 1e6)
            total_comm += output_tensor_size
        print(f'传输张量：{output_tensor_size}')
        print(f'该阶段通信时间: {comm_time}')
        total_time += comm_time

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
        }

        segments.append(segment_info)
    memory_ratios = []
    for stats in segments:
        memory_ratio = stats['total_memory_usage'] / (4 * 1024 ** 3)
        memory_ratios.append(memory_ratio)
    print(f'memory_ratios{memory_ratios}')
    mem_over = np.std(memory_ratios) if memory_ratios else 0

    # 目标4: 负载均衡（计算时间方差）
    compute_times = [stats['compute_time'] for stats in segments]
    if len(compute_times) > 1:
        compute_var = np.std(compute_times)
    else:
        compute_var = 0
    return total_time, total_comm, mem_over, compute_var, segments


if __name__ == "__main__":
    device_flops = {
        'b01_1': 472e9,
        'b01_2': 472e9,
        'b01_3': 472e9,
        'orin_nano': 1310e9,
        'orin_nx': 1880e9,
    }


    model = resnet50()
    fx = symbolic_trace(model)
    ShapeProp(fx).propagate(torch.randn(1, 3, 224, 224))
    df = profile_and_tabulate(model)
    print(f"Model has {len(df)} layers")
    delay = []
    comm = []
    memory = []
    compute = []
    device_data = []
    for period in range(1,2):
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
        cut_points, device_names, best_state = find_optimal_cut_multi_objective(df, device_flops, device_load_dict,
                                                                                device_bandwidth_dict)
        end_time = time.time()
        print(f'运行DP花费{end_time - start_time}秒')

        print("Cut points (layer indices):", cut_points)
        print("Device assignment:", device_names)
        # print("Weighted sum:", best_state['weighted_sum'])

    # # 展示归一化前的原始指标
    # if 'original_metrics' in best_state:
    #     orig = best_state['original_metrics']
    #     print("Original metrics (before normalization):")
    #     print(f"  Total delay: {orig['delay']:.6f} seconds")
    #     print(f"  Total communication: {orig['comm'] / (1024 ** 2):.2f} MB")  # 转换为MB
    #     print(f"  Memory usage std: {orig['mem_std'] / (1024 ** 3):.6f} GB")  # 转换为GB
    #     print(f"  Compute time std: {orig['compute_std']:.6f} seconds")
    # else:
    #     print("Total delay:", best_state['total_delay'])
    #     print("Total communication:", best_state['total_comm'])
    #     print("Memory usage std:", np.std([m for m in best_state['mem_usage'] if m > 0]))
    #     print("Compute times std:", np.std([t for t in best_state['compute_times'] if t > 0]))

        total_time, total_comm, mem_over, compute_var, segments_info = calculate_segment_info(df, cut_points, device_names,
                                                                                          device_flops,
                                                                                          device_load_dict,
                                                                                          device_bandwidth_dict)
        delay.append(total_time)
        comm.append(total_comm)
        memory.append(mem_over)
        compute.append(compute_var)
        device_data.append(segments_info)
        print(total_time,total_comm,mem_over,compute_var)
    periods = len(delay)
    print(sum(delay) / periods, sum(comm) / periods, sum(memory) / periods, sum(compute) / periods)
    print(f'device_data:{device_data}')
    # bucket = {}  # jetson1: [t1, t2, ...]
    # for sub in device_data:  # 100 个子列表
    #     for d in sub:  # 每个子列表 7 个字典
    #         dev = d['assigned_device']
    #         bucket.setdefault(dev, []).append(d['compute_time'])
    #
    # # 2. 算均值并生成结果
    # result = [
    #     {'assigned_device': dev, 'compute_time': statistics.mean(times)}
    #     for dev, times in bucket.items()
    # ]
    # print(result)

    # print(
    #     f"Validation - Total time: {total_time:.6f}s, Total comm: {total_comm / (1024 ** 2):.2f}MB, Memory std: {mem_over:.6f}, Compute std: {compute_var:.6f}s")
    # print(f'Segments info: {segments_info}')