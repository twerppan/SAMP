import math
import time
from torchvision.models import resnet50, ResNet50_Weights, resnet152, ResNet152_Weights,mobilenet_v3_large,efficientnet_b0,vgg19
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
import math
from typing import List, Dict, Tuple, Any
import numpy as np

# 成本参数（根据论文）
MEMORY_COST_PER_GB_PER_SEC = 1.667e-5  # $1.667 × 10^(-5) per GB per second
COMMUNICATION_COST_PER_GB = 2.4e-7  #

# 假设设备计算能力（用于将FLOPs转换为执行时间）
DEVICE_FLOPS = 1.18e12  # 1.18 TFLOPS，根据你的代码中 flops/1180e9 推断
NETWORK_BANDWIDTH = 3e9  # 1 Gbps = 125 MB/s

# ---浮点数计算模块---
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


# ---浮点数计算方法---
def flops_function(fn, out_shape):
    elems = int(torch.tensor(out_shape).prod())
    if fn in (F.relu,): return elems
    if fn in (torch.add,): return elems
    return 0


# ---收集每一层内存消耗、计算量消耗、张量形状、是否可以切割，形成df表存储数据---
def profile_and_tabulate_mopar(model, input_shape=(1, 3, 224, 224)):
    fx_net = symbolic_trace(model)  # 转换为静态计算图
    input_tensor = torch.randn(input_shape)
    ShapeProp(fx_net).propagate(input_tensor)  # 前向传播记录各节点输出维度

    # 收集权重矩阵和偏置的内存需求
    weight_memory = {}
    bias_memory = {}
    for name, module in fx_net.named_modules():
        if isinstance(module, (
        nn.Conv2d, nn.Linear, nn.BatchNorm1d, nn.BatchNorm2d)):  # 此暂时只考虑卷积、线性、Bn的权重参数，transformer、Embedding后续在考虑
            # 权重矩阵的内存需求（字节）
            weight_memory[name] = module.weight.numel() * 4  # 假设为float32位4字节
            # 偏置的内存需求（字节）
            if module.bias is not None:
                bias_memory[name] = module.bias.numel() * 4
            else:
                bias_memory[name] = 0

    rows, nodes = [], list(fx_net.graph.nodes)

    # 先收集所有节点的内存信息
    memory_info = []
    for idx, node in enumerate(nodes):
        tm = node.meta.get('tensor_meta')
        shape = tuple(tm.shape) if tm else None  # 获取形状信息
        if node.op == 'call_module':
            mod = fx_net.get_submodule(node.target)
            f = flops_module(mod, shape) if shape else 0  # 根据节点类型计算浮点计算量
            weight_mem = weight_memory.get(node.target, 0)  # 从预存字典获取内存需求
            bias_mem = bias_memory.get(node.target, 0)
        elif node.op == 'call_function':
            f = flops_function(node.target, shape) if shape else 0
            weight_mem = 0
            bias_mem = 0
        else:
            f = 0
            weight_mem = 0
            bias_mem = 0

        # 激活值内存需求（假设为float32）
        activation_mem = int(torch.tensor(shape).prod()) * 4  if shape else 0#5%数据压缩率

        # 计算总内存占用（激活值+权重+偏置）
        total_mem = activation_mem + weight_mem + bias_mem
        memory_info.append(total_mem)

        next_edge = (node.name, nodes[idx + 1].name) if idx + 1 < len(nodes) else None

        rows.append({
            'idx': idx,
            'node': node.name,
            'shape': shape,
            'size': activation_mem*0.25,  # 激活值内存需求
            'flops': f,
            'edge_to_next': next_edge,
            'weight_memory': weight_mem,  # 权重内存需求
            'bias_memory': bias_mem  # 偏置内存需求
        })

    # 根据内存占用差异计算is_cut
    for idx in range(len(rows) - 1):
        current_mem = memory_info[idx]
        next_mem = memory_info[idx + 1]

        # 计算相对差异（使用最大值作为分母）
        if current_mem == 0 and next_mem == 0:
            diff_ratio = 0
        elif max(current_mem, next_mem) == 0:
            diff_ratio = 0
        else:
            diff_ratio = abs(current_mem - next_mem) / max(current_mem, next_mem)

        # 如果差异小于等于5%，则标记为False（不切割），否则为True（切割）
        rows[idx]['is_cut'] = diff_ratio > 0.3

    # 最后一层默认为True（切割点）
    if rows:
        rows[-1]['is_cut'] = True

    df = pd.DataFrame(rows)
    df['flops (MFLOPs)'] = df['flops'] / 1e6
    # 总内存需求（激活值 + 权重 + 偏置）
    df['total_memory'] = df['size'] + df['weight_memory'] + df['bias_memory']

    # 重新排列列顺序，确保is_cut在正确的位置
    return df[
        ['idx', 'node', 'shape', 'size', 'weight_memory', 'bias_memory', 'total_memory', 'flops (MFLOPs)', 'is_cut',
         'edge_to_next']]


# ---构建得到关键边后的逻辑块---
def build_logic_blocks(fx_net):
    """构建逻辑块：根据is_cut标记将节点合并为块  返回逻辑块列表，每个块为节点名列表"""
    # 构建 FX 图的 DAG
    G = nx.DiGraph()
    for n in fx_net.graph.nodes:
        G.add_node(n.name)
    for n in fx_net.graph.nodes:
        for inp in n.all_input_nodes:
            G.add_edge(inp.name, n.name)

    # 首先获取df以得到is_cut信息
    # 这里我们需要修改：build_logic_blocks应该接收df作为参数
    # 但为了保持接口不变，我们可以创建一个新的函数或者修改调用方式
    # 暂时先这样实现，稍后在main函数中调整
    nodes = list(fx_net.graph.nodes)

    # 由于我们需要df中的is_cut信息，这里需要重新计算
    # 更好的做法是将df作为参数传入
    # 我们先创建一个临时的方法
    model = fx_net
    if hasattr(fx_net, 'model'):
        model = fx_net.model

    df = profile_and_tabulate_mopar(model)

    # 创建节点名到is_cut的映射
    is_cut_dict = {}
    for _, row in df.iterrows():
        is_cut_dict[row['node']] = row['is_cut']

    # 将连续节点按is_cut进行分块
    blocks = []
    current = []
    for idx, node in enumerate(nodes):
        current.append(node.name)
        # 如果当前节点的is_cut为True，则当前块结束
        if is_cut_dict.get(node.name, True):  # 默认为True，即切割
            blocks.append(current)
            current = []

    # 如果还有剩余的节点，添加到最后一个块
    if current:
        # 如果blocks为空，直接添加
        if not blocks:
            blocks.append(current)
        else:
            # 否则合并到最后一个块
            blocks[-1].extend(current)

    return blocks
def preprocess_blocks(logic_blocks, df, input_size=0):
    """预处理逻辑块信息（支持分支结构）"""
    # 步骤1: 构建块级DAG
    block_edges = []
    block_to_index = {}
    node_to_block = {}

    # 建立节点到块的映射
    for block_idx, block in enumerate(logic_blocks):
        block_to_index[tuple(block)] = block_idx
        for node in block:
            node_to_block[node] = block_idx

    # 构建块间连接关系
    for i in range(len(logic_blocks)):
        current_block = logic_blocks[i]
        last_node = current_block[-1]

        # 查找当前块最后一个节点的所有后继节点
        last_node_row = df[df['node'] == last_node].iloc[0]
        if last_node_row['edge_to_next'] is None:
            continue

        successor_node = last_node_row['edge_to_next'][1]
        if successor_node in node_to_block:
            successor_block_idx = node_to_block[successor_node]
            if successor_block_idx != i:  # 避免自环
                block_edges.append((i, successor_block_idx))

    # 步骤2: 计算每个块的内部峰值和输出大小
    block_peaks = []
    block_output_sizes = []

    for block in logic_blocks:
        block_df = df[df['node'].isin(block)].sort_values('idx')

        if block_df.empty:
            block_peaks.append(0)
            block_output_sizes.append(0)
            continue

        # 计算块内峰值激活（考虑输入-输出叠加）
        intra_peak = 0
        prev_output = input_size if block == logic_blocks[0] else 0

        for _, row in block_df.iterrows():
            # 节点计算时瞬时内存 = 输入激活 + 输出激活
            instant_activation = prev_output + row['size']
            if instant_activation > intra_peak:
                intra_peak = instant_activation
            prev_output = row['size']  # 当前输出成为下一节点的输入

        block_peaks.append(intra_peak)
        block_output_sizes.append(block_df.iloc[-1]['size'])

    # 步骤3: 处理分支结构
    block_info = []

    for block_idx, block in enumerate(logic_blocks):
        block_df = df[df['node'].isin(block)]

        # 查找当前块的所有直接后继块
        successors = [v for u, v in block_edges if u == block_idx]

        if len(successors) > 1:  # 存在分支
            # 计算每个分支的峰值内存
            branch_peaks = [block_peaks[succ_idx] for succ_idx in successors]

            # 并行峰值 = 当前块输出 + 所有分支峰值之和
            parallel_peak = block_output_sizes[block_idx] + sum(branch_peaks)

            # 最终峰值 = max(块内峰值, 并行峰值)
            peak_activation = max(block_peaks[block_idx], parallel_peak)
        else:
            peak_activation = block_peaks[block_idx]  # 无分支使用块内峰值

        # 计算块的起始和结束层索引
        start_layer = block_df['idx'].min()
        end_layer = block_df['idx'].max()

        # 计算块的其他信息
        total_flops = block_df['flops (MFLOPs)'].sum() * 1e6
        weight_mem = block_df['weight_memory'].sum()
        bias_mem = block_df['bias_memory'].sum()
        output_size = block_output_sizes[block_idx]

        block_info.append({
            'flops': total_flops,
            'weight_mem': weight_mem,
            'bias_mem': bias_mem,
            'peak_activation': peak_activation,
            'output_size': output_size,
            'total_memory': weight_mem + bias_mem + peak_activation,
            'start_layer': start_layer,
            'end_layer': end_layer
        })

    return block_info


def dynamic_programming_partition(block_info, memory_cost_per_gb_per_sec=MEMORY_COST_PER_GB_PER_SEC,
                                  communication_cost_per_gb=COMMUNICATION_COST_PER_GB,
                                  device_flops=DEVICE_FLOPS):
    """
    动态规划算法寻找最优垂直切割点（算法1的第7-18行）

    参数:
    - block_info: 预处理后的逻辑块信息列表
    - memory_cost_per_gb_per_sec: 内存成本（$/GB/秒）
    - communication_cost_per_gb: 通信成本（$/GB）
    - device_flops: 设备计算能力（FLOPS）

    返回:
    - split_points: 最优切割点列表
    - min_total_cost: 最小总成本
    - dp: 动态规划表
    - backtrack: 回溯表
    """

    n = len(block_info)
    if n == 0:
        return [], 0, [], []

    # 步骤1: 计算每个块的计算成本和通信成本
    # 计算成本 = 内存分配 × 执行时间 × 内存单位成本
    # 通信成本 = 传输数据量 × 通信单位成本

    # 准备数据
    block_compute_costs = []  # 每个块的计算成本
    block_execution_times = []  # 每个块的执行时间
    block_memory_allocations = []  # 每个块的内存分配（字节）
    block_output_sizes = []  # 每个块的输出数据大小（字节）

    for block in block_info:
        # 计算执行时间（秒）= FLOPs / 设备FLOPS
        exec_time = block['flops'] / device_flops
        block_execution_times.append(exec_time)

        # 内存分配 = 峰值激活内存 + 权重内存 + 偏置内存（转换为GB）
        memory_gb = block['total_memory'] / 1e9  # 字节转换为GB

        # 计算成本 = 内存分配(GB) × 执行时间(秒) × 内存单位成本($/GB/秒)
        compute_cost = memory_gb * exec_time * memory_cost_per_gb_per_sec
        block_compute_costs.append(compute_cost)

        # 记录内存分配（GB）和输出大小（GB）
        block_memory_allocations.append(memory_gb)
        block_output_sizes.append(block['output_size'] / 1e9)  # 字节转换为GB

    # 步骤2: 初始化动态规划表
    # dp[i] 表示处理前i个块的最小总成本
    dp = [float('inf')] * (n + 1)
    dp[0] = 0  # 没有块时的成本为0

    # backtrack[i] 记录到达第i个块时的最优分割点
    backtrack = [-1] * (n + 1)

    # split_points数组，记录每个块的最优切割点
    optimal_split_points = [[] for _ in range(n + 1)]

    # 步骤3: 动态规划计算最小成本
    for i in range(1, n + 1):
        # 考虑从第j个块到第i个块作为一个切片（0-indexed）
        for j in range(0, i):
            # 计算从j到i-1这个切片的计算成本
            # 这个切片的最大内存分配 = max(block_memory_allocations[j:i])
            slice_memory_gb = max(block_memory_allocations[j:i])
            # 这个切片的执行时间 = sum(block_execution_times[j:i])
            slice_exec_time = sum(block_execution_times[j:i])
            # 计算成本
            slice_compute_cost = slice_memory_gb * slice_exec_time * memory_cost_per_gb_per_sec

            # 通信成本（如果j>0，需要从上一个切片传输数据）
            communication_cost = 0
            if j > 0:
                # 传输的数据量 = 前一个切片的输出大小
                data_transfer_gb = block_output_sizes[j - 1]
                communication_cost = data_transfer_gb * communication_cost_per_gb

            # 总成本 = 前j个块的最小成本 + 当前切片的计算成本 + 通信成本
            total_cost = dp[j] + slice_compute_cost + communication_cost

            # 更新dp[i]和回溯信息
            if total_cost < dp[i]:
                dp[i] = total_cost
                backtrack[i] = j

                # 记录最优分割点
                if j == 0:
                    optimal_split_points[i] = []
                else:
                    # 继承前j个块的分割点，并在j处添加新的分割点
                    optimal_split_points[i] = optimal_split_points[j].copy()
                    if j not in optimal_split_points[i]:  # 避免重复
                        optimal_split_points[i].append(j)

    # 步骤4: 回溯得到最优分割点
    split_points = []
    i = n

    while i > 0:
        j = backtrack[i]
        if j > 0 and j not in split_points:
            split_points.append(j)
        i = j

    # 排序分割点（从小到大）
    split_points.sort()

    return split_points, dp[n], dp, backtrack


def optimize_by_slice_size(n,split_points,min_slice_ratio=0.03):  # 最多5个分片
    """
    基于分片大小进行优化，确保每个分片有合理的规模
    """
    optimal_split_points = []
    pre = 0
    for i in range(len(split_points)):
        if split_points[i]-pre > min_slice_ratio*n:
            optimal_split_points.append(split_points[i])
            pre = split_points[i]

    return optimal_split_points


def limit_slice_count(split_points, total_blocks, max_slices=6):
    """
    限制分割点数量，使得最终切片数 ≤ max_slices。
    通过不断合并间隔最小的两个相邻切片实现。
    """
    if len(split_points) + 1 <= max_slices:
        return split_points

    # 将所有分割点排序（假设已排序）
    points = sorted(split_points)
    # 构造所有切片的边界
    bounds = [0] + points + [total_blocks]
    # 计算每个切片的长度（块数）
    slice_lengths = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]

    # 当切片数超过 max_slices 时，合并两个相邻的最小长度切片
    while len(slice_lengths) > max_slices:
        # 找到最小长度切片所在的相邻对（合并代价最小）
        min_combined_len = float('inf')
        merge_idx = -1
        for i in range(len(slice_lengths) - 1):
            combined = slice_lengths[i] + slice_lengths[i + 1]
            if combined < min_combined_len:
                min_combined_len = combined
                merge_idx = i
        # 合并第 i 和 i+1 切片
        slice_lengths[merge_idx] = slice_lengths[merge_idx] + slice_lengths.pop(merge_idx + 1)
        # 对应的分割点也需要移除
        points.pop(merge_idx)

    return points
def evaluate_horizontal_parallelism(block_info, vertical_split_points):
    """
    简洁版水平并行配置评估
    参数:
    - block_info: 所有块的信息
    - vertical_split_points: 垂直切割点
    返回:
    - slice_configs: 每个分片的并行配置
    """

    n = len(block_info)
    sorted_points = sorted(vertical_split_points)
    all_points = [0] + sorted_points + [n]
    total_slices = len(all_points) - 1

    slice_configs = []

    # print("\n" + "=" * 80)
    # print("MOPAR水平并行配置评估")
    # print("=" * 80)
    print(f"总分片数: {total_slices}")
    print(f"垂直切割点: {sorted_points}")

    for slice_idx in range(total_slices):
        start = all_points[slice_idx]
        end = all_points[slice_idx + 1]
        slice_blocks = [block_info[idx] for idx in range(start, end)]

        # 计算分片统计信息
        total_flops = sum(block['flops'] for block in slice_blocks)
        output_size = slice_blocks[-1]['output_size'] if slice_blocks else 0
        total_com_data = sum(block['output_size'] for block in slice_blocks)
        num_layers = len(slice_blocks)
        has_next_slice = slice_idx < total_slices - 1

        # 评估不同并行配置
        results = []

        # 计算网络带宽（字节/秒）
        network_bandwidth_bytes = NETWORK_BANDWIDTH / 8

        # 评估不并行的情况
        computation_time = total_flops / DEVICE_FLOPS
        communication_time = output_size / network_bandwidth_bytes if has_next_slice else 0
        total_time_no_parallel = computation_time + communication_time

        results.append({
            'num_subslices': 1,
            'computation_time':computation_time,
            'communication_time':communication_time,
            'total_time': total_time_no_parallel
        })

        # 评估并行配置（2, 3, 4个子分片）
        max_subslices = min(4, num_layers)  # 最多4个子分片

        for num_subslices in range(2, max_subslices + 1):
            # 并行计算时间
            parallel_computation_time = total_flops / (DEVICE_FLOPS * num_subslices)

            # 聚合时间（每层都需要聚合）模拟通信数据压缩到5%
            total_aggregation_time = (2*(num_subslices-1)*total_com_data)/(network_bandwidth_bytes*num_subslices)


            # 总时间
            total_time = parallel_computation_time + total_aggregation_time

            results.append({
                'num_subslices': num_subslices,
                'computation_time':parallel_computation_time,
                'communication_time':total_aggregation_time,
                'total_time': total_time
            })
        # print(f'results:{results}')
        # 选择最优配置（总时间最短）
        optimal_result = min(results, key=lambda x: x['total_time'])
        optimal_subslices = optimal_result['num_subslices']

        # 记录配置
        slice_configs.append({
            'slice_idx': slice_idx,
            'start_block': start,
            'end_block': end,
            'num_blocks': end - start,
            'optimal_subslices': optimal_subslices,
            'optimal_time': optimal_result['total_time'],
            'no_parallel_time': results[0]['total_time']
        })

        # 打印结果
        if optimal_subslices == 1:
            print(f"分片 {slice_idx}: 无并行 (时间: {optimal_result['total_time']:.6f}s)")
        else:
            improvement = (results[0]['total_time'] - optimal_result['total_time']) / results[0]['total_time'] * 100
            print(
                f"分片 {slice_idx}: {optimal_subslices}个子分片 (时间: {optimal_result['total_time']:.6f}s, 提升: {improvement:.2f}%)")

    # 打印总结
    # print("\n" + "=" * 80)
    # print("配置总结")
    # print("=" * 80)

    total_time_no_parallel = sum(config['no_parallel_time'] for config in slice_configs)
    total_time_with_parallel = sum(config['optimal_time'] for config in slice_configs)
    total_improvement = (total_time_no_parallel - total_time_with_parallel) / total_time_no_parallel * 100

    print(f"总时间（无并行）: {total_time_no_parallel:.6f}s")
    print(f"总时间（最优并行）: {total_time_with_parallel:.6f}s")
    print(f"总体提升: {total_improvement:.2f}%")

    slices_with_parallel = sum(1 for config in slice_configs if config['optimal_subslices'] > 1)
    print(f"采用并行的分片数: {slices_with_parallel}/{total_slices}")

    return slice_configs


def get_slice_configs(model):
    input_shape = (1, 3, 224, 224)
    """获取模型的分片配置"""
    # model = efficientnet_b0()

    # 后续的代码封装成函数
    fx = symbolic_trace(model)
    ShapeProp(fx).propagate(torch.randn(input_shape))

    # 1.1 构建逻辑块
    logical_layers = build_logic_blocks(fx)
    # print("基于内存差异的逻辑块logical_layers:", logical_layers)


    df = profile_and_tabulate_mopar(model)
    print("块数量:", len(logical_layers))
    block_info_mopar = preprocess_blocks(logical_layers, df)
    print("块数量:", len(block_info_mopar))
    split_points, min_total_cost, dp_table, backtrack_table = dynamic_programming_partition(block_info_mopar)

    # print(len(split_points))
    # print(split_points)
    # 方案2：基于分片大小的优化
    # print("方案2：基于分片大小的优化")
    n = len(block_info_mopar)
    optimized_points_2 = optimize_by_slice_size(n, split_points, min_slice_ratio=0.03)
    optimized_points_2 = limit_slice_count(optimized_points_2, n, max_slices=8)

    # print(optimized_points_2)
    # 水平并行配置评估
    slice_configs = evaluate_horizontal_parallelism(block_info_mopar, optimized_points_2)
    print(f'slice_configs:{slice_configs}')
    (total_time, Throughput,total_energy,device_stats) = evaluate_mopar(slice_configs,block_info_mopar,optimized_points_2)

    return (total_time, Throughput,total_energy,device_stats)


def evaluate_mopar(slice_configs, block_info_mopar,split_points):
    n = len(block_info_mopar)
    all_points = [0] + sorted(split_points) + [n]
    segment_stats = []
    for slice_idx in range(len(all_points)-1):
        start = all_points[slice_idx]
        end = all_points[slice_idx + 1]
        slice_blocks = [block_info_mopar[idx] for idx in range(start, end)]

    # 计算分片统计信息
        total_flops = sum(block['flops'] for block in slice_blocks)
        total_memory = sum(block['total_memory'] for block in slice_blocks)
        output_size = slice_blocks[-1]['output_size'] if slice_blocks else 0
        total_com_data = sum(block['output_size'] for block in slice_blocks)

        segment_stats.append({
            'block_num': slice_idx,
            'optimal_subslices':slice_configs[slice_idx]['optimal_subslices'],
            'total_com_data':total_com_data,
            'flops': total_flops,
            'memory': total_memory,
            'output_size': output_size,
            'start_layer': block_info_mopar[start]['start_layer'],
            'end_layer': block_info_mopar[end-1]['end_layer']
        })
    device_flops = {
        'b01_1': 472e9,
        'b01_2': 472e9,
        'b01_3': 472e9,
        'b01_4': 472e9,
        'b01_5': 472e9,
        'b01_6': 472e9,
        'b01_7': 472e9,
        'orin_nano': 1280e9,
        'orin_nx': 1570e9,
    }
    def power(dev, flops, output_size):
        if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
            return 0.000000000000000000001084434900 * flops ** 2.1197336943 + 4015.150342 + output_size /10240
        elif dev == 'orin_nano':
            return 0.000000000000000000000000790173 * flops ** 2.2709473950 + 7308.620708+ output_size /10240
        else:
            return 0.000000000000000000149728199386 * flops ** 1.8440332133 + 8982.426369 + output_size /10240
    # def power(dev, flops, output_size):
    #     if dev in ['b01_1', 'b01_2', 'b01_3','b01_4','b01_5','b01_6','b01_7']:
    #         return 2600 + 33.7624 * flops ** 0.2416 + 0.1465 * output_size ** 0.3578
    #     elif dev == 'orin_nano':
    #         return 5200 + 6.1416 * flops ** 0.3482 + 0.2189 * output_size ** 0.3092
    #     else:
    #         return 5800 + 7.3463 * flops ** 0.3533 + 30.570317 * math.log(output_size)

    data1 = pd.read_csv('E:/test/Resnet_test/Bottleneck/bandwidth_load/device_load_table_100_periods_mopar.csv', index_col=0)
    row_data = data1.iloc[0]

    # 构造字典
    device_load_dict = row_data.to_dict()
    device_available_flops = {}
    for device, flops in device_flops.items():
        load = device_load_dict.get(device, 0)
        available_flops = flops * (1 - load)
        device_available_flops[device] = available_flops
    sorted_devices = sorted(device_available_flops.items(),
                            key=lambda kv: kv[1],
                            reverse=True
                            )
    print(f'sorted_devices:{sorted_devices}')
    device_stats = sorted(segment_stats, key=lambda x: x['flops'], reverse=True)
    print(f'device_stats:{device_stats}')
    segment_times = []
    total_energy = 0
    count_para = 0
    count_para1 = 0
    for i in range(len(device_stats)):
        if device_stats[i]['optimal_subslices'] != 1:
            optimal_subslices = device_stats[i]['optimal_subslices']
            compute_time_list = []
            device_stats[i]['energy']=0
            device_stats[i]['device']=''
            for j in range(1,optimal_subslices+1):
                dev,flops = sorted_devices[-j-optimal_subslices]

                compute_time = device_stats[i]['flops'] / (optimal_subslices * flops)
                compute_time_list.append(compute_time)
                device_stats[i]['device'] += dev
                device_stats[i]['energy'] += power(dev, device_stats[i]['flops'] / 3,device_stats[i]['output_size'] / 3) * compute_time
            comm_time = device_stats[i]['total_com_data']*8*2*(optimal_subslices-1)/(NETWORK_BANDWIDTH*optimal_subslices)
            device_stats[i]['compute_time'] = max(compute_time_list)
            device_stats[i]['comm_time'] = comm_time
            count_para += 1
            count_para1 += optimal_subslices
        else:
            dev, flops = sorted_devices[i-count_para]
            compute_time = device_stats[i]['flops'] /  flops
            device_stats[i]['compute_time'] = compute_time
            comm_time = device_stats[i]['output_size'] * 8 / 1e9      #这里的带宽为1e9bps
            if device_stats[i]['block_num'] == 3:
                comm_time=0
            device_stats[i]['comm_time'] = comm_time
            device_stats[i]['device'] = dev
            device_stats[i]['device_flop'] = flops

            device_stats[i]['energy'] = power(dev,device_stats[i]['flops'],device_stats[i]['output_size'])*compute_time
        segment_times.append(device_stats[i]['compute_time'])
        segment_times.append(device_stats[i]['comm_time'])
        total_energy += device_stats[i]['energy']
    total_time = sum(segment_times)
    Throughput = max(segment_times)

    return (total_time, Throughput,total_energy,device_stats)

# 在主函数中使用
if __name__ == "__main__":
    # 假设已经得到了block_info
    # # 调用动态规划分割算法
    # model = resnet152()
    # fx = symbolic_trace(model)
    # ShapeProp(fx).propagate(torch.randn(1, 3, 224, 224))
    #
    # # 1.1 构建逻辑块
    # logical_layers = build_logic_blocks(fx)
    # print("基于内存差异的逻辑块logical_layers:", logical_layers)
    # print("块数量:", len(logical_layers))
    #
    # df = profile_and_tabulate_mopar(model)
    #
    # block_info = preprocess_blocks(logical_layers, df)
    # split_points, min_total_cost, dp_table, backtrack_table = dynamic_programming_partition(block_info)
    #
    # print(len(split_points))
    # print(split_points)
    # # 方案2：基于分片大小的优化
    # print("方案2：基于分片大小的优化")
    # n = len(block_info)
    # optimized_points_2 = optimize_by_slice_size(n, split_points, min_slice_ratio=0.03)  # 最多5个分片
    #
    # print(optimized_points_2)
    # # 水平并行配置评估
    # slice_configs = evaluate_horizontal_parallelism(block_info, optimized_points_2)
    # print(slice_configs)
    (total_time, Throughput,total_energy,device_stats) = get_slice_configs()

