import math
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
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import matplotlib
# --- 步骤 1.1：关键路径判断算法识别关键路径。 & 将不可分割节点合并为逻辑块 ---
def find_critical_edges_dag(edges):
    in_degree = defaultdict(int)
    out_degree = defaultdict(int)
    nodes = set()
    for u, v in edges:
        out_degree[u] += 1
        in_degree[v] += 1
        nodes.update([u, v])
    sources = [n for n in nodes if in_degree[n] == 0]
    sinks = [n for n in nodes if out_degree[n] == 0]
    if len(sources) != 1 or len(sinks) != 1:
        raise ValueError("图必须只含一个源节点和一个汇节点")
    source, sink = sources[0], sinks[0]
    adj, reverse_adj = defaultdict(list), defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
        reverse_adj[v].append(u)
    topo, q = [], deque([source])
    tmp_in = in_degree.copy()
    while q:
        u = q.popleft(); topo.append(u)
        for v in adj[u]:
            tmp_in[v] -= 1
            if tmp_in[v] == 0: q.append(v)
    src_paths = defaultdict(int); src_paths[source] = 1
    for u in topo:
        for v in adj[u]: src_paths[v] += src_paths[u]
    dest_paths = defaultdict(int); dest_paths[sink] = 1
    for v in reversed(topo):
        for u in reverse_adj[v]: dest_paths[u] += dest_paths[v]
    total = src_paths[sink]
    return [(u, v) for u, v in edges if src_paths[u] * dest_paths[v] == total]


def build_graph_and_find_cuts(fx_net):
    G = nx.DiGraph()
    for n in fx_net.graph.nodes:
        G.add_node(n.name)
    for n in fx_net.graph.nodes:
        for inp in n.all_input_nodes:
            G.add_edge(inp.name, n.name)
    return find_critical_edges_dag(list(G.edges()))

#---浮点数计算模块---
def flops_module(mod, out_shape):
    elems = int(torch.tensor(out_shape).prod())
    if isinstance(mod, nn.Conv2d):
        Cin, Cout = mod.in_channels, mod.out_channels
        Kh, Kw = mod.kernel_size
        H, W = out_shape[2], out_shape[3]
        g = mod.groups
        return 2 * (Cin//g)*Kh*Kw * Cout * H * W
    if isinstance(mod, nn.Linear):
        return 2 * mod.in_features * mod.out_features
    if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
        return 2 * elems
    if isinstance(mod, (nn.ReLU, nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
        return elems
    return 0

#---浮点数计算方法---
def flops_function(fn, out_shape):
    elems = int(torch.tensor(out_shape).prod())
    if fn in (F.relu,): return elems
    if fn in (torch.add,): return elems
    return 0

#---收集每一层内存消耗、计算量消耗、张量形状、是否可以切割，形成df表存储数据---
def profile_and_tabulate(model, input_shape=(1, 3, 224, 224)):
    fx_net = symbolic_trace(model)              #转换为静态计算图
    input_tensor = torch.randn(input_shape)
    ShapeProp(fx_net).propagate(input_tensor)           #前向传播记录各节点输出维度

    # 收集权重矩阵和偏置的内存需求
    weight_memory = {}
    bias_memory = {}
    for name, module in fx_net.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm1d, nn.BatchNorm2d)):      #此暂时只考虑卷积、线性、Bn的权重参数，transformer、Embedding后续在考虑
            # 权重矩阵的内存需求（字节）
            weight_memory[name] = module.weight.numel() * 4  # 假设为float32位4字节
            # 偏置的内存需求（字节）
            if module.bias is not None:
                bias_memory[name] = module.bias.numel() * 4
            else:
                bias_memory[name] = 0

    cuts = build_graph_and_find_cuts(fx_net)        #关键边初步筛选
    rows, nodes = [], list(fx_net.graph.nodes)

    for idx, node in enumerate(nodes):
        tm = node.meta.get('tensor_meta')
        shape = tuple(tm.shape) if tm else None# 获取形状信息
        if node.op == 'call_module':
            mod = fx_net.get_submodule(node.target)
            f = flops_module(mod, shape) if shape else 0#根据节点类型计算浮点计算量
            weight_mem = weight_memory.get(node.target, 0)# 从预存字典获取内存需求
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
        # 激活值内存需求（假设为float32）
        activation_mem = int(torch.tensor(shape).prod()) * 4 if shape else 0
        # print(activation_mem+weight_mem+bias_mem)
        rows.append({
            'idx': idx,
            'node': node.name,
            'shape': shape,
            'size': activation_mem*0.25,  # 激活值内存需求
            'flops (MFLOPs)': f,
            'edge_to_next': next_edge,
            'is_cut': next_edge in cuts,
            'weight_memory': weight_mem,  # 权重内存需求
            'bias_memory': bias_mem,  # 偏置内存需求
            'total_memory':activation_mem+weight_mem+bias_mem
        })

    df = pd.DataFrame(rows)
    # df['flops (MFLOPs)'] = df['flops']
    # 总内存需求（激活值 + 权重 + 偏置）
    # df['total_memory'] = df['size']*0.25 + df['weight_memory'] + df['bias_memory']
    return df[
        ['idx', 'node', 'shape', 'size', 'weight_memory', 'bias_memory', 'total_memory', 'flops (MFLOPs)', 'is_cut',
         'edge_to_next']]

#---构建得到关键边后的逻辑块---
def  build_logic_blocks(fx_net):
    """构建逻辑块：将连通且不可在关键路径处剪切的节点合并为块  返回逻辑块列表，每个块为节点名列表"""
    # 构建 FX 图的 DAG
    G = nx.DiGraph()
    for n in fx_net.graph.nodes:
        G.add_node(n.name)
    for n in fx_net.graph.nodes:
        for inp in n.all_input_nodes:
            G.add_edge(inp.name, n.name)
    # 求关键割边
    cuts = find_critical_edges_dag(list(G.edges()))
    # 将连续节点按是否为割边进行分块
    nodes = list(fx_net.graph.nodes)
    blocks = []
    current = []
    for idx, node in enumerate(nodes):
        current.append(node.name)
        # 下一个边
        next_edge = (node.name, nodes[idx+1].name) if idx+1 < len(nodes) else None
        # 如果该边是割边或到末尾，则当前块结束
        if next_edge in cuts or next_edge is None:
            blocks.append(current)
            current = []
    return blocks

def find_bottleneck_segments(df, blocks, thresh_ratio=1.8):
    """
    修改后的函数：为每个瓶颈段返回独立的logical_layers

    Args:
        df: 数据帧
        blocks: 逻辑块
        thresh_ratio: 阈值比率

    Returns:
        segments: 检测到的瓶颈段
        merged_topk: 按总计算量排序的前K个瓶颈段
        all_logical_layers: 每个瓶颈段对应的独立logical_layers列表
    """
    # 步骤1: 计算每个逻辑块的总计算量和节点索引范围
    block_flops = []
    block_indices = []  # 存储每个逻辑块的起始和结束节点索引
    block_nodes = []  # 存储每个逻辑块的节点名列表

    # 创建节点名到df行的映射
    node_to_row = {row['node']: row for _, row in df.iterrows()}

    for block in blocks:
        total_flops = 0
        start_idx = float('inf')
        end_idx = -1
        node_list = []

        for node_name in block:
            row = node_to_row.get(node_name)
            if row is not None:
                total_flops += row['flops (MFLOPs)']
                node_list.append(node_name)
                start_idx = min(start_idx, row['idx'])
                end_idx = max(end_idx, row['idx'])
                # start_idx = block.index(node_name)


        if start_idx <= end_idx:  # 确保有效的索引范围
            block_flops.append(total_flops)
            block_indices.append((start_idx, end_idx))
            block_nodes.append(node_list)

    if not block_flops:
        return [], [], []

    # 步骤2: 使用滑动窗口检测瓶颈块
    n_blocks = len(block_flops)
    avg_flops = sum(block_flops) / n_blocks
    segments = []  # 存储检测到的瓶颈段
    segments_block = []
    left = 0  # 窗口左指针
    current_sum = 0  # 当前窗口内FLOPs总和

    # 使用右指针遍历所有逻辑块
    for right in range(n_blocks):
        current_sum += block_flops[right]
        window_size = right - left + 1
        current_avg = current_sum / window_size

        # 当窗口平均值小于等于阈值时，记录为瓶颈段
        if current_avg <= thresh_ratio * avg_flops:
            # 记录当前窗口（排除新加入的右边界元素）
            if window_size > 1:  # 至少2个块才能形成有效段
                start_idx = block_indices[left][0]
                start_id_block = left
                end_idx = block_indices[right - 1][1]
                end_id_block = right-1
                segments.append((start_idx, end_idx))
                segments_block.append((start_id_block,end_id_block))
            # 重置窗口到下一个位置
            left = right + 1
            current_sum = 0
        # 否则继续扩展窗口（自动发生在循环中）

    # 检查剩余未处理块
    if left < n_blocks:
        # 剩余块作为一个整体检查
        window_size = n_blocks - left
        current_avg = sum(block_flops[left:]) / window_size
        if current_avg <= thresh_ratio * avg_flops:
            start_idx = block_indices[left][0]
            end_idx = block_indices[-1][1]
            start_id_block = left
            end_id_block = len(block_indices)-1
            segments.append((start_idx, end_idx))
            segments_block.append((start_id_block, end_id_block))

    # 步骤3: 按总计算量排序取TopK
    merged_topk = []
    for i in range(len(segments)):
        start, end = segments[i]
        start_id, end_id = segments_block[i]

        # 计算该段的总FLOPs
        total_flops = df[(df['idx'] >= start) & (df['idx'] <= end)]['flops (MFLOPs)'].sum()

        merged_topk.append((start, end, total_flops,start_id,end_id))

    # 按总计算量降序排序
    merged_topk.sort(key=lambda x: x[2], reverse=True)
    # 取前5个瓶颈段
    # merged_topk = merged_topk[:3]

    return merged_topk
#重计算每个块的峰值内存、flops等数据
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
        total_flops = block_df['flops (MFLOPs)'].sum()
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
def allocate_blocks_by_device_capacity(block_info, sorted_devices):
    """
    根据设备可用计算能力比例分配block_info中的块

    Args:
        block_info: 块信息列表，每个元素包含'flops'等字段
        sorted_devices: 排序后的设备列表，每个元素为(device_name, available_flops)

    Returns:
        allocation_result: 分配结果，每个元素为(device_name, [block_indices])
    """
    # 1. 提取所有块的flops值
    block_flops = [block['flops'] for block in block_info]
    total_flops = sum(block_flops)

    # 2. 计算总可用计算能力和每个设备的权重比例
    total_available_flops = sum(flops for _, flops in sorted_devices)
    device_weights = []
    device_names = []

    for device_name, available_flops in sorted_devices:
        weight = available_flops / total_available_flops
        device_weights.append(weight)
        device_names.append(device_name)

    # 3. 计算每个设备的目标flops
    target_flops_per_device = [weight * total_flops for weight in device_weights]

    # 4. 贪心算法分配块
    allocations = []
    current_device_idx = 0
    current_sum = 0
    current_blocks = []

    # 对于除最后一个设备外的所有设备
    for i, flops in enumerate(block_flops):
        current_sum += flops
        current_blocks.append(i)

        # 如果当前设备是最后一个设备，直接分配所有剩余块
        if current_device_idx == len(device_weights) - 1:
            continue

        # 检查是否应该切换到下一个设备
        current_target = target_flops_per_device[current_device_idx]

        # 如果已经达到或超过目标，考虑是否切换
        if current_sum >= current_target:
            # 计算两种方案的误差：
            # 方案1: 不包含当前块（切换早一点）
            error_without_current = abs(current_sum - flops - current_target)
            # 方案2: 包含当前块（切换晚一点）
            error_with_current = abs(current_sum - current_target)

            # 选择误差更小的方案
            if error_without_current < error_with_current and len(current_blocks) > 1:
                # 移除最后一个块
                last_block = current_blocks.pop()
                current_sum -= flops
                # 分配当前设备
                allocations.append((device_names[current_device_idx], current_blocks.copy()))
                # 开始下一个设备，从当前块开始
                current_device_idx += 1
                current_blocks = [last_block]
                current_sum = flops
            else:
                # 分配当前设备
                allocations.append((device_names[current_device_idx], current_blocks.copy()))
                # 开始下一个设备
                current_device_idx += 1
                current_blocks = []
                current_sum = 0

    # 5. 分配最后一个设备的所有剩余块
    if current_blocks:
        allocations.append((device_names[current_device_idx], current_blocks))
    # 如果还有设备没有分配到块，确保每个设备至少有一个块
    elif current_device_idx < len(device_names):
        # 从最后一个设备借一个块给这个设备
        if allocations and allocations[-1][1]:
            last_device_blocks = allocations[-1][1]
            borrowed_block = last_device_blocks.pop()
            allocations.append((device_names[current_device_idx], [borrowed_block]))

    return allocations


def evaluate_individual_proportion(block_info):
    device_flops = {
        'b01_1': 472e9,
        'b01_2': 472e9,
        'b01_3': 472e9,
        'b01_4': 472e9,
        'orin_nano': 1310e9,
        'orin_nx': 1880e9,
    }
    data1 = pd.read_csv('E:/test/Resnet_test/Bottleneck/bandwidth_load/device_load_table_100_periods_mopar.csv',
                        index_col=0)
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
    allocations = allocate_blocks_by_device_capacity(block_info, sorted_devices)
    print(f'allocations:{allocations}')
    """
      评估个体的适应度（考虑异构设备负载）
      """

    num_blocks = len(block_info)

    # 2. 划分段落
    segments = [touple[1] for touple in allocations]

    # 3. 计算段落资源需求
    segment_stats = []
    count = 0
    for seg in segments:
        total_flops = sum(block_info[i]['flops'] for i in seg)
        total_memory = sum(block_info[i]['total_memory'] for i in seg)
        last_block_idx = seg[-1]
        output_size = block_info[last_block_idx]['output_size']
        segment_stats.append({
            'block_num': count,
            'name': f'{seg[0]}_{seg[-1]}',
            'flops': total_flops,
            'memory': total_memory,
            'output_size': output_size,
            'start_layer':block_info[seg[0]]['start_layer'],
            'end_layer':block_info[seg[-1]]['end_layer']
        })
        count += 1

    device_stats = sorted(segment_stats, key=lambda x: x['flops'], reverse=True)

    def power(dev, flops, output_size):
        if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
            return 2600 + 33.7624 * flops ** 0.2416 + 0.1465 * output_size ** 0.3578
        elif dev == 'orin_nano':
            return 5200 + 6.1416 * flops ** 0.3482 + 0.2189 * output_size ** 0.3092
        else:
            return 5800 + 7.3463 * flops ** 0.3533 + 30.570317 * math.log(output_size)

    segment_times = []

    total_energy = 0
    for i in range(len(device_stats)):
        dev, flops = sorted_devices[i]
        compute_time = device_stats[i]['flops'] / flops
        device_stats[i]['compute_time'] = compute_time
        comm_time = device_stats[i]['output_size'] * 8 / 3e9  # 这里的带宽为1e9bps
        if device_stats[i]['block_num'] == 5:
            comm_time = 0
        device_stats[i]['comm_time'] = comm_time
        device_stats[i]['device'] = dev
        device_stats[i]['device_flop'] = flops

        device_stats[i]['energy'] = power(dev, device_stats[i]['flops'],device_stats[i]['output_size']) * compute_time
        segment_times.append(device_stats[i]['compute_time'])
        segment_times.append(device_stats[i]['comm_time'])
        total_energy += device_stats[i]['energy']
    # print(f'device_stats:{device_stats}')

    total_time = sum(segment_times)
    # print(f'total_flops:{total_flops}')
    # 目标2: 流水线时长（最短设备计算时间+通信时长）（吞吐量）
    Throughput = max(segment_times)

    return (total_time, Throughput, total_energy,device_stats)



if __name__ == "__main__":
    # setup_chinese_font()
    # 初始化模型并进行 shape propagation
    model = resnet152()
    fx = symbolic_trace(model)
    ShapeProp(fx).propagate(torch.randn(1, 3, 224, 224))

    # 1.1 构建逻辑块
    logical_layers = build_logic_blocks(fx)
    print("关键边后的逻辑块logical_layers:", logical_layers)
    print(len(logical_layers))

    df = profile_and_tabulate(model)
    block_info = preprocess_blocks(logic_blocks=logical_layers,df=df)

    (total_time, Throughput, total_energy, device_stats) = evaluate_individual_proportion(block_info)

