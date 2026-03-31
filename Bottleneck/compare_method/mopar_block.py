import math
import time
from torchvision.models import resnet50, ResNet50_Weights, resnet152, ResNet152_Weights,mobilenet_v3_large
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

# 成本参数（根据论文）
MEMORY_COST_PER_GB_PER_SEC = 1.667e-5  # $1.667 × 10^(-5) per GB per second
COMMUNICATION_COST_PER_GB = 1e-7  # $0.09 per GB

# 假设设备计算能力（用于将FLOPs转换为执行时间）
DEVICE_FLOPS = 1.18e12  # 1.18 TFLOPS，根据你的代码中 flops/1180e9 推断
# ---浮点数计算模块---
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
        activation_mem = int(torch.tensor(shape).prod()) * 1 if shape else 0
        # print(activation_mem+weight_mem+bias_mem)
        rows.append({
            'idx': idx,
            'node': node.name,
            'shape': shape,
            'size': activation_mem,  # 激活值内存需求
            'flops': f,
            'edge_to_next': next_edge,
            'is_cut': next_edge in cuts,
            'weight_memory': weight_mem,  # 权重内存需求
            'bias_memory': bias_mem  # 偏置内存需求
        })

    df = pd.DataFrame(rows)
    df['flops (MFLOPs)'] = df['flops'] / 1e6
    # 总内存需求（激活值 + 权重 + 偏置）
    df['total_memory'] = df['size'] + df['weight_memory'] + df['bias_memory']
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


def optimize_by_slice_size(block_info, split_points,
                           min_slice_ratio=0.03,  # 每个分片至少占总块数的15%
                           max_slices=250):  # 最多5个分片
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
# 在主函数中使用
if __name__ == "__main__":
    # setup_chinese_font()
    # 初始化模型并进行 shape propagation
    model = mobilenet_v3_large()
    fx = symbolic_trace(model)
    ShapeProp(fx).propagate(torch.randn(1, 3, 224, 224))

    # 1.1 构建逻辑块
    logical_layers = build_logic_blocks(fx)
    print("关键边后的逻辑块logical_layers:", logical_layers)
    print(len(logical_layers))


    df = profile_and_tabulate(model)

    block_info = preprocess_blocks(logical_layers, df)
    split_points, min_total_cost, dp_table, backtrack_table = dynamic_programming_partition(block_info)

    print(len(split_points))
    print(split_points)
    # 方案2：基于分片大小的优化
    print("方案2：基于分片大小的优化")
    n = len(block_info)
    optimized_points_2 = optimize_by_slice_size(n, split_points,min_slice_ratio=0.03,max_slices=250)  # 最多5个分片

    print(optimized_points_2)


