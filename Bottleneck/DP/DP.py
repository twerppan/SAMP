import time
from torchvision.models import resnet50,ResNet50_Weights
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
def build_logic_blocks(fx_net):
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
            'total_memory': weight_mem + bias_mem + peak_activation
        })

    return block_info


def multi_objective_dp(block_info, devices, device_flops, device_load, bandwidth,
                       alpha=0.5, beta=0.3, gamma=0.2, memory_threshold=0.2, time_threshold=0.2):
    n = len(block_info)  # 块数量
    m = len(devices)     # 设备数量

    # 预计算计算时间
    comp_times = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            available_flops = device_flops[j] * (1 - device_load[j])
            comp_times[i, j] = block_info[i]['flops'] / available_flops if available_flops > 0 else float('inf')

    # 预计算通信时间
    comm_times = np.zeros((n - 1, m, m))
    for i in range(n - 1):
        data_size_bits = block_info[i]['output_size'] * 8
        for j in range(m):
            for k in range(m):
                if j == k:
                    comm_times[i, j, k] = 0
                else:
                    bw = bandwidth[j][k]
                    comm_times[i, j, k] = data_size_bits / (bw * 1e6) if bw > 0 else float('inf')

    block_memories = [b['total_memory'] for b in block_info]

    dp = [[[None] * (1 << m) for _ in range(m)] for _ in range(n)]

    for j in range(m):
        mask = 1 << j
        dp[0][j][mask] = (
            comp_times[0, j],
            {j: block_memories[0]},
            {j: comp_times[0, j]},
            None
        )

    for i in range(1, n):
        for j in range(m):  # 当前块分配到设备j
            for mask in range(1 << m):
                min_cost = (float('inf'), None, None, None)

                for k in range(m):  # 前一个块分配到设备k
                    if not (mask & (1 << j)):  # ✅ 修正：设备j没在当前mask里，跳过
                        continue
                    prev_mask = mask  # ✅ 不再强制删除j
                    prev_state = dp[i - 1][k][prev_mask]
                    if prev_state is None:
                        continue

                    comm_time = comm_times[i - 1, k, j]
                    prev_time, prev_mem, prev_comp, _ = prev_state
                    new_time = prev_time + comm_time + comp_times[i, j]

                    new_mem = prev_mem.copy()
                    new_mem[j] = new_mem.get(j, 0) + block_memories[i]
                    new_comp = prev_comp.copy()
                    new_comp[j] = new_comp.get(j, 0) + comp_times[i, j]

                    mem_values = list(new_mem.values())
                    comp_values = list(new_comp.values())

                    mem_std = np.std(mem_values) if len(mem_values) > 1 else 0
                    mem_penalty = max(0, mem_std - memory_threshold * np.mean(mem_values))
                    comp_std = np.std(comp_values) if len(comp_values) > 1 else 0
                    comp_penalty = max(0, comp_std - time_threshold * np.mean(comp_values))

                    cost = (
                            alpha * new_time +
                            beta * mem_penalty +
                            gamma * comp_penalty
                    )

                    if cost < min_cost[0]:
                        min_cost = (
                            cost,
                            new_time,
                            new_mem,
                            new_comp,
                            (i - 1, k, prev_mask)
                        )

                if min_cost[0] < float('inf'):
                    dp[i][j][mask] = min_cost[1:]

    # ✅ 搜索所有mask（允许部分设备未使用）
    best_state = None
    best_cost = float('inf')
    best_j = -1
    best_mask = None  # 新增记录最优 mask

    for mask in range(1, 1 << m):  # ✅ 遍历所有可能设备组合（非空）
        used_device_count = bin(mask).count('1')
        if used_device_count < 3:  # ✅ 最少使用 5 个设备
            continue

        for j in range(m):
            state = dp[n - 1][j][mask]
            if state is None:
                continue

            total_time, mem_dist, comp_dist, _ = state
            mem_values = list(mem_dist.values())
            comp_values = list(comp_dist.values())

            mem_std = np.std(mem_values)
            comp_std = np.std(comp_values)

            mem_penalty = max(0, mem_std - memory_threshold * np.mean(mem_values))
            comp_penalty = max(0, comp_std - time_threshold * np.mean(comp_values))

            # ✅ 添加惩罚项：若设备使用数少于目标则惩罚（已由约束替代）
            device_usage_penalty = 0.0  # 可保留作微调备用

            cost = (
                    alpha * total_time +
                    beta * mem_penalty +
                    gamma * comp_penalty +
                    device_usage_penalty
            )

            if cost < best_cost:
                best_cost = cost
                best_state = (total_time, mem_dist, comp_dist)
                best_j = j
                best_mask = mask  # ✅ 记录最优 mask

    # ✅ 回溯解（限制最小设备使用数）
    if best_state is None:
        raise ValueError("No valid allocation found with at least 5 devices")

    assignment = [-1] * n
    current_i = n - 1
    current_j = best_j
    current_mask = best_mask  # ✅ 使用最优 mask

    while current_i >= 0:
        assignment[current_i] = current_j
        state = dp[current_i][current_j][current_mask]
        if state is None:
            break
        _, _, _, prev = state
        if prev is None:
            break
        current_i, current_j, current_mask = prev
    total_time, mem_dist, comp_dist = best_state
    mem_values = list(mem_dist.values())
    comp_values = list(comp_dist.values())

    stats = {
        'total_time': total_time,
        'memory_std': np.std(mem_values),
        'memory_mean': np.mean(mem_values),
        'compute_std': np.std(comp_values),
        'compute_mean': np.mean(comp_values),
        'memory_distribution': mem_dist,
        'compute_distribution': comp_dist
    }

    print(f"Best cost: {best_cost}, best_j: {best_j}")
    return best_cost, assignment, stats



def visualize_allocation(assignment, block_info, devices, stats):
    """可视化分配结果和资源分布"""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    # 1. 分配方案可视化
    plt.figure(figsize=(14, 10))
    gs = GridSpec(3, 2, height_ratios=[1, 1, 1])

    # 块到设备的分配
    ax1 = plt.subplot(gs[0, :])
    device_blocks = {d: [] for d in devices}
    for i, dev_idx in enumerate(assignment):
        device_blocks[devices[dev_idx]].append(i)

    # 为每个设备创建条形
    for i, device in enumerate(devices):
        if device_blocks[device]:
            start = min(device_blocks[device])
            end = max(device_blocks[device])
            ax1.broken_barh([(start, end - start + 1)], (i - 0.4, 0.8),
                            facecolors=plt.cm.tab10(i), label=device)

    ax1.set_yticks(range(len(devices)))
    ax1.set_yticklabels(devices)
    ax1.set_xlabel('Block Index')
    ax1.set_ylabel('Device')
    ax1.set_title('Block Allocation to Devices')
    ax1.grid(True, axis='x', linestyle='--', alpha=0.7)
    ax1.legend(loc='upper right')

    # 2. 内存分布
    ax2 = plt.subplot(gs[1, 0])
    mem_values = [stats['memory_distribution'].get(i, 0) for i, _ in enumerate(devices)]
    mem_values_mb = [v / (1024 * 1024) for v in mem_values]  # 转换为MB

    ax2.bar(devices, mem_values_mb, color=plt.cm.tab10.colors)
    ax2.set_xlabel('Device')
    ax2.set_ylabel('Memory (MB)')
    ax2.set_title(f'Memory Distribution (Std: {stats["memory_std"] / 1024 / 1024:.2f} MB)')
    ax2.grid(True, axis='y', linestyle='--', alpha=0.7)
    ax2.tick_params(axis='x', rotation=45)

    # 3. 计算时间分布
    ax3 = plt.subplot(gs[1, 1])
    comp_values = [stats['compute_distribution'].get(i, 0) for i, _ in enumerate(devices)]

    ax3.bar(devices, comp_values, color=plt.cm.tab10.colors)
    ax3.set_xlabel('Device')
    ax3.set_ylabel('Compute Time (s)')
    ax3.set_title(f'Compute Time Distribution (Std: {stats["compute_std"]:.4f} s)')
    ax3.grid(True, axis='y', linestyle='--', alpha=0.7)
    ax3.tick_params(axis='x', rotation=45)

    # 4. 资源均衡性
    ax4 = plt.subplot(gs[2, :])
    metrics = ['Memory', 'Compute Time']
    values = [stats['memory_std'] / stats['memory_mean'] * 100,
              stats['compute_std'] / stats['compute_mean'] * 100]

    ax4.bar(metrics, values, color=['skyblue', 'salmon'])
    ax4.set_ylabel('Coefficient of Variation (%)')
    ax4.set_title('Resource Imbalance Metrics')
    ax4.grid(True, axis='y', linestyle='--', alpha=0.7)

    for i, v in enumerate(values):
        ax4.text(i, v + 0.5, f"{v:.2f}%", ha='center')

    plt.savefig('allocation_analysis.png')
    plt.close()


def balance_optimization(block_info, devices, device_flops, device_load, bandwidth):
    """多轮优化寻找最佳平衡点"""
    best_cost = float('inf')
    best_assignment = None
    best_stats = None

    # 尝试不同的权重组合
    alpha_values = [0.001, 0.005, 0.01]
    beta_values = [0.4, 0.5, 0.6]
    gamma_values = [0.4, 0.5, 0.6]

    for alpha, beta, gamma in itertools.product(alpha_values, beta_values, gamma_values):
        print(f"\nRunning optimization with weights: "
              f"α={alpha:.1f} (time), β={beta:.1f} (memory), γ={gamma:.1f} (compute)")


        cost, assignment, stats = multi_objective_dp(
            block_info, devices, device_flops, device_load, bandwidth,
            alpha, beta, gamma
        )
        print(cost, assignment, stats)
        print(f"  Total time: {stats['total_time']:.4f} s")
        print(
            f"  Memory std: {stats['memory_std'] / 1024 / 1024:.2f} MB (mean: {stats['memory_mean'] / 1024 / 1024:.2f} MB)")
        print(f"  Compute std: {stats['compute_std']:.4f} s (mean: {stats['compute_mean']:.4f} s)")
        print(f"  Combined cost: {cost:.4f}")

        if cost < best_cost:
            best_cost = cost
            best_assignment = assignment
            best_stats = stats
            print("  🎯 New best solution found!")


    if best_stats is None:
        print("\n❌ No valid allocation found for any weight combination.")
        return float('inf'), None, None
    return best_cost, best_assignment, best_stats




# 主流程
if __name__ == "__main__":
    # 初始化模型
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    fx = symbolic_trace(model)
    ShapeProp(fx).propagate(torch.randn(1, 3, 224, 224))
    blocks = build_logic_blocks(fx)
    df = profile_and_tabulate(model)

    # 分析块资源信息
    block_info = preprocess_blocks(blocks, df)
    print(f'Number of blocks: {len(block_info)}')

    # 设备配置
    devices = ["rpi5_1", "rpi5_2", "rpi5_3", "jetson1", "jetson2", "jetson3", "pc_cpu"]
    device_flops = [320e9, 320e9, 320e9, 472e9, 472e9, 472e9, 500e9]  # FLOPS
    device_load = [0.182, 0.235, 0.203, 0.217, 0.246, 0.300, 0.483]  # 负载

    # 带宽矩阵 (Mbps)
    bandwidth = [
        [0, 102, 94, 56, 58, 56, 67],
        [102, 0, 104, 49, 50, 60, 88],
        [94, 104, 0, 55, 41, 50, 86],
        [56, 49, 55, 0, 208, 214, 170],
        [58, 50, 41, 208, 0, 208, 179],
        [56, 60, 50, 214, 208, 0, 152],
        [67, 88, 86, 170, 179, 152, 0]
    ]

    # 运行多目标优化
    start_time = time.time()
    cost, assignment, stats = balance_optimization(
        block_info, devices, device_flops, device_load, bandwidth
    )
    elapsed = time.time() - start_time

    if stats is None:
        print("\nNo valid allocation. Optimization failed.")
        exit(1)

    # 打印结果
    print("\n" + "=" * 80)
    print("Optimal Allocation Found")
    print(f"Total optimization time: {elapsed:.2f} seconds")
    print(f"Minimum combined cost: {cost:.4f}")
    print(f"Total pipeline time: {stats['total_time']:.4f} seconds")
    print(f"Memory std/mean ratio: {stats['memory_std'] / stats['memory_mean'] * 100:.2f}%")
    print(f"Compute time std/mean ratio: {stats['compute_std'] / stats['compute_mean'] * 100:.2f}%")

    print("\nBlock assignments:")
    device_counts = {d: 0 for d in devices}
    for i, dev_idx in enumerate(assignment):
        device = devices[dev_idx]
        device_counts[device] += 1
        print(f"Block {i:2d} -> {device} (Device {dev_idx})")

    print("\nDevice workload summary:")
    for i, device in enumerate(devices):
        mem = stats['memory_distribution'].get(i, 0) / (1024 * 1024)  # MB
        comp = stats['compute_distribution'].get(i, 0)
        blocks = device_counts[device]
        print(f"{device}: {blocks:2d} blocks, "
              f"{mem:7.2f} MB memory, "
              f"{comp:7.4f} s compute time")

    # 可视化结果
    visualize_allocation(assignment, block_info, devices, stats)
    print("\nAllocation visualization saved to 'allocation_analysis.png'")

    # 分析设备利用率
    total_time = stats['total_time']
    device_util = []
    for i, device in enumerate(devices):
        comp_time = stats['compute_distribution'].get(i, 0)
        util = comp_time / total_time * 100
        device_util.append(util)
        print(f"{device}: {util:.1f}% utilization")

    # 设备利用率可视化
    plt.figure(figsize=(10, 6))
    plt.bar(devices, device_util, color=plt.cm.tab10.colors)
    plt.xlabel('Device')
    plt.ylabel('Utilization (%)')
    plt.title('Device Utilization in Pipeline')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('device_utilization.png')
    plt.close()
    print("Device utilization visualization saved to 'device_utilization.png'")