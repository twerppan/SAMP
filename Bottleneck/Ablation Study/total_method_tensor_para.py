import math
import time
from torchvision.models import resnet50,ResNet50_Weights,resnet152,ResNet152_Weights,mobilenet_v3_large,MobileNet_V3_Large_Weights,efficientnet_b0, EfficientNet_B0_Weights,vgg19, VGG16_Weights,densenet121, DenseNet121_Weights,convnext_tiny, ConvNeXt_Tiny_Weights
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
import mopar0
from matplotlib.ticker import ScalarFormatter
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull
import warnings
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import ticker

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
            'size': activation_mem*0.25,  # 激活值内存需求,以25%比率压缩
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
        total_comm = block_df['size'].sum()
        weight_mem = block_df['weight_memory'].sum()
        bias_mem = block_df['bias_memory'].sum()
        output_size = block_output_sizes[block_idx]

        block_info.append({
            'flops': total_flops,
            'comm_tensor':total_comm,
            'weight_mem': weight_mem,
            'bias_mem': bias_mem,
            'peak_activation': peak_activation,
            'output_size': output_size,
            'total_memory': weight_mem + bias_mem + peak_activation,
            'start_layer': start_layer,
            'end_layer': end_layer
        })

    return block_info

# --- 步骤 1.4：NSGA-II 多目标优化寻找切割方案的帕累托前沿 --
def nsga2_optimize(b1,a2,b2,a3,b3,logic_blocks,df, device_flops, mem_limit,device_load_dict,device_bandwidth_dict,
                   pop_size=50, ngen=100, threshold=0.001, crossover_rate=0.8, mutation_rate=0.2):
    """
    使用 NSGA-II 算法优化模型划分方案
    切割点数量固定为设备数量减一
    """
    # 1. 预处理逻辑块信息
    block_info = preprocess_blocks(logic_blocks, df)
    print(f'block_info:{block_info}')

    num_blocks = len(block_info)
    num_devices = len(device_flops)

    # 计算切割点数量（如果是切割为4份子张量，寻找num_devices-6,如果切割为3份则num_devices-5，依次num_devices-4）
    num_cuts = 3

    # 2. 初始化种群
    population = initialize_population(num_blocks, num_cuts, pop_size,b1,a2,b2,a3,b3)
    # print(population)
    # print(f'population{population}')
    # 3. NSGA-II 主循环
    prev_front = None
    for gen in range(ngen):
        # 评估种群
        fitness = []
        for ind in population:
            # try:
            fit = evaluate_individual(ind,block_info,device_flops,mem_limit,device_load_dict,device_bandwidth_dict)
            fitness.append(fit)
            # print(fitness)
        # print(f'fitness:{fitness}')
        # 非支配排序
        fronts, ranks = non_dominated_sorting(fitness)
        # print(f'fronts:{fronts}')
        # print(f'ranks:{ranks}')
        # 如果没有前沿，跳过这一代
        if not fronts or not any(fronts):
            print(f"第 {gen} 代: 没有找到前沿")
            population = initialize_population(num_blocks, num_cuts, pop_size, b1, a2, b2, a3, b3)
            continue

        # 计算拥挤度
        crowding = calculate_crowding(fitness, fronts)
        # print(f'crowding:{crowding}')
        # 选择父代 (锦标赛选择)
        parents = tournament_selection(population, fitness, ranks, crowding, pop_size)
        # 生成子代
        offspring = []
        while len(offspring) < pop_size:
            # 选择两个父代
            if len(parents) < 2:
                parents.extend(initialize_population(num_blocks, num_cuts, max(2, pop_size - len(parents)),b1,a2,b2,a3,b3))

            p1, p2 = random.sample(parents, 2)
            # 交叉
            if random.random() < crossover_rate:
                try:
                    c1, c2 = crossover(p1, p2, num_cuts)
                except Exception as e:
                    print(f"交叉时出错: {e}")
                    c1, c2 = p1[:], p2[:]
            else:
                c1, c2 = p1[:], p2[:]

            # 变异
            if random.random() < mutation_rate:
                c1 = mutate(c1, num_blocks, num_cuts, b1, a2, b2, a3, b3)
            if random.random() < mutation_rate:
                c2 = mutate(c2, num_blocks, num_cuts, b1, a2, b2, a3, b3)
            # 如果子代数量超过种群大小，只取所需数量
            if len(offspring) + 2 <= pop_size:
                offspring.extend([c1, c2])
            else:
                offspring.append(c1)

        # 保留精英
        try:
            # print(f'精英保留前population:{population}')
            population = elitism(population, offspring, fitness, pop_size,block_info,device_flops,mem_limit,device_load_dict,device_bandwidth_dict)
            # print(f'精英保留后population:{population}')

        except Exception as e:
            print(f"精英保留时出错: {e}")
            population = parents[:pop_size]

        # 检查终止条件 (帕累托前沿变化)
        if gen > 0 and fronts and check_convergence(fronts[0], prev_front, threshold):
            print(f"在 {gen} 代收敛")
            break

        if fronts and fronts[0]:
            prev_front = fronts[0]

        # 打印进度
        if gen % 1 == 0:
            min_delay = min(f[0] for f in fitness) if fitness and any(f[2] != float('inf') for f in fitness) else float('inf')
            min_bottleneck = min(f[1] for f in fitness) if fitness and any(f[2] != float('inf') for f in fitness) else float('inf')
            min_power = min(f[2] for f in fitness) if fitness and any(f[2] != float('inf') for f in fitness) else float('inf')
            # 检查种群中切割点是否重复
            duplicate_count = sum(1 for ind in population if len(set(ind)) != len(ind))
            print(
                f"第 {gen} 代: 前沿大小 {len(fronts[0]) if fronts and fronts[0] else 0}, 最小总延迟 {min_delay:.8f},最小瓶颈时长 {min_bottleneck:.8f},最小能耗 {min_power:.8f},重复个体数 {duplicate_count}")

    # 4. 返回帕累托最优解和块信息
    return population, block_info

def evaluate_individual_EDP_AMP(ind, block_info, device_flops, mem_limit,device_load_dict,device_bandwidth_dict,name):
    """
      评估个体的适应度（考虑异构设备负载）
      """
    cut_points = ind.copy()
    num_blocks = len(block_info)
    all_cuts = sorted(cut_points)
    # 2. 划分段落
    segments = []
    start = 0
    for cut in all_cuts:
        segments.append(list(range(start, cut)))
        start = cut
    segments.append(list(range(start, num_blocks)))

    # sorted_devices = {
    #     'orin_nx': 1880e9,
    #     'b01_2': 472e9,
    #     'b01_4': 472e9,
    #     'b01_3': 472e9,
    #     'b01_1': 472e9,
    #     'orin_nano': 1310e9,
    # }
    sorted_devices = {
        'b01_4': 472e9,
        'b01_2': 472e9,
        'orin_nano': 1280e9,
        'b01_1': 472e9,
        'orin_nx': 1570e9,
        'b01_3': 472e9,
    }
    for device, flops in sorted_devices.items():
        load = device_load_dict.get(device, 0)
        available_flops = flops * (1 - load)
        sorted_devices[device] = available_flops
    # 3. 计算段落资源需求
    segment_stats = []
    count = 0
    if name=='Resnet':
        device_list = ['b01_4',  'b01_2', 'orin_nano', 'b01_1','orin_nx','b01_3'] #resnet
    elif name=='VGG':
        device_list = ['b01_1','orin_nano', 'b01_4','orin_nx', 'b01_2',   'b01_3']  # VGG19
    elif name=='MobileNet':
        device_list = ['b01_4', 'b01_3', 'b01_1', 'b01_2', 'orin_nx', 'orin_nano']  # mobileNet
    else:
        device_list = ['b01_3', 'b01_2', 'b01_1', 'orin_nx', 'orin_nano', 'b01_4']  # efficientNet


    for seg in segments:
        dev = device_list[count]
        flops = sorted_devices[dev]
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
            'end_layer':block_info[seg[-1]]['end_layer'],
            'device' : dev,
            'device_flop' : flops
        })
        count += 1

    device_stats = sorted(segment_stats, key=lambda x: x['flops'], reverse=True)
    def power(dev, flops, output_size):
        if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
            return 0.000000000000000000001084434900 * flops ** 2.1197336943 + 4015.150342 + output_size /10240
        elif dev == 'orin_nano':
            return 0.000000000000000000000000790173 * flops ** 2.2709473950 + 7308.620708+ output_size /10240
        else:
            return 0.000000000000000000149728199386 * flops ** 1.8440332133 + 8982.426369 + output_size /10240

    # def power(dev, flops, output_size):
    #     if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
    #         return 2600 + 33.7624 * flops ** 0.2416 + 0.1465 * output_size ** 0.3578
    #     elif dev == 'orin_nano':
    #         return 5200 + 6.1416 * flops ** 0.3482 + 0.2189 * output_size ** 0.3092
    #     else:
    #         return 5800 + 7.3463 * flops ** 0.3533 + 30.570317 * math.log(output_size)

    segment_times = []

    total_energy = 0
    for i in range(len(device_stats)):
        dev, flops = device_stats[i]['device'],device_stats[i]['device_flop']
        compute_time = device_stats[i]['flops'] / flops
        device_stats[i]['compute_time'] = compute_time
        comm_time = device_stats[i]['output_size'] * 8 / 3e9  # 这里的带宽为1e9bps
        if device_stats[i]['block_num'] == 5:
            comm_time = 0
        device_stats[i]['comm_time'] = comm_time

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
def evaluate_individual_DP(ind, block_info, device_flops, mem_limit,device_load_dict,device_bandwidth_dict):
    """
      评估个体的适应度（考虑异构设备负载）
      """
    cut_points = ind.copy()
    num_blocks = len(block_info)
    all_cuts = sorted(cut_points)
    # 2. 划分段落
    segments = []
    start = 0
    for cut in all_cuts:
        segments.append(list(range(start, cut)))
        start = cut
    segments.append(list(range(start, num_blocks)))

    # 3. 计算段落资源需求
    segment_stats = []
    count = 0
    for seg in segments:
        # print(f'len(block_info):{len(block_info)}')
        # print(f'len(seg):{len(seg)}')
        total_flops = sum(block_info[i]['flops'] for i in seg)
        total_comm = sum(block_info[i]['comm_tensor'] for i in seg)
        total_memory = sum(block_info[i]['total_memory'] for i in seg)
        last_block_idx = seg[-1]
        output_size = block_info[last_block_idx]['output_size']
        segment_stats.append({
            'block_num': count,
            'name': f'{seg[0]}_{seg[-1]}',
            'total_comm': total_comm,
            'flops': total_flops,
            'memory': total_memory,
            'output_size': output_size,
            'start_layer':block_info[seg[0]]['start_layer'],
            'end_layer':block_info[seg[-1]]['end_layer']
        })
        count += 1

    device_available_flops = {}
    for device, flops in device_flops.items():
        load = device_load_dict.get(device, 0)
        available_flops = flops * (1 - load)
        device_available_flops[device] = available_flops
    sorted_devices = sorted(device_available_flops.items(),
                            key=lambda kv: kv[1],
                            reverse=True
                            )
    device_stats = sorted(segment_stats, key=lambda x: x['flops'], reverse=True)
    def power(dev, flops, output_size):
        if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
            return 0.000000000000000000001084434900 * flops ** 2.1197336943 + 4015.150342 + output_size /10240
        elif dev == 'orin_nano':
            return 0.000000000000000000000000790173 * flops ** 2.2709473950 + 7308.620708+ output_size /10240
        else:
            return 0.000000000000000000149728199386 * flops ** 1.8440332133 + 8982.426369 + output_size /10240
    # def power(dev, flops, output_size):
    #     if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
    #         return 2600 + 33.7624 * flops ** 0.2416 + 0.1465 * output_size ** 0.3578
    #     elif dev == 'orin_nano':
    #         return 5200 + 6.1416 * flops ** 0.3482 + 0.2189 * output_size ** 0.3092
    #     else:
    #         return 5800 + 7.3463 * flops ** 0.3533 + 30.570317 * math.log(output_size)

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


def evaluate_individual2(ind, block_info, device_flops, mem_limit,device_load_dict,device_bandwidth_dict):
    """
      评估个体的适应度（考虑异构设备负载）
      """
    cut_points = ind.copy()
    num_blocks = len(block_info)
    all_cuts = sorted(cut_points)
    # 2. 划分段落
    segments = []
    start = 0
    for cut in all_cuts:
        segments.append(list(range(start, cut)))
        start = cut
    segments.append(list(range(start, num_blocks)))

    # 3. 计算段落资源需求
    segment_stats = []
    count = 0
    for seg in segments:
        # print(f'len(block_info):{len(block_info)}')
        # print(f'len(seg):{len(seg)}')
        total_flops = sum(block_info[i]['flops'] for i in seg)
        total_comm = sum(block_info[i]['comm_tensor'] for i in seg)
        total_memory = sum(block_info[i]['total_memory'] for i in seg)
        last_block_idx = seg[-1]
        output_size = block_info[last_block_idx]['output_size']
        segment_stats.append({
            'block_num': count,
            'name': f'{seg[0]}_{seg[-1]}',
            'total_comm': total_comm,
            'flops': total_flops,
            'memory': total_memory,
            'output_size': output_size,
            'start_layer':block_info[seg[0]]['start_layer'],
            'end_layer':block_info[seg[-1]]['end_layer']
        })
        count += 1

    device_available_flops = {}
    for device, flops in device_flops.items():
        load = device_load_dict.get(device, 0)
        available_flops = flops * (1 - load)
        device_available_flops[device] = available_flops
    sorted_devices = sorted(device_available_flops.items(),
                            key=lambda kv: kv[1],
                            reverse=True
                            )
    # print(f'device_available_flops:{device_available_flops}')
    # print(f'sorted_devices：{sorted_devices}')
    device_stats = sorted(segment_stats, key=lambda x: x['flops'], reverse=True)
    def power(dev, flops, output_size):
        if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
            return 0.000000000000000000001084434900 * flops ** 2.1197336943 + 4015.150342 + output_size /10240
        elif dev == 'orin_nano':
            return 0.000000000000000000000000790173 * flops ** 2.2709473950 + 7308.620708+ output_size /10240
        else:
            return 0.000000000000000000149728199386 * flops ** 1.8440332133 + 8982.426369 + output_size /10240
    # def power(dev, flops, output_size):
    #     if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
    #         return 2600 + 33.7624 * flops ** 0.2416 + 0.1465 * output_size ** 0.3578
    #     elif dev == 'orin_nano':
    #         return 5200 + 6.1416 * flops ** 0.3482 + 0.2189 * output_size ** 0.3092
    #     else:
    #         return 5800 + 7.3463 * flops ** 0.3533 + 30.570317 * math.log(output_size)

    segment_times = []

    total_energy = 0
    count_para = 0
    for i in range(len(device_stats)):
        if device_stats[i]['block_num'] == 0:
            dev1, flops1 = sorted_devices[-1]
            dev2, flops2 = sorted_devices[-2]
            dev3, flops3 = sorted_devices[-3]
            compute_time1 = device_stats[i]['flops'] / (3 * flops1)
            compute_time2 = device_stats[i]['flops'] / (3 * flops2)
            compute_time3 = device_stats[i]['flops'] / (3 * flops3)
            comm_time = device_stats[i]['total_comm'] * 8 *0.8/ (3 * 3e9)  # 这里的带宽为3e9bps,通信额外压缩80%
            device_stats[i]['compute_time'] = max(compute_time1, compute_time2, compute_time3)
            device_stats[i]['comm_time'] = comm_time
            count_para = 1
            device_stats[i]['device'] = dev1
            device_stats[i]['energy'] = power(dev1, device_stats[i]['flops'] / 3,
                                              device_stats[i]['output_size'] / 3) * compute_time1 \
                                        + power(dev2, device_stats[i]['flops'] / 3,
                                                device_stats[i]['output_size'] / 3) * compute_time2 \
                                        + power(dev3, device_stats[i]['flops'] / 3,
                                                device_stats[i]['output_size'] / 3) * compute_time3
            # bandwidth1 = device_bandwidth_dict.get((dev1, sorted_devices[i + 1]), 0) * 1e7


        else:
            dev, flops = sorted_devices[i - count_para]
            compute_time = device_stats[i]['flops'] / flops
            device_stats[i]['compute_time'] = compute_time
            comm_time = device_stats[i]['output_size'] * 8 / 3e9  # 这里的带宽为1e9bps
            if device_stats[i]['block_num'] == 3:
                comm_time = 0
            device_stats[i]['comm_time'] = comm_time
            device_stats[i]['device'] = dev
            device_stats[i]['device_flop'] = flops

            device_stats[i]['energy'] = power(dev, device_stats[i]['flops'],
                                              device_stats[i]['output_size']) * compute_time
        segment_times.append(device_stats[i]['compute_time'])
        segment_times.append(device_stats[i]['comm_time'])
        total_energy += device_stats[i]['energy']
    # print(f'device_stats:{device_stats}')

    total_time = sum(segment_times)
    # print(f'total_flops:{total_flops}')
    # 目标2: 流水线时长（最短设备计算时间+通信时长）（吞吐量）
    Throughput = max(segment_times)

    return (total_time, Throughput, total_energy,device_stats)

def evaluate_individual(ind, block_info, device_flops, mem_limit,device_load_dict,device_bandwidth_dict):
    """
    评估个体的适应度（考虑异构设备负载）
    """
    cut_points = ind.copy()
    num_blocks = len(block_info)
    all_cuts = sorted(cut_points)
    # 2. 划分段落
    segments = []
    start = 0
    for cut in all_cuts:
        segments.append(list(range(start, cut)))
        start = cut
    segments.append(list(range(start, num_blocks)))

    # 3. 计算段落资源需求
    segment_stats = []
    count=0
    for seg in segments:
        # print(f'len(block_info):{len(block_info)}')
        # print(f'len(seg):{len(seg)}')
        total_flops = sum(block_info[i]['flops'] for i in seg)
        total_comm = sum(block_info[i]['comm_tensor'] for i in seg)
        total_memory = sum(block_info[i]['total_memory'] for i in seg)
        last_block_idx = seg[-1]
        output_size = block_info[last_block_idx]['output_size']
        segment_stats.append({
            'block_num': count,
            'name': f'{seg[0]}_{seg[-1]}',
            'total_comm': total_comm,
            'flops': total_flops,
            'memory': total_memory,
            'output_size': output_size,
            'start_layer':block_info[seg[0]]['start_layer'],
            'end_layer':block_info[seg[-1]]['end_layer']
        })
        count += 1

    device_available_flops = {}
    for device, flops in device_flops.items():
        load = device_load_dict.get(device, 0)
        available_flops = flops * (1 - load)
        device_available_flops[device] = available_flops
    sorted_devices = sorted(device_available_flops.items(),
        key=lambda kv: kv[1],
        reverse=True
    )
    # print(f'device_available_flops:{device_available_flops}')
    # print(f'sorted_devices：{sorted_devices}')
    device_stats = sorted(segment_stats, key=lambda x: x['flops'], reverse=True)
    def power(dev, flops, output_size):
        if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
            return 0.000000000000000000001084434900 * flops ** 2.1197336943 + 4015.150342 + output_size /10240
        elif dev == 'orin_nano':
            return 0.000000000000000000000000790173 * flops ** 2.2709473950 + 7308.620708+ output_size /10240
        else:
            return 0.000000000000000000149728199386 * flops ** 1.8440332133 + 8982.426369 + output_size /10240
    # def power(dev,flops,output_size):
    #     if dev in ['b01_1', 'b01_2', 'b01_3','b01_4']:
    #         return 2600 + 33.7624 * flops**0.2416 + 0.1465 * output_size**0.3578
    #     elif dev == 'orin_nano':
    #         return 5200 +  6.1416 * flops**0.3482 + 0.2189 * output_size**0.3092
    #     else:
    #         return 5800 + 7.3463 * flops**0.3533 + 30.570317 * math.log(output_size)

    segment_times= []

    total_energy = 0
    count_para = 0
    for i in range(len(device_stats)):
        if device_stats[i]['block_num'] == 0:
            dev1,flops1 = sorted_devices[-1]
            dev2,flops2 = sorted_devices[-2]
            dev3,flops3 = sorted_devices[-3]
            compute_time1 = device_stats[i]['flops'] / (3 * flops1)
            compute_time2 = device_stats[i]['flops'] / (3 * flops2)
            compute_time3 = device_stats[i]['flops'] / (3 * flops3)
            comm_time = device_stats[i]['total_comm'] * 8 / (3*3e9)        #这里的带宽为3e9bps，然后3为三份子张量
            device_stats[i]['compute_time'] = max(compute_time1,compute_time2,compute_time3)
            device_stats[i]['comm_time'] = comm_time
            count_para = 1
            device_stats[i]['device'] = dev1
            device_stats[i]['energy'] = power(dev1,device_stats[i]['flops']/3,device_stats[i]['output_size']/3)*compute_time1\
                                        +power(dev2,device_stats[i]['flops']/3,device_stats[i]['output_size']/3)*compute_time2\
                                        +power(dev3, device_stats[i]['flops'] / 3, device_stats[i]['output_size']/3)*compute_time3
            # bandwidth1 = device_bandwidth_dict.get((dev1, sorted_devices[i + 1]), 0) * 1e7


        else:
            dev, flops = sorted_devices[i-count_para]
            compute_time = device_stats[i]['flops'] /  flops
            device_stats[i]['compute_time'] = compute_time
            comm_time = device_stats[i]['output_size'] * 8 / 3e9      #这里的带宽为1e9bps
            if device_stats[i]['block_num'] == 3:
                comm_time=0
            device_stats[i]['comm_time'] = comm_time
            device_stats[i]['device'] = dev
            device_stats[i]['device_flop'] = flops

            device_stats[i]['energy'] = power(dev,device_stats[i]['flops'],device_stats[i]['output_size'])*compute_time
        segment_times.append(device_stats[i]['compute_time'])
        segment_times.append(device_stats[i]['comm_time'])
        total_energy += device_stats[i]['energy']
    # print(f'device_stats:{device_stats}')

    total_time = sum(segment_times)
    # print(f'total_flops:{total_flops}')
    # 目标2: 流水线时长（最短设备计算时间+通信时长）（吞吐量）
    Throughput = max(segment_times)

    return (total_time, Throughput,total_energy)

def initialize_population(num_blocks, num_cuts, pop_size,b1,a2,b2,a3,b3):
    population = []
    for _ in range(pop_size):
        if num_cuts == 0:
            individual = []
        else:
            candidate_positions1 = [i for i in range(b1, a2)]
            candidate_positions2 = [i for i in range(b2, a3)]
            candidate_positions3 = [i for i in range(b3, num_blocks-3)]
            # 确保不请求超过可用位置的数量
            actual_cuts = min(num_cuts, num_blocks)
            if actual_cuts > 0:
                cut_point1 = random.choice(candidate_positions1)    #在所有的逻辑块中随机采样所有的可能的切割点
                cut_point2 = random.choice(candidate_positions2)
                cut_point3 = random.choice(candidate_positions3)
                individual = [cut_point1, cut_point2,cut_point3]
            else:
                individual = []

        population.append(individual)
    return population
def crossover(p1, p2, num_cuts):
    """交叉操作 - 确保切割点不重复"""
    if num_cuts <= 1:
        return p1[:], p2[:]

    # 确保切割点排序
    p1 = sorted(p1)
    p2 = sorted(p2)

    # 选择交叉点
    cross_point = random.randint(1, num_cuts - 1)

    # 创建新个体
    child1 = p1[:cross_point] + p2[cross_point:]
    child2 = p2[:cross_point] + p1[cross_point:]


    child1 = sorted(set(child1))
    child2 = sorted(set(child2))


    return child1, child2


def mutate(individual, num_blocks, num_cuts,b1,a2,b2,a3,b3):
    """变异操作 - 确保切割点不重复"""
    if num_cuts == 0:
        return individual

    # 创建新个体的副本
    new_individual = individual[:]

    # 随机选择一个切割点进行变异,    # 生成新的切割点位置，确保不重复且在有效范围内
    idx = random.randint(0, num_cuts-1)
    if idx == 0:
        candidate_positions1 = [i for i in range(b1, a2)if i not in new_individual]
        new_cut = random.choice(candidate_positions1)
        new_individual[idx] = new_cut

    elif idx == 1:
        candidate_positions2 = [i for i in range(b2, a3)]
        new_cut = random.choice(candidate_positions2)
        new_individual[idx] = new_cut
    else:
        candidate_positions3 = [i for i in range(b3, num_blocks-1)if i not in new_individual]
        new_cut = random.choice(candidate_positions3)
        new_individual[idx] = new_cut
    new_individual.sort()

    return new_individual

def non_dominated_sorting(fitness):
    """非支配排序"""
    pop_size = len(fitness)
    if pop_size == 0:
        return [], []

    # 支配关系矩阵
    dominates = [[False] * pop_size for _ in range(pop_size)]
    # 被支配计数
    dominated_count = [0] * pop_size
    # 支配解集合
    dominates_set = [[] for _ in range(pop_size)]
    # 前沿列表
    fronts = [[]]

    # 计算支配关系
    for i in range(pop_size):
        for j in range(pop_size):
            if i == j:
                continue
            if dominates_fitness(fitness[i], fitness[j]):
                dominates[i][j] = True
                dominates_set[i].append(j)
            elif dominates_fitness(fitness[j], fitness[i]):
                dominated_count[i] += 1

        # 第一前沿 (非被支配解)
        if dominated_count[i] == 0:
            fronts[0].append(i)

    # 如果没有找到任何前沿，直接返回空结果
    if not fronts[0]:
        return [], [0] * pop_size

    # 分层其他前沿
    current_front = 0
    while current_front < len(fronts) and fronts[current_front]:
        next_front = []
        for i in fronts[current_front]:
            for j in dominates_set[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    next_front.append(j)

        if next_front:
            fronts.append(next_front)
        current_front += 1

    # 为每个个体分配前沿等级
    ranks = [0] * pop_size
    for rank, front in enumerate(fronts):
        for i in front:
            ranks[i] = rank

    return fronts, ranks

def dominates_fitness(f1, f2):
    """判断f1是否支配f2 (所有目标最小化)"""
    # f1在所有目标上不劣于f2，且至少一个目标更好
    not_worse = all(x <= y for x, y in zip(f1, f2))
    better = any(x < y for x, y in zip(f1, f2))
    return not_worse and better

def calculate_crowding(fitness, fronts):
    """计算拥挤度距离"""
    num_objectives = len(fitness[0]) if fitness else 0
    crowding = [0] * len(fitness) if fitness else []

    if not fitness or not fronts:
        return crowding

    for front in fronts:
        if not front:
            continue

        # 对每个目标计算拥挤度
        for obj_idx in range(num_objectives):
            # 按当前目标排序
            try:
                sorted_front = sorted(front, key=lambda i: fitness[i][obj_idx])
            except:
                continue

            # 跳过空前沿
            if not sorted_front:
                continue

            min_val = fitness[sorted_front[0]][obj_idx]
            max_val = fitness[sorted_front[-1]][obj_idx]

            # 边界点有无限拥挤度
            if len(sorted_front) > 1:
                crowding[sorted_front[0]] = float('inf')
                crowding[sorted_front[-1]] = float('inf')
            elif len(sorted_front) == 1:
                crowding[sorted_front[0]] = float('inf')

            # 计算内部点的拥挤度
            if max_val - min_val < 1e-8 or len(sorted_front) <= 2:
                continue

            for i in range(1, len(sorted_front) - 1):
                idx = sorted_front[i]
                next_val = fitness[sorted_front[i + 1]][obj_idx]
                prev_val = fitness[sorted_front[i - 1]][obj_idx]
                crowding[idx] += (next_val - prev_val) / (max_val - min_val)

    return crowding

def tournament_selection(population, fitness, ranks, crowding, num_parents):
    """锦标赛选择父代"""
    parents = []
    # if not population or not fitness:
    #     return initialize_population(26,len(population[0]) if population else [],)

    for _ in range(num_parents):
        # 随机选择4个候选
        candidates = random.sample(range(len(population)), min(4, len(population)))
        # 按前沿等级和拥挤度排序
        try:
            candidates.sort(key=lambda i: (ranks[i], -crowding[i]))
        except:
            parents.append(population[random.choice(candidates)])
            continue

        parents.append(population[candidates[0]])
    return parents

def elitism(parents, offspring, parent_fitness, pop_size,block_info,device_flops,mem_limit,device_load_dict,device_bandwidth_dict):
    """精英保留策略"""
    combined = parents + offspring
    # 评估所有子代
    # print(f'combined:{combined}')
    offspring_fitness = []
    for ind in offspring:
        try:
            # 这里需要传入实际参数，但当前上下文没有
            # 由于这是一个简化版，我们假设子代已经被评估
            fit = evaluate_individual(ind, block_info, device_flops, mem_limit, device_load_dict, device_bandwidth_dict)
            # fit = (0, 0, 0, 0)  # 占位符
            offspring_fitness.append(fit)
        except:
            offspring_fitness.append((float('inf'), float('inf'), float('inf'), float('inf')))

    combined_fitness = parent_fitness + offspring_fitness

    # 非支配排序
    fronts, ranks = non_dominated_sorting(combined_fitness)
    # print(f'fronts:{fronts}')
    # print(f'ranks:{ranks}')
    if not fronts:
        return parents[:pop_size]

    # 计算拥挤度
    crowding = calculate_crowding(combined_fitness, fronts)

    # 选择前pop_size个个体
    indices = list(range(len(combined)))
    try:
        indices.sort(key=lambda i: (ranks[i], -crowding[i]))
    except:
        indices = list(range(len(combined)))

    return [combined[i] for i in indices[:pop_size]]

def check_convergence(current_front, prev_front, threshold):
    """检查帕累托前沿是否收敛"""
    if not prev_front or not current_front:
        return False
    # print(f'current_front:{current_front}')
    # print(f'prev_front:{prev_front}')

    # 计算前沿变化率 (使用目标空间距离)
    min_distances = []
    for i in current_front:
        min_dist = min(np.linalg.norm(np.array(i) - np.array(j)) for j in prev_front)
        min_distances.append(min_dist)
    # print(f'min_distances:{min_distances}')

    avg_change = sum(min_distances) / len(min_distances)
    # print(f'avg_change:{avg_change}')


    return avg_change < threshold

def case_select(df, data):
    cases = []
    # 遍历每个瓶颈段
    start_idx, end_idx = data['start_layer'], data['end_layer'],

    # 获取起始节点信息
    start_row = df[df['idx'] == start_idx]
    if not start_row.empty:
        cut_layer = start_row.iloc[0]['node']
    else:
        cut_layer = None

    # 获取结束节点信息
    end_row = df[df['idx'] == end_idx]
    if not end_row.empty:
        paste_layer = end_row.iloc[0]['node']
    else:
        paste_layer = None
    if start_idx==0:
        start_idx = 4
        cut_layer= 'maxpool'

    # 如果找到了有效的切割点，添加到配置列表
    if cut_layer and paste_layer:
        cases.append({
            'cut_layer': cut_layer,
            'paste_layer': paste_layer,
            'start_idx': start_idx,
            'end_idx': end_idx,
        })

    return cases
def split_model(model, start_cut, end_cut):
    traced = symbolic_trace(model)

    # 查找起始和结束节点（增加容错处理）
    nodes = list(traced.graph.nodes)
    # for i in nodes:
    #     print(i.target)
    #     print(i.name)
    start_node = next(n for n in nodes if n.name == start_cut)
    end_node = next(n for n in nodes if n.name == end_cut)

    # 构建前向部分
    front_graph = torch.fx.Graph()
    front_remap = {}
    front_input = None

    # 复制输入节点和前置节点
    for node in nodes:
        if node.op == 'placeholder':
            front_input = front_graph.placeholder(node.name)
            front_remap[node] = front_input
        if node == start_node:
            break
        if node.op != 'placeholder':
            new_node = front_graph.node_copy(node, lambda n: front_remap[n])
            front_remap[node] = new_node

    # 前向部分输出为start_node的输入
    front_graph.output(front_remap[start_node.args[0]])
    front_module = GraphModule(traced, front_graph)

    # 构建中间部分
    mid_graph = torch.fx.Graph()
    mid_input = mid_graph.placeholder('mid_input')
    mid_remap = {start_node.args[0]: mid_input}

    current_node = start_node
    while current_node != end_node.next:
        new_node = mid_graph.node_copy(current_node, lambda n: mid_remap.get(n, mid_input))
        mid_remap[current_node] = new_node
        current_node = current_node.next

    mid_graph.output(mid_remap[end_node])
    mid_module = GraphModule(traced, mid_graph)

    # 构建后向部分（关键修正部分）
    tail_graph = torch.fx.Graph()
    tail_input = tail_graph.placeholder('tail_input')
    tail_remap = {end_node: tail_input}

    current_node = end_node.next
    output_val = None

    # 只复制有效节点，跳过output节点
    while current_node is not None:
        if current_node.op == 'output':
            # 捕获原始输出值
            output_val = current_node.args[0]
            break
        new_node = tail_graph.node_copy(
            current_node,
            lambda n: tail_remap.get(n, tail_input)
        )
        tail_remap[current_node] = new_node
        current_node = current_node.next

    # 添加新的输出节点
    if output_val is not None:
        tail_graph.output(tail_remap[output_val])
    else:
        # 处理没有后续层的情况
        tail_graph.output(tail_input)

    tail_module = GraphModule(traced, tail_graph)

    return front_module, mid_module, tail_module

def create_split_fn_4_grid(model, start_layer, end_layer, num_splits=4):
    front, mid, tail = split_model(model, start_layer, end_layer)

    def forward_fn(x):
        # 前向传播
        front_out = front(x)

        # 空间维度分割为4份
        _, _, h, w = front_out.shape
        h_chunk = h // 2
        w_chunk = w // 2

        chunks = [
            front_out[:, :, :h_chunk, :w_chunk],
            front_out[:, :, :h_chunk, w_chunk:],
            front_out[:, :, h_chunk:, :w_chunk],
            front_out[:, :, h_chunk:, w_chunk:],
        ]
        # 并行处理中间部分
        mid_outs = [mid(chunk) for chunk in chunks]

        # 重新拼接张量
        top = torch.cat([mid_outs[0], mid_outs[1]], dim=3)
        bottom = torch.cat([mid_outs[2], mid_outs[3]], dim=3)
        concat_out = torch.cat([top, bottom], dim=2)

        return tail(concat_out)

    return forward_fn
def create_split_fn_4_weight(model, start_layer, end_layer, num_splits=4):
    front, mid, tail = split_model(model, start_layer, end_layer)

    front, mid, tail = split_model(model, start_layer, end_layer)

    def forward_fn(x):
        front_out = front(x)
        _, _, h, w = front_out.shape
        chunk_width = w // 4  # 计算每份宽度

        # 沿宽度切割为4份
        chunks = [
            front_out[:, :, :, 0:chunk_width],
            front_out[:, :, :, chunk_width:2 * chunk_width],
            front_out[:, :, :, 2 * chunk_width:3 * chunk_width],
            front_out[:, :, :, 3 * chunk_width:]
        ]

        # 并行处理中间层
        mid_outs = [mid(chunk) for chunk in chunks]

        # 沿宽度维度拼接结果
        concat_out = torch.cat(mid_outs, dim=3)
        return tail(concat_out)

    return forward_fn

def create_split_fn_4_height(model, start_layer, end_layer, num_splits=4):
    front, mid, tail = split_model(model, start_layer, end_layer)

    def forward_fn(x):
        front_out = front(x)
        _, _, h, w = front_out.shape
        chunk_height = h // 4  # 计算每份高度

        # 沿高度切割为4份
        chunks = [
            front_out[:, :, 0:chunk_height, :],
            front_out[:, :, chunk_height:2 * chunk_height, :],
            front_out[:, :, 2 * chunk_height:3 * chunk_height, :],
            front_out[:, :, 3 * chunk_height:, :]
        ]

        # 并行处理中间层
        mid_outs = [mid(chunk) for chunk in chunks]

        # 沿高度维度拼接结果
        concat_out = torch.cat(mid_outs, dim=2)
        return tail(concat_out)

    return forward_fn

def create_split_fn_2_weight(model, start_layer, end_layer):
    front, mid, tail = split_model(model, start_layer, end_layer)

    def forward_fn(x):
        # 前向传播
        front_out = front(x)

        # 沿宽度分割为两份
        _, _, h, w = front_out.shape
        w_split = w // 2  # 计算分割点

        # 切割左右两部分
        left_chunk = front_out[:, :, :, :w_split]
        right_chunk = front_out[:, :, :, w_split:]

        # 并行处理中间部分
        mid_left = mid(left_chunk)
        mid_right = mid(right_chunk)

        # 沿宽度重新拼接
        concat_out = torch.cat([mid_left, mid_right], dim=3)

        return tail(concat_out)

    return forward_fn

def create_split_fn_2_height(model, start_layer, end_layer):
    front, mid, tail = split_model(model, start_layer, end_layer)

    def forward_fn(x):
        # 前向传播
        front_out = front(x)

        # 沿高度分割为两份
        _, _, h, w = front_out.shape
        h_split = h // 2  # 计算高度分割点

        # 切割上下两部分
        top_chunk = front_out[:, :, :h_split, :]
        bottom_chunk = front_out[:, :, h_split:, :]

        # 并行处理中间部分
        mid_top = mid(top_chunk)
        mid_bottom = mid(bottom_chunk)

        # 沿高度重新拼接
        concat_out = torch.cat([mid_top, mid_bottom], dim=2)

        return tail(concat_out)

    return forward_fn
def create_split_fn_3_weight(model, start_layer, end_layer, num_splits=3):
    front, mid, tail = split_model(model, start_layer, end_layer)

    def forward_fn(x):
        front_out = front(x)
        _, _, h, w = front_out.shape
        chunk_width = w // 3  # 计算每份宽度

        # 沿宽度切割为4份
        chunks = [
            front_out[:, :, :, 0:chunk_width],
            front_out[:, :, :, chunk_width:2 * chunk_width],
            front_out[:, :, :, 2 * chunk_width:],
        ]

        # 并行处理中间层
        mid_outs = [mid(chunk) for chunk in chunks]

        # 沿宽度维度拼接结果
        concat_out = torch.cat(mid_outs, dim=3)
        return tail(concat_out)

    return forward_fn

def create_split_fn_3_height(model, start_layer, end_layer, num_splits=3):
    front, mid, tail = split_model(model, start_layer, end_layer)
    def forward_fn(x):
        front_out = front(x)
        _, _, h, w = front_out.shape
        chunk_height = h // 3  # 计算每份高度

        # 沿高度切割为4份
        chunks = [
            front_out[:, :, 0:chunk_height, :],
            front_out[:, :, chunk_height:2 * chunk_height, :],
            front_out[:, :, 2 * chunk_height:, :],
        ]

        # 并行处理中间层
        mid_outs = [mid(chunk) for chunk in chunks]

        # 沿高度维度拼接结果
        concat_out = torch.cat(mid_outs, dim=2)
        return tail(concat_out)

    return forward_fn

# 定义 ImageDataset 类加载测试数据集
class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_files, images_dir, preprocess):
        self.image_files = image_files
        self.images_dir = images_dir
        self.preprocess = preprocess

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.image_files[idx])
        img = Image.open(img_path).convert('RGB')
        input_tensor = self.preprocess(img)
        return input_tensor, self.image_files[idx]

#精度损失评估类
class MultiModelEvaluator:
    def __init__(self, cases, images_dir, ground_truth_path, batch_size=64):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.cases = cases
        self.images_dir = images_dir
        self.ground_truth_path = ground_truth_path
        self.batch_size = batch_size

        # 加载原始模型
        self.base_model = resnet152(weights=ResNet152_Weights.IMAGENET1K_V1).to(self.device)
        self.base_model.eval()

        # 定义十种种切割方法
        self.split_methods = {
            'split_2_height': create_split_fn_2_height,
            'split_2_weight': create_split_fn_2_weight,
            'split_3_height': create_split_fn_3_height,
            'split_3_weight': create_split_fn_3_weight,
            'split_4_height': create_split_fn_4_height,
            'split_4_weight': create_split_fn_4_weight,
            'split_4_grid': create_split_fn_4_grid
        }

        # 创建所有切割模型
        self.models = {}
        for case in cases:
            case_key = f"{case['cut_layer']}--{case['paste_layer']}"
            self.models[case_key] = {}

            # 为每种切割方法创建模型
            for method_name, split_fn in self.split_methods.items():
                model = self.create_cut_model(case, split_fn)
                self.models[case_key][method_name] = {
                    'model': model,
                    'predictions': []
                }

        # 图像预处理
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # 加载图像文件列表
        self.image_files = [f for f in os.listdir(images_dir) if f.endswith(".JPEG")]
        self.dataset = ImageDataset(self.image_files, images_dir, self.preprocess)
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # 加载真实标签
        self.ground_truth = self.load_ground_truth()

    def create_cut_model(self, case, split_fn):
        """创建切割模型（使用指定的切割函数）"""
        # 使用基础模型的权重引用，避免复制
        model = resnet152(weights=None).to(self.device)

        # 共享基础权重
        for param_src, param_dest in zip(self.base_model.parameters(), model.parameters()):
            param_dest.data = param_src.data
            param_dest.requires_grad = False

        # 应用指定的切割函数
        forward_fn = split_fn(model, case['cut_layer'], case['paste_layer'])
        return forward_fn

    def load_ground_truth(self):
        """加载真实标签"""
        ground_truth = {}
        with open(self.ground_truth_path, 'r') as f:
            for line in f:
                parts = line.strip().split(': ')
                if len(parts) >= 2:
                    img_name = parts[0]
                    true_class = parts[1]
                    ground_truth[img_name] = true_class
        return ground_truth

    def evaluate(self):
        """执行评估（包含七种切割方式）"""
        start_time = time.time()

        # 使用大batch一次处理所有模型
        with torch.no_grad():
            for inputs, img_names in tqdm(self.dataloader, desc="处理批次"):
                inputs = inputs.to(self.device, non_blocking=True)

                # 对每个切割方案执行推理
                for case_key, methods in self.models.items():
                    for method_name, method_info in methods.items():
                        outputs = method_info['model'](inputs)
                        probabilities = torch.nn.functional.softmax(outputs, dim=1)
                        predicted_classes = torch.argmax(probabilities, dim=1).cpu().numpy()

                        # 存储预测结果
                        for img_name, pred_class in zip(img_names, predicted_classes):
                            img_base = os.path.splitext(img_name)[0]
                            method_info['predictions'].append((img_base, str(pred_class)))

        # 计算准确率并保存结果
        for case in self.cases:
            case_key = f"{case['cut_layer']}--{case['paste_layer']}"
            case_methods = self.models.get(case_key, {})

            # 初始化准确率字典
            case['accuracies'] = {}
            best_accuracy = 0
            best_method = None

            for method_name, method_info in case_methods.items():
                predict_txt = f"test5h/CutPredict{case['cut_layer']}--{case['paste_layer']}_{method_name}_5h.txt"

                # 写入预测文件
                with open(predict_txt, 'w') as f:
                    for img_base, pred_class in method_info['predictions']:
                        f.write(f"{img_base}: {pred_class}\n")

                # 计算准确率
                correct = 0
                total = 0
                for img_base, pred_class in method_info['predictions']:
                    true_class = self.ground_truth.get(img_base)
                    if true_class and true_class == pred_class:
                        correct += 1
                    total += 1

                accuracy = correct / total if total > 0 else 0
                case['accuracies'][method_name] = accuracy

                # 更新最佳方法
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_method = method_name

                print(f"切割方案 {case_key} 方法 {method_name} 准确率: {accuracy:.4f} ({correct}/{total})")

            # 记录最佳准确率和方法
            case['best_accuracy'] = best_accuracy
            case['best_method'] = best_method
            print(f"切割方案 {case_key} 最佳方法: {best_method} 准确率: {best_accuracy:.4f}")

        elapsed = time.time() - start_time
        print(f"评估完成! 总耗时: {elapsed:.4f}秒")
        return self.cases

def parallel_evulate(data):
    print(f'data:{data}')
    split_layer =  next(d for d in data[3] if d.get('block_num') == 2)
    cases = case_select(df, split_layer)
    print(f'验证的瓶颈层案例cases：{cases}')

    images_dir = r"../5h"
    ground_truth_path = r"ground_truth_label_5h.txt"

    # 创建评估器
    evaluator = MultiModelEvaluator(
        cases=cases,
        images_dir=images_dir,
        ground_truth_path=ground_truth_path,
        batch_size=32  # 更大的批处理大小
    )

    # 执行评估
    results = evaluator.evaluate()
    print(results)
    best_case = max(results, key=lambda x: x['best_accuracy'])
    print(f"最佳切割方法: {best_case['best_method']}")

    return best_case
def plot_pareto_front_VGG(pareto_solutions, block_info, device_flops, mem_limit, device_load_dict, device_bandwidth_dict):
    if not pareto_solutions:
        print("No Pareto solutions found")
        return

    # Re-evaluate all Pareto solutions
    fitness_values = []
    # all_device_stats = []
    result_data = []
    for solution in pareto_solutions:
        result = evaluate_individual2(
            solution,
            block_info,
            device_flops,
            mem_limit,
            device_load_dict,
            device_bandwidth_dict
        )
        if result[0] < float('inf'):
            result_data.append(result)
            fitness_values.append(result[:3])  # First four objectives
            # all_device_stats.append(result[3])  # Device statistics
            # print(result[4])

    # Convert to numpy array
    fitness_array = np.array(fitness_values)
    # print(f'fitness_array{fitness_array}')
    # objectives = ['Total Delay (s)', 'Total Communication (MB)', 'Memory Std Dev', 'Compute Time Std Dev']
    result_dp = evaluate_individual_DP(
        [39,41,42,43,44],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict
    )
    result_edp_amp = evaluate_individual_EDP_AMP(
        [6,14,16,25,27],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict,
        name='VGG'
    )
    result_mopar = mopar0.get_slice_configs(model=vgg19())

    # result_proportion = proportional_division_0.evaluate_individual_proportion(block_info)
    # 定义每个指标最优的个体索引
    best_delay_idx = np.argmin(fitness_array[:, 0])
    best_bottle_idx = np.argmin(fitness_array[:, 1])
    best_energy_idx = np.argmin(fitness_array[:, 2])
    print(best_delay_idx, best_bottle_idx, best_energy_idx)
    evaluate_ind=[]
    # print(f'best_delay:{result_data[best_delay_idx]}')
    # print(f'best_bottle:{result_data[best_bottle_idx]}')
    # print(f'best_energy:{result_data[best_energy_idx]}')

    evaluate_ind.append(result_data[best_delay_idx])
    evaluate_ind.append(result_data[best_bottle_idx])
    evaluate_ind.append(result_data[best_energy_idx])
    evaluate_ind.append(result_dp)
    evaluate_ind.append(result_mopar)
    # evaluate_ind.append(result_proportion)
    evaluate_ind.append(result_edp_amp)

    for i in evaluate_ind:
        print(i)
    draw_compare(evaluate_ind)
    # draw_pareto_front(evaluate_ind)

def plot_pareto_front_EfficientNet(pareto_solutions, block_info, device_flops, mem_limit, device_load_dict, device_bandwidth_dict):
    if not pareto_solutions:
        print("No Pareto solutions found")
        return

    # Re-evaluate all Pareto solutions
    fitness_values = []
    # all_device_stats = []
    result_data = []
    for solution in pareto_solutions:
        result = evaluate_individual2(
            solution,
            block_info,
            device_flops,
            mem_limit,
            device_load_dict,
            device_bandwidth_dict
        )
        if result[0] < float('inf'):
            result_data.append(result)
            fitness_values.append(result[:3])  # First four objectives
            # all_device_stats.append(result[3])  # Device statistics
            # print(result[4])

    # Convert to numpy array
    fitness_array = np.array(fitness_values)
    # print(f'fitness_array{fitness_array}')
    # objectives = ['Total Delay (s)', 'Total Communication (MB)', 'Memory Std Dev', 'Compute Time Std Dev']
    result_dp = evaluate_individual_DP(
        [48,49,56,57,61],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict
    )
    result_edp_amp = evaluate_individual_EDP_AMP(
        [10,17,25,41,50],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict,
        name='EfficientNet'
    )
    result_mopar = mopar0.get_slice_configs(model=efficientnet_b0())

    # result_proportion = proportional_division_0.evaluate_individual_proportion(block_info)
    # 定义每个指标最优的个体索引
    best_delay_idx = np.argmin(fitness_array[:, 0])
    best_bottle_idx = np.argmin(fitness_array[:, 1])
    best_energy_idx = np.argmin(fitness_array[:, 2])
    print(best_delay_idx, best_bottle_idx, best_energy_idx)
    evaluate_ind=[]
    # print(f'best_delay:{result_data[best_delay_idx]}')
    # print(f'best_bottle:{result_data[best_bottle_idx]}')
    # print(f'best_energy:{result_data[best_energy_idx]}')

    evaluate_ind.append(result_data[best_delay_idx])
    evaluate_ind.append(result_data[best_bottle_idx])
    evaluate_ind.append(result_data[best_energy_idx])
    evaluate_ind.append(result_dp)
    evaluate_ind.append(result_mopar)
    # evaluate_ind.append(result_proportion)
    evaluate_ind.append(result_edp_amp)

    for i in evaluate_ind:
        print(i)
    draw_compare(evaluate_ind)
    # draw_pareto_front(evaluate_ind)

def plot_pareto_front_mobileNet(pareto_solutions, block_info, device_flops, mem_limit, device_load_dict, device_bandwidth_dict):
    if not pareto_solutions:
        print("No Pareto solutions found")
        return

    # Re-evaluate all Pareto solutions
    fitness_values = []
    # all_device_stats = []
    result_data = []
    for solution in pareto_solutions:
        result = evaluate_individual2(
            solution,
            block_info,
            device_flops,
            mem_limit,
            device_load_dict,
            device_bandwidth_dict
        )
        if result[0] < float('inf'):
            result_data.append(result)
            fitness_values.append(result[:3])  # First four objectives
            # all_device_stats.append(result[3])  # Device statistics
            # print(result[4])

    # Convert to numpy array
    fitness_array = np.array(fitness_values)
    # print(f'fitness_array{fitness_array}')
    # objectives = ['Total Delay (s)', 'Total Communication (MB)', 'Memory Std Dev', 'Compute Time Std Dev']
    result_dp = evaluate_individual_DP(
        [43,44,48,49,50],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict
    )
    result_edp_amp = evaluate_individual_EDP_AMP(
        [4,11,18,20,36],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict,
        name='MobileNet'
    )
    result_mopar = mopar0.get_slice_configs(model=mobilenet_v3_large())

    # result_proportion = proportional_division_0.evaluate_individual_proportion(block_info)
    # 定义每个指标最优的个体索引
    best_delay_idx = np.argmin(fitness_array[:, 0])
    best_bottle_idx = np.argmin(fitness_array[:, 1])
    best_energy_idx = np.argmin(fitness_array[:, 2])
    print(best_delay_idx, best_bottle_idx, best_energy_idx)
    evaluate_ind=[]
    # print(f'best_delay:{result_data[best_delay_idx]}')
    # print(f'best_bottle:{result_data[best_bottle_idx]}')
    # print(f'best_energy:{result_data[best_energy_idx]}')

    evaluate_ind.append(result_data[best_delay_idx])
    evaluate_ind.append(result_data[best_bottle_idx])
    evaluate_ind.append(result_data[best_energy_idx])
    evaluate_ind.append(result_dp)
    evaluate_ind.append(result_mopar)
    # evaluate_ind.append(result_proportion)
    evaluate_ind.append(result_edp_amp)

    for i in evaluate_ind:
        print(i)
    draw_compare(evaluate_ind)
    # draw_pareto_front(evaluate_ind)
def plot_pareto_front_resnet(pareto_solutions, block_info, device_flops, mem_limit, device_load_dict, device_bandwidth_dict):
    if not pareto_solutions:
        print("No Pareto solutions found")
        return

    # Re-evaluate all Pareto solutions
    fitness_values = []
    # all_device_stats = []
    result_data = []
    for solution in pareto_solutions:
        result = evaluate_individual2(
            solution,
            block_info,
            device_flops,
            mem_limit,
            device_load_dict,
            device_bandwidth_dict
        )
        if result[0] < float('inf'):
            result_data.append(result)
            fitness_values.append(result[:3])  # First four objectives
            # all_device_stats.append(result[3])  # Device statistics
            # print(result[4])

    # Convert to numpy array
    fitness_array = np.array(fitness_values)
    # print(f'fitness_array{fitness_array}')
    # objectives = ['Total Delay (s)', 'Total Communication (MB)', 'Memory Std Dev', 'Compute Time Std Dev']
    result_dp = evaluate_individual_DP(
        [1,52,53,54,55],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict
    )
    result_edp_amp = evaluate_individual_EDP_AMP(
        [8,13,27,32,50],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict,
        name= 'Resnet'
    )
    result_mopar = mopar0.get_slice_configs(model=resnet152())

    # result_proportion = proportional_division_0.evaluate_individual_proportion(block_info)
    # 定义每个指标最优的个体索引
    best_delay_idx = np.argmin(fitness_array[:, 0])
    best_bottle_idx = np.argmin(fitness_array[:, 1])
    best_energy_idx = np.argmin(fitness_array[:, 2])
    print(best_delay_idx, best_bottle_idx, best_energy_idx)
    evaluate_ind=[]
    # print(f'best_delay:{result_data[best_delay_idx]}')
    # print(f'best_bottle:{result_data[best_bottle_idx]}')
    # print(f'best_energy:{result_data[best_energy_idx]}')

    evaluate_ind.append(result_data[best_delay_idx])
    evaluate_ind.append(result_data[best_bottle_idx])
    evaluate_ind.append(result_data[best_energy_idx])
    evaluate_ind.append(result_dp)
    evaluate_ind.append(result_mopar)
    # evaluate_ind.append(result_proportion)
    evaluate_ind.append(result_edp_amp)

    for i in evaluate_ind:
        print(i)
    draw_compare(evaluate_ind)
    # draw_pareto_front(evaluate_ind)
def plot_pareto_front_VGG_all(pareto_solutions, block_info, device_flops, mem_limit, device_load_dict, device_bandwidth_dict):
    if not pareto_solutions:
        print("No Pareto solutions found")
        return

    # 重新评估所有帕累托解
    result_data = []
    for solution in pareto_solutions:
        result = evaluate_individual2(
            solution,
            block_info,
            device_flops,
            mem_limit,
            device_load_dict,
            device_bandwidth_dict
        )
        if result[0] < float('inf'):
            result_data.append(result)

    result_dp = evaluate_individual_DP(
        [39,41,42,43,44],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict
    )
    result_edp_amp = evaluate_individual_EDP_AMP(
        [6,14,16,25,27],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict,
        name='VGG'
    )
    result_mopar = mopar0.get_slice_configs(model=vgg19())


    # 构建 evaluate_ind: 所有帕累托前沿点 + 对比方法
    evaluate_ind = result_data + [result_dp, result_mopar, result_edp_amp]

    # 生成方法名称列表（用于图例）
    # 帕累托前沿点统一名称，对比方法各自独立
    method_names = ['Pareto Front Points'] * len(result_data) + ['Latency-Optimal', 'MOPAR', 'EDP-AMP']

    print(f"Total points: {len(evaluate_ind)} (Pareto: {len(result_data)}, Others: 3)")

    # 绘制三维帕累托图，指定前 len(result_data) 个点为帕累托前沿点
    draw_3d_pareto(evaluate_ind, method_names, pareto_count=len(result_data))
    draw_pareto_front(evaluate_ind, method_names, pareto_count=len(result_data))
def plot_pareto_front_efficientNet_all(pareto_solutions, block_info, device_flops, mem_limit, device_load_dict, device_bandwidth_dict):
    if not pareto_solutions:
        print("No Pareto solutions found")
        return

    # 重新评估所有帕累托解
    result_data = []
    for solution in pareto_solutions:
        result = evaluate_individual2(
            solution,
            block_info,
            device_flops,
            mem_limit,
            device_load_dict,
            device_bandwidth_dict
        )
        if result[0] < float('inf'):
            result_data.append(result)

    result_dp = evaluate_individual_DP(
        [48,49,56,57,61],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict
    )
    result_edp_amp = evaluate_individual_EDP_AMP(
        [10,17,25,41,50],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict,
        name='EfficientNet'
    )
    result_mopar = mopar0.get_slice_configs(model=efficientnet_b0())
    # 构建 evaluate_ind: 所有帕累托前沿点 + 对比方法
    evaluate_ind = result_data + [result_dp, result_mopar, result_edp_amp]

    # 生成方法名称列表（用于图例）
    # 帕累托前沿点统一名称，对比方法各自独立
    method_names = ['Pareto Front Points'] * len(result_data) + ['Latency-Optimal', 'MOPAR', 'EDP-AMP']

    print(f"Total points: {len(evaluate_ind)} (Pareto: {len(result_data)}, Others: 3)")

    # 绘制三维帕累托图，指定前 len(result_data) 个点为帕累托前沿点
    draw_3d_pareto(evaluate_ind, method_names, pareto_count=len(result_data))
    draw_pareto_front(evaluate_ind, method_names, pareto_count=len(result_data))
def plot_pareto_front_mobileNet_all(pareto_solutions, block_info, device_flops, mem_limit, device_load_dict, device_bandwidth_dict):
    if not pareto_solutions:
        print("No Pareto solutions found")
        return

    # 重新评估所有帕累托解
    result_data = []
    for solution in pareto_solutions:
        result = evaluate_individual2(
            solution,
            block_info,
            device_flops,
            mem_limit,
            device_load_dict,
            device_bandwidth_dict
        )
        if result[0] < float('inf'):
            result_data.append(result)

    # 获取对比方法的结果
    result_dp = evaluate_individual_DP(
        [43, 44, 48, 49, 50],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict
    )
    result_edp_amp = evaluate_individual_EDP_AMP(
        [4, 11, 18, 20, 36],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict,
        name='MobileNet'
    )
    result_mopar = mopar0.get_slice_configs(model=mobilenet_v3_large())

    # 构建 evaluate_ind: 所有帕累托前沿点 + 对比方法
    evaluate_ind = result_data + [result_dp, result_mopar, result_edp_amp]

    # 生成方法名称列表（用于图例）
    # 帕累托前沿点统一名称，对比方法各自独立
    method_names = ['Pareto Front Points'] * len(result_data) + ['Latency-Optimal', 'MOPAR', 'EDP-AMP']

    print(f"Total points: {len(evaluate_ind)} (Pareto: {len(result_data)}, Others: 3)")

    # 绘制三维帕累托图，指定前 len(result_data) 个点为帕累托前沿点
    draw_3d_pareto(evaluate_ind, method_names, pareto_count=len(result_data))
    draw_pareto_front(evaluate_ind, method_names, pareto_count=len(result_data))
def plot_pareto_front_resnet_all(pareto_solutions, block_info, device_flops, mem_limit, device_load_dict, device_bandwidth_dict):
    if not pareto_solutions:
        print("No Pareto solutions found")
        return

    # 重新评估所有帕累托解
    result_data = []
    for solution in pareto_solutions:
        result = evaluate_individual2(
            solution,
            block_info,
            device_flops,
            mem_limit,
            device_load_dict,
            device_bandwidth_dict
        )
        if result[0] < float('inf'):
            result_data.append(result)

    # 获取对比方法的结果
    result_dp = evaluate_individual_DP(
        [1,52,53,54,55],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict
    )
    result_edp_amp = evaluate_individual_EDP_AMP(
        [8,13,27,32,50],
        block_info,
        device_flops,
        mem_limit,
        device_load_dict,
        device_bandwidth_dict,
        name='Resnet'
    )
    result_mopar = mopar0.get_slice_configs(model=resnet152())

    # 构建 evaluate_ind: 所有帕累托前沿点 + 对比方法
    evaluate_ind = result_data + [result_dp, result_mopar, result_edp_amp]

    # 生成方法名称列表（用于图例）
    # 帕累托前沿点统一名称，对比方法各自独立
    method_names = ['Pareto Front Points'] * len(result_data) + ['Latency-Optimal', 'MOPAR', 'EDP-AMP']

    print(f"Total points: {len(evaluate_ind)} (Pareto: {len(result_data)}, Others: 3)")

    # 绘制三维帕累托图，指定前 len(result_data) 个点为帕累托前沿点
    draw_3d_pareto(evaluate_ind, method_names, pareto_count=len(result_data))
    draw_pareto_front(evaluate_ind, method_names, pareto_count=len(result_data))
def draw_3d_pareto(evaluate_ind, method_names=None, pareto_count=0):
    """
      在三维空间中绘制所有方案，帕累托前沿点用红色星形，其他对比方法用不同形状/颜色。
      不绘制任何连线、曲面或前沿曲线。

      参数:
          evaluate_ind: list of [delay, throughput, energy, details]
          method_names: list of str, 与 evaluate_ind 长度一致
          pareto_count: 前 pareto_count 个点视为帕累托前沿点
      """
    if method_names is None:
        method_names = [f'Method_{i}' for i in range(len(evaluate_ind))]

    # 提取数据
    delays = np.array([data[0] for data in evaluate_ind])
    throughputs = np.array([data[1] for data in evaluate_ind])
    energies = np.array([data[2] for data in evaluate_ind])

    # 分离帕累托前沿点和对比方法点
    pareto_delays = delays[:pareto_count]
    pareto_throughputs = throughputs[:pareto_count]
    pareto_energies = energies[:pareto_count]
    other_delays = delays[pareto_count:]
    other_throughputs = throughputs[pareto_count:]
    other_energies = energies[pareto_count:]
    other_names = method_names[pareto_count:]

    # 创建三维图
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.tick_params(axis='x', labelsize=20)
    ax.tick_params(axis='y', labelsize=20)
    ax.tick_params(axis='z', labelsize=20)
    # 绘制对比方法点（每个方法不同颜色形状）
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', 'p']
    for i, (d, t, e) in enumerate(zip(other_delays, other_throughputs, other_energies)):
        ax.scatter(d, t, e, s=150, marker=markers[i % len(markers)],
                   color=colors[i % len(colors)], edgecolors='black', alpha=0.7,linewidths=0.8,
                   label=other_names[i])

    # 绘制帕累托前沿点（红色星形，统一图例）
    if pareto_count > 0:
        ax.scatter(pareto_delays, pareto_throughputs, pareto_energies,
                   s=200, marker='*', color='red', edgecolors='black',linewidths=0.8,
                   label='Pareto Front Points')
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.zaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    # 设置坐标轴标签
    ax.set_xlabel('Delay', fontsize=20,labelpad=15)
    ax.set_ylabel('Bottleneck', fontsize=20,labelpad=15)
    ax.set_zlabel('Energy', fontsize=20,labelpad=6)
    # ax.set_title('Pareto Front in 3D Space (Delay, Throughput, Energy)', fontsize=16, fontweight='bold')
    ax.invert_yaxis()
    # 图例去重
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    # ax.legend(by_label.values(), by_label.keys(), loc='upper left',bbox_to_anchor=(0.04, 0.8), fontsize=20,handletextpad=0.01,borderpad=0.2,handlelength=1) #efficient
    # ax.legend(by_label.values(), by_label.keys(), loc='upper left',bbox_to_anchor=(0.04, 0.82), fontsize=20,handletextpad=0.01,borderpad=0.2,handlelength=1)  #mobilenet
    ax.legend(by_label.values(), by_label.keys(), loc='upper left',bbox_to_anchor=(0.48, 0.6), fontsize=20,handletextpad=0.01,borderpad=0.2,handlelength=1)  #resnet
    # ax.legend(by_label.values(), by_label.keys(), loc='upper left',bbox_to_anchor=(0.04, 0.8), fontsize=20,handletextpad=0.01,borderpad=0.2,handlelength=1)  #vgg


    ax.view_init(elev=18, azim=-50)
    plt.tight_layout()
    plt.subplots_adjust(left=0.2, right=0.95, top=0.95, bottom=0.1)
    # plt.savefig('model_single_inference_compare/pareto_front_3d_mobilenet.pdf', dpi=300, bbox_inches='tight',pad_inches=0.3)
    # plt.savefig('model_single_inference_compare/pareto_front_3d_efficientnet.pdf', dpi=300, bbox_inches='tight',pad_inches=0.3)
    plt.savefig('model_single_inference_compare/pareto_front_3d_resnet222.pdf', dpi=300, bbox_inches='tight',pad_inches=0.3)
    # plt.savefig('model_single_inference_compare/pareto_front_3d_VGG.pdf', dpi=300,bbox_inches='tight',pad_inches=0.3)

    plt.show()
def draw_pareto_front(evaluate_ind, method_names=None, pareto_count=0):
    """
    绘制三个二维子图，展示延迟、吞吐量、能耗两两之间的关系。
    前 pareto_count 个点视为帕累托前沿点，统一用红色星形；其余为对比方法，各自不同形状颜色。
    不绘制帕累托前沿曲线。

    参数:
        evaluate_ind: list of [delay, throughput, energy, details]
        method_names: list of str, 与 evaluate_ind 长度一致
        pareto_count: 前 pareto_count 个点视为帕累托前沿点
    """
    if method_names is None:
        method_names = [f'Method_{i}' for i in range(len(evaluate_ind))]

    # 提取数据
    delays = np.array([data[0] for data in evaluate_ind])
    throughputs = np.array([data[1] for data in evaluate_ind])
    energies = np.array([data[2] for data in evaluate_ind])

    # 分离前沿点与对比方法
    if pareto_count > 0:
        pareto_delays = delays[:pareto_count]
        pareto_throughputs = throughputs[:pareto_count]
        pareto_energies = energies[:pareto_count]
        other_delays = delays[pareto_count:]
        other_throughputs = throughputs[pareto_count:]
        other_energies = energies[pareto_count:]
        other_names = method_names[pareto_count:]
    else:
        pareto_delays = np.array([])
        pareto_throughputs = np.array([])
        pareto_energies = np.array([])
        other_delays = delays
        other_throughputs = throughputs
        other_energies = energies
        other_names = method_names

    # 设置颜色和标记
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', 'p']
    pareto_marker = '*'
    pareto_color = 'red'
    pareto_size = 120

    # 创建三个子图
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    plt.rcParams.update({'font.size': 14})

    plots_info = [
        {'ax': axes[0], 'xlabel': 'Delay (s)', 'ylabel': 'Energy (J)', 'title': 'Delay vs Energy',
         'pareto_x': pareto_delays, 'pareto_y': pareto_energies,
         'other_x': other_delays, 'other_y': other_energies},
        {'ax': axes[1], 'xlabel': 'Delay (s)', 'ylabel': 'Throughput', 'title': 'Delay vs Throughput',
         'pareto_x': pareto_delays, 'pareto_y': pareto_throughputs,
         'other_x': other_delays, 'other_y': other_throughputs},
        {'ax': axes[2], 'xlabel': 'Energy (J)', 'ylabel': 'Throughput', 'title': 'Energy vs Throughput',
         'pareto_x': pareto_energies, 'pareto_y': pareto_throughputs,
         'other_x': other_energies, 'other_y': other_throughputs}
    ]

    for idx, info in enumerate(plots_info):
        ax = info['ax']

        # 1. 绘制对比方法点（每个方法独立图例）
        for i, (x, y) in enumerate(zip(info['other_x'], info['other_y'])):
            ax.scatter(x, y, s=80, marker=markers[i % len(markers)],
                       color=colors[i % len(colors)], edgecolors='black', alpha=0.7,
                       label=other_names[i])

        # 2. 绘制帕累托前沿点（统一红色星形，只在第一个子图添加一次图例）
        if pareto_count > 0 and len(info['pareto_x']) > 0:
            ax.scatter(info['pareto_x'], info['pareto_y'], s=pareto_size, marker=pareto_marker,
                       color=pareto_color, edgecolors='black',
                       label='Pareto Front Points' if idx == 0 else "")

        # 3. 设置标签和标题
        ax.set_xlabel(info['xlabel'], fontsize=14)
        ax.set_ylabel(info['ylabel'], fontsize=14)
        ax.set_title(info['title'], fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')

        # 4. 图例去重
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), loc='best', fontsize=10, ncol=2)
    plt.tight_layout()
    # plt.savefig('model_single_inference_compare/pareto_front_mobilenet.pdf', dpi=300, bbox_inches='tight')
    # plt.savefig('model_single_inference_compare/pareto_front_efficientnet.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('model_single_inference_compare/pareto_front_resnet222.pdf', dpi=300, bbox_inches='tight')
    # plt.savefig('model_single_inference_compare/pareto_front_VGG.pdf', dpi=300, bbox_inches='tight')

    plt.show()

def draw_compare(evaluate_ind):
    # 方法名称 - 现在有六个方案
    method_names = ['Best_D', 'Best_T', 'Best_E',
                    'Latency-Optimal', 'MOPAR', 'EDP-AMP']

    # 提取各方法的总体指标
    delays = [data[0] for data in evaluate_ind]
    throughputs = [data[1] for data in evaluate_ind]
    energies = [data[2] for data in evaluate_ind]
    details_lists = [data[3] for data in evaluate_ind]

    # 设置颜色方案 - 为六个方案设置不同颜色
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c',
              '#d62728', '#9467bd', '#8c564b']
    # 设置不同的填充图案（hatch），对应六个柱子
    hatches = ['//', '\\\\', 'o', '.', '*', 'xx']  # 注意反斜杠需要转义
    # 设置全局字体
    plt.rcParams.update({'font.size': 24})

    # 1. 延迟对比图
    plt.figure(figsize=(14, 7))  # 增加宽度以容纳六个方法
    bars = plt.bar(method_names, delays, color=colors, edgecolor='black',
                   linewidth=1.5)
    # plt.title('Delay Comparison of Different Methods', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Delay (seconds)', fontsize=24)

    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    plt.grid(True, alpha=0.3, linestyle='--')
    # plt.xticks(rotation=45, ha='right')

    # 在柱子上添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.5f}', ha='center', va='bottom', fontsize=24, fontweight='bold')

    plt.tight_layout()
    # plt.savefig('model_single_inference_compare/delay_mobilenet.pdf')
    # plt.savefig('model_single_inference_compare/delay_efficientnet.pdf')
    plt.savefig('delay_resnet222.pdf')
    # plt.savefig('model_single_inference_compare/delay_vgg.pdf')

    plt.show()

    # 2. 吞吐量对比图
    plt.figure(figsize=(14, 7))
    bars = plt.bar(method_names, throughputs, color=colors, edgecolor='black',
                   linewidth=1.5)
    # plt.title('Throughput Comparison of Different Methods', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Throughput', fontsize=24)

    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    plt.grid(True, alpha=0.3, linestyle='--')
    # plt.xticks(rotation=45, ha='right')

    # 在柱子上添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.5f}', ha='center', va='bottom', fontsize=24, fontweight='bold')

    plt.tight_layout()
    # plt.savefig('model_single_inference_compare/throughput_mobilenet.pdf')
    # plt.savefig('model_single_inference_compare/throughput_efficientnet.pdf')
    plt.savefig('throughput_resnet222.pdf')
    # plt.savefig('model_single_inference_compare/throughput_vgg.pdf')


    plt.show()

    # 3. 能耗对比图
    plt.figure(figsize=(14, 7))
    bars = plt.bar(method_names, energies, color=colors, edgecolor='black',
                   linewidth=1.5)
    # plt.title('Energy Consumption Comparison of Different Methods', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Energy', fontsize=24)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    plt.grid(True, alpha=0.3, linestyle='--')
    # plt.xticks(rotation=45, ha='right')

    # 在柱子上添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.2f}', ha='center', va='bottom', fontsize=24, fontweight='bold')

    plt.tight_layout()
    # plt.savefig('model_single_inference_compare/energy_mobilenet.pdf')
    # plt.savefig('model_single_inference_compare/energy_efficientnet.pdf')
    plt.savefig('energy_resnet222.pdf')
    # plt.savefig('model_single_inference_compare/energy_vgg.pdf')

    plt.show()
    # # 4. 各设备执行时间对比图
    # # 收集所有设备
    # all_devices = set()
    # for details in details_lists:
    #     for item in details:
    #         all_devices.add(item['device'])
    # all_devices = sorted(list(all_devices))
    #
    # # 为每个方法准备设备执行时间数据
    # compute_times_by_method = []
    # comm_times_by_method = []
    #
    # for i, details in enumerate(details_lists):
    #     compute_times = []
    #     comm_times = []
    #
    #     # 按设备分组
    #     device_data = {}
    #     for item in details:
    #         device = item['device']
    #         if device not in device_data:
    #             device_data[device] = {'compute': 0, 'comm': 0}
    #         device_data[device]['compute'] += item['compute_time']
    #         device_data[device]['comm'] += item['comm_time']
    #
    #     # 确保所有设备都有数据
    #     for device in all_devices:
    #         if device in device_data:
    #             compute_times.append(device_data[device]['compute'])
    #             comm_times.append(device_data[device]['comm'])
    #         else:
    #             compute_times.append(0)
    #             comm_times.append(0)
    #
    #     compute_times_by_method.append(compute_times)
    #     comm_times_by_method.append(comm_times)
    #
    # # 绘制堆积柱状图
    # plt.figure(figsize=(12, 8))
    # x = np.arange(len(all_devices))
    # width = 0.2
    #
    # for i, method_name in enumerate(method_names):
    #     offset = i * width
    #     bars_bottom = np.zeros(len(all_devices))
    #
    #     # 计算时间部分
    #     bars_compute = plt.bar(x + offset, compute_times_by_method[i], width,
    #                            bottom=bars_bottom,
    #                            label=f'{method_name} (Compute)',
    #                            color=plt.cm.tab20(i * 2), alpha=0.8, edgecolor='black', linewidth=1)
    #     bars_bottom += compute_times_by_method[i]
    #
    #     # 通信时间部分
    #     bars_comm = plt.bar(x + offset, comm_times_by_method[i], width,
    #                         bottom=bars_bottom,
    #                         label=f'{method_name} (Comm)',
    #                         color=plt.cm.tab20(i * 2 + 1), alpha=0.8, edgecolor='black', linewidth=1)
    #
    # plt.title('Device Execution Time Breakdown', fontsize=16, fontweight='bold', pad=20)
    # plt.xlabel('Device', fontsize=14)
    # plt.ylabel('Time (seconds)', fontsize=14)
    #
    # # 修改这里：设置横坐标为设备名称
    # plt.xticks(x + width * (len(method_names) - 1) / 2, all_devices, rotation=45, ha='right')
    #
    # plt.legend(loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=10)
    # plt.grid(True, alpha=0.3, linestyle='--')
    #
    # # 添加数值标签（只显示较大的值）
    # for i in range(len(method_names)):
    #     for j in range(len(all_devices)):
    #         total_time = compute_times_by_method[i][j] + comm_times_by_method[i][j]
    #         if total_time > 0.001:  # 只显示大于0.001的值
    #             plt.text(x[j] + i * width, total_time + 0.0002,
    #                      f'{total_time:.4f}', ha='center', va='bottom',
    #                      fontsize=9, rotation=90)
    #
    # plt.tight_layout()
    # plt.show()
    #
    # # 5. 各设备内存使用对比图
    # # 为每个方法准备设备内存数据
    # memory_by_method = []
    #
    # for i, details in enumerate(details_lists):
    #     memory_usage = []
    #
    #     # 按设备分组
    #     device_memory = {}
    #     for item in details:
    #         device = item['device']
    #         if device not in device_memory:
    #             device_memory[device] = 0
    #         device_memory[device] += item['memory'] / (1024 ** 2)  # 转换为MB
    #
    #     # 确保所有设备都有数据
    #     for device in all_devices:
    #         if device in device_memory:
    #             memory_usage.append(device_memory[device])
    #         else:
    #             memory_usage.append(0)
    #
    #     memory_by_method.append(memory_usage)
    #
    # # 绘制分组柱状图
    # plt.figure(figsize=(12, 8))
    # x = np.arange(len(all_devices))
    # width = 0.2
    #
    # for i, method_name in enumerate(method_names):
    #     bars = plt.bar(x + i * width, memory_by_method[i], width,
    #                    label=method_name, alpha=0.8, edgecolor='black', linewidth=1.5)
    #
    #     # 添加数值标签
    #     for j, val in enumerate(memory_by_method[i]):
    #         if val > 0:  # 只显示大于0的值
    #             plt.text(x[j] + i * width, val + 1,
    #                      f'{val:.1f}', ha='center', va='bottom', fontsize=10)
    #
    # plt.title('Device Memory Usage Comparison', fontsize=16, fontweight='bold', pad=20)
    # plt.xlabel('Device', fontsize=14)
    # plt.ylabel('Memory (MB)', fontsize=14)
    #
    # # 修改这里：设置横坐标为设备名称
    # plt.xticks(x + width * (len(method_names) - 1) / 2, all_devices, rotation=45, ha='right')
    #
    # plt.legend()
    # plt.grid(True, alpha=0.3, linestyle='--')
    #
    # plt.tight_layout()
    # plt.show()
    #
    # # 打印详细数据对比表
    # print("=" * 100)
    # print("DETAILED PERFORMANCE COMPARISON")
    # print("=" * 100)
    # print(f"{'Method':<20} {'Delay (s)':<15} {'Throughput':<15} {'Energy':<15}")
    # print("-" * 70)
    #
    # for i, method_name in enumerate(method_names):
    #     print(f"{method_name:<20} {delays[i]:<15.6f} {throughputs[i]:<15.6f} {energies[i]:<15.2f}")
    #
    # print("\n" + "=" * 100)
    # print("DEVICE-LEVEL DETAILED COMPARISON")
    # print("=" * 100)
    #
    # for i, (method_name, details) in enumerate(zip(method_names, details_lists)):
    #     print(f"\n{method_name}:")
    #     print("-" * 80)
    #     total_compute = sum(item['compute_time'] for item in details)
    #     total_comm = sum(item['comm_time'] for item in details)
    #     total_memory = sum(item['memory'] for item in details) / (1024 ** 2)  # MB
    #
    #     print(f"Total Compute Time: {total_compute:.6f} s")
    #     print(f"Total Communication Time: {total_comm:.6f} s")
    #     print(f"Total Memory: {total_memory:.2f} MB")
    #     print(f"Delay: {delays[i]:.6f} s, Throughput: {throughputs[i]:.6f}, Energy: {energies[i]:.2f}")
    #
    #     # 按设备汇总
    #     device_summary = {}
    #     for item in details:
    #         device = item['device']
    #         if device not in device_summary:
    #             device_summary[device] = {
    #                 'compute': 0,
    #                 'comm': 0,
    #                 'memory': 0,
    #                 'blocks': 0
    #             }
    #         device_summary[device]['compute'] += item['compute_time']
    #         device_summary[device]['comm'] += item['comm_time']
    #         device_summary[device]['memory'] += item['memory']
    #         device_summary[device]['blocks'] += 1
    #
    #     print("Device Breakdown:")
    #     for device, stats in device_summary.items():
    #         print(f"  {device}: {stats['blocks']} blocks, "
    #               f"Compute: {stats['compute']:.6f}s, "
    #               f"Comm: {stats['comm']:.6f}s, "
    #               f"Total Time: {(stats['compute'] + stats['comm']):.6f}s, "
    #               f"Memory: {stats['memory'] / (1024 ** 2):.2f}MB")
# 主流程示例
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

    block_info = preprocess_blocks(logical_layers, df)
    for i, item in enumerate(block_info):
        item['start_block'] = i
        item['end_block'] = i+1

    merg = sorted(block_info, key=lambda x: x['flops'], reverse=True)[:3]
    # merg= find_bottleneck_segments(df,logical_layers,1.8)
    # merg = merg[:3]
    merg.sort(key=lambda x: x['start_block'], reverse=False)
    print(f'merg:{merg}')
    # a1, b1 = merg[0][3],merg[0][4]
    # a2, b2 = merg[1][3], merg[1][4]
    # a3, b3 = merg[2][3], merg[2][4]
    a1, b1 = merg[0]['start_block'],merg[0]['end_block']
    a2, b2 = merg[1]['start_block'], merg[1]['end_block']
    a3, b3 = merg[2]['start_block'], merg[2]['end_block']
    print(a1, b1, a2, b2, a3,b3)

    images_dir = r"../5h"
    ground_truth_path = r"ground_truth_label_5h.txt"
    #帕累托边界
    index_front = 0
    block_number = 0

    device_flops = {
        'b01_1': 472e9,
        'b01_2': 472e9,
        'b01_3': 472e9,
        'b01_4': 472e9,
        'orin_nano': 1280e9,
        'orin_nx': 1570e9,
    }
    for period in range(0,1):
        data1 = pd.read_csv('device_load_table_100_periods_mopar.csv', index_col=0)
        row_data = data1.iloc[period]

        # 构造字典
        device_load_dict = row_data.to_dict()
        data2 = pd.read_csv('device_bandwidth_table_100_periods.csv')

        # 过滤对应 period 的数据
        period_df = data2[data2['period'] == period]
        device_bandwidth_dict = {}
        for _, row in period_df.iterrows():
            key = row['from_device'], row['to_device']
            device_bandwidth_dict[key] = float(row['bandwidth_mbps'])
        mem_limit = 200 * 1024 ** 2  # 4GB
        bandwidth_bps = 8e7  # 80Mb/s

        start_time = time.time()
        # 5. 运行优化
        pareto_solutions, block_info = nsga2_optimize(
            b1,a2,b2,a3,b3,
            logic_blocks=logical_layers,
            df=df,
            device_flops=device_flops,
            mem_limit=mem_limit,
            device_load_dict=device_load_dict,
            device_bandwidth_dict=device_bandwidth_dict,
            pop_size=30,
            ngen=50
        )
        end_time = time.time()
        print(f'帕累托切割点求解耗时{end_time - start_time}s')

        print(f'pareto_solutions{pareto_solutions}')
        plot_pareto_front_resnet(pareto_solutions, block_info,device_flops, mem_limit,device_load_dict,device_bandwidth_dict)
        # plot_pareto_front_resnet_all(pareto_solutions, block_info,device_flops, mem_limit,device_load_dict,device_bandwidth_dict)

