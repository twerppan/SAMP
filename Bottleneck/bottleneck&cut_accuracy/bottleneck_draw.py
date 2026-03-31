import matplotlib.pyplot as plt
import numpy as np
import math
import time
from torchvision.models import resnet50,ResNet50_Weights,resnet152,ResNet152_Weights,mobilenet_v3_large,MobileNet_V3_Large_Weights,efficientnet_b0, EfficientNet_B0_Weights,vgg16, VGG16_Weights,densenet121, DenseNet121_Weights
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

import numpy as np
import matplotlib.pyplot as plt

def plot_block_flops(block_info, segments=None, num_peaks=3, title="Block FLOPs Distribution",
                     figsize=(12, 6), dpi=100, peak_colors=None):
    """
    绘制美观的单子图：逻辑块 FLOPs 分布，可高亮特定段并自动标记峰值点。
    优化：白色背景、黑色网格线，所有文本字体大小为22，无标题。
    """
    # 提取数据
    num_blocks = len(block_info)
    block_indices = np.arange(num_blocks)
    flops = [info['flops'] for info in block_info]

    # 创建画布
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # 设置白色背景
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    # 绘制折线 + 圆点标记
    ax.plot(block_indices, flops, color='#1f77b4', linewidth=2.5, marker='o',
            markersize=6, markerfacecolor='white', markeredgecolor='#1f77b4',
            markeredgewidth=1.5, label='FLOPs', zorder=3)

    # 填充下方区域
    ax.fill_between(block_indices, 0, flops, color='#1f77b4', alpha=0.25, zorder=2)

    # 高亮指定段（如果提供）
    if segments:
        highlight_colors = ['#e41a1c', '#ff7f00', '#4daf4a', '#984ea3', '#ff69b4']
        for i, seg in enumerate(segments):
            if i >= len(highlight_colors):
                break
            if isinstance(seg, (tuple, list)):
                start, end = seg
            else:
                start, end = seg['start'], seg['end']
            start = max(0, start)
            end = min(num_blocks - 1, end)
            if start <= end:
                x_seg = block_indices[start:end+1]
                y_seg = flops[start:end+1]
                ax.fill_between(x_seg, 0, y_seg, color=highlight_colors[i],
                                alpha=0.6, label=f'Segment {i+1} [{start}:{end}]', zorder=4)
                ax.axvline(x=start-0.5, color='gray', linestyle='--', linewidth=1, alpha=0.7)
                ax.axvline(x=end+0.5, color='gray', linestyle='--', linewidth=1, alpha=0.7)

    # 自动检测并标记峰值
    if num_peaks > 0:
        # 查找局部最大值（比左右邻居都大）
        local_max = []
        for i in range(1, num_blocks - 1):
            if flops[i] > flops[i-1] and flops[i] > flops[i+1]:
                local_max.append(i)
        # 如果局部最大值不足，补充全局最大的几个（排除已选中的）
        candidates = list(set(local_max))
        if len(candidates) < num_peaks:
            # 按值排序取全局最大值索引（排除已选）
            all_indices = sorted(range(num_blocks), key=lambda i: flops[i], reverse=True)
            for idx in all_indices:
                if idx not in candidates:
                    candidates.append(idx)
                if len(candidates) >= num_peaks:
                    break
        # 取前 num_peaks 个（按值排序）
        candidates = sorted(candidates, key=lambda i: flops[i], reverse=True)[:num_peaks]

        # 峰值颜色
        if peak_colors is None:
            peak_colors = ['#e41a1c', '#ff7f00', '#4daf4a', '#984ea3', '#ff69b4']
        # 标记每个峰值
        for j, idx in enumerate(candidates):
            color = peak_colors[j % len(peak_colors)]
            ax.plot(idx, flops[idx], 'o', markersize=12, color=color,
                    markeredgecolor='white', markeredgewidth=1.5,
                    label=f'Peak {j+1}', zorder=5)
            # 可选：添加垂直浅色条带
            ax.axvspan(idx-0.4, idx+0.4, alpha=0.15, color=color, zorder=1)

    # 黑色网格线（透明度0.2）
    ax.grid(True, linestyle='-', color='black', alpha=0.2, zorder=1)

    # 轴标签（字体大小22）
    ax.set_xlabel('Block Index', fontsize=22)
    ax.set_ylabel('FLOPs (MFLOPs)', fontsize=22)

    # 刻度字体大小22
    ax.tick_params(axis='both', labelsize=22)

    # 图例（字体大小22，位置自动优化）
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        ax.legend(unique.values(), unique.keys(), loc='upper right',
                  frameon=True, fancybox=True, shadow=True, fontsize=22)

    # 美化坐标轴（保留，但颜色适当淡化）
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#888888')
    ax.spines['bottom'].set_color('#888888')

    plt.tight_layout()
    plt.savefig('bottleneck_logic.pdf')
    plt.show()

    return fig, ax


def plot_node_flops_clean(df, segments=None, title="Node FLOPs Distribution",
                          figsize=(16, 3), dpi=100, line_color='#2E86AB',
                          fill_color='#A2D9F0', show_markers=False, marker_size=4):
    """
    绘制扁平的节点 FLOPs 分布图（无圆圈标记，线条细，适合节点多的模型）。
    参数：
        df: 包含 'idx' 和 'flops (MFLOPs)' 的 DataFrame
        segments: 可选的高亮段列表，每个元素为 (start, end) 或包含 'start'/'end' 的字典
        figsize: 图像尺寸 (宽, 高)，默认 (16,3) 使图像扁平
        dpi: 分辨率
        line_color: 折线颜色
        fill_color: 填充颜色
        show_markers: 是否显示标记点（默认 False）
        marker_size: 标记点大小（当 show_markers=True 时有效）
    """
    # 按 idx 排序确保顺序
    df_sorted = df.sort_values('idx')
    x = df_sorted['idx'].values
    y = df_sorted['flops (MFLOPs)'].values

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # 设置白色背景
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    # 绘制折线（细线，无标记）
    line_kwargs = dict(color=line_color, linewidth=1.5, zorder=3)  # 线宽从 2.5 降为 1.5
    if show_markers:
        line_kwargs.update(marker='o', markersize=marker_size,
                           markerfacecolor='white', markeredgecolor=line_color,
                           markeredgewidth=1.2)
    ax.plot(x, y, **line_kwargs, label='FLOPs per node')

    # 填充下方区域（透明度略降）
    ax.fill_between(x, 0, y, color=fill_color, alpha=0.3, zorder=2)  # alpha 从 0.4 降为 0.3

    # 高亮指定段（如果提供）
    if segments:
        highlight_colors = ['#E06B6B', '#F39C12', '#5D9B9B', '#8E6B8E', '#E67E22']
        for i, seg in enumerate(segments):
            if i >= len(highlight_colors):
                break
            if isinstance(seg, (tuple, list)):
                start, end = seg
            else:
                start, end = seg['start'], seg['end']
            mask = (x >= start) & (x <= end)
            if not np.any(mask):
                continue
            x_seg = x[mask]
            y_seg = y[mask]
            ax.fill_between(x_seg, 0, y_seg, color=highlight_colors[i],
                            alpha=0.5, label=f'Segment {i+1} [{start}:{end}]', zorder=4)
            # 在段边界添加垂直虚线
            ax.axvline(x=start - 0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
            ax.axvline(x=end + 0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)

    # 黑色网格线（透明度0.2）
    ax.grid(True, linestyle='-', color='black', alpha=0.2, zorder=1)

    # 轴标签（字体大小22）
    ax.set_xlabel('Node Index', fontsize=22)
    ax.set_ylabel('FLOPs (MFLOPs)', fontsize=22)

    # 刻度字体大小22
    ax.tick_params(axis='both', labelsize=22)

    # 图例（若有高亮段，字体大小22）
    if segments:
        ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=False, fontsize=22)

    # 美化坐标轴边框
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('#dddddd')
        ax.spines[spine].set_linewidth(1)

    plt.tight_layout()
    plt.savefig('bottleneck_model.pdf')
    plt.show()

    return fig, ax

model = resnet50()
# model = mobilenet_v3_large()
# model = efficientnet_b0()
# model = densenet121()
fx = symbolic_trace(model)
ShapeProp(fx).propagate(torch.randn(1, 3, 224, 224))

# 1.1 构建逻辑块
logical_layers = build_logic_blocks(fx)
print("关键边后的逻辑块logical_layers:", logical_layers)
print(len(logical_layers))


df = profile_and_tabulate(model)
block_info = preprocess_blocks(logical_layers, df)
plot_block_flops(block_info)
plot_node_flops_clean(df)