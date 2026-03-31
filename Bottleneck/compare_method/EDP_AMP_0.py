import numpy as np
import math
import random
from typing import List, Dict, Tuple, Any
import time
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

from collections import defaultdict, deque
import networkx as nx


class MCDI_Optimizer:
    """
    多设备协同DNN推理优化器 - 块级别版本
    实现EDP（进化设备放置）和AMP（自适应模型分区）算法
    """

    def __init__(self, device_flops: Dict[str, float],
                 block_info: List[Dict],
                 transmission_rates: Dict[Tuple[str, str], float]):
        """
        初始化优化器 - 块级别版本

        参数:
        - device_flops: 设备计算能力 (FLOPS/秒)
        - block_info: 逻辑块信息列表
        - transmission_rates: 设备间传输速率 (MB/s)
        """
        self.device_flops = device_flops
        self.device_names = list(device_flops.keys())
        self.device_count = len(device_flops)

        self.block_info = block_info
        self.block_count = len(block_info)

        self.transmission_rates = transmission_rates

        # 创建设备索引映射
        self.device_idx_map = {name: i for i, name in enumerate(self.device_names)}

        # 默认算法参数
        self.particle_count = 20
        self.max_iterations = 20
        self.mutation_particles = 3
        self.social_factor = 0.1

        # PSO参数
        self.r1 = 0.5  # 惯性权重
        self.r2 = 0.5  # 个体学习因子
        self.r3 = 0.2  # 社会学习因子

    def particle_to_placement(self, particle_position: np.ndarray) -> Dict[str, Any]:
        """
        将粒子位置解码为设备放置方案，每个阶段只有一个设备
        """
        device_count = len(particle_position)
        # 对位置值排序，确定设备执行顺序
        sorted_indices = np.argsort(particle_position)  # 索引按照位置值升序排列

        # 每个设备单独成为一个阶段（阶段数 = 设备数）
        stages = {i: [sorted_indices[i]] for i in range(device_count)}

        # 构建设备关系矩阵 P (D×D)
        P = np.zeros((device_count, device_count), dtype=int)
        for i in range(device_count - 1):
            src = sorted_indices[i]
            dst = sorted_indices[i + 1]
            P[src, dst] = 1  # 前一阶段设备指向后一阶段设备

        # 阶段到设备名称的映射
        stage_device_map = {i: [self.device_names[idx]] for i, idx in enumerate(sorted_indices)}

        return {
            'placement_matrix': P,
            'stage_device_map': stage_device_map,
            'sorted_indices': sorted_indices,
            'stages': stages
        }
    def compute_fitness(self, placement: Dict[str, Any]) -> float:
        """
        计算适应度值（系统吞吐量）
        """
        try:
            # 创建AMP算法实例
            amp = AMPAlgorithm(placement, self.block_info,
                               self.device_flops, self.transmission_rates)
            throughput, _ = amp.optimize()
            return throughput
        except Exception as e:
            print(f"计算适应度时出错: {e}")
            return 0.0

    def edp_algorithm(self) -> Tuple[Dict[str, Any], float]:
        """
        执行EDP算法 - 块级别版本
        """
        D = self.device_count
        N = self.particle_count
        T_max = self.max_iterations
        N_mut = self.mutation_particles

        # 初始化粒子群
        positions = np.random.uniform(1, D, (N, D))

        velocities = np.random.uniform(-1, 1, (N, D))
        fitness_values = np.zeros(N)

        # 个体最佳和全局最佳
        pbest_positions = positions.copy()
        pbest_fitness = np.full(N, -float('inf'))
        gbest_position = None
        gbest_fitness = -float('inf')

        # 主迭代循环
        for t in range(T_max):
            print(f"EDP迭代 {t + 1}/{T_max}")

            # 评估所有粒子
            for n in range(N):
                # 解码粒子位置
                placement = self.particle_to_placement(positions[n])

                # 计算适应度（吞吐量）
                fitness_values[n] = self.compute_fitness(placement)

                # 更新个体最佳
                if fitness_values[n] > pbest_fitness[n]:
                    pbest_fitness[n] = fitness_values[n]
                    pbest_positions[n] = positions[n].copy()

            # 更新全局最佳
            max_fitness_idx = np.argmax(fitness_values)
            if fitness_values[max_fitness_idx] > gbest_fitness:
                gbest_fitness = fitness_values[max_fitness_idx]
                gbest_position = positions[max_fitness_idx].copy()

            # 更新粒子速度和位置
            for n in range(N):
                # 计算粒子群的平均位置
                avg_position = np.mean(positions, axis=0)

                # 随机选择一个比当前粒子适应度好的粒子
                better_particles = [i for i in range(N)
                                    if fitness_values[i] > fitness_values[n]]

                # 对每个维度更新
                for d in range(D):
                    # 随机选择一个更好的粒子（如果存在）
                    if better_particles:
                        k = random.choice(better_particles)
                        cognitive_component = self.r2 * random.random() * (
                                pbest_positions[k, d] - positions[n, d]
                        )
                    else:
                        cognitive_component = 0

                    # 社会学习组件
                    social_component = self.social_factor * random.random() * (
                            avg_position[d] - positions[n, d]
                    )

                    # 速度更新（公式11）
                    velocities[n, d] = (
                            self.r1 * random.random() * velocities[n, d] +
                            cognitive_component +
                            social_component
                    )

                    # 位置更新（公式12）
                    learning_prob = 0.5 * (1 - fitness_values[n] /
                                           (np.max(fitness_values) + 1e-10))

                    if random.random() <= learning_prob:
                        positions[n, d] += velocities[n, d]
                        # 边界处理
                        positions[n, d] = np.clip(positions[n, d], 1, D)

            # 随机变异策略
            sorted_indices = np.argsort(fitness_values)
            for i in range(N_mut):
                idx = sorted_indices[i]
                positions[idx] = np.random.uniform(1, D, D)
                velocities[idx] = np.random.uniform(-1, 1, D)

            print(f"  当前最佳吞吐量: {gbest_fitness:.4f}")

        # 返回最佳方案
        best_placement = self.particle_to_placement(gbest_position)
        return best_placement, gbest_fitness

    def amp_algorithm(self, device_placement: Dict[str, Any]) -> Tuple[Dict, Dict]:
        """
        执行AMP算法 - 块级别版本
        """
        amp = AMPAlgorithm(device_placement, self.block_info,
                           self.device_flops, self.transmission_rates)
        throughput, partition = amp.optimize()
        return partition, {'throughput': throughput}

    def optimize(self) -> Dict[str, Any]:
        """执行联合优化"""
        print("开始EDP算法优化设备放置...")
        best_placement, best_throughput = self.edp_algorithm()

        print("\n开始AMP算法优化模型分区...")
        model_partition, amp_results = self.amp_algorithm(best_placement)

        return {
            'device_placement': best_placement,
            'model_partition': model_partition,
            'throughput': best_throughput,
            'amp_results': amp_results
        }


class AMPAlgorithm:
    """
    基于动态规划的自适应模型分区算法 - 块级别版本
    """

    def __init__(self, device_placement: Dict[str, Any],
                 block_info: List[Dict],
                 device_flops: Dict[str, float],
                 transmission_rates: Dict[Tuple[str, str], float]):

        self.device_placement = device_placement
        self.block_info = block_info
        self.device_flops = device_flops
        self.device_names = list(device_flops.keys())
        self.transmission_rates = transmission_rates

        # 从设备放置中获取阶段信息
        self.stages = device_placement['stages']
        self.stage_count = len(self.stages)
        self.placement_matrix = device_placement['placement_matrix']

        # 设备ID到索引的映射
        self.device_to_idx = {name: idx for idx, name in enumerate(self.device_names)}
        self.device_count = len(self.device_names)
        self.block_count = len(block_info)

    def compute_block_time(self, device_name: str, block_idx: int) -> float:
        """计算设备执行单个块的时间"""
        device_flops = self.device_flops[device_name]
        block_flops = self.block_info[block_idx]['flops'] * 1e6  # 从MFLOPs转换为FLOPs

        return block_flops / device_flops if device_flops > 0 else float('inf')

    def compute_transmission_time(self, src_device: str, dst_device: str,
                                  data_size: float) -> float:
        """计算传输时间"""
        # 获取传输速率
        if (src_device, dst_device) in self.transmission_rates:
            rate = self.transmission_rates[(src_device, dst_device)]
        elif (dst_device, src_device) in self.transmission_rates:
            rate = self.transmission_rates[(dst_device, src_device)]
        else:
            # 默认速率
            rate = 10.0  # MB/s

        # 转换为秒
        return data_size / rate if rate > 0 else float('inf')

    def ensure_unique_positions(positions):
        """确保每个粒子的位置向量内无重复值（通过微小扰动）"""
        for i in range(len(positions)):
            pos = positions[i]
            # 检查是否有重复
            unique, counts = np.unique(np.round(pos, decimals=10), return_counts=True)
            if len(unique) < len(pos):
                # 存在重复，添加微小随机噪声
                for j in range(len(pos)):
                    pos[j] += np.random.uniform(-1e-6, 1e-6)
            # 可选：重新排序并重新赋值以保持唯一性（更简单的方法）
            # 下面方法直接按排序顺序重新赋予等差值，但会丢失原有数值信息，可能影响收敛
            # sorted_idx = np.argsort(pos)
            # pos[sorted_idx] = np.arange(1, len(pos)+1) + np.random.uniform(-0.1, 0.1, len(pos))
        return positions
    def intra_block_partition(self, stage_idx: int, start_block: int,
                              end_block: int) -> Dict[str, float]:
        if stage_idx not in self.stages:
            return {}
        device_idx = self.stages[stage_idx][0]
        device_name = self.device_names[device_idx]
        return {device_name: 1.0}

    def compute_stage_time(self, stage_idx: int, start_block: int,
                           end_block: int) -> float:
        """
        计算给定阶段的执行时间 - 块级别版本
        """
        if stage_idx not in self.stages:
            return float('inf')

        stage_device_indices = self.stages[stage_idx]

        if len(stage_device_indices) == 0:
            return float('inf')

        # 块内分区
        partition_ratios = self.intra_block_partition(stage_idx, start_block, end_block)

        device_times = []

        for device_name, ratio in partition_ratios.items():
            # 计算设备计算时间
            compute_time = 0.0
            for block_idx in range(start_block, end_block + 1):
                block_time = self.compute_block_time(device_name, block_idx)
                compute_time += block_time * ratio  # 简化处理，按比例分配计算时间

            # 计算设备传输时间
            transmission_time = 0.0
            device_idx = self.device_to_idx[device_name]

            # 找出前驱设备
            for src_idx in range(self.device_count):
                if self.placement_matrix[src_idx, device_idx] == 1:
                    src_name = self.device_names[src_idx]
                    # 传输数据大小（最后一个块的输出大小）
                    if start_block > 0:
                        data_size = self.block_info[start_block - 1]['output_size_mb']
                    else:
                        data_size = 0.1  # 默认输入大小
                    trans_time = self.compute_transmission_time(src_name, device_name, data_size)
                    transmission_time = max(transmission_time, trans_time)

            # 阶段时间 = max(计算时间, 传输时间)
            device_time = max(compute_time, transmission_time)
            device_times.append(device_time)

        # 阶段时间由最慢的设备决定
        return max(device_times) if device_times else float('inf')

    def inter_block_partition_dp(self) -> Tuple[np.ndarray, Dict]:
        """
        块间分区的动态规划算法
        """
        B = self.block_count
        S = self.stage_count

        # 初始化DP表
        dp = np.full((B + 1, S + 1), float('inf'))
        dp[0, 0] = 0.0

        # 记录决策点
        decision = {}

        # 动态规划填表
        for b in range(1, B + 1):
            for s in range(1, min(S, b) + 1):
                min_time = float('inf')
                best_split = 0

                # 尝试所有可能的分区点
                for b_prime in range(s - 1, b):
                    # 前s-1个阶段处理前b_prime个块
                    time_prev = dp[b_prime, s - 1]

                    # 第s阶段处理b_prime到b-1个块
                    time_curr = self.compute_stage_time(s - 1, b_prime, b - 1)

                    # 阶段时间由最慢阶段决定
                    stage_time = max(time_prev, time_curr)

                    if stage_time < min_time:
                        min_time = stage_time
                        best_split = b_prime

                dp[b, s] = min_time
                decision[(b, s)] = best_split

        return dp, decision

    def backtrack_partition(self, dp: np.ndarray, decision: Dict) -> Dict[int, List[int]]:
        """
        回溯得到最佳分区方案
        """
        B = self.block_count
        S = self.stage_count

        partition = {}
        b = B
        s = S

        while s > 0 and b > 0:
            split_point = decision.get((b, s), 0)

            # 第s阶段处理split_point到b-1个块
            partition[s - 1] = [split_point, b - 1]

            # 更新b和s进行回溯
            b = split_point
            s -= 1

        return partition

    def optimize(self) -> Tuple[float, Dict]:
        """
        执行AMP算法优化 - 块级别版本
        """
        # Step 1: 块间分区动态规划
        dp_table, decisions = self.inter_block_partition_dp()

        # Step 2: 回溯得到最佳分区
        inter_partition = self.backtrack_partition(dp_table, decisions)

        # Step 3: 为每个阶段执行块内分区并计算详细分配
        final_assignment = {}
        stage_times = {}

        for stage_idx in range(self.stage_count):
            if stage_idx in inter_partition:
                start_block, end_block = inter_partition[stage_idx]

                # 块内分区
                intra_ratios = self.intra_block_partition(stage_idx, start_block, end_block)

                # 计算阶段时间
                stage_time = self.compute_stage_time(stage_idx, start_block, end_block)
                stage_times[stage_idx] = stage_time

                final_assignment[stage_idx] = {
                    'blocks': list(range(start_block, end_block + 1)),
                    'block_range': (start_block, end_block),
                    'devices': intra_ratios,
                    'stage_time': stage_time
                }

        # 计算吞吐量（由最慢阶段决定）
        if stage_times:
            max_stage_time = max(stage_times.values())
            throughput = 1.0 / max_stage_time if max_stage_time > 0 else 0.0
        else:
            throughput = 0.0

        return throughput, final_assignment


# --- 您的分析代码 ---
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
        u = q.popleft();
        topo.append(u)
        for v in adj[u]:
            tmp_in[v] -= 1
            if tmp_in[v] == 0: q.append(v)
    src_paths = defaultdict(int);
    src_paths[source] = 1
    for u in topo:
        for v in adj[u]: src_paths[v] += src_paths[u]
    dest_paths = defaultdict(int);
    dest_paths[sink] = 1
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


def profile_and_tabulate(model, input_shape=(1, 3, 224, 224)):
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

    cuts = build_graph_and_find_cuts(fx_net)  # 关键边初步筛选
    rows, nodes = [], list(fx_net.graph.nodes)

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

        next_edge = (node.name, nodes[idx + 1].name) if idx + 1 < len(nodes) else None
        # 激活值内存需求（假设为float32）
        activation_mem = int(torch.tensor(shape).prod()) * 4 if shape else 0
        rows.append({
            'idx': idx,
            'node': node.name,
            'shape': shape,
            'size': activation_mem,  # 字节数
            'flops (MFLOPs)': f,
            'edge_to_next': next_edge,
            'is_cut': next_edge in cuts,
            'weight_memory': weight_mem,  # 权重内存需求
            'bias_memory': bias_mem,  # 偏置内存需求
            'total_memory': activation_mem + weight_mem + bias_mem
        })

    df = pd.DataFrame(rows)
    return df[
        ['idx', 'node', 'shape', 'size', 'weight_memory', 'bias_memory', 'total_memory', 'flops (MFLOPs)', 'is_cut',
         'edge_to_next']]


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
        next_edge = (node.name, nodes[idx + 1].name) if idx + 1 < len(nodes) else None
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

        # 输出大小（最后一个节点的输出）
        last_row = block_df.iloc[-1]
        block_output_sizes.append(last_row['size'])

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
        start_layer = int(block_df['idx'].min())
        end_layer = int(block_df['idx'].max())

        # 计算块的其他信息
        total_flops = block_df['flops (MFLOPs)'].sum()
        weight_mem = block_df['weight_memory'].sum()
        bias_mem = block_df['bias_memory'].sum()
        output_size = block_output_sizes[block_idx]

        # 将字节转换为MB
        output_size_mb = output_size / (1024 * 1024)
        peak_activation_mb = peak_activation / (1024 * 1024)
        weight_mem_mb = weight_mem / (1024 * 1024)
        bias_mem_mb = bias_mem / (1024 * 1024)

        block_info.append({
            'block_id': block_idx,
            'nodes': block,
            'flops': total_flops,  # MFLOPs
            'weight_mem': weight_mem_mb,  # MB
            'bias_mem': bias_mem_mb,  # MB
            'peak_activation': peak_activation_mb,  # MB
            'output_size_mb': output_size_mb,  # MB
            'total_memory': weight_mem_mb + bias_mem_mb + peak_activation_mb,  # MB
            'start_layer': start_layer,
            'end_layer': end_layer,
            'node_count': len(block)
        })

    return block_info


def prepare_transmission_rates(device_names: List[str]) -> Dict[Tuple[str, str], float]:
    """准备设备间传输速率"""
    rates = {}

    # 示例：相同类型的设备间传输速率较高
    for i, dev1 in enumerate(device_names):
        for j, dev2 in enumerate(device_names):
            if i != j:
                # 根据设备类型估算传输速率
                if 'b01' in dev1 and 'b01' in dev2:
                    rates[(dev1, dev2)] = 50.0  # MB/s
                elif 'orin' in dev1 and 'orin' in dev2:
                    rates[(dev1, dev2)] = 100.0  # MB/s
                else:
                    rates[(dev1, dev2)] = 30.0  # MB/s

    return rates


def main():
    """主函数示例"""
    print("初始化MCDI优化器 - 块级别版本...")

    # 设备计算能力
    device_flops = {
        'b01_1': 472e9,  # 472 GFLOPS
        'b01_2': 472e9,
        'b01_3': 472e9,
        'b01_4': 472e9,
        'orin_nano': 1280e9,  # 1.31 TFLOPS
        'orin_nx': 1570e9,  # 1.88 TFLOPS
    }

    print(f"设备数量: {len(device_flops)}")
    print("设备计算能力:")
    for name, flops in device_flops.items():
        print(f"  {name}: {flops / 1e9:.0f} GFLOPS")

    # 加载ResNet模型并分析
    print("\n加载并分析ResNet模型...")
    try:
        import torchvision
        # 这里可以改为resnet152
        model = torchvision.models.efficientnet_b0(pretrained=False)
        print("ResNet152模型加载成功")

        # 分析模型
        df = profile_and_tabulate(model, input_shape=(1, 3, 224, 224))
        print(f"模型分析完成，共 {len(df)} 个节点")

        # 构建逻辑块
        fx_net = symbolic_trace(model)
        logic_blocks = build_logic_blocks(fx_net)
        print(f"构建了 {len(logic_blocks)} 个逻辑块")

        # 预处理块信息
        # 输入大小：3*224*224*4字节 = 602112字节 ≈ 0.57MB
        input_size = 3 * 224 * 224 * 4
        block_info = preprocess_blocks(logic_blocks, df, input_size)
        print(f"预处理完成，生成 {len(block_info)} 个块信息")

        # 显示块信息
        print("\n前5个块的信息:")
        for i in range(min(5, len(block_info))):
            block = block_info[i]
            print(f"  块 {i}: {block['node_count']}个节点, FLOPs: {block['flops']:.0f}M, "
                  f"输出大小: {block['output_size_mb']:.4f}MB")

    except ImportError:
        print("未找到torchvision，使用示例数据")
        # 创建示例块信息
        block_info = [
            {'flops': 1000, 'output_size_mb': 1.0, 'start_layer': 0, 'end_layer': 5},
            {'flops': 2000, 'output_size_mb': 0.5, 'start_layer': 6, 'end_layer': 10},
            {'flops': 3000, 'output_size_mb': 0.25, 'start_layer': 11, 'end_layer': 15},
            {'flops': 4000, 'output_size_mb': 0.125, 'start_layer': 16, 'end_layer': 20},
            {'flops': 5000, 'output_size_mb': 0.0625, 'start_layer': 21, 'end_layer': 25},
        ]

    # 准备传输速率
    print("\n准备设备间传输速率...")
    transmission_rates = prepare_transmission_rates(list(device_flops.keys()))
    print(f"传输速率矩阵大小: {len(transmission_rates)}")

    # 创建优化器 - 使用块信息
    optimizer = MCDI_Optimizer(device_flops, block_info, transmission_rates)

    # 执行优化
    print("\n开始优化过程...")
    start_time = time.time()
    result = optimizer.optimize()
    end_time = time.time()

    # 输出结果
    print("\n" + "=" * 50)
    print("优化结果 - 块级别版本")
    print("=" * 50)
    print(f"优化耗时: {end_time - start_time:.2f}秒")
    print(f"系统吞吐量: {result['throughput']:.4f} tasks/second")

    print("\n设备放置方案:")
    placement = result['device_placement']
    for stage, devices in placement['stage_device_map'].items():
        print(f"  阶段 {stage}: {devices}")

    print("\n模型分区方案:")
    partition = result['model_partition']
    for stage, info in partition.items():
        print(f"  阶段 {stage}:")
        print(f"    分配的块: {info['blocks']}")
        print(f"    块范围: {info['block_range'][0]}~{info['block_range'][1]}")
        print(f"    阶段执行时间: {info['stage_time']:.4f}秒")
        if 'devices' in info:
            for device, ratio in info['devices'].items():
                print(f"    设备 {device}: 分配比例 {ratio:.2%}")

    if 'amp_results' in result:
        print(f"\nAMP算法吞吐量: {result['amp_results']['throughput']:.4f}")


if __name__ == "__main__":
    main()