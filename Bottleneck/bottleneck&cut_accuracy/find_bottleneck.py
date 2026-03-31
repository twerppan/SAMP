import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def generate_sample_data(n=50, pattern_type="mixed"):
    """生成模拟的块计算量数据"""
    np.random.seed(42)

    if pattern_type == "mixed":
        data = np.zeros(n)

        # 第一个高计算量区域 (索引 5-15)
        data[5:16] = np.random.uniform(80, 120, 11)

        # 第二个更高计算量区域 (索引 25-35)
        data[25:36] = np.random.uniform(120, 180, 11)

        # 第三个中等计算量区域 (索引 40-48)
        data[40:49] = np.random.uniform(60, 100, 9)

        # 添加一些随机噪声到整个序列
        data += np.random.normal(0, 10, n)
        data = np.maximum(data, 1)

    elif pattern_type == "single_peak":
        data = np.ones(n) * 30
        peak_center = 25
        for i in range(n):
            dist = abs(i - peak_center)
            if dist < 8:
                data[i] = 150 * np.exp(-dist ** 2 / 20)
        data += np.random.normal(0, 5, n)

    elif pattern_type == "multiple_small":
        data = np.ones(n) * 20
        peaks = [8, 18, 32, 45]
        for peak in peaks:
            for i in range(max(0, peak - 3), min(n, peak + 4)):
                dist = abs(i - peak)
                data[i] += 80 * np.exp(-dist ** 2 / 4)
        data += np.random.normal(0, 3, n)

    return data


def find_dense_segments_dpc(data, k_neighbors=5, min_cluster_size=3):
    """基于密度峰值聚类(DPC)算法查找高计算量连续块"""
    n = len(data)

    # 1. 准备特征矩阵
    features = []

    for i in range(n):
        current_val = data[i]

        # 局部上下文（前后几个点的平均值）
        left_context = data[max(0, i - 2):i]
        right_context = data[i + 1:min(n, i + 3)]

        # 修正这里：检查是否有上下文数据
        if len(left_context) > 0 or len(right_context) > 0:
            # 合并上下文数据
            context_data = np.concatenate([left_context, right_context])
            context_avg = np.mean(context_data)
        else:
            context_avg = current_val

        # 特征向量
        features.append([
            current_val,
            i,  # 位置信息
            current_val - context_avg,  # 与局部上下文的差异
            np.log(current_val + 1)  # 对数变换
        ])

    features = np.array(features)

    # 2. 标准化特征
    scaler = StandardScaler()

    # 对除了位置信息之外的特征进行标准化
    features_to_scale = features[:, [0, 2, 3]]
    scaled_features = scaler.fit_transform(features_to_scale)

    # 重新组合特征矩阵
    features_scaled = np.zeros_like(features)
    features_scaled[:, 0] = scaled_features[:, 0]
    features_scaled[:, 1] = features[:, 1] / n  # 归一化位置 [0,1]
    features_scaled[:, 2] = scaled_features[:, 1]
    features_scaled[:, 3] = scaled_features[:, 2]

    # 3. 计算局部密度
    nn = NearestNeighbors(n_neighbors=k_neighbors)
    nn.fit(features_scaled)

    distances, indices = nn.kneighbors(features_scaled)
    avg_distances = np.mean(distances[:, 1:], axis=1)
    local_density = 1.0 / (avg_distances + 1e-8)

    # 4. 计算到更高密度点的最小距离
    n_points = len(features_scaled)
    delta = np.zeros(n_points)
    nearest_higher_density = np.zeros(n_points, dtype=int)

    density_order = np.argsort(-local_density)

    for i, idx in enumerate(density_order):
        higher_density_points = density_order[:i]

        if len(higher_density_points) > 0:
            distances_to_higher = np.linalg.norm(
                features_scaled[idx] - features_scaled[higher_density_points],
                axis=1
            )

            min_dist_idx = np.argmin(distances_to_higher)
            delta[idx] = distances_to_higher[min_dist_idx]
            nearest_higher_density[idx] = higher_density_points[min_dist_idx]
        else:
            delta[idx] = np.max(delta) if i > 0 else 1.0
            nearest_higher_density[idx] = idx

    # 5. 识别聚类中心
    decision_scores = local_density * delta
    density_threshold = np.percentile(local_density, 75)
    delta_threshold = np.percentile(delta, 75)

    cluster_centers = []
    for i in range(n_points):
        if local_density[i] > density_threshold and delta[i] > delta_threshold:
            cluster_centers.append(i)

    if len(cluster_centers) == 0:
        cluster_centers = np.argsort(-decision_scores)[:3].tolist()

    # 6. 分配点到聚类中心
    cluster_labels = -np.ones(n_points, dtype=int)

    for i, center in enumerate(cluster_centers):
        cluster_labels[center] = i

    for idx in density_order:
        if cluster_labels[idx] == -1:
            nearest_higher = nearest_higher_density[idx]
            if nearest_higher >= 0 and cluster_labels[nearest_higher] != -1:
                cluster_labels[idx] = cluster_labels[nearest_higher]

    # 7. 后处理：提取连续的高计算量块
    clusters_info = {}

    for cluster_id in range(len(cluster_centers)):
        cluster_points = np.where(cluster_labels == cluster_id)[0]

        if len(cluster_points) == 0:
            continue

        sorted_points = np.sort(cluster_points)

        # 分割为连续段
        continuous_segments = []
        current_segment = [sorted_points[0]]

        for i in range(1, len(sorted_points)):
            if sorted_points[i] == sorted_points[i - 1] + 1:
                current_segment.append(sorted_points[i])
            else:
                if len(current_segment) >= min_cluster_size:
                    continuous_segments.append(current_segment)
                current_segment = [sorted_points[i]]

        if len(current_segment) >= min_cluster_size:
            continuous_segments.append(current_segment)

        # 分析每个连续段
        for seg_idx, seg in enumerate(continuous_segments):
            if len(seg) < min_cluster_size:
                continue

            start_idx = seg[0]
            end_idx = seg[-1]

            segment_data = data[start_idx:end_idx + 1]

            segment_info = {
                'start': start_idx,
                'end': end_idx,
                'length': len(seg),
                'total_value': np.sum(segment_data),
                'avg_value': np.mean(segment_data),
                'max_value': np.max(segment_data),
                'data_points': seg,
                'cluster_id': cluster_id
            }

            key = f"cluster_{cluster_id}_seg_{seg_idx}"
            clusters_info[key] = segment_info

    # 8. 排序和筛选
    sorted_segments = sorted(
        clusters_info.values(),
        key=lambda x: x['avg_value'],
        reverse=True
    )

    return sorted_segments[:3]


def visualize_results(data, segments, title="DPC算法检测结果"):
    """可视化结果"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # 子图1: 原始数据和检测到的段
    ax1.plot(data, 'b-', linewidth=1.5, label='块计算量')
    ax1.fill_between(range(len(data)), 0, data, alpha=0.3)

    colors = ['red', 'green', 'orange', 'purple', 'brown']
    for i, seg in enumerate(segments):
        if i >= len(colors):
            break
        start, end = seg['start'], seg['end']
        ax1.fill_between(range(start, end + 1), 0, data[start:end + 1],
                         color=colors[i], alpha=0.5, label=f'段{i + 1}: [{start},{end}]')

    ax1.set_xlabel('块索引')
    ax1.set_ylabel('计算量')
    ax1.set_title(f'{title} - 检测到{len(segments)}个高计算量段')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 子图2: 决策图（密度 vs 距离）
    # 计算特征用于决策图
    n = len(data)
    features = []
    for i in range(n):
        features.append([data[i], i, np.log(data[i] + 1)])

    features = np.array(features)
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # 计算密度和距离
    nn = NearestNeighbors(n_neighbors=5)
    nn.fit(features_scaled)
    distances, _ = nn.kneighbors(features_scaled)
    avg_distances = np.mean(distances[:, 1:], axis=1)
    local_density = 1.0 / (avg_distances + 1e-8)

    # 计算delta（到更高密度点的最小距离）
    density_order = np.argsort(-local_density)
    delta = np.zeros(n)

    for i, idx in enumerate(density_order):
        higher_density_points = density_order[:i]
        if len(higher_density_points) > 0:
            distances_to_higher = np.linalg.norm(
                features_scaled[idx] - features_scaled[higher_density_points],
                axis=1
            )
            delta[idx] = np.min(distances_to_higher)
        else:
            delta[idx] = np.max(delta) if i > 0 else 1.0

    # 绘制决策图
    ax2.scatter(local_density, delta, alpha=0.6, c='blue')

    # 标记检测到的段的中心点
    for i, seg in enumerate(segments):
        if i >= len(colors):
            break
        center = (seg['start'] + seg['end']) // 2
        ax2.scatter(local_density[center], delta[center],
                    color=colors[i], s=200, marker='*',
                    label=f'段{i + 1}中心')

    ax2.set_xlabel('局部密度')
    ax2.set_ylabel('最小距离(δ)')
    ax2.set_title('决策图：密度峰值点识别')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # plt.tight_layout()
    plt.show()

    # 打印详细结果
    print("\n" + "=" * 60)
    print(f"{title}")
    print("=" * 60)
    print(f"数据点总数: {len(data)}")
    print(f"检测到的高计算量段数量: {len(segments)}")
    print("-" * 60)

    for i, seg in enumerate(segments):
        print(f"\n段 {i + 1}:")
        print(f"  位置: 块 {seg['start']} 到 {seg['end']} (共{seg['length']}个块)")
        print(f"  总计算量: {seg['total_value']:.2f}")
        print(f"  平均计算量: {seg['avg_value']:.2f}")
        print(f"  最大计算量: {seg['max_value']:.2f}")
        print(f"  具体块索引: {seg['data_points']}")

    print("=" * 60)


def main():
    """主函数：演示DPC算法"""
    print("基于密度峰值聚类(DPC)的高计算量连续块检测")
    print("=" * 60)

    # 1. 生成模拟数据
    print("\n1. 生成模拟数据...")
    data = generate_sample_data(50, pattern_type="mixed")

    print(f"数据长度: {len(data)}")
    print(f"数据范围: [{np.min(data):.2f}, {np.max(data):.2f}]")
    print(f"平均值: {np.mean(data):.2f}, 标准差: {np.std(data):.2f}")

    # 2. 使用DPC算法检测高计算量连续块
    print("\n2. 使用DPC算法检测高计算量连续块...")
    dense_segments = find_dense_segments_dpc(
        data,
        k_neighbors=5,
        min_cluster_size=3
    )

    # 3. 可视化结果
    print("\n3. 可视化结果...")
    visualize_results(data, dense_segments, "DPC算法 - 混合模式数据")

    # 4. 测试不同数据模式
    print("\n4. 测试不同数据模式...")

    # 测试单个高峰模式
    print("\n  测试单个高峰模式:")
    data_single = generate_sample_data(50, pattern_type="single_peak")
    segments_single = find_dense_segments_dpc(data_single, min_cluster_size=2)
    visualize_results(data_single, segments_single, "DPC算法 - 单高峰模式")

    # 测试多个小高峰模式
    print("\n  测试多个小高峰模式:")
    data_multiple = generate_sample_data(50, pattern_type="multiple_small")
    segments_multiple = find_dense_segments_dpc(data_multiple, min_cluster_size=2)
    visualize_results(data_multiple, segments_multiple, "DPC算法 - 多小高峰模式")


if __name__ == "__main__":
    main()