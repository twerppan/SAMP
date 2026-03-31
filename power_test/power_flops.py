from jtop import jtop
import time, csv, datetime
import torch
import numpy as np

# 检查GPU是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")
if torch.cuda.is_available():
    print(f"GPU名称: {torch.cuda.get_device_name(0)}")
    print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")

# 测试配置
FLOPS_TARGETS = [1e6, 5e6, 1e7, 2e7, 5e7, 6e7,7e7,8e7,9e7,1e8, 1.2e8,1.3e8,1.4e8,1.5e8, 1.7e8,2e8, 2.5e8,
                 3e8, 3.5e8, 4e8, 4.5e8, 5e8,5.2e8,5.3e8,5.4e8, 5.5e8, 5.7e8,5.8e8,5.9e8,6e8, 6.3e8,6.5e8, 7e8,
                 7.5e8, 8e8, 9e8, 1e9, 1.2e9, 1.5e9, 1.7e9, 2e9, 2.3e9,
                 2.7e9, 3e9,5e9,7e9,9e9,1e10,1.5e10,2e10,3e10,5e10]  # FLOPs目标
# FLOPS_TARGETS = [5e10, 6e10, 7e10, 8e10, 9e10, 1e11, 1.2e11, 1.4e11, 1.6e11, 1.8e11,
#                  2e11, 2.3e11, 2.7e11, 3e11, 3.3e11, 3.5e11, 3.8e11, 4e11, 4.4e11,
#                  4.7e11, 5e11, 5.5e11, 6e11, 6.5e11, 7e11, 7.5e11, 8e11, 8.5e11,
#                  9e11, 1e12,1.5e12,2e12]
# 测试配置
# FLOPS_TARGETS = [1e6,1e6, 1e7, 5e7, 1e8, 2e8, 5e8, 7e8, 1e9,2e9,3e9]  # FLOPs目标
MIN_TEST_DURATION = 2.0  # 最小测试持续时间（秒）
MAX_TEST_DURATION = 10.0  # 最大测试持续时间（秒）
INTERVAL = 0.1  # jtop数据记录间隔


def verify_gpu_computation():
    """验证GPU计算是否正常工作"""
    print("验证GPU计算...")
    try:
        # 创建一个简单的GPU计算任务
        a = torch.randn(1000, 1000, device=device)
        b = torch.randn(1000, 1000, device=device)

        # 预热GPU
        for _ in range(20):
            c = torch.mm(a, b)
        torch.cuda.synchronize()

        # 测量性能
        start_time = time.time()
        for _ in range(50):
            c = torch.mm(a, b)
        torch.cuda.synchronize()
        end_time = time.time()

        # 检查结果是否在GPU上
        if c.is_cuda:
            print(f"✓ GPU计算验证成功 - 平均迭代时间: {(end_time - start_time) / 50:.6f}秒")
            return True
        else:
            print("✗ 计算未在GPU上执行")
            return False
    except Exception as e:
        print(f"✗ GPU计算验证失败: {e}")
        return False


def sustained_gpu_computation(target_flops, min_duration, max_duration, jetson=None):
    """
    执行持续的GPU计算，确保最小测试时间
    """
    # 根据目标FLOPs计算矩阵大小
    # 矩阵乘法的FLOPs约为 2 * n^3
    n = int((target_flops / 2) ** (1 / 3))
    # 确保矩阵大小合理
    n = max(128, min(n, 2048))  # 扩大限制范围
    n = (n // 32) * 32  # 调整为32的倍数以优化GPU性能

    expected_flops = 2 * n * n * n

    print(f"目标FLOPs: {target_flops:.2e}")
    print(f"矩阵大小: {n}x{n}, 单次运算FLOPs: {expected_flops:.2e}")

    # 创建随机矩阵在GPU上
    a = torch.randn(n, n, device=device, dtype=torch.float32)
    b = torch.randn(n, n, device=device, dtype=torch.float32)

    # 延长预热阶段
    print("预热GPU...")
    warmup_iterations = 100
    for i in range(warmup_iterations):
        c = torch.mm(a, b)
        if i % 20 == 0 and jetson is not None:
            # 在预热期间也记录一些数据点
            torch.cuda.synchronize()
    torch.cuda.synchronize()

    # 测量单次迭代时间（更准确的测量）
    measurement_iterations = 50
    start_time = time.time()
    for _ in range(measurement_iterations):
        c = torch.mm(a, b)
    torch.cuda.synchronize()
    end_time = time.time()

    iteration_time = (end_time - start_time) / measurement_iterations
    iterations_per_second = 1.0 / iteration_time if iteration_time > 0 else 0

    print(f"单次迭代时间: {iteration_time:.6f}秒")
    print(f"每秒迭代: {iterations_per_second:.2f}")

    # 计算需要的迭代次数，确保最小和最大持续时间
    min_iterations = max(1, int(min_duration * iterations_per_second))
    max_iterations = int(max_duration * iterations_per_second)
    target_iterations = min(max_iterations, max(min_iterations, int(target_flops / expected_flops)))

    print(f"目标迭代次数: {target_iterations} (持续时间: {target_iterations / iterations_per_second:.2f}秒)")

    # 准备记录数据
    power_readings = []
    cpu_usages = []
    gpu_usages = []
    timestamps = []

    # 记录初始GPU状态
    if jetson is not None:
        torch.cuda.synchronize()
        initial_stats = jetson.stats
        initial_gpu_usage = initial_stats.get('GPU', 0)
        print(f"初始GPU使用率: {initial_gpu_usage}%")

    # 开始持续计算
    test_start = time.time()
    actual_iterations = 0
    total_flops = 0
    last_record_time = test_start

    try:
        # 持续计算直到达到目标迭代次数或最大时间
        while actual_iterations < target_iterations and (time.time() - test_start) < max_duration:
            current_time = time.time()

            # 执行一批GPU计算
            batch_size = min(10, target_iterations - actual_iterations)
            for _ in range(batch_size):
                c = torch.mm(a, b)
                actual_iterations += 1
                total_flops += expected_flops

            # 定期执行一些CPU计算（每20次GPU迭代）
            if actual_iterations % 20 == 0 and actual_iterations > 0:
                cpu_data = np.random.rand(1000, 1000)
                cpu_result = np.linalg.norm(cpu_data)

            # 记录数据（至少每INTERVAL秒记录一次）
            if current_time - last_record_time >= INTERVAL and jetson is not None:
                # 确保所有GPU操作完成
                torch.cuda.synchronize()

                # 获取功耗数据
                power_data = jetson.power
                total_power = power_data.get('tot', {}).get('power', 0)

                # 获取CPU和GPU使用率
                stats = jetson.stats
                cpu_usage = (stats.get('CPU1', 0) + stats.get('CPU2', 0) +
                             stats.get('CPU3', 0) + stats.get('CPU4', 0)) / 4
                gpu_usage = stats.get('GPU', 0)

                # 记录数据
                power_readings.append(total_power)
                cpu_usages.append(cpu_usage)
                gpu_usages.append(gpu_usage)
                timestamps.append(current_time)

                last_record_time = current_time

    except Exception as e:
        print(f"计算过程中出错: {e}")

    # 确保所有GPU计算完成
    torch.cuda.synchronize()
    actual_duration = time.time() - test_start

    # 如果记录数据为空，添加最终数据点
    if not power_readings and jetson is not None:
        torch.cuda.synchronize()
        power_data = jetson.power
        total_power = power_data.get('tot', {}).get('power', 0)
        stats = jetson.stats
        cpu_usage = (stats.get('CPU1', 0) + stats.get('CPU2', 0) +
                     stats.get('CPU3', 0) + stats.get('CPU4', 0)) / 4
        gpu_usage = stats.get('GPU', 0)

        power_readings.append(total_power)
        cpu_usages.append(cpu_usage)
        gpu_usages.append(gpu_usage)
        timestamps.append(time.time())

    # 计算实际FLOPs速率
    actual_flops_rate = total_flops / actual_duration if actual_duration > 0 else 0

    print(f"实际完成: {actual_iterations}次迭代")
    print(f"总FLOPs: {total_flops:.2e}")
    print(f"耗时: {actual_duration:.3f}秒")
    print(f"实际FLOPs速率: {actual_flops_rate:.2e} FLOPs/秒")
    print(f"记录的数据点数: {len(power_readings)}")

    return total_flops, actual_flops_rate, actual_duration, power_readings, cpu_usages, gpu_usages, timestamps


# 验证GPU计算
if not verify_gpu_computation():
    print("GPU计算验证失败，退出测试")
    exit(1)

with jtop() as jetson, open('power_flops_orinnno.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
        'Tops_target',
        'actual_flops',
        'total_power_mW',
        'cpu_usage_percent',
        'gpu_usage_percent',
        'test_duration',
        'cumulative_energy_joules'
    ])

    print(f"\n开始可靠的GPU测试")

    for target_flops in FLOPS_TARGETS:
        print(f"\n=== 测试目标FLOPs: {target_flops:.0e} ===")

        try:
            # 执行持续计算，传入jetson对象用于实时监控
            total_flops, flops_rate, actual_duration, power_readings, cpu_usages, gpu_usages, timestamps = \
                sustained_gpu_computation(target_flops, MIN_TEST_DURATION, MAX_TEST_DURATION, jetson)

            # 计算平均值和总能耗
            if power_readings and timestamps:
                avg_power = sum(power_readings) / len(power_readings)
                avg_cpu_usage = sum(cpu_usages) / len(cpu_usages)
                avg_gpu_usage = sum(gpu_usages) / len(gpu_usages)

                # 计算总能耗（焦耳）
                total_energy = 0
                for i in range(len(power_readings) - 1):
                    avg_power_interval = (power_readings[i] + power_readings[i + 1]) / 2
                    time_diff = timestamps[i + 1] - timestamps[i]
                    total_energy += avg_power_interval * time_diff / 1000  # 转换为焦耳

                # 如果只有一个数据点，估算能耗
                if len(power_readings) == 1 and actual_duration > 0:
                    total_energy = avg_power * actual_duration / 1000

                # 写入数据
                writer.writerow([
                    target_flops,
                    total_flops,
                    avg_power,
                    round(avg_cpu_usage, 2),
                    round(avg_gpu_usage, 2),
                    actual_duration,
                    round(total_energy, 6)
                ])

                print(f"结果: 平均功耗={avg_power:.0f}mW")
                print(f"      CPU使用率={avg_cpu_usage:.1f}%, GPU使用率={avg_gpu_usage:.1f}%")
                print(f"      总能耗={total_energy:.2f}焦耳")
                print(f"      数据点数量={len(power_readings)}")

            else:
                print("警告: 没有记录到功耗数据")
                # 写入默认值
                writer.writerow([
                    target_flops,
                    total_flops,
                    0,
                    0,
                    0,
                    actual_duration,
                    0
                ])

        except Exception as e:
            print(f"测试失败: {e}")
            import traceback

            traceback.print_exc()

            # 即使测试失败，也记录已收集的数据
            if power_readings and timestamps:
                avg_power = sum(power_readings) / len(power_readings)
                avg_cpu_usage = sum(cpu_usages) / len(cpu_usages)
                avg_gpu_usage = sum(gpu_usages) / len(gpu_usages)

                writer.writerow([
                    target_flops,
                    total_flops if 'total_flops' in locals() else 0,
                    avg_power,
                    round(avg_cpu_usage, 2),
                    round(avg_gpu_usage, 2),
                    actual_duration if 'actual_duration' in locals() else 0,
                    0
                ])
            else:
                writer.writerow([
                    target_flops,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0
                ])

        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(3)  # 测试间隔

print('\n测试完成 -> power_flops_orinNX.csv')