from jtop import jtop
import time
import csv
import datetime
import socket
import struct
import random
import threading
import numpy as np
from queue import Queue
import os
import sys

# 配置参数
TARGET_IP = "10.40.1.95"
TARGET_PORT = 8888
DURATION = 500  # 总测试时长（秒）
INTERVAL = 0.1  # 提高采样频率以获得更精确的平均值
SOCKET_TIMEOUT = 30  # 增加超时时间，特别是对于大数据量
COOLDOWN_TIME = 5  # 测试间的冷却时间

# 要测试的不同数据量（单位：字节）
# DATA_SIZES = [
#     1048576,  # 1MB
#     5242880,  # 5MB
#     10485760,  # 10MB
#
#     20971520,  # 20MB
#
#     31457280,  # 30MB
#
#     41943040,  # 40MB
#
#     52428800,  # 50MB
#
#     62914560,  # 60MB
#
#     73400320,  # 70MB
#
#     83886080,  # 80MB
#
#     94371840,  # 90MB
#
#     104857600,  # 100MB
#     157286400,
#     209715200
# ]
DATA_SIZES = [
    1048576,  # 1MB
    1168314,  # ~1.1MB
    1301726,  # ~1.2MB
    1450372,  # ~1.4MB
    1615992,  # ~1.5MB
    1800524,  # ~1.7MB
    2006128,  # ~1.9MB
    2235211,  # ~2.1MB
    2490453,  # ~2.4MB
    2774841,  # ~2.6MB
    3091704,  # ~2.9MB
    3444750,  # ~3.3MB
    3838110,  # ~3.7MB
    4276390,  # ~4.1MB
    4764716,  # ~4.5MB
    5308806,  # ~5.1MB
    5915026,  # ~5.6MB
    6590471,  # ~6.3MB
    7343046,  # ~7.0MB
    8181558,  # ~7.8MB
    9115822,  # ~8.7MB
    10156770,  # ~9.7MB
    11316586,  # ~10.8MB
    12608842,  # ~12.0MB
    14048664,  # ~13.4MB
    15652900,  # ~14.9MB
    17440326,  # ~16.6MB
    19431861,  # ~18.5MB
    21650812,  # ~20.6MB
    24123149,  # ~23.0MB
    26877804,  # ~25.6MB
    29947018,  # ~28.6MB
    33366709,  # ~31.8MB
    37176900,  # ~35.5MB
    41422182,  # ~39.5MB
    46152238,  # ~44.0MB
    51422426,  # ~49.0MB
    57294424,  # ~54.6MB
    63836954,  # ~60.9MB
    71126584,  # ~67.8MB
    79248627,  # ~75.6MB
    88298137,  # ~84.2MB
    98381024,  # ~93.8MB
    109615289,  # ~104.5MB
    122132411,  # ~116.5MB
    136078880,  # ~129.8MB
    151617915,  # ~144.6MB
    168931375,  # ~161.1MB
    188221883,  # ~179.5MB
    209715200  # 200MB
]

class PowerMonitor:
    """功耗监控器"""

    def __init__(self, jetson):
        self.jetson = jetson
        self.samples = []
        self.start_time = None

    def start(self):
        """开始监控"""
        self.samples = []
        self.start_time = time.time()

    def sample(self):
        """采集一个功耗样本"""
        try:
            power_data = self.jetson.power
            total_power = power_data.get('tot', {}).get('power', 0)
            timestamp = time.time() - self.start_time

            # 获取更多功耗信息（可选）
            cpu_power = power_data.get('CPU', {}).get('power', 0)
            gpu_power = power_data.get('GPU', {}).get('power', 0)

            self.samples.append({
                'timestamp': timestamp,
                'total_power': total_power,
                'cpu_power': cpu_power,
                'gpu_power': gpu_power
            })
            return total_power
        except Exception as e:
            print(f"功耗采样错误: {e}")
            return 0

    def stop(self):
        """停止监控并返回统计数据"""
        if not self.samples:
            return None

        total_powers = [s['total_power'] for s in self.samples]
        cpu_powers = [s['cpu_power'] for s in self.samples]
        gpu_powers = [s['gpu_power'] for s in self.samples]

        return {
            'avg_total_power': np.mean(total_powers),
            'max_total_power': np.max(total_powers),
            'min_total_power': np.min(total_powers),
            'avg_cpu_power': np.mean(cpu_powers) if cpu_powers else 0,
            'avg_gpu_power': np.mean(gpu_powers) if gpu_powers else 0,
            'sample_count': len(self.samples),
            'duration': self.samples[-1]['timestamp'] if self.samples else 0
        }


def generate_random_bytes(size):
    """生成指定大小的随机字节数据（兼容Python 3.8）"""
    # 方法1：使用os.urandom（更快，适合大量数据）
    try:
        return os.urandom(size)
    except:
        pass

    # 方法2：使用random.getrandbits
    try:
        # 分块生成，避免内存问题
        chunk_size = 65536  # 64KB
        data = bytearray()
        remaining = size

        while remaining > 0:
            current_chunk = min(chunk_size, remaining)
            # 生成随机整数并转换为字节
            random_int = random.getrandbits(current_chunk * 8)
            data.extend(random_int.to_bytes(current_chunk, byteorder='big'))
            remaining -= current_chunk

        return bytes(data)
    except Exception as e:
        print(f"生成随机数据失败: {e}")
        # 方法3：回退到简单方法
        return bytes([random.randint(0, 255) for _ in range(size)])


def pre_generate_test_data(sizes):
    """预先生成所有测试数据"""
    print("正在预生成测试数据...")
    test_data = {}
    total_size = 0

    for size in sizes:
        start_gen = time.time()
        # 生成随机数据
        data = generate_random_bytes(size)
        test_data[size] = data
        total_size += size
        gen_time = time.time() - start_gen
        print(f"  生成 {size / 1024 / 1024:.2f}MB 数据，耗时: {gen_time:.2f}秒")

    print(f"总计预生成 {len(sizes)} 组数据，总大小: {total_size / 1024 / 1024:.2f}MB")
    return test_data


def send_data_and_measure(host, port, data, monitor):
    """发送数据并测量传输期间的功耗"""
    result = {
        'success': False,
        'transmission_time': 0,
        'data_size': len(data),
        'power_stats': None,
        'throughput': 0
    }

    try:
        # 创建TCP套接字
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # 禁用Nagle算法
        sock.settimeout(SOCKET_TIMEOUT)

        # 建立连接（连接建立过程不记录功耗）
        print(f"  正在连接到 {host}:{port}...")
        connect_start = time.time()
        sock.connect((host, port))
        connect_time = time.time() - connect_start
        print(f"  连接建立耗时: {connect_time:.3f}秒")

        # 启动功耗监控
        monitor.start()
        transmission_start = time.time()

        # 发送数据大小信息
        data_size = len(data)
        sock.sendall(struct.pack('!I', data_size))

        # 发送数据
        total_sent = 0
        chunk_size = 65536  # 增加到64KB以提高传输效率

        print(f"  开始传输 {data_size / 1024 / 1024:.2f}MB 数据...")
        last_print_time = time.time()

        while total_sent < data_size:
            chunk = data[total_sent:total_sent + chunk_size]
            sent = sock.send(chunk)
            if sent == 0:
                raise RuntimeError("Socket连接中断")
            total_sent += sent

            # 定期显示进度
            current_time = time.time()
            if current_time - last_print_time > 1.0:  # 每秒显示一次进度
                progress = total_sent / data_size * 100
                elapsed = current_time - transmission_start
                speed = total_sent / elapsed / 1024 / 1024  # MB/s
                print(f"    进度: {progress:.1f}%, 速度: {speed:.2f} MB/s")
                last_print_time = current_time

            # 在传输过程中采样功耗
            monitor.sample()

        transmission_end = time.time()
        result['transmission_time'] = transmission_end - transmission_start

        # 停止监控并获取统计数据
        result['power_stats'] = monitor.stop()
        result['success'] = True

        # 计算吞吐量
        result['throughput'] = data_size / result['transmission_time'] / 1024 / 1024  # MB/s

        # 计算有效统计数据（排除可能的异常值）
        if result['power_stats']:
            powers = [s['total_power'] for s in monitor.samples]
            # 去除前10%和后10%的样本以减少启动/结束阶段的影响
            trim_count = int(len(powers) * 0.1)
            trimmed_powers = powers[trim_count:-trim_count] if len(powers) > 20 else powers

            result['power_stats']['trimmed_avg'] = np.mean(trimmed_powers) if trimmed_powers else 0
            result['power_stats']['transmission_duration'] = result['transmission_time']

        sock.close()

    except socket.timeout:
        print("  传输超时！")
        result['error'] = "传输超时"
    except Exception as e:
        print(f"  传输错误: {e}")
        result['error'] = str(e)

    return result


def wait_for_stable_power(jetson, threshold=50, duration=3):
    """等待功耗稳定"""
    print("  等待功耗稳定...")
    samples = []
    start_time = time.time()

    while time.time() - start_time < duration:
        try:
            power_data = jetson.power
            total_power = power_data.get('tot', {}).get('power', 0)
            samples.append(total_power)
            time.sleep(0.2)
        except:
            pass

    if len(samples) > 10:
        # 计算最后10个样本的平均值作为稳定功耗
        avg_power = np.mean(samples[-10:])
        std_power = np.std(samples[-10:])

        # 检查是否稳定（标准差小于阈值）
        if std_power < threshold:
            print(f"  功耗已稳定: {avg_power:.0f}mW (±{std_power:.0f}mW)")
            return avg_power
        else:
            print(f"  功耗波动较大: {avg_power:.0f}mW (±{std_power:.0f}mW)")

    return samples[-1] if samples else 0


def run_single_test(jetson, data_size, test_data, writer, test_counter):
    """运行单次测试"""
    print(f"\n{'=' * 60}")
    print(f"测试 #{test_counter}: 数据大小 {data_size / 1024 / 1024:.2f}MB")
    print('=' * 60)

    # 等待系统冷却
    print(f"  冷却 {COOLDOWN_TIME} 秒...")
    time.sleep(COOLDOWN_TIME)

    # 等待功耗稳定
    baseline_power = wait_for_stable_power(jetson)

    # 初始化功耗监控器
    monitor = PowerMonitor(jetson)

    # 执行传输测试
    start_test_time = time.time()
    result = send_data_and_measure(TARGET_IP, TARGET_PORT, test_data[data_size], monitor)

    if result['success']:
        # 记录成功结果
        transmission_time = result['transmission_time']
        data_size_mb = data_size / 1024 / 1024

        print(f"  ✓ 传输成功！")
        print(f"    传输时间: {transmission_time:.3f}秒")
        print(f"    吞吐量: {result['throughput']:.2f} MB/s")

        if result['power_stats']:
            stats = result['power_stats']
            print(f"    平均功耗: {stats['avg_total_power']:.0f}mW")
            print(f"    传输期间平均功耗: {stats.get('trimmed_avg', 0):.0f}mW")
            print(f"    最大功耗: {stats['max_total_power']:.0f}mW")
            print(f"    CPU平均功耗: {stats['avg_cpu_power']:.0f}mW")
            print(f"    GPU平均功耗: {stats['avg_gpu_power']:.0f}mW")
            print(f"    采样点数: {stats['sample_count']}")

            # 记录到CSV
            timestamp = datetime.datetime.now().strftime('%F %T')
            writer.writerow([
                timestamp,
                test_counter,
                data_size,
                data_size_mb,
                transmission_time,
                result['throughput'],
                stats['avg_total_power'],
                stats.get('trimmed_avg', 0),
                stats['max_total_power'],
                stats['min_total_power'],
                stats['avg_cpu_power'],
                stats['avg_gpu_power'],
                stats['sample_count'],
                baseline_power,
                'SUCCESS'
            ])
    else:
        # 记录失败结果
        print(f"  ✗ 传输失败: {result.get('error', '未知错误')}")
        timestamp = datetime.datetime.now().strftime('%F %T')
        writer.writerow([
            timestamp,
            test_counter,
            data_size,
            data_size / 1024 / 1024,
            0, 0, 0, 0, 0, 0, 0, 0, 0, baseline_power,
            f"FAILED: {result.get('error', '未知错误')}"
        ])

    return result


def main():
    # 检查Python版本
    print(f"Python版本: {sys.version}")

    # 打开CSV文件准备记录数据
    csv_filename = f'power_communication_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    print(f"数据将保存到: {csv_filename}")

    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        # 写入标题行
        writer.writerow([
            'timestamp',
            'test_id',
            'data_size_bytes',
            'data_size_mb',
            'transmission_time_seconds',
            'throughput_mb_per_s',
            'avg_power_mw',
            'trimmed_avg_power_mw',
            'max_power_mw',
            'min_power_mw',
            'avg_cpu_power_mw',
            'avg_gpu_power_mw',
            'sample_count',
            'baseline_power_mw',
            'status'
        ])

        # 预生成所有测试数据（在监控开始之前）
        test_data = pre_generate_test_data(DATA_SIZES)

        # 初始化jtop
        with jtop() as jetson:
            if not jetson.ok():
                print("无法初始化jtop，请检查Jetson设备状态")
                return

            print(f"\n开始通信功耗测试")
            print(f"目标设备: {TARGET_IP}:{TARGET_PORT}")
            print(f"总测试时长限制: {DURATION} 秒")
            print(f"采样间隔: {INTERVAL} 秒")
            print("=" * 60)

            # 记录测试开始时间
            test_start_time = time.time()
            test_counter = 1

            # 测试每个数据量
            for data_size in DATA_SIZES:
                # 检查是否超过总测试时长
                if time.time() - test_start_time > DURATION:
                    print(f"\n达到总测试时长限制: {DURATION} 秒，停止测试")
                    break

                # 执行单次测试
                result = run_single_test(jetson, data_size, test_data, writer, test_counter)
                test_counter += 1

                # 如果测试失败，可以跳过或继续
                if not result['success']:
                    print("  测试失败，继续下一个测试...")

            # 计算总测试时间
            total_test_time = time.time() - test_start_time
            print(f"\n{'=' * 60}")
            print(f"测试完成，总耗时: {total_test_time:.2f} 秒")
            print('=' * 60)

    print(f'\n数据已保存到 -> {csv_filename}')
    print('测试完成！')


if __name__ == "__main__":
    main()