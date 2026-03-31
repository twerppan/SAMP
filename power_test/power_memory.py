from jtop import jtop
import time, csv, datetime
import random

DURATION = 300  # 延长到5分钟
INTERVAL = 0.5
MEMORY_INCREMENT_INTERVAL = 1  # 减少到每1秒增加一次内存占用
INCREMENT_SIZE_MB = 200  # 增加到每次200MB
MAX_MEMORY_PERCENT = 80  # 最大使用80%的内存


def create_and_activate_memory_blocks():
    """创建内存块并进行实际的内存访问"""
    blocks = []
    block_size = INCREMENT_SIZE_MB * 1024 * 1024  # 转换为字节

    try:
        # 创建并实际初始化内存块
        block = bytearray(block_size)

        # 关键改进：实际写入数据到内存块
        # 每隔一定间隔写入随机数据，确保物理内存被实际使用
        chunk_size = 4096  # 按页大小访问
        for i in range(0, len(block), chunk_size):
            end = min(i + chunk_size, len(block))
            # 写入一些数据（这里使用简单的模式）
            for j in range(i, end):
                block[j] = (j % 256)  # 写入非零数据

        blocks.append(block)
        return blocks
    except MemoryError:
        print("内存不足，无法分配更多内存块")
        return blocks


def access_memory_blocks(blocks):
    """定期访问已分配的内存块，确保它们保持活跃状态"""
    for block in blocks:
        # 定期读取内存数据，保持内存活跃
        if len(block) > 0:
            # 随机访问一些位置
            for _ in range(1000):
                idx = random.randint(0, len(block) - 1)
                _ = block[idx]  # 读取操作


with jtop() as jetson, open('power_memory_nanob01.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
        'time',
        'total_power_mW',
        'ram_used_KB',
        'ram_total_KB',
        'ram_usage_percent',
        'ram_buffers_KB',
        'ram_cached_KB',
        'ram_shared_KB',
        'cpu_usage_percent',
        'gpu_usage_percent',
        'memory_blocks_count'
    ])

    memory_blocks = []
    last_increment_time = time.time()
    last_access_time = time.time()
    block_count = 0

    # 获取总内存大小
    memory_data = jetson.memory
    ram_data = memory_data.get('RAM', {})
    ram_total = ram_data.get('tot', 0)
    max_memory_kb = ram_total * MAX_MEMORY_PERCENT / 100
    print(f"总内存: {ram_total / 1024:.2f} MB, 目标最大使用: {max_memory_kb / 1024:.2f} MB")

    t0 = time.time()
    while jetson.ok() and (time.time() - t0) < DURATION:
        current_time = time.time()

        # 获取当前内存使用情况
        memory_data = jetson.memory
        ram_data = memory_data.get('RAM', {})
        ram_used = ram_data.get('used', 0)

        # 内存压力测试：定期增加内存占用，但不超过最大限制
        if (current_time - last_increment_time >= MEMORY_INCREMENT_INTERVAL and
                ram_used < max_memory_kb):
            new_blocks = create_and_activate_memory_blocks()
            if new_blocks:
                memory_blocks.extend(new_blocks)
                block_count += len(new_blocks)
                current_memory_mb = block_count * INCREMENT_SIZE_MB
                print(
                    f"已分配 {block_count} 个内存块，总共占用约 {current_memory_mb} MB ({ram_used / 1024:.2f}/{ram_total / 1024:.2f} MB)")
            else:
                print("无法分配更多内存块，可能已达到系统限制")
            last_increment_time = current_time

        # 定期访问内存块，保持内存活跃
        if current_time - last_access_time >= 1.0:  # 每秒访问一次
            if memory_blocks:
                access_memory_blocks(memory_blocks)
            last_access_time = current_time

        # 获取功耗数据
        power_data = jetson.power
        total_power = power_data.get('tot', {}).get('power', 0)

        # 获取内存数据
        memory_data = jetson.memory

        # RAM数据
        ram_data = memory_data.get('RAM', {})
        ram_used = ram_data.get('used', 0)
        ram_total = ram_data.get('tot', 0)
        ram_buffers = ram_data.get('buffers', 0)
        ram_cached = ram_data.get('cached', 0)
        ram_shared = ram_data.get('shared', 0)

        # 计算RAM使用百分比
        ram_usage_percent = 0
        if ram_total > 0:
            ram_usage_percent = (ram_used / ram_total) * 100

        # 获取CPU和GPU使用率
        stats = jetson.stats
        cpu_usage = (stats.get('CPU1', 0) + stats.get('CPU2', 0) +
                     stats.get('CPU3', 0) + stats.get('CPU4', 0)) / 4
        gpu_usage = stats.get('GPU', 0)

        writer.writerow([
            datetime.datetime.now().strftime('%F %T'),
            total_power,
            ram_used,
            ram_total,
            round(ram_usage_percent, 2),
            ram_buffers,
            ram_cached,
            ram_shared,
            round(cpu_usage, 2),
            gpu_usage,
            block_count
        ])

        time.sleep(INTERVAL)

    # 测试结束后清理内存
    print("测试完成，清理内存...")
    memory_blocks.clear()

print('完成 -> power_memory_nanob01.csv')
print(f'最大内存块数量: {block_count}')
print(f'最大内存占用: {block_count * INCREMENT_SIZE_MB} MB')