import pandas as pd

def get_device_bandwidth_dict(period: int) -> dict:
    # 读取 CSV 文件
    df = pd.read_csv('device_bandwidth_table_100_periods.csv')

    # 过滤对应 period 的数据
    period_df = df[df['period'] == period]

    # 构造字典
    bandwidth_dict = {}
    for _, row in period_df.iterrows():
        key = row['from_device'],row['to_device']
        bandwidth_dict[key] = float(row['bandwidth_mbps'])

    return bandwidth_dict

# 示例：获取第 1 个 period 的带宽字典
device_bandwidth_dict = get_device_bandwidth_dict(1)
print(type(device_bandwidth_dict['rpi5_1', 'rpi5_2']))
print(device_bandwidth_dict.values())

