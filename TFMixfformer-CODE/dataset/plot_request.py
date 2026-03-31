import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

# 设置全局字体大小
plt.rcParams.update({'font.size': 24})

# 读取文件
file = '2_streamers_100MiB_labeled.csv'
df = pd.read_csv(file)

# 将 timestamp 列（Unix 时间戳，秒）转换为 datetime 对象
df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')

# 提取数据
x = df['datetime']
y_s0 = df['rtsp_sessions_s0']
y_s1 = df['rtsp_sessions_s1']

# 创建图形
fig, ax = plt.subplots(figsize=(10, 5))

# 绘制两条线，添加点标记
line0, = ax.plot(x, y_s0, color='#6A4E9B', linewidth=2, marker='o', markersize=4,
                 markevery=50, label='rtsp_sessions_s0')
line1, = ax.plot(x, y_s1, color='#E68A2E', linewidth=2, marker='s', markersize=4,
                 markevery=50, label='rtsp_sessions_s1')

# 分别创建两个图例，放置在不同位置
legend0 = ax.legend(handles=[line0], loc='upper left')
legend1 = ax.legend(handles=[line1], loc='upper right')

# 添加图例后，需要将两个图例都添加到轴上（否则第二个会覆盖第一个）
ax.add_artist(legend0)
ax.add_artist(legend1)

# 坐标轴标签
ax.set_xlabel('Time')
ax.set_ylabel('Number of RTSP Sessions')

# 不添加标题
# ax.set_title(...) 省略

# 设置 x 轴时间格式（显示时:分:秒）
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
# 自动选择刻度间隔
ax.xaxis.set_major_locator(mdates.AutoDateLocator())

# x 轴标签不倾斜
plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

# 网格
ax.grid(alpha=0.3)

# 自动调整布局
plt.tight_layout()

# 显示图形
plt.show()

# 如需保存高分辨率图片，取消下面注释
plt.savefig('rtsp_sessions_s0_s1.pdf', dpi=300)