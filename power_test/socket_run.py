
# enhanced_receiver.py
import socket
import struct
import threading
import time
import sys


class EnhancedReceiver:
    def __init__(self, host='0.0.0.0', port=8888):
        self.host = host
        self.port = port
        self.running = False
        self.total_received = 0
        self.total_connections = 0

    def handle_client(self, client_socket, address):
        try:
            print(f"\n[{time.strftime('%H:%M:%S')}] 连接 #{self.total_connections}: {address}")

            # 设置较大的接收缓冲区
            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)

            # 接收数据大小（4字节）
            size_data = b''
            while len(size_data) < 4:
                chunk = client_socket.recv(4 - len(size_data))
                if not chunk:
                    print("  连接在接收数据大小前关闭")
                    return
                size_data += chunk

            data_size = struct.unpack('!I', size_data)[0]
            print(f"  预期接收: {data_size:,} 字节 ({data_size / 1024:.2f} KB)")

            if data_size > 100 * 1024 * 1024:  # 大于100MB
                print(f"  警告: 数据量过大 ({data_size / 1024 / 1024:.2f} MB)，可能处理缓慢")

            # 接收数据
            received = 0
            start_time = time.time()
            last_print_time = start_time

            while received < data_size:
                # 计算剩余字节
                remaining = data_size - received
                chunk_size = min(65536, remaining)  # 每次最多64KB

                chunk = client_socket.recv(chunk_size)
                if not chunk:
                    print(f"  连接意外中断，已接收 {received}/{data_size}")
                    break

                received += len(chunk)

                # 每0.5秒打印一次进度
                current_time = time.time()
                if current_time - last_print_time >= 0.5:
                    percent = received / data_size * 100
                    speed = received / (current_time - start_time) / 1024
                    print(f"  进度: {percent:.1f}% ({received:,}/{data_size:,}), 速度: {speed:.1f} KB/s", end='\r')
                    last_print_time = current_time

            end_time = time.time()
            transfer_time = end_time - start_time

            if received == data_size:
                self.total_received += received
                print(f"\n  ✓ 接收完成! 耗时: {transfer_time:.3f}秒")
                if transfer_time > 0:
                    speed = data_size / transfer_time / 1024
                    print(f"  平均速度: {speed:.1f} KB/s")

                # 发送确认
                try:
                    client_socket.send(b'OK')
                    print("  已发送确认")
                except:
                    print("  无法发送确认")
            else:
                print(f"\n  ✗ 接收不完整: {received:,}/{data_size:,} 字节")

        except ConnectionResetError:
            print(f"\n  ✗ 连接被对端重置")
        except Exception as e:
            print(f"\n  ✗ 错误: {type(e).__name__}: {e}")
        finally:
            client_socket.close()
            print(f"  连接关闭")

    def start(self):
        self.running = True
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # 增加积压连接数
        server.bind((self.host, self.port))
        server.listen(10)

        print(f"增强版接收服务器启动在 {self.host}:{self.port}")
        print(f"本机IP: {socket.gethostbyname(socket.gethostname())}")
        print("=" * 60)

        try:
            while self.running:
                try:
                    client, addr = server.accept()
                    self.total_connections += 1
                    thread = threading.Thread(target=self.handle_client, args=(client, addr))
                    thread.daemon = True
                    thread.start()
                except Exception as e:
                    print(f"接受连接时出错: {e}")
        except KeyboardInterrupt:
            print("\n服务器正在关闭...")
        finally:
            server.close()
            print(f"\n服务器已关闭")
            print(f"总连接数: {self.total_connections}")
            print(f"总接收数据: {self.total_received:,} 字节 ({self.total_received / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    print("正在启动增强版接收服务器...")
    print("按 Ctrl+C 停止服务器\n")

    # 检查端口是否被占用
    try:
        test_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        test_socket.settimeout(1)
        test_socket.connect(('127.0.0.1', 8888))
        test_socket.close()
        print("警告: 端口8888已被占用!")
        choice = input("是否继续？(y/n): ")
        if choice.lower() != 'y':
            sys.exit(0)
    except:
        pass  # 端口可用

    receiver = EnhancedReceiver('0.0.0.0', 8888)
    receiver.start()