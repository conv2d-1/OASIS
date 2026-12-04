"""启动 OASIS 前端静态服务，并打印可供访问的地址。

用法:
    python frontend/serve.py                # 默认 0.0.0.0:18080
    python frontend/serve.py --port 18080
"""

from __future__ import annotations

import argparse
import functools
import socket
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
API_PORT = 18081


def ipv4_addresses() -> list[str]:
    """返回本机所有非回环 IPv4 地址，默认路由所在的地址排在最前。"""
    found: list[str] = []
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        found.append(probe.getsockname()[0])
        probe.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in found and not ip.startswith("127."):
                found.append(ip)
    except OSError:
        pass
    return found


def print_banner(host: str, port: int) -> None:
    line = "=" * 62
    print(line)
    print(" OASIS 前端已启动")
    print(line)
    print(f" 本机      http://127.0.0.1:{port}/")
    if host == "0.0.0.0":
        addresses = ipv4_addresses()
        if addresses:
            print(f" 对外      http://{addresses[0]}:{port}/   <- 把这个地址发给别人")
            print(f" API 服务  http://{addresses[0]}:{API_PORT}/api/health")
            if len(addresses) > 1:
                print(" 其他网卡  " + ", ".join(f"http://{ip}:{port}/" for ip in addresses[1:]))
                print("           （VMware / WSL / 虚拟网卡，一般可忽略）")
            print(" 注意: 公网 IP 由 DHCP 分配，换网络或租约到期后会变；")
            print("       地址变了就重启本服务，会重新打印。")
        else:
            print(" 未检测到可用 IPv4 地址（可能只有回环网卡）。")
    else:
        print(f" 监听      {host}:{port}（仅该地址可访问）")
    print(" 关闭本窗口即停止服务。")
    print(line, flush=True)


class NoCacheHandler(SimpleHTTPRequestHandler):
    """禁用浏览器缓存，改完前端代码刷新一次就能看到最新结果。"""

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the OASIS frontend")
    parser.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=18080, help="port (default 18080)")
    args = parser.parse_args()

    handler = functools.partial(NoCacheHandler, directory=str(HERE))
    print_banner(args.host, args.port)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
