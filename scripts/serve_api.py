"""启动 OASIS API，并打印可供访问的地址。

用法:
    python scripts/serve_api.py                # 默认 0.0.0.0:18081
    python scripts/serve_api.py --port 18081
    python scripts/serve_api.py --host 127.0.0.1   # 只允许本机访问
"""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FRONTEND_PORT = 18080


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
    print(" OASIS API 已启动")
    print(line)
    print(f" 本机      http://127.0.0.1:{port}/api/health")
    if host == "0.0.0.0":
        addresses = ipv4_addresses()
        if addresses:
            print(f" 对外      http://{addresses[0]}:{port}/api/health   <- 把这个地址给访问者")
            print(f" 前端页面  http://{addresses[0]}:{FRONTEND_PORT}/")
            if len(addresses) > 1:
                print(" 其他网卡  " + ", ".join(f"http://{ip}:{port}/api/health" for ip in addresses[1:]))
                print("           （VMware / WSL / 虚拟网卡，一般可忽略）")
            print(" 注意: 公网 IP 由 DHCP 分配，换网络或租约到期后会变；")
            print("       地址变了就重启本服务，会重新打印。")
        else:
            print(" 未检测到可用 IPv4 地址（可能只有回环网卡）。")
    else:
        print(f" 监听      {host}:{port}（仅该地址可访问）")
    print(" 关闭本窗口即停止服务。")
    print(line, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the OASIS FastAPI service")
    parser.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=18081, help="port (default 18081)")
    parser.add_argument("--reload", action="store_true", help="auto reload on code change")
    args = parser.parse_args()

    import uvicorn

    print_banner(args.host, args.port)
    uvicorn.run("api.main:app", host=args.host, port=args.port, reload=args.reload, log_level="info")


if __name__ == "__main__":
    main()
