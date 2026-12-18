"""网络对时：问时间服务器（NTP）现在几点，算出本机时钟快了 / 慢了多少。

乐队几个人约好同一个时间开始：只靠 Windows 自己同步的时间，几台电脑之间常差几十到几百毫秒；
这里自己问一次，按来回最快的那次算，误差一般在几毫秒（最多是来回时间的一半）。
只发一个 48 字节的标准 NTP 请求，不带任何本机信息。
"""

from __future__ import annotations

import socket
import struct
import time
from dataclasses import dataclass

# 按顺序问，第一个回答的就用它（各家服务器都对准了标准时间，彼此差不到几毫秒）
SERVERS = ("ntp.aliyun.com", "time.cloudflare.com", "pool.ntp.org", "time.windows.com")
SAMPLES = 5  # 每个服务器问几次，取来回最快的那次（最准）
TIMEOUT = 1.0
NTP_EPOCH = 2208988800  # 1900-01-01 到 1970-01-01 的秒数


@dataclass(frozen=True)
class TimeCheck:
    offset: float  # 标准时间 - 本机时间（秒）；正数 = 本机慢了
    rtt: float  # 那次来回用了多久（秒），误差最多是它的一半
    server: str


def _stamp(data: bytes) -> float:
    sec, frac = struct.unpack("!II", data)
    return sec - NTP_EPOCH + frac / 2**32


def query(server: str, timeout: float = TIMEOUT) -> TimeCheck:
    """问一次。连不上 / 没回答抛 OSError。"""
    packet = b"\x23" + 47 * b"\0"  # 版本 4，客户端模式
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        t0 = time.time()
        sock.sendto(packet, (server, 123))
        data, _ = sock.recvfrom(48)
        t3 = time.time()
    if len(data) < 48:
        raise OSError(f"{server} 的回答太短")
    t1, t2 = _stamp(data[32:40]), _stamp(data[40:48])  # 服务器收到、发出的时间
    if t2 <= 0:
        raise OSError(f"{server} 没给时间")
    return TimeCheck(((t1 - t0) + (t2 - t3)) / 2, max(0.0, (t3 - t0) - (t2 - t1)), server)


def check(servers: tuple[str, ...] = SERVERS, samples: int = SAMPLES) -> TimeCheck | None:
    """对一次时：第一个能回答的服务器问 samples 次，返回来回最快的那次；都连不上返回 None。"""
    for server in servers:
        best: TimeCheck | None = None
        for _ in range(samples):
            try:
                result = query(server)
            except OSError:
                continue
            if best is None or result.rtt < best.rtt:
                best = result
        if best is not None:
            return best
    return None
