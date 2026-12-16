"""跳过每日广播：每日广播是星空背景、桌子前面两个人，下面一个深橄榄色的圆角对话框。
看到这个对话框就一直按空格往下翻（打字中按 = 补完这句，已显示完按 = 下一句），翻完对话框没了就停。

游戏里 F、空格、左键都能翻；这里只按空格：万一认错了在大世界里，空格只是跳一下，F 会去和东西互动、左键会用工具。
对话框要连续 stable_checks 帧都在才开始按，两次按键至少隔 interval_ms。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from betterpp import vision
from betterpp.config import AutoBroadcastConfig

VK_SPACE = 0x20
GONE_SECONDS = 1.5  # 对话框连续这么久看不到才算广播放完了（换句、换镜头时可能闪一下）


class BroadcastSink(Protocol):
    def press_key(self, vk: int) -> bool: ...


class AutoBroadcast:
    """每帧调用 on_frame；按了空格返回 "broadcast"，没做事返回 None。"""

    def __init__(
        self,
        config: AutoBroadcastConfig,
        sink: BroadcastSink,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.sink = sink
        self.clock = clock
        self.log = log
        self.reset()

    def reset(self) -> None:
        self._seen = 0
        self._active = False  # 正在翻一段广播
        self._presses = 0
        self._missing_since: float | None = None
        self._last_press = float("-inf")

    def on_frame(self, frame: np.ndarray) -> str | None:
        now = self.clock()
        if not vision.broadcast_bubble(frame):
            self._seen = 0
            if self._active:
                if self._missing_since is None:
                    self._missing_since = now
                if now - self._missing_since >= GONE_SECONDS:
                    self.log(f"每日广播放完了（按了 {self._presses} 次空格）")
                    self._active = False
                    self._presses = 0
            return None
        self._missing_since = None
        self._seen += 1
        if self._seen < max(1, self.config.stable_checks):
            return None
        if not self._active:
            self._active = True
            self._presses = 0
            self.log("看到每日广播：一直按空格往下翻")
        if now - self._last_press < self.config.interval_ms / 1000:
            return None
        if not self.sink.press_key(VK_SPACE):
            return None  # 游戏不在前台之类：下一帧再试
        self._last_press = now
        self._presses += 1
        return "broadcast"
