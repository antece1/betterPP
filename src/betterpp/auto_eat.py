"""自动吃饭：力气用光时游戏会在画面上方弹出「没有力气时无法使用工具，试试摇树或烹饪，获得并食用食物。」，
看到这句就按一下 Z（吃右下角快捷栏里的食物）。

一条提示只按一次：提示一直挂着不再按，等它消失（连续 GONE_SECONDS 看不到，一两帧没认出来不算）以后再出来才算新的一条。
两次按 Z 之间至少隔 cooldown_ms（吃东西有动画，提示可能闪一下又出来），免得连吃两份。
快捷栏里没有食物时按 Z 没反应，不会出事。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from betterpp import vision
from betterpp.config import AutoEatConfig

VK_Z = 0x5A
GONE_SECONDS = 0.5  # 提示连续这么久看不到才算消失了


class EatSink(Protocol):
    def press_key(self, vk: int) -> bool: ...


class AutoEat:
    """每帧调用 on_frame；按了 Z 返回 "eat"，没做事返回 None。"""

    def __init__(
        self,
        config: AutoEatConfig,
        sink: EatSink,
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
        self._handled = False  # 这条提示已经按过 Z 了
        self._missing_since: float | None = None  # 提示从什么时候开始一直看不到
        self._last_press = float("-inf")

    def on_frame(self, frame: np.ndarray) -> str | None:
        toast = vision.find_hungry_toast(frame)
        now = self.clock()
        if toast is None:
            self._seen = 0
            if self._missing_since is None:
                self._missing_since = now
            if now - self._missing_since >= GONE_SECONDS:
                self._handled = False
            return None
        self._missing_since = None
        self._seen += 1
        if self._handled or self._seen < max(1, self.config.stable_checks):
            return None
        if now - self._last_press < self.config.cooldown_ms / 1000:
            return None
        if not self.sink.press_key(VK_Z):
            return None  # 游戏不在前台之类：下一帧再试
        self._handled = True
        self._last_press = now
        self.log(f"没力气了（看到提示 {toast[0]},{toast[1]}）：按 Z 吃快捷栏里的食物")
        return "eat"
