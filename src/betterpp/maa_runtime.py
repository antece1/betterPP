# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）v0.2.6 的 agent/daily/runtime.py（只是同名同参数的接口）
# （原作者 architect9331 及贡献者，AGPL-3.0-only）。
"""给照搬的 MaaPetit 代码用的运行环境：截图、认字、点击、按键的名字和参数跟它的 Runtime 一样，底下用 BetterPP 自己的。"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Protocol

import numpy as np

from betterpp.daily import FULL_ROI, DailyIO, DailyOptions, DailyRoutine, Roi, Screen, TextLine, TextReader
from betterpp.fish_aim import MOVE_KEYS
from betterpp.visit import VK_ALT


class RuntimeIO(DailyIO, Protocol):
    def move_relative(self, dx: int, dy: int) -> bool: ...

    def key_down(self, vk: int) -> bool: ...

    def key_up(self, vk: int) -> None: ...


class MaaRuntime:
    """坐标都按 1280x720。用户停下时抛 daily.Stopped；游戏不在前台时截图会一直等。"""

    def __init__(
        self,
        io: RuntimeIO,
        reader: TextReader,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.io = io
        self.log = log
        self.screen = Screen(io, reader, should_stop, sleep, clock)
        self._ui = DailyRoutine(DailyOptions(), self.screen, log, set(), lambda _: None)

    @property
    def stopped(self) -> bool:
        return bool(self.screen.should_stop())

    def now(self) -> float:
        return self.screen.now()

    def sleep(self, seconds: float) -> None:
        self.screen.wait(seconds)

    def capture(self) -> np.ndarray:
        return self.screen.grab()

    def ocr(self, roi: Roi = FULL_ROI, frame: np.ndarray | None = None) -> list[TextLine]:
        return self.screen.read(roi, frame)

    def find_text(
        self, patterns: str | Iterable[str], roi: Roi = FULL_ROI, frame: np.ndarray | None = None
    ) -> TextLine | None:
        lines = self.ocr(roi, frame)
        names = [patterns] if isinstance(patterns, str) else list(patterns)
        return next((line for name in names for line in lines if name in line.text), None)

    def is_main_hud(self, frame: np.ndarray) -> bool:
        return self._ui._is_main_hud(frame)

    def click(self, x: float, y: float, post_delay: float = 0.45, hold_alt: bool = False) -> bool:
        if not hold_alt:
            return self.screen.click(round(x), round(y), post_delay)
        try:
            if not self.io.key_down(VK_ALT):  # 大世界里按住 Alt 才有鼠标
                return False
            self.screen.wait(0.4)
            return self.screen.click(round(x), round(y), post_delay)
        finally:
            self.io.key_up(VK_ALT)

    def click_text(self, text: str, roi: Roi, post_delay: float = 0.65) -> TextLine | None:
        hit = self.find_text(text, roi)
        return hit if hit is not None and self.click(*hit.center, post_delay=post_delay) else None

    def press_key(self, vk: int, post_delay: float = 0.4) -> bool:
        return self.screen.key(vk, post_delay)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int, post_delay: float) -> bool:
        return self.screen.drag(x1, y1, x2, y2, duration_ms / 1000.0, post_delay)

    def hold_key(self, direction: str, seconds: float) -> bool:
        self.screen.grab()  # 游戏不在前台时等它回来再走，不然这一步白按
        vk = MOVE_KEYS[direction]
        try:
            if not self.io.key_down(vk):
                return False
            self.screen.wait(seconds)
            return True
        finally:
            self.io.key_up(vk)

    def camera(self, dx: int, dy: int) -> bool:
        self.screen.check()
        return self.io.move_relative(dx, dy)
