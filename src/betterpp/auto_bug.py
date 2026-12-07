"""半自动捕虫：自己用 WASD 走到虫子旁边，虫子头上出现黄色标记（离得够近了）就自动点左键挥网。

- 打开时先换上捕虫网：按住 Tab 打开工具轮盘，把鼠标挪到右上角的捕虫网再松开。只换一次，之后自己换了别的工具不再管。
- 只在大世界里（左上角有手机图标）挥网：对话、菜单里不点。
- 标记要连续 stable_checks 帧都在才挥；挥完一次标记还在（没抓到），隔 interval_ms 再挥。
- 抓到以后弹出的「抓到了！」气泡交给「跳过新捕获」。
- 玩家按着 Ctrl / Alt / Win（这时发 Tab 会变成 Alt+Tab）或 Tab（工具轮盘开着）时什么都不做，等松开。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from betterpp import vision
from betterpp.config import AutoBugConfig

VK_TAB = 0x09
MAX_EQUIP_TRIES = 3


class BugSink(Protocol):
    """半自动捕虫往游戏发操作的接口。坐标是游戏画面坐标。"""

    def input_busy(self) -> bool:
        """玩家正按着 Ctrl / Alt / Win 或 Tab：先别动，等松开。"""
        ...

    def left_click(self) -> bool:
        """在鼠标现在的位置点一下左键（鼠标不在游戏上就不点）。发出去了返回 True。"""
        ...

    def wheel_select(self, vk: int, center: tuple[int, int], target: tuple[int, int]) -> bool:
        """按住 vk 打开轮盘，把鼠标挪到 target 再松开。做完了返回 True。"""
        ...


class AutoBug:
    """每帧调用 on_frame；返回这一帧做了什么（给日志和测试看），没做事返回 None。"""

    def __init__(
        self,
        config: AutoBugConfig,
        sink: BugSink,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.sink = sink
        self.clock = clock
        self.log = log
        self.reset()

    def reset(self) -> None:
        """开关半自动捕虫时清空状态：再打开时重新换一次捕虫网。"""
        self._equipped = False
        self._equip_tries = 0
        self._seen = 0
        self._last_swing = float("-inf")
        self._swings = 0  # 这只虫子挥了几次网（标记消失就清零）

    def on_frame(self, frame: np.ndarray) -> str | None:
        if not vision.world_ui_visible(frame):
            self._seen = 0
            return None
        if self.sink.input_busy():
            # 这时点左键会点到轮盘上 / 变成 Alt+点击；发 Tab 会变成 Alt+Tab。不算一次失败，等松开
            self._seen = 0
            return None
        if self.config.equip_net and not self._equipped:
            return self._equip(frame)
        marker = vision.find_bug_marker(frame)
        if marker is None:
            if self._swings:
                self.log("黄色标记没了")
            self._seen = 0
            self._swings = 0
            return None
        self._seen += 1
        if self._seen < max(1, self.config.stable_checks):
            return "bug-settling"
        now = self.clock()
        if now - self._last_swing < self.config.interval_ms / 1000:
            return None
        if not self.sink.left_click():
            return None
        self._last_swing = self.clock()
        self._swings += 1
        again = f"（第 {self._swings} 次）" if self._swings > 1 else ""
        self.log(f"看到虫子头上的黄色标记 ({marker[0]},{marker[1]})，点左键挥网{again}")
        return "bug-swing"

    def _equip(self, frame: np.ndarray) -> str | None:
        if self._equip_tries >= MAX_EQUIP_TRIES:
            self._equipped = True  # 换不上就算了，照样看标记挥网
            self.log("换捕虫网没成功（游戏一直不在前台？），请自己按住 Tab 选捕虫网")
            return None
        self._equip_tries += 1
        center = vision.scaled_point(frame, vision.TOOL_WHEEL_CENTER)
        target = vision.scaled_point(frame, vision.TOOL_WHEEL_NET)
        if not self.sink.wheel_select(VK_TAB, center, target):
            return None
        self._equipped = True
        self._last_swing = self.clock()  # 换完等一下再挥：工具轮盘刚收起
        self.log(f"按住 Tab 打开工具轮盘，鼠标挪到捕虫网 ({target[0]},{target[1]}) 松开，换上捕虫网")
        return "bug-equip"
