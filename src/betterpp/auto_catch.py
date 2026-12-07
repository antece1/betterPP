"""自动跳过新捕获提示：抓到 / 钓到 / 网到新东西时弹出的「抓到了！第一次抓到了…」气泡，按一下推进键关掉。

这种气泡和对话框一模一样，只是没有名字牌；角色自言自语的气泡也是这样，一起跳过。
气泡弹出时是空的，字打出来以后再按（按的键跟「推进对话」的设置一样：空格 / F / 点击）。
按第一下如果字还没打完，会先把字补完，气泡还在就隔一会儿再按。
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from betterpp import vision
from betterpp.auto_dialogue import VK_F, VK_SPACE, InputSink
from betterpp.config import ADVANCE_CLICK, ADVANCE_F, AutoCatchConfig


class AutoCatch:
    """每帧调用 on_frame；按了键返回 "skip-bubble"，没做事返回 None。"""

    def __init__(
        self,
        config: AutoCatchConfig,
        sink: InputSink,
        advance_mode: Callable[[], str],
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.sink = sink
        self.advance_mode = advance_mode
        self.clock = clock
        self.log = log
        self.reset()

    def reset(self) -> None:
        self._seen = 0
        self._last_press = float("-inf")
        self._logged = False

    def on_frame(self, frame: np.ndarray) -> str | None:
        bubble = vision.find_nameless_bubble(frame)
        if bubble is None or not bubble.has_text:
            self._seen = 0
            if bubble is None:
                self._logged = False  # 气泡没了，下一个气泡再记一次日志
            return None
        self._seen += 1
        if self._seen < max(1, self.config.stable_checks):
            return None
        now = self.clock()
        if now - self._last_press < self.config.interval_ms / 1000:
            return None
        mode = self.advance_mode()
        if mode == ADVANCE_CLICK:
            sent = self.sink.click(*vision.scaled_point(frame, vision.BOX_CENTER))
        else:
            sent = self.sink.press_key(VK_F if mode == ADVANCE_F else VK_SPACE)
        if not sent:
            return None
        self._last_press = now
        if not self._logged:
            self._logged = True
            self.log("跳过新捕获提示")
        return "skip-bubble"
