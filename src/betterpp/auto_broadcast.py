"""跳过每日广播：每日广播是星空背景、桌子前面两个人，第一句（「嗒啦~」）是深橄榄色的圆角对话框，
点一下以后变成和普通对话一样的白色对话框（有名字牌）。

看到深色对话框才开始，之后不管深色白色都往下翻（打字中按 = 补完这句，已显示完按 = 下一句），
直到回到大世界。不看「自动对话」的开关。
- 深色：左键点对话框、空格轮着来。不按 F：万一认错了在大世界里会去和东西互动。
- 白色：左键点对话框、F、空格轮着来。有选项时交给 chooser（和自动对话一样的规则）。
对话框要连续 stable_checks 帧都在才按，两次至少隔 interval_ms。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from betterpp import vision
from betterpp.config import AutoBroadcastConfig

VK_SPACE = 0x20
VK_F = 0x46
GONE_SECONDS = 1.5  # 对话框连续这么久看不到、又认出了大世界，才算广播放完了
LOST_SECONDS = 20.0  # 一直认不出大世界：对话框没了这么久也算放完（换句、换镜头时会没一会儿）


class BroadcastSink(Protocol):
    def press_key(self, vk: int) -> bool: ...
    def click(self, x: int, y: int) -> bool: ...


class OptionChooser(Protocol):
    def on_frame(self, frame: np.ndarray) -> str | None: ...


class AutoBroadcast:
    """每帧调用 on_frame；点了 / 按了返回 "broadcast"，没做事返回 None。"""

    def __init__(
        self,
        config: AutoBroadcastConfig,
        sink: BroadcastSink,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
        chooser: OptionChooser | None = None,
    ) -> None:
        self.config = config
        self.sink = sink
        self.clock = clock
        self.log = log
        self.chooser = chooser
        self.reset()

    @property
    def active(self) -> bool:
        """正在翻一段广播：这期间的白色对话框也归这里管，自动对话先别动。"""
        return self._active

    def reset(self) -> None:
        self._seen = 0
        self._active = False  # 正在翻一段广播
        self._presses = 0
        self._white_presses = 0
        self._missing_since: float | None = None
        self._last_press = float("-inf")

    def on_frame(self, frame: np.ndarray) -> str | None:
        now = self.clock()
        dark = vision.broadcast_bubble(frame)
        # 白色对话框和普通对话长得一样，只有从深色那句翻过来的才算广播
        white = vision.analyze(frame) if self._active and not dark else None
        if not dark and not (white is not None and white.in_dialogue):
            self._seen = 0
            if self._active:
                if self._missing_since is None:
                    self._missing_since = now
                gone = now - self._missing_since
                if gone >= LOST_SECONDS or (gone >= GONE_SECONDS and vision.world_ui_visible(frame)):
                    self.log(f"每日广播放完了（一共点 / 按了 {self._presses} 次）")
                    self._active = False
            return None
        self._missing_since = None
        self._seen += 1
        if self._seen < max(1, self.config.stable_checks):
            return None
        if not self._active:
            self._active = True
            self._presses = 0
            self._white_presses = 0
            self.log("看到每日广播：点一下，再一直往下翻")
        if now - self._last_press < self.config.interval_ms / 1000:
            return None
        if white is not None and white.options and self.chooser is not None:
            return self.chooser.on_frame(frame)
        keys = (None, VK_SPACE) if white is None else (None, VK_F, VK_SPACE)  # None = 点对话框
        key = keys[(self._presses if white is None else self._white_presses) % len(keys)]
        if key is None:
            sent = self.sink.click(*vision.scaled_point(frame, vision.BOX_CENTER))
        else:
            sent = self.sink.press_key(key)
        if not sent:
            return None  # 游戏不在前台之类：下一帧再试
        self._last_press = now
        self._presses += 1
        if white is not None:
            self._white_presses += 1
        return "broadcast"
