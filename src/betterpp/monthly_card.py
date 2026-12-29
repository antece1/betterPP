"""月卡奖励：每天第一次进游戏，走出家门后会弹出月卡（种星月卡 / 季卡）的每日奖励，点一下任意位置才继续。

用文字识别找「点击任意位置继续」「点击空白处领取奖励」这类提示，看到就点提示字的位置；
点完可能还有一层「获得物品」，接着点，直到看不到提示。弹窗的标题和提示字参考 MaaPetit。
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from betterpp import vision

# 认字的区域和点的位置都是 1280x720 下的坐标
SCAN_SIZE = (1280, 720)
SCAN_ROI = (240, 60, 800, 650)  # (x, y, 宽, 高)
PROMPT_MIN_Y = 480  # 提示字在画面下方，上面的字不算
BLANK_POINT = (160, 540)  # 只认出标题、没认出提示字时点这里（左边空白处，不会点到物品）

PROMPT = re.compile(r"点击(任意位置|任意处|任意区域|空白处|屏幕)?(即可)?(继续|关闭|领取|领取奖励)")
TITLES = ("月卡每日福利", "每日月卡福利", "季卡每日赠礼", "每日福利领取")
# 画面上有这些字就不点：可能是付款、退出的窗口
NEVER = ("购买", "充值", "支付", "退出游戏")

SCAN_INTERVAL = 1.0  # 认完一次字以后隔多久再认（认一次要两三百毫秒，太勤会耽误别的功能）
CLICK_WAIT = 1.5  # 点完等弹窗的动画
QUIET_SECONDS = 4.0  # 点过以后这么久没再看到提示就算领完了
MAX_CLICKS = 8  # 一直点不掉就停下


class TextReader(Protocol):
    def lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]: ...


class ClickSink(Protocol):
    def click(self, x: int, y: int) -> bool: ...


class MonthlyCard:
    """每帧调一次 on_frame；点了返回 "monthly-card"。done 变成 True 后不用再调。"""

    def __init__(
        self,
        sink: ClickSink,
        reader: TextReader,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.sink = sink
        self.reader = reader
        self.clock = clock
        self.log = log
        self.done = False
        self.clicks = 0
        self.deadline = float("inf")  # 到这时候还没看到就不等了（进到大世界以后由引擎设）
        self._next_scan = 0.0
        self._last_click = 0.0

    def on_frame(self, frame: np.ndarray) -> str | None:
        now = self.clock()
        if self.done or now < self._next_scan:
            return None
        if now >= self.deadline:
            self.done = True
            return None
        # 广播和普通对话交给别的功能翻，这时候不认字，免得拖慢它们
        if vision.broadcast_bubble(frame) or vision.is_dialogue_box(frame)[0]:
            return None
        try:
            target = self._find(frame)
        finally:
            self._next_scan = self.clock() + SCAN_INTERVAL
        if target is None:
            if self.clicks and now - self._last_click >= QUIET_SECONDS:
                self.done = True
                self.log("月卡奖励领完了")
            return None
        if self.clicks >= MAX_CLICKS:
            self.done = True
            self.log(f"月卡奖励点了 {self.clicks} 次还在，停下了，请手动点")
            return None
        text, (x, y) = target
        h, w = frame.shape[:2]
        if not self.sink.click(round(x * w / SCAN_SIZE[0]), round(y * h / SCAN_SIZE[1])):
            return None  # 游戏不在前台，下次再试
        self.clicks += 1
        self._last_click = self.clock()
        self._next_scan = self._last_click + CLICK_WAIT
        self.log(f"领月卡奖励：看到「{text}」，点一下")
        return "monthly-card"

    def _find(self, frame: np.ndarray) -> tuple[str, tuple[int, int]] | None:
        """要点的字和位置（1280x720 坐标）；没有弹窗返回 None。"""
        x0, y0, w, h = SCAN_ROI
        small = cv2.resize(frame, SCAN_SIZE, interpolation=cv2.INTER_AREA)
        lines = [
            (re.sub(r"\W", "", text), (x0 + bx + bw // 2, y0 + by + bh // 2))
            for text, (bx, by, bw, bh) in self.reader.lines(small[y0 : y0 + h, x0 : x0 + w])
        ]
        if any(word in text for text, _ in lines for word in NEVER):
            return None
        for text, point in lines:
            if point[1] >= PROMPT_MIN_Y and PROMPT.fullmatch(text):
                return text, point
        for text, _ in lines:
            if any(title in text for title in TITLES):
                return text, BLANK_POINT
        return None
