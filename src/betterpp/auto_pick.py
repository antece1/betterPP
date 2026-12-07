"""自动拾取：当前选中的交互提示是「拾取」就按 F（默认长按：游戏里长按 F 会把附近能捡的一起捡起来）。

- 只看选中的那一条（左边带「F」图标的）：按 F 只对它起作用。选中的是「查看」/ NPC 名字时不按。
- 提示要连续 stable_checks 帧都是「拾取」才按：刚弹出、正在消失的那一帧不按。
- 按完一次后先不按，等提示消失（哪怕只有一帧）再按下一个；花丛里下一朵花常常出现在同一个位置、
  文字也一样，靠「消失过」才分得清是新的。提示一直不消失（一堆东西叠在一起）就隔 repress_ms 再按。
- 「拾取」后面还有字的（「拾取雪球」这种）要用 OCR 读出来，不在「不拾取」名单里才按；没装 OCR 就不按。
  名单只看选中的那一条：长按时附近别的东西（包括名单里的）也会被一起捡起来。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from betterpp import vision
from betterpp.auto_dialogue import OptionReader
from betterpp.config import AutoPickConfig

VK_F = 0x46
# 两次按 F 之间至少隔这么久（按键本身要 30ms，游戏也要一两帧反应）
MIN_PRESS_GAP = 0.15


class PickSink(Protocol):
    """自动拾取往游戏发按键的接口。"""

    def press_key(self, vk: int) -> bool:
        """点一下。发出去了返回 True；游戏不在前台 / 自动拾取已关时不发，返回 False。"""
        ...

    def hold_key(self, vk: int, seconds: float) -> bool:
        """按住 seconds 秒再松开（一定会松开）。按满了返回 True。"""
        ...


class AutoPick:
    """每帧调用 on_frame；返回这一帧做了什么（给日志和测试看），没做事返回 None。"""

    def __init__(
        self,
        config: AutoPickConfig,
        sink: PickSink,
        reader: OptionReader | None = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.sink = sink
        self.reader = reader
        self.clock = clock
        self.log = log
        self.reset()

    def reset(self) -> None:
        """开关自动拾取时清空状态。"""
        self._armed = True
        self._last_press = float("-inf")
        self._seen = 0
        self._text_cache: tuple[bytes, str | None] | None = None
        self._last_log = ""

    def on_frame(self, frame: np.ndarray) -> str | None:
        now = self.clock()
        prompt = vision.find_interact_prompt(frame)
        if prompt is None or not prompt.pick:
            # 提示消失了（或者换成了别的提示）：下一次出现「拾取」就是新的东西
            self._armed = True
            self._seen = 0
            return None

        self._seen += 1
        if self._seen < max(1, self.config.stable_checks):
            return "pick-settling"
        since = now - self._last_press
        if since < MIN_PRESS_GAP:
            return None
        if not self._armed and since < self.config.repress_ms / 1000:
            return None

        label = "拾取"
        if prompt.extra_text:
            text = self._read_text(frame, prompt)
            if text is None:
                self._log_once("提示「拾取」后面还有字，没装 OCR 读不出来，不自动拾取")
                return "pick-unread"
            hit = next((k for k in self.config.blacklist if k and k in text), None)
            if hit:
                self._log_once(f"「{text}」在不拾取名单里（{hit}），跳过")
                return "pick-blocked"
            label = text

        hold = self.config.long_press
        if hold:
            # 按住期间截图循环停着；中途被打断（切走了 / 关掉了）就当没按，下次再来
            ok = self.sink.hold_key(VK_F, self.config.hold_ms / 1000)
        else:
            ok = self.sink.press_key(VK_F)
        if not ok:
            return None
        self._armed = False
        self._last_press = self.clock()  # 长按的话从松开算起
        self._log(f"自动拾取：{label}（长按 F {self.config.hold_ms} ms）" if hold else f"自动拾取：{label}")
        return "pick"

    def _read_text(self, frame: np.ndarray, prompt: vision.InteractPrompt) -> str | None:
        """OCR 读整条提示的文字。同一张图（缩小后的像素一样）不重复读：读一次要几十毫秒。"""
        if self.reader is None:
            return None
        r = prompt.text_rect
        crop = frame[r.y : r.y + r.h, r.x : r.x + r.w]
        if crop.size == 0:
            return None
        key = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (48, 8), interpolation=cv2.INTER_AREA).tobytes()
        if self._text_cache is not None and self._text_cache[0] == key:
            return self._text_cache[1]
        try:
            text: str | None = self.reader.read(frame, r).strip() or None
        except Exception as e:  # noqa: BLE001 - OCR 出错就当读不出来
            self._log_once(f"OCR 出错：{e}")
            text = None
        self._text_cache = (key, text)
        return text

    def _log(self, text: str) -> None:
        self._last_log = text
        self.log(text)

    def _log_once(self, text: str) -> None:
        if text != self._last_log:
            self._log(text)
