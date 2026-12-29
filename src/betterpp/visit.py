"""拜访星空码：按住 Alt 点左上角的星球图标 → 点「星空码」→ 点粘贴 → 点「前往拜访」。

星空码（像 USA-ABCD1234）从剪贴板来：在网页、聊天里复制好就行。BetterPP 不去读任何网站。
每次都先认字看现在开着哪个界面，再决定点什么，所以从哪一步开始都行。
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from betterpp import vision

VK_ALT = 0x12

CODE = re.compile(r"[A-Z]{2,4}-[A-Z0-9]{8}")

PLANET_ICON = (255, 85)  # 大世界左上角的星球图标（2560x1440 坐标），手机图标右边
READ_SIZE = (1280, 720)  # 认字前缩到这么大
# 星空码窗口的截图（1283x844）里量的位置：别的按钮按这两行字的距离换算，窗口大小、位置变了也对得上
REF_TAB = (467, 90)  # 「使用星空码」中心
REF_GO = (678, 724)  # 「前往拜访」中心
REF_PASTE = (1083, 427)  # 粘贴按钮
REF_GO_FILL = (790, 703, 825, 745)  # 「前往拜访」按钮上没有字的一块
ACTIVE_BGR = (42, 46, 53)  # 能点的按钮底色；没填码时是灰的

ALT_WAIT = 0.4  # 按下 Alt 等鼠标出来
OPEN_WAIT = 1.2  # 点完等界面打开
PASTE_WAIT = 0.8
READ_WAIT = 0.4  # 没认出来时隔多久再看
MAX_TRIES = 3  # 同一个按钮最多点几次
STUCK_SECONDS = 10.0  # 这么久都认不出界面就停下
LEAVE_SECONDS = 6.0  # 点了「前往拜访」窗口还在这么久：没去成


class VisitSink(Protocol):
    def click(self, x: int, y: int) -> bool: ...

    def key_down(self, vk: int) -> bool: ...

    def key_up(self, vk: int) -> None: ...


class TextReader(Protocol):
    def lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]: ...


def find_code(text: str | None) -> str | None:
    """整段文字就是一个星空码时返回它；别的文字（一段话、网址）都不算。"""
    code = (text or "").strip().upper()
    return code if CODE.fullmatch(code) else None


class VisitPlanet:
    """每帧调用 on_frame；返回做了什么，没做事返回 None。done 为 True 时结束了，ok 表示点了「前往拜访」。"""

    def __init__(
        self,
        code: str,
        sink: VisitSink,
        set_clipboard: Callable[[str], bool],
        reader: TextReader | None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.code = code
        self.sink = sink
        self.set_clipboard = set_clipboard
        self.reader = reader
        self.clock = clock
        self.log = log
        self.done = False
        self.ok = False
        self._wait_until = 0.0
        self._progress_at = clock()
        self._alt = False
        self._pasted = False
        self._went_at: float | None = None
        self._tries: dict[str, int] = {}

    def _finish(self, ok: bool, message: str) -> None:
        self.done = True
        self.ok = ok
        self.sink.key_up(VK_ALT)
        self.log(message)

    def _click(self, point: tuple[int, int], what: str, wait: float) -> bool:
        if self._tries.get(what, 0) >= MAX_TRIES:
            self._finish(False, f"拜访：点了 {MAX_TRIES} 次{what}都没反应，停下了")
            return False
        if not self.sink.click(*point):
            return False  # 游戏不在前台，等切回来
        self._tries[what] = self._tries.get(what, 0) + 1
        self._progress_at = self.clock()
        self._wait_until = self._progress_at + wait
        self.log(f"拜访：点{what}")
        return True

    def on_frame(self, frame: np.ndarray) -> str | None:
        if self.done:
            return None
        if self.reader is None:
            self._finish(False, "拜访要用文字识别（OCR）找按钮，这个版本没有 OCR")
            return None
        now = self.clock()
        if now < self._wait_until:
            return None
        if self._alt:
            # 上一帧按下了 Alt，鼠标出来了：点图标，再松开
            self._alt = False
            clicked = self._click(vision.scaled_point(frame, PLANET_ICON), "左上角的星球图标", OPEN_WAIT)
            self.sink.key_up(VK_ALT)
            return "visit-icon" if clicked else None

        small = cv2.resize(frame, READ_SIZE, interpolation=cv2.INTER_AREA)
        s = frame.shape[1] / READ_SIZE[0]
        found: dict[str, tuple[int, int]] = {}
        for text, (x, y, w, h) in self.reader.lines(small):
            found.setdefault(re.sub(r"\W", "", text), (round((x + w / 2) * s), round((y + h / 2) * s)))
        self._wait_until = self.clock() + READ_WAIT
        tab, go = found.get("使用星空码"), found.get("前往拜访")

        if self._went_at is not None:
            if go is None:
                self._finish(True, f"拜访：出发了（{self.code}）")
            elif now - self._went_at > LEAVE_SECONDS:
                self._finish(False, "拜访：点了「前往拜访」没去成（星空码过期、对方满员或者不在线？），停下了")
            return None
        if tab is not None and go is not None:
            return self._use_code(frame, tab, go)
        if tab is not None:
            return "visit-tab" if self._click(tab, "「使用星空码」", OPEN_WAIT) else None
        if "星空码" in found:
            return "visit-code" if self._click(found["星空码"], "「星空码」", OPEN_WAIT) else None
        if vision.hud_phone_visible(frame):
            if self.sink.key_down(VK_ALT):
                self._alt = True
                self._wait_until = self.clock() + ALT_WAIT
            return None
        if now - self._progress_at > STUCK_SECONDS:
            self._finish(False, "拜访：不在大世界，也没看到星空码的界面，停下了")
        return None

    def _use_code(self, frame: np.ndarray, tab: tuple[int, int], go: tuple[int, int]) -> str | None:
        k = (go[1] - tab[1]) / (REF_GO[1] - REF_TAB[1])
        if k <= 0:
            return None

        def at(x: int, y: int) -> tuple[int, int]:
            return round(go[0] + (x - REF_GO[0]) * k), round(go[1] + (y - REF_GO[1]) * k)

        if self._pasted:
            (x0, y0), (x1, y1) = at(*REF_GO_FILL[:2]), at(*REF_GO_FILL[2:])
            fill = frame[y0:y1, x0:x1].astype(np.int16)
            if fill.size and float((np.abs(fill - np.array(ACTIVE_BGR)).max(axis=2) <= 14).mean()) >= 0.8:
                if not self._click(go, "「前往拜访」", OPEN_WAIT):
                    return None
                self._went_at = self.clock()
                return "visit-go"
        if not self.set_clipboard(self.code):
            return None  # 别的程序正占着剪贴板，下次再试
        if not self._click(at(*REF_PASTE), "粘贴", PASTE_WAIT):
            return None
        self._pasted = True
        return "visit-paste"
