# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.3.0-beta.6（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/jump_vision.py（认黄色跳跃按钮）、agent/action/assist/kinds/jump.py（一个提示只按一次）。
# 改动：截图不压成 1280x720，只把右下角那一块按宽度缩放后再认；非 16:9 的窗口按贴着底边算。
"""自动跳跃：跑图遇到台阶、木栏、草丛，画面右边会弹出黄色圆形的跳跃按钮，看到它就按一下空格翻过去。

一个提示只按一次：要连着 GONE_FRAMES 帧看不到才算消失，再出来才算新的一个（一直按的话，正在打字时会往聊天框里打空格）。
两次之间至少隔 COOLDOWN 秒。对话框开着时不按，空格会把对话推下去。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from betterpp import vision
from betterpp.config import AutoJumpConfig

VK_SPACE = 0x20
COOLDOWN = 0.55
GONE_FRAMES = 2

# 1280x720 下按钮周围的一块（x, y, 宽, 高）：四周留了空，碰到边的黄色是场景不是按钮
PROMPT_ROI = (1140, 390, 140, 170)
YELLOW_LOW = np.array([18, 130, 170], dtype=np.uint8)
YELLOW_HIGH = np.array([32, 255, 255], dtype=np.uint8)
# 太阳照着的草地（H 30~32）会和按钮连成一片：再用窄一点的黄色认一遍
WARM_YELLOW_HIGH = np.array([29, 255, 255], dtype=np.uint8)
# 小圆点（直径 72 以内）看形状就够；大按钮（约 83x77）还要中间有浅色图标
SMALL_MAX_SPAN = 72
SMALL_MAX_AREA = 3300
LARGE_MAX_SPAN = 104
LARGE_MAX_AREA = 7800


def find_jump_prompt(frame: np.ndarray) -> tuple[int, int] | None:
    """右边的黄色跳跃按钮，返回它的中心（画面坐标），没有返回 None。frame 是 BGR。"""
    h, w = frame.shape[:2]
    s = w / 1280
    x, y, rw, rh = PROMPT_ROI
    left, top = round(x * s), h - round((720 - y) * s)
    roi = frame[max(0, top) : top + round(rh * s), left : left + round(rw * s)]
    if top < 0 or roi.size == 0:
        return None
    small = cv2.resize(roi, (rw, rh), interpolation=cv2.INTER_AREA if s >= 1 else cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH)
    count = cv2.countNonZero(yellow)
    if not count:
        return None
    box = _button_box(hsv, yellow, allow_small=True)
    if box is None:
        warm = cv2.inRange(hsv, YELLOW_LOW, WARM_YELLOW_HIGH)
        if 0 < cv2.countNonZero(warm) < count:
            box = _button_box(hsv, warm, allow_small=False)
    if box is None:
        return None
    bx, by, bw, bh = box
    return round(left + (bx + bw / 2) * s), round(top + (by + bh / 2) * s)


def _button_box(hsv: np.ndarray, yellow: np.ndarray, *, allow_small: bool) -> tuple[int, int, int, int] | None:
    """黄色的几块里哪一块是按钮：不碰边、位置对、大小对、够圆。"""
    rh, rw = yellow.shape
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 900 <= area <= LARGE_MAX_AREA:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x < 6 or y < 6 or x + w > rw - 6 or y + h > rh - 6:
            continue
        if not 0.20 * rw <= x + w / 2 <= 0.80 * rw or not 0.30 * rh <= y + h / 2 <= 0.85 * rh:
            continue
        aspect = min(w, h) / max(w, h)
        if min(w, h) < 34 or max(w, h) > LARGE_MAX_SPAN or aspect < 0.72:
            continue
        circularity = 4 * math.pi * area / cv2.arcLength(contour, True) ** 2
        fill = area / (w * h)
        if not 0.62 <= fill <= 0.86:
            continue
        if area <= SMALL_MAX_AREA and max(w, h) <= SMALL_MAX_SPAN:
            # 圆占外接圆的 95% 以上；方块、菱形、一丛花都不到 70%
            _, radius = cv2.minEnclosingCircle(contour)
            if allow_small and circularity >= 0.70 and area >= 0.85 * math.pi * radius**2:
                return x, y, w, h
            continue
        solidity = area / cv2.contourArea(cv2.convexHull(contour))
        if aspect >= 0.80 and circularity >= 0.68 and solidity >= 0.85 and _has_icon(hsv, contour):
            return x, y, w, h
    return None


def _has_icon(hsv: np.ndarray, contour: np.ndarray) -> bool:
    """按钮正中间有没有浅色的图标（边上的反光、下面空格键的白边不算）。"""
    x, y, w, h = cv2.boundingRect(contour)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, (1,), thickness=-1)
    rows, cols = np.ogrid[: hsv.shape[0], : hsv.shape[1]]
    core = mask.astype(bool) & (
        ((cols + 0.5 - (x + w / 2)) / (0.31 * w)) ** 2 + ((rows + 0.5 - (y + h / 2)) / (0.31 * h)) ** 2 <= 1
    )
    total = int(core.sum())
    light = core & (hsv[:, :, 1] <= 70) & (hsv[:, :, 2] >= 190)
    if total <= 0 or not 0.12 <= int(light.sum()) / total <= 0.50:
        return False
    ys, xs = np.nonzero(light)
    left, right = (xs.min() - x) / w, (xs.max() + 1 - x) / w
    top, bottom = (ys.min() - y) / h, (ys.max() + 1 - y) / h
    if not 0.18 <= right - left <= 0.62 or not 0.20 <= bottom - top <= 0.62:
        return False
    return bool(0.35 <= (left + right) / 2 <= 0.65 and 0.35 <= (top + bottom) / 2 <= 0.70)


class JumpSink(Protocol):
    def press_key(self, vk: int) -> bool: ...


class AutoJump:
    """每帧调用 on_frame；按了空格返回 "jump"，没做事返回 None。"""

    def __init__(
        self,
        config: AutoJumpConfig,
        sink: JumpSink,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.sink = sink
        self.clock = clock
        self.log = log
        self.reset()

    def reset(self) -> None:
        self._handled = False  # 这个提示已经按过空格了
        self._missing = 0  # 按过以后连着几帧看不到提示
        self._last_press = float("-inf")

    def on_frame(self, frame: np.ndarray) -> str | None:
        point = find_jump_prompt(frame)
        if point is None:
            self._missing += 1
            if self._missing >= GONE_FRAMES:
                self._handled = False
            return None
        self._missing = 0
        now = self.clock()
        if self._handled or now - self._last_press < COOLDOWN or vision.analyze(frame).in_dialogue:
            return None
        if not self.sink.press_key(VK_SPACE):
            return None  # 游戏不在前台之类：下一帧再试
        self._handled = True
        self._last_press = now
        self.log(f"自动跳跃：看到跳跃提示（{point[0]},{point[1]}），按空格")
        return "jump"
