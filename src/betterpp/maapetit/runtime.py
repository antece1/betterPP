# SPDX-License-Identifier: AGPL-3.0-only
# 接口的名字和参数照 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）的 agent/daily/runtime.py、
# agent/fishing_shared.py（_fishing_policy）（原作者 architect9331 及贡献者，AGPL-3.0-only）。
"""钓鱼时给照搬的 MaaPetit 代码用的运行环境：截图、按键走 FishCtx（切出游戏会自己等、松键），认字走文字识别。"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from betterpp.daily import TextReader
from betterpp.fish_aim import VK_SPACE, VK_Z, FishCtx
from betterpp.maapetit.nav_input import Controller, ForegroundInput, wall_time
from betterpp.maapetit.shims import FULL_ROI, Frame, OCRHit, task_time
from betterpp.maapetit.stamina.models import ToolIdlePolicy
from betterpp.visit import VK_ALT

_detail = logging.getLogger(__name__).info
VK_ESCAPE = 0x1B
NAMED_KEYS = {"food": VK_Z, "menu": VK_ESCAPE, "skip": VK_SPACE}


class FishRuntime:
    """坐标都是 1280x720。没有文字识别时 ocr 返回空（弹窗、渔获名字就认不出来）。"""

    capture_horizontal_scale = 1.0

    def __init__(self, ctx: FishCtx, reader: TextReader | None) -> None:
        self.ctx = ctx
        self.reader = reader
        self.controller = Controller(ctx)
        task_time.clock = ctx.clock
        wall_time.clock = ctx.clock
        wall_time.wait = ctx.wait

    @property
    def stopped(self) -> bool:
        return bool(self.ctx.should_stop())

    @property
    def capture_vertical_scale(self) -> float:
        return float(self.ctx.vscale)

    def capture(self) -> Frame:
        return self.ctx.capture()

    def sleep(self, seconds: float) -> None:
        self.ctx.wait(seconds)

    def log(self, text: str, *, detail: bool = False) -> None:
        (_detail if detail else self.ctx.log)(text)

    def diagnostic(
        self, category: str, reason: str, image: Frame | None = None, details: dict[str, Any] | None = None
    ) -> None:
        del image
        _detail("%s：%s %s", category, reason, details or "")

    # ------------------------------------------------------------ 认字

    def ocr(self, roi: Sequence[int] = FULL_ROI, frame: Frame | None = None) -> list[OCRHit]:
        if frame is None:
            frame = self.capture()
        if self.reader is None:
            return []
        x, y, w, h = roi
        x0, y0 = max(0, x), max(0, y)
        crop = frame[y0 : y + h, x0 : x + w]
        if crop.size == 0:
            return []
        lines = ((text.strip(), box) for text, box in self.reader.lines(crop))
        hits = [OCRHit(text, (x0 + bx, y0 + by, bw, bh)) for text, (bx, by, bw, bh) in lines if text]
        return sorted(hits, key=lambda hit: (hit.box[1], hit.box[0]))

    def find_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        frame: Frame | None = None,
        exact: bool = False,
        ignore_case: bool = False,
    ) -> OCRHit | None:
        hits = self.ocr(roi, frame)
        for pattern in [patterns] if isinstance(patterns, str) else patterns:
            want = pattern.casefold() if ignore_case else pattern
            for hit in hits:
                text = hit.text.casefold() if ignore_case else hit.text
                if text == want if exact else want in text:
                    return hit
        return None

    def wait_for_text(
        self, patterns: str | Iterable[str], *, roi: Sequence[int] = FULL_ROI, timeout: float = 5.0
    ) -> OCRHit | None:
        names = [patterns] if isinstance(patterns, str) else list(patterns)
        deadline = self.ctx.clock() + max(0.1, timeout)
        while True:
            hit = self.find_text(names, roi=roi)
            if hit is not None or self.ctx.clock() >= deadline:
                return hit
            self.sleep(0.45)

    # ------------------------------------------------------------ 点击、按键

    def _native(self, x: float, y: float) -> tuple[int, int]:
        if self.ctx.native is None:
            self.capture()
        assert self.ctx.native is not None
        h, w = self.ctx.native.shape[:2]
        return round(x * w / 1280), round(y * h / 720)

    def _after(self, ok: bool, post_delay: float) -> bool:
        if ok and post_delay > 0:
            self.sleep(post_delay)
        return ok

    def click(self, x: float, y: float, *, post_delay: float = 0.45, hold_alt: bool = False) -> bool:
        self.ctx.check()
        point = self._native(x, y)
        if not hold_alt:
            return self._after(bool(self.ctx.io.click(*point)), post_delay)
        try:
            self.ctx.key_down(VK_ALT)  # 大世界里按住 Alt 才有鼠标
            self.sleep(0.4)
            return self._after(bool(self.ctx.io.click(*point)), post_delay)
        finally:
            self.ctx.key_up(VK_ALT)

    def click_box(self, box: tuple[int, int, int, int], *, post_delay: float = 0.45) -> bool:
        x, y, w, h = box
        return self.click(x + w // 2, y + h // 2, post_delay=post_delay)

    def click_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        post_delay: float = 0.65,
        frame: Frame | None = None,
    ) -> OCRHit | None:
        hit = self.find_text(patterns, roi=roi, frame=frame)
        return hit if hit is not None and self.click(*hit.center, post_delay=post_delay) else None

    def press_key(self, target: int | str, *, post_delay: float = 0.4) -> bool:
        self.ctx.check()
        vk = NAMED_KEYS[target] if isinstance(target, str) else target
        return self._after(bool(self.ctx.io.press_key(vk)), post_delay)

    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int, post_delay: float, end_hold_ms: int = 0
    ) -> bool:
        del end_hold_ms
        self.ctx.check()
        drag: Callable[..., bool] | None = getattr(self.ctx.io, "drag", None)
        if drag is None:
            return False
        return self._after(bool(drag(*self._native(x1, y1), *self._native(x2, y2), duration_ms / 1000.0)), post_delay)

    def _foreground_guard(self, *, require_foreground: bool = True) -> None:
        del require_foreground
        self.ctx.check()

    def _foreground_input(self) -> ForegroundInput:
        return ForegroundInput(self.ctx)

    def _use_background_input(self) -> bool:
        return False


def fishing_policy(ctx: FishCtx, label: str, release: Callable[[], None]) -> ToolIdlePolicy:
    """吃东西前要等到的状态：鱼竿空闲、线不在水里、没有对话气泡。"""
    return ToolIdlePolicy(
        is_idle=ctx.is_idle_hud,
        active=ctx.is_cast_line_active,
        dialogue=ctx.catch_bubble,
        release_controls=release,
        label=label,
    )


__all__ = ["FishRuntime", "fishing_policy"]
