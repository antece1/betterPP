# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# daily/runtime.py，里面的实现是 BetterPP 自己的。
"""搬来的做菜、摆花代码和游戏窗口之间的一层：截图、键鼠、文字识别、等待、日志。

画面都先变成 1280x720 再给识别用，点的时候再换算回窗口里真正的像素（game_view.GameViewport）。

游戏切到后台：按着的键和鼠标全松开，等它回来；回来以后 generation 加一，之前截的图就都作废，要重新看再点。
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from math import hypot
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from betterpp.petit.diagnostics import save_image
from betterpp.petit.game_view import REFERENCE_VIEWPORT, GameViewport, parse_game_frame, scales_of
from betterpp.petit.img_types import Frame, OCRHit
from betterpp.petit.navigation.models import NavigationError
from betterpp.petit.runtime_paths import data_directory
from betterpp.petit.shared.world_hud import shows_world
from betterpp.petit.task_control import Session, TaskStopped
from betterpp.tree.host import Binding, ForegroundInput, TreeIO

FULL_ROI = (0, 0, 1280, 720)
WHEEL_DELTA = 120
NO_FRAME_TRIES = 20  # 在前台却拿不到画面，最多再试这么多次
MAX_DIAGNOSTICS = 40  # 认不出画面时存的截图最多留这么多份，再多就删最早的
LEFT, RIGHT = 0, 1

KEYS = {
    "forward": ord("W"),
    "left": ord("A"),
    "backward": ord("S"),
    "right": ord("D"),
    "construction": ord("K"),  # 星球建设
    "stow_tool": ord("R"),  # 收起工具；拖着花的时候是收回这株
}


class PetitIO(TreeIO, Protocol):
    """比砍树多要的几样：右键、滚轮、鼠标现在在哪。坐标是窗口里的真实像素。"""

    def right_down(self) -> bool: ...

    def right_up(self) -> None: ...

    def wheel(self, delta: int) -> bool: ...

    def cursor(self) -> tuple[int, int] | None: ...


class TextLines(Protocol):
    def scored_lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int], float]]: ...


class _Keys:
    def get(self, name: str) -> Binding:
        return Binding("key", KEYS[name])


class _Input(ForegroundInput):
    """按住 / 松开和等游戏回到前台，和砍树共用；多了右键，还记下在后台等了多久。"""

    def __init__(self, io: PetitIO, stopped: Callable[[], bool], log: Callable[[str], None], session: Session) -> None:
        super().__init__(io, stopped, log, time.sleep, time.monotonic)
        self.io: PetitIO = io
        self.bindings = _Keys()  # type: ignore[assignment]
        self.session = session

    def check(self) -> None:
        before, began = self.generation, self._clock()
        super().check()
        if self.generation != before:
            self.session.generation += 1
            self.session.paused += self._clock() - began

    def mouse_down(self, button: int) -> bool:
        if not (self.io.right_down() if button == RIGHT else self.io.left_down()):
            return False
        self.buttons.add(button)
        return True

    def release_mouse(self, button: int) -> None:
        if button in self.buttons:
            self.buttons.discard(button)
            if button == RIGHT:
                self.io.right_up()
            else:
                self.io.left_up()


class _Controller:
    def __init__(self, runtime: Runtime) -> None:
        self._rt = runtime
        self.cached_image: np.ndarray | None = None

    @property
    def resolution(self) -> tuple[int, int]:
        """游戏窗口的大小。"""
        return self._rt.viewport.frame_size


class _UI:
    def __init__(self, runtime: Runtime) -> None:
        self._rt = runtime

    def is_main_hud(self, frame: Frame) -> bool:
        """在大世界里、什么都没打开：右上角那排按钮的名字认得出来。"""
        from betterpp.petit.layers.l1.runtime_adapter import RuntimeOps

        return shows_world(frame, scales_of(self._rt), RuntimeOps(self._rt).read)


class Runtime:
    allow_background = False  # 只在前台操作

    def __init__(
        self,
        io: PetitIO,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        reader: TextLines | None,
        *,
        session: Session | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        self.io = io
        self.reader = reader
        self.session = session or Session()
        self.frame_viewport: GameViewport | None = None
        self.inputs = 0  # 发过多少次操作：发过以后，之前的截图就不能再拿来瞄准
        self.controller = _Controller(self)
        self.ui = _UI(self)
        self.last_message = ""
        self._should_stop = should_stop
        self._log = log
        self._on_progress = on_progress
        self._input = _Input(io, should_stop, log, self.session)

    # ---------------------------------------------------------------- 停止、等待、日志

    @property
    def stopped(self) -> bool:
        return bool(self._should_stop())

    def release(self) -> None:
        """松开所有按着的键和鼠标。"""
        self._input.release()

    def sleep(self, seconds: float) -> None:
        """等一会儿；按了停止马上返回，由调用的地方看 stopped。"""
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0 and not self.stopped:
            time.sleep(min(0.05, left))

    def log(self, text: str, **_: Any) -> None:
        self.last_message = text
        self._log(text)

    def show_progress(self, text: str) -> None:
        if self._on_progress is not None:
            self._on_progress(text)

    # ---------------------------------------------------------------- 画面

    def capture(self) -> Frame:
        """一帧 1280x720 的画面。游戏在后台就一直等；比例不认识的窗口抛 GameFrameSizeError。"""
        for _ in range(NO_FRAME_TRIES):
            self._input.check()
            raw = self.io.grab()
            if raw is not None and raw.ndim == 3 and raw.size > 0:
                viewport, valid = parse_game_frame(np.ascontiguousarray(raw[:, :, :3]))
                self.frame_viewport = viewport
                self.session.capture_size = viewport.frame_size
                self.controller.cached_image = valid
                return viewport.normalize(valid)
            time.sleep(0.05)
        raise NavigationError("拿不到游戏画面。")

    @property
    def viewport(self) -> GameViewport:
        return self.frame_viewport or REFERENCE_VIEWPORT

    @property
    def capture_vertical_scale(self) -> float:
        return self.viewport.vertical_scale

    @property
    def capture_horizontal_scale(self) -> float:
        return self.viewport.horizontal_scale

    def ocr(
        self, *, roi: Sequence[int] = FULL_ROI, frame: Frame | None = None, anchor: str = "auto", **_: Any
    ) -> list[OCRHit]:
        """认 roi（x, y, 宽, 高）里的字。带鱼屏的画面压窄了，先拉回原来的宽度再认。"""
        source = self.capture() if frame is None else frame
        if self.reader is None or source is None or source.size == 0:
            return []
        x, y, w, h = (int(v) for v in roi)
        if anchor == "panel":
            x, y, w, h = self.viewport.panel_roi((x, y, w, h))
        elif anchor == "hud":
            x, y, w, h = self.viewport.hud_roi((x, y, w, h))
        elif anchor == "auto":
            x, y, w, h = self.viewport.anchor_roi((x, y, w, h))
        x0, y0 = max(0, x), max(0, y)
        crop = source[y0 : max(y0, y + h), x0 : max(x0, x + w)]
        if crop.size == 0:
            return []
        squeeze = 1.0 if anchor == "natural" else self.capture_horizontal_scale
        if squeeze < 0.999:
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] / squeeze)), crop.shape[0]))
        else:
            squeeze = 1.0
        return [
            OCRHit(text.strip(), (round(x0 + bx * squeeze), y0 + by, max(1, round(bw * squeeze)), bh), score)
            for text, (bx, by, bw, bh), score in self.reader.scored_lines(crop)
            if text.strip() and bw > 0 and bh > 0
        ]

    # ---------------------------------------------------------------- 鼠标

    def _native(self, x: float, y: float) -> tuple[int, int]:
        return self.viewport.to_capture(round(x), round(y))

    def cursor_position(self) -> tuple[int, int] | None:
        """鼠标在画面上的位置；不在游戏窗口里是 None。"""
        point = self.io.cursor() if self.io.ready() else None
        return None if point is None else self.viewport.to_reference(*point)

    def move(self, x: int, y: int) -> bool:
        self._input.check()
        self.inputs += 1
        return self.io.move_to(*self._native(x, y))

    def _press_at(self, x: int, y: int, *, settle: float, hold: float) -> bool:
        """移过去、按下、松开。鼠标留在原地：挪回去会在列表上扫出别的悬停效果。"""
        self._input.check()
        self.inputs += 1
        if not self.io.move_to(*self._native(x, y)):
            return False
        time.sleep(settle)
        if self.stopped or not self._input.mouse_down(LEFT):
            return False
        try:
            time.sleep(hold)
        finally:
            self._input.release_mouse(LEFT)
        return True

    def click(self, x: int, y: int, *, post_delay: float = 0.45, **_: Any) -> bool:
        done = self._press_at(x, y, settle=0.03, hold=0.05)
        if done and post_delay > 0:
            self.sleep(post_delay)
        return done

    def slow_input(self, x: int, y: int, *, wheel: int = 0) -> bool:
        """第二种点法 / 滚法：鼠标先停稳再按，按久一点。"""
        if not wheel:
            done = self._press_at(x, y, settle=0.18, hold=0.12)
            self.sleep(0.45)
            return done
        self._input.check()
        self.inputs += 1
        if not self.io.move_to(*self._native(x, y)):
            return False
        time.sleep(0.08)
        done = not self.stopped and self.io.wheel(wheel)
        self.sleep(0.25)
        return done

    def scroll(
        self, x: int, y: int, *, dy: int = -WHEEL_DELTA, steps: int = 1, step_interval: float = 0.025,
        post_delay: float = 0.25, **_: Any,
    ) -> bool:
        self._input.check()
        self.inputs += 1
        if not self.io.move_to(*self._native(x, y)):
            return False
        time.sleep(0.05)
        for _step in range(max(1, steps)):
            if self.stopped or not self.io.wheel(dy):
                return False
            time.sleep(step_interval)
        self.sleep(post_delay)
        return True

    def scroll_in_place(self, x: int, y: int, *, dy: int, steps: int) -> bool:
        """在地图上滚：每滚一格都看鼠标还在不在原处（玩家自己在动鼠标就不滚了）。"""
        if not self.move(x, y):
            return False
        self.sleep(0.1)
        for _ in range(steps):
            at = self.cursor_position()
            if self.stopped or at is None or max(abs(at[0] - x), abs(at[1] - y)) > 5 or not self.io.wheel(dy):
                return False
            self.sleep(0.075)
        return True

    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 160, end_hold_ms: int = 300,
        post_delay: float = 0.35, contact: int = LEFT,
    ) -> bool:
        """按住左键（contact=1 是右键）拖过去。end_hold_ms：到了停一下再松，列表不会顺着惯性滑走。"""
        self._input.check()
        self.inputs += 1
        generation = self.session.generation
        if not self.io.move_to(*self._native(x1, y1)):
            return False
        time.sleep(0.03)
        if self.stopped or not self._input.mouse_down(contact):
            return False
        try:
            time.sleep(0.03)
            span = max(0.08, min(1.5, duration_ms / 1000))
            distance = hypot(x2 - x1, y2 - y1)
            # 先挪一小步过了「开始拖」的门槛，后面的距离才都算数
            start = min(14.0, distance * 0.1) / distance if distance >= 40 else 0.0
            steps = max(4, round(span / 0.012))
            for i in range(steps + 1):
                if self.stopped or not self.io.ready():
                    return False
                k = start + (1 - start) * i / steps
                if not self.io.move_to(*self._native(x1 + (x2 - x1) * k, y1 + (y2 - y1) * k)):
                    return False
                time.sleep(span / steps)
            time.sleep(end_hold_ms / 1000)
        finally:
            self._input.release_mouse(contact)
        if self.session.generation != generation:
            return False
        self.sleep(post_delay)
        return True

    def drag_with_preview(
        self, start: tuple[int, int], preview: Callable[[], bool], *, cancel_key: str,
        confirm_cancel: Callable[[], None] | None = None,
    ) -> bool:
        """按住左键拿起一株花，看清楚再决定：preview 返回 True 才松手放下，别的情况都先按 cancel_key 收回。"""
        if not self.move(*start):
            raise NavigationError("无法定位拖动起点。")
        self.sleep(0.06)
        at = self.cursor_position()
        if at is None or max(abs(at[0] - start[0]), abs(at[1] - start[1])) > 5:
            raise NavigationError("鼠标未到达拖动起点。")
        commit = False
        if self.stopped or not self._input.mouse_down(LEFT):
            raise NavigationError("左键按不下去，请检查游戏窗口。")
        try:
            self.sleep(0.05)
            commit = preview() is True and not self.stopped
        finally:
            try:
                if not commit:
                    self._recall(KEYS[cancel_key], confirm_cancel)
            finally:
                self._input.release_mouse(LEFT)
                self.inputs += 1
        self.sleep(0.55)
        return commit

    def _recall(self, key: int, confirm: Callable[[], None] | None) -> None:
        """收回手上的花。停止以后也要收：直接松手就种下去了。io.press_cancel 停止后也能发（游戏要在前台）。"""
        press = getattr(self.io, "press_cancel", self.io.press_key)
        cancelled = press(key)
        if self.stopped:
            time.sleep(0.25)
            return
        self.sleep(0.25)
        if confirm is not None:
            confirm()
        elif not cancelled:
            raise NavigationError("无法取消拖动预览，请检查游戏。")

    # ---------------------------------------------------------------- 按键

    def press_key(self, target: str | int, *, post_delay: float = 0.4, **_: Any) -> bool:
        self._input.check()
        self.inputs += 1
        done = self.io.press_key(target if isinstance(target, int) else KEYS[target])
        if done and post_delay > 0:
            self.sleep(post_delay)
        return done

    def hold_key(self, target: str, seconds: float) -> bool:
        self.inputs += 1
        self._input.hold(target, seconds)
        return True

    # ---------------------------------------------------------------- 认不出画面时留个底

    def diagnostic(self, category: str, reason: str, image: Frame | None = None, details: Any = None) -> Path | None:
        """存一张遮住 UID 的截图和说明，放在 user/petit/debug 里。存不了就算了，不影响任务。"""
        if image is None:
            return None
        folder = data_directory() / "debug"
        path = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{category}.jpg"
        try:
            save_image(path, image)
            note = {"reason": reason, "details": details}
            path.with_suffix(".json").write_text(json.dumps(note, ensure_ascii=False, default=str, indent=2), "utf-8")
            for old in sorted(folder.glob("*.jpg"))[:-MAX_DIAGNOSTICS]:
                old.unlink(missing_ok=True)
                old.with_suffix(".json").unlink(missing_ok=True)
        except (OSError, ValueError, cv2.error):
            return None
        return path


def capture_original_frame(controller: _Controller | None, reference: Frame) -> Frame | None:
    """没缩小过的游戏画面（存给玩家看的截图用）。"""
    image = getattr(controller, "cached_image", None)
    return None if image is None or image.shape == reference.shape else image


__all__ = ["KEYS", "PetitIO", "Runtime", "TaskStopped", "TextLines", "capture_original_frame"]
