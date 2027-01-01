"""砍树的输入 / 截图 / 吃东西这一层（betterpp.tree.host、stamina）：切走松键、等回来接着按、停了马上退。用假时钟，不真等。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp.tree import host
from betterpp.tree.host import ForegroundInput, NavigationError, Runtime, TaskStopped, relative_camera
from betterpp.tree.stamina import FoodVision, StaminaReady, StaminaService, StaminaStopped, ToolIdlePolicy

W, Z = 0x57, 0x5A
HUNGRY = cv2.imdecode(
    np.fromfile(next(Path(__file__).parents[1].glob("fixtures/**/world_hungry.*")), np.uint8), cv2.IMREAD_COLOR
)
FULL = np.zeros((720, 1280, 3), np.uint8)


class FakeIO:
    def __init__(self) -> None:
        self.now = 0.0
        self.away: tuple[float, float] | None = None  # 这段时间里切到了别的窗口
        self.frame: np.ndarray | None = FULL
        self.down: set[int] = set()
        self.left = False
        self.mouse_ok = True
        self.events: list[tuple] = []
        self.on_press: Callable[[int], None] = lambda _vk: None

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def ready(self) -> bool:
        return self.away is None or not self.away[0] <= self.now < self.away[1]

    def grab(self) -> np.ndarray | None:
        return self.frame

    def press_key(self, vk: int) -> bool:
        self.events.append(("press", vk))
        self.on_press(vk)
        return True

    def key_down(self, vk: int) -> bool:
        if not self.ready():
            return False
        self.down.add(vk)
        self.events.append(("down", vk, round(self.now, 2)))
        return True

    def key_up(self, vk: int) -> None:
        self.down.discard(vk)
        self.events.append(("up", vk, round(self.now, 2)))

    def move_relative(self, dx: int, dy: int) -> bool:
        self.events.append(("camera", dx, dy))
        return True

    def move_to(self, x: int, y: int) -> bool:
        self.events.append(("move", x, y))
        return True

    def left_down(self) -> bool:
        self.left = self.mouse_ok
        return self.mouse_ok

    def left_up(self) -> None:
        self.left = False

    def click(self, x: int, y: int) -> bool:
        self.events.append(("click", x, y))
        return True


def make(io: FakeIO, stop: Callable[[], bool] = lambda: False, reader=None) -> tuple[Runtime, list[str]]:
    logs: list[str] = []
    return Runtime(io, stop, logs.append, reader, sleep=io.sleep, clock=lambda: io.now), logs


def test_hold_survives_switching_away() -> None:
    """走到一半切走：W 马上松开，回来再按上，在后台的时间不算，按够说好的时间。"""
    io = FakeIO()
    io.away = (0.3, 2.0)
    runtime, logs = make(io)
    runtime._foreground_input().hold("forward", 1.0)
    kinds = [(e[0], e[1]) for e in io.events]
    assert kinds == [("down", W), ("up", W), ("down", W), ("up", W)] and not io.down
    downs, ups = [e[2] for e in io.events if e[0] == "down"], [e[2] for e in io.events if e[0] == "up"]
    walked = sum(u - d for d, u in zip(downs, ups, strict=True))
    assert walked == pytest.approx(1.0, abs=0.12)
    assert logs == ["游戏不在前台，先停在原地等", "游戏回到前台，接着来"]


def test_stop_releases_everything() -> None:
    io = FakeIO()
    runtime, _ = make(io, stop=lambda: io.now > 0.5)
    with pytest.raises(TaskStopped), runtime._foreground_input().pressed("forward"):
        runtime._foreground_input().click_mouse(0, 5.0)
    assert not io.down and not io.left and io.now < 1.0
    # 切走以后才按停止：也要退得出来，不能一直等游戏回到前台
    io = FakeIO()
    io.away = (0.0, 1e9)
    runtime, _ = make(io, stop=lambda: io.now > 3)
    with pytest.raises(TaskStopped):
        runtime.capture()


def test_mouse_that_cannot_press_gives_up() -> None:
    io = FakeIO()
    io.mouse_ok = False
    runtime, _ = make(io)
    with pytest.raises(NavigationError, match="左键按不下去"):
        runtime._foreground_input().click_mouse(0)
    assert io.now < host.MOUSE_RETRY_S + 1


def test_nested_press_keeps_outer_key() -> None:
    io = FakeIO()
    runtime, _ = make(io)
    adapter: ForegroundInput = runtime._foreground_input()
    with adapter.pressed("forward"):
        with adapter.pressed("forward"):
            pass
        assert io.down == {W}
    assert not io.down


def test_capture_scales_to_base_and_clicks_back() -> None:
    io = FakeIO()
    io.frame = np.zeros((1600, 2560, 4), np.uint8)  # 16:10
    runtime, _ = make(io)
    frame = runtime.capture()
    assert frame is not None and frame.shape == (720, 1280, 3)
    assert runtime.capture_vertical_scale == pytest.approx(0.9) and runtime.capture_horizontal_scale == 1.0
    runtime.click(640, 360)
    runtime.move(1280, 720)
    assert io.events == [("click", 1280, 800), ("move", 2560, 1600)]
    io.frame = None
    assert runtime.capture() is None


def test_camera_refuses_wild_moves() -> None:
    io = FakeIO()
    runtime, _ = make(io)
    assert relative_camera(runtime.controller, 500, -200)
    assert not relative_camera(runtime.controller, 9000, 0) and not relative_camera(runtime.controller, 0, 301)
    assert io.events == [("camera", 500, -200)]


class Words:
    def __init__(self, text: str) -> None:
        self.text = text

    def lines(self, _frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        return [(self.text, (5, 6, 70, 20))] if self.text else []


def test_ocr_offsets_and_missing_reader() -> None:
    io = FakeIO()
    runtime, _ = make(io, reader=Words("拾取"))
    hit = runtime.find_text("拾取", roi=(100, 200, 300, 100), frame=FULL)
    assert hit is not None and hit.box == (105, 206, 70, 20)
    assert make(io)[0].ocr(roi=(0, 0, 10, 10), frame=FULL) == []


@pytest.mark.parametrize(
    ("text", "clicks"), [("点击空白处继续", 3), ("点击空白处关闭 前往购买", 0), ("", 0), ("长按拾取", 0)]
)
def test_only_harmless_popups_are_dismissed(text: str, clicks: int) -> None:
    io = FakeIO()
    runtime, _ = make(io, reader=Words(text))
    dismissed, _frame = host.dismiss_blocking_popup(runtime, FULL)
    assert dismissed == bool(clicks) and sum(e[0] == "click" for e in io.events) == clicks


def policy(dialogue: bool = False) -> ToolIdlePolicy:
    return ToolIdlePolicy(is_idle=lambda _f: True, release_controls=lambda: None, dialogue=lambda _f: dialogue)


def test_eats_when_hungry_toast_shows() -> None:
    io = FakeIO()
    io.frame = HUNGRY
    io.on_press = lambda _vk: setattr(io, "frame", FULL)
    runtime, _ = make(io)
    service = StaminaService(runtime, FoodVision())
    assert service.ensure(FULL, policy=policy()) == StaminaReady(FULL)  # 提示不在：不吃
    assert not io.events
    result = service.ensure(HUNGRY, policy=policy())
    assert isinstance(result, StaminaReady) and result.eats_added == 1 and io.events == [("press", Z)]


def test_stops_when_food_runs_out_or_cannot_eat() -> None:
    io = FakeIO()
    io.frame = HUNGRY
    runtime, logs = make(io)
    assert isinstance(StaminaService(runtime, FoodVision()).ensure(HUNGRY, policy=policy()), StaminaStopped)
    assert io.events == [("press", Z)] * 2 and "快捷栏里可能没食物了" in logs[-1]
    io.events.clear()
    off = StaminaService(runtime, FoodVision(), auto_eat=False)
    assert isinstance(off.ensure(HUNGRY, policy=policy()), StaminaStopped)
    food = FoodVision()
    assert isinstance(StaminaService(runtime, food).ensure(HUNGRY, policy=policy(dialogue=True)), StaminaStopped)
    assert food.metrics.blocked and not io.events  # 开着对话框：Z 会按到对话上，不按
