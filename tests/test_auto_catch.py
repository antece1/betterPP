"""跳过新捕获提示：识别没有名字牌的气泡，字出来以后按推进键。"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision
from betterpp.auto_catch import AutoCatch
from betterpp.auto_dialogue import VK_F, VK_SPACE
from betterpp.config import ADVANCE_CLICK, ADVANCE_F, ADVANCE_SPACE, AutoCatchConfig

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


BUBBLE = load("catch_bubble")
EMPTY = load("catch_popup")  # 气泡刚弹出，还没有字
CLOSING = load("catch_bubble_closing")
WORLD = load("world_after_pick")


# ------------------------------------------------------------ 识别


@pytest.mark.parametrize("name", ["catch_bubble", "catch_bubble_fishing", "monologue_bubble"])
def test_nameless_bubble_with_text(name: str) -> None:
    frame = load(name)
    for f in (frame, cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_CUBIC)):
        bubble = vision.find_nameless_bubble(f)
        assert bubble is not None and bubble.has_text
        assert not vision.analyze(f).in_dialogue  # 不会被当成普通对话


def test_empty_bubble_has_no_text() -> None:
    bubble = vision.find_nameless_bubble(EMPTY)
    assert bubble is not None and not bubble.has_text


@pytest.mark.parametrize(
    "name",
    [
        "catch_bubble_closing",  # 气泡正在收起，大世界界面已经出来了：再按空格会跳一下 / 按 F 会搭话
        "dialogue_plain",  # 有名字牌的是普通对话，归自动对话管
        "dialogue_two_options",
        "dialogue_closing_with_hud",
        "world_after_pick",
        "world_beach",
        "black_screen",
        "chapter_banner",
        "title_start_game",
    ],
)
def test_not_a_nameless_bubble(name: str) -> None:
    assert vision.find_nameless_bubble(load(name)) is None


# ------------------------------------------------------------ 流程


class FakeSink:
    def __init__(self) -> None:
        self.keys: list[int] = []
        self.clicks: list[tuple[int, int]] = []
        self.allow = True

    def press_key(self, vk: int) -> bool:
        if self.allow:
            self.keys.append(vk)
        return self.allow

    def click(self, x: int, y: int) -> bool:
        if self.allow:
            self.clicks.append((x, y))
        return self.allow


class Clock:
    def __init__(self) -> None:
        self.t = 50.0

    def __call__(self) -> float:
        return self.t


def make(mode: str = ADVANCE_SPACE) -> tuple[AutoCatch, FakeSink, Clock, list[str]]:
    sink, clock, logs = FakeSink(), Clock(), []
    return AutoCatch(AutoCatchConfig(), sink, lambda: mode, clock=clock, log=logs.append), sink, clock, logs


def test_waits_for_text_then_presses_space() -> None:
    auto, sink, clock, logs = make()
    for _ in range(3):
        clock.t += 0.05
        assert auto.on_frame(EMPTY) is None  # 空气泡不按
    assert auto.on_frame(BUBBLE) is None  # 字刚出来，再看一帧
    clock.t += 0.05
    assert auto.on_frame(BUBBLE) == "skip-bubble"
    assert sink.keys == [VK_SPACE] and logs == ["跳过新捕获提示"]


def test_presses_again_if_bubble_stays() -> None:
    auto, sink, clock, logs = make()
    auto.on_frame(BUBBLE)
    auto.on_frame(BUBBLE)
    clock.t += 0.45
    assert auto.on_frame(BUBBLE) is None
    clock.t += 0.1
    assert auto.on_frame(BUBBLE) == "skip-bubble"
    assert len(sink.keys) == 2 and len(logs) == 1  # 同一个气泡只记一次日志


def test_closing_bubble_and_world_do_nothing() -> None:
    auto, sink, clock, _ = make()
    for frame in (CLOSING, CLOSING, WORLD, WORLD):
        clock.t += 1
        assert auto.on_frame(frame) is None
    assert sink.keys == []


@pytest.mark.parametrize(("mode", "key"), [(ADVANCE_F, VK_F), (ADVANCE_SPACE, VK_SPACE)])
def test_uses_dialogue_advance_key(mode: str, key: int) -> None:
    auto, sink, _, _ = make(mode)
    auto.on_frame(BUBBLE)
    auto.on_frame(BUBBLE)
    assert sink.keys == [key]


def test_click_mode_clicks_bubble_center() -> None:
    auto, sink, _, _ = make(ADVANCE_CLICK)
    auto.on_frame(BUBBLE)
    auto.on_frame(BUBBLE)
    assert sink.clicks == [vision.scaled_point(BUBBLE, vision.BOX_CENTER)]


def test_not_sent_is_retried_next_frame() -> None:
    auto, sink, _, _ = make()
    sink.allow = False
    auto.on_frame(BUBBLE)
    assert auto.on_frame(BUBBLE) is None
    sink.allow = True
    assert auto.on_frame(BUBBLE) == "skip-bubble"
