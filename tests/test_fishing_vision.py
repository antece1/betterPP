"""自动钓鱼的画面识别。

现有截图里没有钓鱼中的画面：咬钩图标、红线用合成画面测（把咬钩图标贴到水面上、在水面上画一条细红线），
Tab 标记用现有的大世界截图测，再拿全部截图确认不会误认出咬钩和红线。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import fishing_vision as fv

FIXTURES = Path(__file__).parent / "fixtures"
ALL = sorted(FIXTURES.glob("*.webp"))
WATER_BGR = (150, 120, 40)  # 偏蓝绿的水面


def load(name: str) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(FIXTURES / f"{name}.webp"), dtype=np.uint8), cv2.IMREAD_COLOR)


def water(noise: int = 6, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.empty((720, 1280, 3), dtype=np.int16)
    frame[:] = WATER_BGR
    frame += rng.integers(-noise, noise + 1, size=frame.shape, dtype=np.int16)
    return np.clip(frame, 0, 255).astype(np.uint8)


def paste_bite(frame: np.ndarray, x: int, y: int, scale: float = 1.0) -> tuple[int, int]:
    """把咬钩图标（带透明通道）贴到 (x, y)，返回贴上去的宽高。"""
    icon = cv2.imdecode(np.fromfile(str(fv.ASSETS / "bite_icon.png"), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if scale != 1.0:
        icon = cv2.resize(icon, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    h, w = icon.shape[:2]
    alpha = icon[:, :, 3:4].astype(np.float32) / 255
    roi = frame[y : y + h, x : x + w].astype(np.float32)
    frame[y : y + h, x : x + w] = (icon[:, :, :3] * alpha + roi * (1 - alpha)).astype(np.uint8)
    return w, h


@pytest.fixture(scope="module")
def eyes() -> fv.FishingVision:
    v = fv.FishingVision()
    assert v.ready
    return v


def test_to_base() -> None:
    assert fv.to_base(np.zeros((1440, 2560, 3), np.uint8)).shape == (720, 1280, 3)
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert fv.to_base(frame) is frame


@pytest.mark.parametrize(
    "name",
    [
        "world_after_pick",
        "world_bug_marker",
        "world_hungry",
        "world_prompt_npc",
        "world_prompt_pick_grass",
        "world_prompt_pick_sand",
        "world_prompt_pick_1080p",
        "tool_wheel_net",
    ],
)
def test_tab_badge_in_world(eyes: fv.FishingVision, name: str) -> None:
    frame = fv.to_base(load(name))
    assert eyes.is_tool_visible(frame)
    assert not eyes.is_rod_active(frame)  # Tab 标记在 = 空闲，线不在水里


@pytest.mark.parametrize(
    "name",
    ["dialogue_plain", "dialogue_two_options", "phone_menu", "cook_recipe_tea", "catch_bubble", "title_start_game"],
)
def test_no_tab_badge_in_menus(eyes: fv.FishingVision, name: str) -> None:
    assert not eyes.is_tool_visible(fv.to_base(load(name)))


@pytest.mark.parametrize("path", ALL, ids=[p.stem for p in ALL])
def test_no_false_bite_or_red_line(eyes: fv.FishingVision, path: Path) -> None:
    frame = fv.to_base(cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR))
    assert eyes.detect_bite(frame) is None
    assert eyes.detect_red_line(frame) is None


def test_world_frames_are_not_holding_a_rod(eyes: fv.FishingVision) -> None:
    """这些截图手上拿的都不是鱼竿。"""
    for name in ("world_after_pick", "world_hungry", "tool_wheel_net", "world_prompt_npc"):
        assert not eyes.is_rod_equipped(fv.to_base(load(name)))


@pytest.mark.parametrize("scale", [0.8, 1.0, 1.18])
def test_bite_on_water(eyes: fv.FishingVision, scale: float) -> None:
    frame = water()
    w, h = paste_bite(frame, 640, 300, scale)
    hit = eyes.detect_bite(frame)
    assert hit is not None
    x, y, bw, bh = hit.box
    assert abs(x - 640) <= 3 and abs(y - 300) <= 3
    assert abs(bw - w) <= 4 and abs(bh - h) <= 4


def test_bite_on_real_frame(eyes: fv.FishingVision) -> None:
    frame = fv.to_base(load("world_prompt_pick_sand")).copy()
    paste_bite(frame, 500, 250)
    hit = eyes.detect_bite(frame)
    assert hit is not None and abs(hit.box[0] - 500) <= 3 and abs(hit.box[1] - 250) <= 3


def test_bite_needs_the_icon_shape(eyes: fv.FishingVision) -> None:
    """一块同样颜色的金色方块不算咬钩。"""
    frame = water()
    cv2.rectangle(frame, (600, 300), (622, 322), (95, 205, 243), -1)
    assert eyes.detect_bite(frame) is None


def test_bite_outside_search_area(eyes: fv.FishingVision) -> None:
    frame = water()
    paste_bite(frame, 1230, 680)  # 右下角工具栏那里
    assert eyes.detect_bite(frame) is None


def draw_red_line(frame: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], thickness: int = 2) -> None:
    cv2.line(frame, p1, p2, (45, 45, 255), thickness, cv2.LINE_AA)


@pytest.mark.parametrize(
    ("p1", "p2"),
    [((400, 250), (800, 450)), ((300, 400), (900, 380)), ((640, 150), (660, 500)), ((500, 200), (580, 300))],
)
def test_red_line(eyes: fv.FishingVision, p1: tuple[int, int], p2: tuple[int, int]) -> None:
    frame = water()
    draw_red_line(frame, p1, p2)
    seg = eyes.detect_red_line(frame)
    assert seg is not None
    assert fv.lines_compatible((*p1, *p2), seg)


def test_thick_red_bar_is_not_a_line(eyes: fv.FishingVision) -> None:
    frame = water()
    draw_red_line(frame, (400, 300), (800, 300), thickness=24)
    assert eyes.detect_red_line(frame) is None


def test_orange_line_is_not_red(eyes: fv.FishingVision) -> None:
    """不危险的时候线是白 / 黄 / 橙的。"""
    frame = water()
    cv2.line(frame, (400, 250), (800, 450), (40, 140, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (300, 400), (900, 380), (240, 240, 240), 2, cv2.LINE_AA)
    assert eyes.detect_red_line(frame) is None


def test_red_line_ignores_background(eyes: fv.FishingVision) -> None:
    frame = water()
    draw_red_line(frame, (400, 250), (800, 450))
    seg = eyes.detect_red_line(frame)
    assert seg is not None
    assert eyes.detect_red_line(frame, ignore=[seg]) is None


def test_red_line_in_region(eyes: fv.FishingVision) -> None:
    frame = water()
    draw_red_line(frame, (400, 250), (800, 450))
    assert eyes.detect_red_line(frame, region=(350, 200, 500, 300)) is not None
    assert eyes.detect_red_line(frame, region=(900, 100, 300, 300)) is None


def test_round_line_lock() -> None:
    lock = fv.RoundLineLock()
    assert lock.observe((400, 250, 800, 450)) is None  # 一次不锁
    region = lock.observe((405, 252, 798, 448))
    assert region is not None
    x, y, w, h = region
    assert x <= 400 and y <= 250 and x + w >= 800 and y + h >= 450
    lock.reset()
    assert lock.region is None
    lock.observe((400, 250, 800, 450))
    assert lock.observe((300, 600, 300, 100)) is None  # 方向差太多：重新开始数
