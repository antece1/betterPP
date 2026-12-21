"""递茶：认背包里的花果茶、认分享的表情气泡，以及整个流程（用假的游戏）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import tea, vision
from betterpp.tea import ShareTea

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(FIXTURES / f"{name}.webp", dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None, name
    return img


# ---------------------------------------------------------------- 识别

# 截图里 5 杯花果茶的位置（换算成 2560 宽）
TEA_CUPS_2560 = [(2133, 894), (2276, 896), (1852, 1031), (1993, 1032), (2135, 1033)]


@pytest.mark.parametrize("width", [2560, 1920, 1883, 1280])
def test_finds_tea_cups(width: int) -> None:
    frame = cv2.resize(load("bag_tea"), (width, round(width * 9 / 16)), interpolation=cv2.INTER_AREA)
    cups = vision.find_tea_cups(frame)
    s = width / 2560
    assert len(cups) == 5
    for (x, y), (ex, ey) in zip(cups, TEA_CUPS_2560, strict=True):
        assert abs(x / s - ex) < 25 and abs(y / s - ey) < 25


def test_finds_perfect_tea_with_badge() -> None:
    """「完美」的花果茶左下角有厨师帽角标、右下角有数量：盖住了杯子下半截也要认得出。"""
    frame = load("music_bag_consumables")
    icon = cv2.imdecode(np.fromfile(FIXTURES / "bag_tea_perfect_icon.png", dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = icon.shape[:2]
    x, y = 2119 - w // 2, 1159 - h // 2
    frame[y : y + h, x : x + w] = icon
    cups = vision.find_tea_cups(frame)
    assert len(cups) == 4
    assert abs(cups[2][0] - 2107) < 15 and abs(cups[2][1] - 1155) < 15


@pytest.mark.parametrize(
    "name", ["world_inventory", "world_prompt_npc", "phone_menu", "cook_recipe_tea", "shop_anchor", "dialogue_plain"]
)
def test_no_tea_cups(name: str) -> None:
    assert vision.find_tea_cups(load(name)) == []


def test_z_slot_cup_only_counts_outside_the_world() -> None:
    # 大世界右下角 Z 快捷栏放的是花果茶时，find_tea_cups 也会找到它；递茶只在看不到大世界界面时才信它
    frame = load("world_hungry")
    assert vision.world_ui_visible(frame)
    assert not vision.world_ui_visible(load("bag_tea"))


def paste_bubble(frame: np.ndarray, size_2560: int, at: tuple[int, int] = (1280, 500)) -> np.ndarray:
    bubble = load("share_bubble_crop")
    s = vision.scale_of(frame)
    size = round(size_2560 * s)
    small = cv2.resize(bubble, (size, size), interpolation=cv2.INTER_AREA)
    out = frame.copy()
    x, y = round(at[0] * s) - size // 2, round(at[1] * s) - size // 2
    out[y : y + size, x : x + size] = small
    return out


# 气泡截图在 2560 画面里可能是 111 像素（原样）或者 151 像素（从 1883 宽的截图里切的）
@pytest.mark.parametrize("size", [111, 125, 151, 165])
@pytest.mark.parametrize("width", [2560, 1280])
def test_share_bubble_visible(size: int, width: int) -> None:
    frame = cv2.resize(load("world_beach"), (2560, 1440))
    frame = paste_bubble(frame, size, at=(1150, 420))
    frame = cv2.resize(frame, (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
    assert vision.share_bubble_visible(frame)


@pytest.mark.parametrize(
    "name",
    [
        "world_beach",
        "world_prompt_npc",
        "world_inventory",
        "dialogue_plain",
        "monologue_bubble",
        "catch_bubble",
        "catch_popup",
        "broadcast",
        "phone_menu",
        "bag_tea",
        "title_loading",
    ],
)
def test_no_share_bubble(name: str) -> None:
    assert not vision.share_bubble_visible(load(name))


# ---------------------------------------------------------------- 流程（假游戏）

CUP_POINTS = [(2133, 894), (2276, 896), (1852, 1031)]
HOLD_POINT = (1574, 1194)


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class FakeGame:
    """一个很小的游戏：大世界 / 背包两个画面，背包里几个格子，拿在手上以后按 T 冒气泡，过一会儿被接走。"""

    def __init__(
        self,
        clock: Clock,
        names: list[str] | None = None,
        bag_open: bool = False,
        tab: str = "消耗品",
        accept_after: float | None = 2.0,
        bubble_after_t: bool = True,
        start_screen: str = "world",
    ) -> None:
        self.clock = clock
        self.names = names if names is not None else ["和煦花果茶"] * len(CUP_POINTS)
        self.screen = "bag" if bag_open else start_screen
        self.tab = tab
        self.accept_after = accept_after
        self.bubble_after_t = bubble_after_t
        self.selected: int | None = None
        self.holding = False
        self.bubble_since: float | None = None
        self.taken = 0
        self.events: list[tuple[float, str]] = []
        self.flicker_at: float | None = None  # 这个时间附近气泡闪没 0.3 秒
        self.others: list[tuple[int, int]] = []  # 旁边别的玩家的气泡
        self.z_slot = False  # 大世界 Z 快捷栏里放着花果茶（大世界里也认得出一个杯子）
        self.hidden_until_scroll = 0  # 背包要往下翻这么多次才看得到花果茶
        self.scrolls = 0

    # 画面：用一张 2560 宽的黑图，识别函数都换成看这里的状态
    def frame(self) -> np.ndarray:
        self._tick()
        return np.zeros((1440, 2560, 3), np.uint8)

    def _tick(self) -> None:
        since, after = self.bubble_since, self.accept_after
        if since is not None and after is not None and self.clock.t - since >= after:
            self.bubble_since = None
            self.taken += 1
            self.events.append((self.clock.t, "taken"))

    def bubble(self) -> bool:
        if self.bubble_since is None:
            return False
        if self.flicker_at is not None and 0 <= self.clock.t - self.flicker_at < 0.3:
            return False
        return self.clock.t - self.bubble_since >= 0.2

    def bubbles(self) -> list[tuple[int, int]]:
        mine = [(1280, 400)] if self.bubble() else []
        return mine + list(self.others)

    def cups(self) -> list[tuple[int, int]]:
        if self.screen == "world" and self.z_slot:
            return [(2171, 1140)]
        if self.screen != "bag" or self.tab != "消耗品" or self.scrolls < self.hidden_until_scroll:
            return []
        return list(CUP_POINTS)

    # sink
    def press_key(self, vk: int) -> bool:
        self.events.append((self.clock.t, f"key:{vk:#x}"))
        if vk == tea.VK_E and self.screen == "world":
            self.screen = "bag"
        elif vk == tea.VK_ESCAPE and self.screen == "bag":
            self.screen = "world"
        elif (
            vk == tea.VK_T
            and self.screen == "world"
            and self.holding
            and self.bubble_after_t
            and self.bubble_since is None
        ):
            self.bubble_since = self.clock.t
        return True

    def click(self, x: int, y: int) -> bool:
        self.events.append((self.clock.t, f"click:{x},{y}"))
        if self.screen != "bag":
            return True
        if (x, y) == tea.CONSUMABLES_TAB:
            self.tab = "消耗品"
            return True
        for i, (cx, cy) in enumerate(self.cups()):
            if abs(x - cx) < 10 and abs(y - cy) < 10:
                self.selected = i
                return True
        if self.selected is not None and (x, y) == HOLD_POINT:
            self.holding = True
            self.screen = "world"
        return True

    def scroll(self, x: int, y: int, notches: int) -> bool:
        self.events.append((self.clock.t, f"scroll:{notches}"))
        if self.screen == "bag":
            self.scrolls += 1
        return True

    # OCR
    def find(self, frame: np.ndarray, box: tuple[int, int, int, int], text: str) -> tuple[int, int] | None:
        if self.screen != "bag":
            return None
        if text == tea.BAG_TITLE_TEXT:
            return (1944, 46) if self.tab == "消耗品" else None
        if self.selected is None:
            return None
        if text == tea.NAME_TEXT:
            return (1478, 454) if tea.NAME_TEXT in self.names[self.selected] else None
        if text == tea.HOLD_TEXT:
            return HOLD_POINT
        return None

    def keys(self, vk: int) -> list[float]:
        return [t for t, e in self.events if e == f"key:{vk:#x}"]


@pytest.fixture
def fake_vision(monkeypatch: pytest.MonkeyPatch):
    games: list[FakeGame] = []

    def current() -> FakeGame:
        return games[-1]

    monkeypatch.setattr(vision, "find_tea_cups", lambda _f: current().cups())
    monkeypatch.setattr(vision, "find_share_bubbles", lambda _f: current().bubbles())
    monkeypatch.setattr(vision, "world_ui_visible", lambda _f: current().screen == "world")
    return games


def make(
    games: list[FakeGame], count: int = 3, reader: bool = True, **kw: object
) -> tuple[ShareTea, FakeGame, list[str]]:
    clock = Clock()
    game = FakeGame(clock, **kw)  # type: ignore[arg-type]
    games.append(game)
    logs: list[str] = []
    job = ShareTea(game, count=count, reader=game if reader else None, clock=clock, log=logs.append)
    return job, game, logs


def run(job: ShareTea, game: FakeGame, seconds: float = 120.0, dt: float = 0.05) -> None:
    end = game.clock.t + seconds
    while not job.done and game.clock.t < end:
        job.on_frame(game.frame())
        game.clock.t += dt


def test_shares_three_cups(fake_vision: list[FakeGame]) -> None:
    job, game, logs = make(fake_vision, count=3)
    run(job, game)
    assert job.done and job.ok and job.shared == 3 and game.taken == 3
    assert len(game.keys(tea.VK_E)) == 1
    assert len(game.keys(tea.VK_T)) == 3
    assert game.holding
    assert logs[-1] == "递完了：3 杯茶都被接走了"
    # 一杯被接走以后，至少等 1 秒（加上确认气泡消失的时间）才按下一次 T
    taken = [t for t, e in game.events if e == "taken"]
    t_keys = game.keys(tea.VK_T)
    for done_at, next_t in zip(taken, t_keys[1:], strict=False):
        assert next_t - done_at >= tea.NEXT_WAIT + tea.GONE_SECONDS - 0.01


def test_bag_already_open(fake_vision: list[FakeGame]) -> None:
    job, game, _ = make(fake_vision, count=1, bag_open=True)
    run(job, game)
    assert job.ok and game.keys(tea.VK_E) == []


def test_skips_cup_that_is_not_flower_tea(fake_vision: list[FakeGame]) -> None:
    job, game, logs = make(fake_vision, count=1, names=["暖暖蘑菇汤", "和煦花果茶", "和煦花果茶"])
    run(job, game)
    assert job.ok and game.selected == 1
    assert "点的不是和煦花果茶，试下一个" in logs


def test_no_flower_tea_stops(fake_vision: list[FakeGame]) -> None:
    job, game, logs = make(fake_vision, count=1, names=["暖暖蘑菇汤"] * 3)
    run(job, game)
    assert job.done and not job.ok and game.keys(tea.VK_T) == []
    assert "名字都不是「和煦花果茶」" in logs[-1]


def test_opens_consumables_tab(fake_vision: list[FakeGame]) -> None:
    job, game, _ = make(fake_vision, count=1, tab="收藏品")
    run(job, game)
    assert job.ok
    assert f"click:{tea.CONSUMABLES_TAB[0]},{tea.CONSUMABLES_TAB[1]}" in [e for _, e in game.events]


def test_without_ocr_stops(fake_vision: list[FakeGame]) -> None:
    job, game, logs = make(fake_vision, reader=False)
    run(job, game, seconds=2)
    assert job.done and not job.ok and game.events == []
    assert "OCR" in logs[-1]


def test_not_in_world_stops(fake_vision: list[FakeGame]) -> None:
    job, game, logs = make(fake_vision, start_screen="menu")
    run(job, game, seconds=10)
    assert job.done and not job.ok and game.events == []
    assert "先回到大世界再递茶" in logs[-1]


def test_no_bubble_after_t_stops(fake_vision: list[FakeGame]) -> None:
    job, game, logs = make(fake_vision, bubble_after_t=False)
    run(job, game, seconds=30)
    assert job.done and not job.ok and job.shared == 0
    assert len(game.keys(tea.VK_T)) == tea.MAX_T_WITHOUT_BUBBLE
    assert "没看到分享的表情" in logs[-1]


def test_nobody_takes_the_tea_stops(fake_vision: list[FakeGame]) -> None:
    job, game, logs = make(fake_vision, accept_after=None)
    run(job, game, seconds=tea.TAKE_TIMEOUT + 30)
    assert job.done and not job.ok and job.shared == 0
    assert len(game.keys(tea.VK_T)) == 1
    assert "没人接茶" in logs[-1]


def test_bubble_flicker_is_not_a_take(fake_vision: list[FakeGame]) -> None:
    job, game, _ = make(fake_vision, count=1, accept_after=5.0)
    game.flicker_at = 0.0
    while not job.done and game.clock.t < 200:
        if game.bubble_since is not None and game.flicker_at == 0.0:
            game.flicker_at = game.bubble_since + 2.0  # 气泡出来 2 秒后闪没 0.3 秒
        job.on_frame(game.frame())
        game.clock.t += 0.05
    assert job.ok and job.shared == 1 and game.taken == 1
    assert len(game.keys(tea.VK_T)) == 1


def test_background_time_does_not_count(fake_vision: list[FakeGame]) -> None:
    # 等人接茶时游戏切到后台 5 分钟（引擎不送帧）：回来以后不算超时
    job, game, _ = make(fake_vision, count=1, accept_after=None)
    while game.bubble_since is None:
        job.on_frame(game.frame())
        game.clock.t += 0.05
    run(job, game, seconds=5)
    game.clock.t += 300
    job.on_frame(game.frame())
    assert not job.done
    game.accept_after = 0.0
    run(job, game, seconds=10)
    assert job.ok and job.shared == 1


def test_z_slot_cup_in_world_is_not_clicked(fake_vision: list[FakeGame]) -> None:
    job, game, _ = make(fake_vision, count=1)
    game.z_slot = True
    run(job, game)
    assert job.ok and len(game.keys(tea.VK_E)) == 1
    assert "click:2171,1140" not in [e for _, e in game.events]


def test_bag_open_but_scrolled_past_the_tea(fake_vision: list[FakeGame]) -> None:
    job, game, _ = make(fake_vision, count=1, bag_open=True)
    game.hidden_until_scroll = 2
    run(job, game)
    assert job.ok and game.keys(tea.VK_E) == [] and game.scrolls == 2


def test_neighbour_bubble_staying_does_not_block(fake_vision: list[FakeGame]) -> None:
    # 旁边一直有别的玩家的气泡：自己的被接走了照样算
    job, game, _ = make(fake_vision, count=2)
    game.others = [(700, 300)]
    run(job, game)
    assert job.ok and job.shared == 2 and game.taken == 2


def test_neighbour_bubble_is_not_counted_as_mine(fake_vision: list[FakeGame]) -> None:
    # 按了 T 自己没冒气泡，旁边别的玩家刚好冒了一个又没了：不算递出去
    job, game, logs = make(fake_vision, bubble_after_t=False)
    while not game.keys(tea.VK_T):
        job.on_frame(game.frame())
        game.clock.t += 0.05
    game.others = [(1900, 700)]
    run(job, game, seconds=1.0)
    game.others = []
    run(job, game, seconds=30)
    assert job.done and not job.ok and job.shared == 0
    assert "没看到分享的表情" in logs[-1]


# ---------------------------------------------------------------- 引擎


def test_engine_tea_request_without_window() -> None:
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine.toggle_tea()
    engine._check_tea()
    assert engine._tea is None and not engine.status.sharing_tea
    assert logs[-1] == "没找到游戏窗口，没法递茶"


def test_engine_tea_exclusive_with_other_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp import win32
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    monkeypatch.setattr(win32, "is_foreground", lambda _hwnd: True)
    logs: list[str] = []
    cfg = AppConfig()
    cfg.tea.count = 4
    engine = Engine(cfg, logs.append)
    engine._hwnd = 1234
    engine.share_tea()
    engine._check_tea()
    assert engine.status.sharing_tea and engine._tea is not None and engine._tea.count == 4
    assert logs[-1] == "开始递茶：递 4 杯"
    engine.cook()
    engine._check_cook()
    assert engine._cook is None and "递完再烹饪" in logs[-1]
    engine.buy_anchor()
    engine._check_buy()
    assert engine._buy is None and "递完再买星锚" in logs[-1]
    engine.claim_footprint()
    engine._check_claim()
    assert engine._claim is None and "递完再领络米足迹" in logs[-1]
    engine.toggle_tea()  # 正在递：停下
    engine._check_tea()
    assert engine._tea is None and not engine.status.sharing_tea
    assert logs[-1] == "已停止递茶（递出去 0 杯）"
    engine.cook()
    engine._check_cook()
    assert engine._cook is not None
    engine.share_tea()
    engine._check_tea()
    assert engine._tea is None and "正在半自动烹饪，先停下再递茶" in logs[-1]


def test_waits_after_slow_ocr_and_scroll(fake_vision: list[FakeGame]) -> None:
    """读字要一秒多：滚完以后照样等够 SCROLL_WAIT 才点，不点还在滑动的格子。"""
    job, game, _ = make(fake_vision, count=1, bag_open=True)
    game.hidden_until_scroll = 1
    find = game.find

    def slow_find(frame: np.ndarray, box: tuple[int, int, int, int], text: str) -> tuple[int, int] | None:
        game.clock.t += 1.0
        return find(frame, box, text)

    game.find = slow_find  # type: ignore[method-assign]
    run(job, game)
    assert job.ok
    scrolled = next(t for t, e in game.events if e.startswith("scroll"))
    clicked = next(t for t, e in game.events if e.startswith("click"))
    assert clicked - scrolled >= tea.SCROLL_WAIT


def test_name_shown_late_is_read_again(fake_vision: list[FakeGame]) -> None:
    """点完格子详情出来得慢：多读几次，不马上当成点错了。"""
    job, game, logs = make(fake_vision, count=1)
    find = game.find

    def late_find(frame: np.ndarray, box: tuple[int, int, int, int], text: str) -> tuple[int, int] | None:
        clicked = [t for t, e in game.events if e.startswith("click")]
        if text == tea.NAME_TEXT and game.clock.t - clicked[0] < 1.5:
            return None
        return find(frame, box, text)

    game.find = late_find  # type: ignore[method-assign]
    run(job, game)
    assert job.ok and game.selected == 0
    assert "点的不是和煦花果茶，试下一个" not in logs
