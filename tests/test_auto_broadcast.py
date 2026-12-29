"""跳过每日广播：认每日广播的深橄榄色对话框，在就轮着点击、按空格。用假的时钟和假的键盘。

broadcast 是每日广播的截图（星空背景、桌子前面两个人，下面对话框里一句「嗒啦~」）。
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision
from betterpp.auto_broadcast import LOST_SECONDS, VK_F, VK_SPACE, AutoBroadcast
from betterpp.config import AppConfig, AutoBroadcastConfig
from betterpp.engine import Engine

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


BROADCAST = load("broadcast")
WORLD = load("world_after_pick")
DIALOGUE = load("dialogue_plain")
BLACK = load("black_screen")


@pytest.mark.parametrize("width", [1280, 1920, 2560])
def test_bubble_found_at_any_size(width: int) -> None:
    frame = cv2.resize(BROADCAST, (width, width * 9 // 16), interpolation=cv2.INTER_CUBIC)
    assert vision.broadcast_bubble(frame)


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.webp")), ids=lambda p: p.stem)
def test_no_bubble_on_other_fixtures(path: Path) -> None:
    if path.stem == "broadcast":
        return
    assert not vision.broadcast_bubble(load(path.stem))


def test_long_text_still_counts() -> None:
    """两整行长字（从字的起点一直写到对话框右边 x≈1800）也还是广播对话框：字不压到四边那几条。"""
    frame = BROADCAST.copy()
    s = frame.shape[1] / 2560
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.6 * s, max(1, round(4 * s))
    text = "W"
    while cv2.getTextSize(text + "W", font, scale, thick)[0][0] <= (1800 - 760) * s:
        text += "W"
    for y in (1200, 1290):
        cv2.putText(frame, text, (round(760 * s), round(y * s)), font, scale, (230, 230, 230), thick)
    assert vision.broadcast_bubble(frame)


def test_big_area_of_same_color_is_not_bubble() -> None:
    """整片都是这个颜色（比如一面墙）：对话框上面那条也是这个颜色 → 不算。"""
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:] = vision.BROADCAST_BGR
    assert not vision.broadcast_bubble(frame)


def test_half_drawn_bubble_is_not_bubble() -> None:
    """对话框只有一半（比如正在弹出来、或者被别的东西挡住一边）：不算。"""
    frame = BROADCAST.copy()
    frame[:, 640:] = WORLD[:, 640:]
    assert not vision.broadcast_bubble(frame)


class FakeSink:
    def __init__(self) -> None:
        self.sent: list[object] = []
        self.allow = True

    def press_key(self, vk: int) -> bool:
        if self.allow:
            self.sent.append(vk)
        return self.allow

    def click(self, x: int, y: int) -> bool:
        if self.allow:
            self.sent.append((x, y))
        return self.allow


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make(**kw: int) -> tuple[AutoBroadcast, FakeSink, Clock, list[str]]:
    sink, clock, logs = FakeSink(), Clock(), []
    cfg = AutoBroadcastConfig(**kw)
    return AutoBroadcast(cfg, sink, clock=clock, log=logs.append), sink, clock, logs


def feed(bc: AutoBroadcast, clock: Clock, frame: np.ndarray, seconds: float, step: float = 0.05) -> list[str]:
    actions = []
    end = clock.t + seconds - 1e-9
    while clock.t < end:
        action = bc.on_frame(frame)
        if action:
            actions.append(action)
        clock.t += step
    return actions


def test_clicks_then_presses_space_while_bubble_is_up() -> None:
    bc, sink, clock, logs = make()
    assert feed(bc, clock, BROADCAST, 0.05) == []  # 要连续两帧都看到
    actions = feed(bc, clock, BROADCAST, 3.0)
    # 至少隔 0.3 秒按一次：每 50ms 一帧时是第 6 或第 7 帧按，3 秒按 9~10 次
    assert 9 <= len(actions) <= 10 and set(actions) == {"broadcast"}
    click = (640, 610)  # 对话框里面；第一下是点击，后面和空格轮着来
    assert sink.sent[:4] == [click, VK_SPACE, click, VK_SPACE] and set(sink.sent) == {click, VK_SPACE}
    assert logs == ["看到每日广播：点一下，再一直往下翻"]


def test_stops_and_logs_when_bubble_is_gone() -> None:
    bc, sink, clock, logs = make()
    feed(bc, clock, BROADCAST, 1.0)
    pressed = len(sink.sent)
    assert feed(bc, clock, WORLD, 1.0) == []  # 不在了就不按
    assert len(logs) == 1  # 还没满 1.5 秒：可能只是换镜头闪一下
    feed(bc, clock, WORLD, 1.0)
    assert logs[-1] == f"每日广播放完了（一共点 / 按了 {pressed} 次）"
    assert len(sink.sent) == pressed


def test_short_flicker_is_same_broadcast() -> None:
    bc, _, clock, logs = make()
    feed(bc, clock, BROADCAST, 0.5)
    feed(bc, clock, WORLD, 0.3)  # 换镜头闪了一下
    assert feed(bc, clock, BROADCAST, 0.5)  # 接着按
    assert logs == ["看到每日广播：点一下，再一直往下翻"]  # 还是同一段广播：没有再说一次「看到」，也没说「放完了」


def test_white_box_after_dark_one_is_part_of_broadcast() -> None:
    """点过「嗒啦~」后变成普通的白色对话框：点击、F、空格轮着来；中间换镜头没了几秒也接着翻。"""
    bc, sink, clock, logs = make()
    feed(bc, clock, DIALOGUE, 2.0)
    assert sink.sent == [] and not bc.active  # 没看到深色那句：是普通对话，不归这里管
    feed(bc, clock, BROADCAST, 0.5)
    sink.sent.clear()
    feed(bc, clock, DIALOGUE, 2.0)
    click = (640, 610)
    assert sink.sent[:4] == [click, VK_F, VK_SPACE, click]
    feed(bc, clock, BLACK, 5.0)
    assert bc.active and feed(bc, clock, DIALOGUE, 1.0)
    feed(bc, clock, WORLD, 2.0)
    assert not bc.active and len(logs) == 2
    sink.sent.clear()
    feed(bc, clock, DIALOGUE, 1.0)
    assert sink.sent == []


def test_broadcast_ends_even_if_world_is_never_recognised() -> None:
    bc, _, clock, _ = make()
    feed(bc, clock, BROADCAST, 0.5)
    feed(bc, clock, BLACK, LOST_SECONDS + 1)
    assert not bc.active


def test_options_go_to_chooser() -> None:
    bc, sink, clock, _ = make()
    chosen: list[int] = []

    class Chooser:
        def on_frame(self, _frame: np.ndarray) -> str | None:
            chosen.append(1)
            return "option 0"

    bc.chooser = Chooser()
    feed(bc, clock, BROADCAST, 0.5)
    sink.sent.clear()
    feed(bc, clock, load("dialogue_two_options"), 1.0)
    assert chosen and sink.sent == []


def test_single_frame_is_not_enough() -> None:
    bc, sink, clock, _ = make()
    for _ in range(5):  # 隔一帧才认出来一次：不按
        bc.on_frame(BROADCAST)
        clock.t += 0.05
        bc.on_frame(WORLD)
        clock.t += 0.05
    assert sink.sent == []


def test_interval_setting() -> None:
    bc, _, clock, _ = make(interval_ms=1000)
    assert len(feed(bc, clock, BROADCAST, 3.0)) == 3


def test_refused_press_retries_next_frame() -> None:
    bc, sink, clock, _ = make()
    sink.allow = False  # 游戏不在前台
    assert feed(bc, clock, BROADCAST, 0.5) == []
    sink.allow = True
    assert feed(bc, clock, BROADCAST, 0.05) == ["broadcast"]


def test_engine_toggle_broadcast() -> None:
    logs: list[str] = []
    cfg = AppConfig()
    engine = Engine(cfg, logs.append)
    assert cfg.auto_broadcast.enabled and engine.status.broadcast_enabled
    engine.toggle_broadcast()
    assert not cfg.auto_broadcast.enabled and logs[-1] == "跳过每日广播：关"
    assert engine._reset_broadcast.is_set() and not engine._reset_eat.is_set()
    engine.toggle_all()  # 别的开着 → 全关
    assert not cfg.auto_broadcast.enabled and not cfg.auto_dialogue.enabled
    engine.toggle_all()  # 都关着 → 全开，跳过每日广播也开
    assert cfg.auto_broadcast.enabled and cfg.auto_dialogue.enabled
    for name in ("dialogue", "pick", "catch", "eat"):
        engine.set_enabled(**{name: False})
    engine.toggle_all()  # 只剩跳过每日广播开着（刚启动时就是这样）→ 算「都关着」，全开
    assert cfg.auto_broadcast.enabled and cfg.auto_dialogue.enabled


@pytest.mark.parametrize("nogui", [False, True])
def test_turned_on_at_every_start(monkeypatch: pytest.MonkeyPatch, nogui: bool) -> None:
    """上次关着存下来的，重新启动也是开的。"""
    from betterpp import __main__ as app
    from betterpp import gui

    cfg = AppConfig()
    cfg.auto_broadcast.enabled = False
    started: list[bool] = []
    monkeypatch.setattr(AppConfig, "load_checked", classmethod(lambda _cls: (cfg, False)))
    monkeypatch.setattr(app, "_log_errors_to_file", lambda: None)
    monkeypatch.setattr(app, "_nogui", lambda c, _start: started.append(c.auto_broadcast.enabled))
    monkeypatch.setattr(gui, "main", lambda c, _start: started.append(c.auto_broadcast.enabled))
    monkeypatch.setattr(app.sys, "argv", ["betterpp", *(["--nogui"] if nogui else [])])
    app.main()
    assert started == [True]
