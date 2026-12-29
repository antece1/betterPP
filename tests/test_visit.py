"""拜访星空码：假的认字器、假的时钟，画面是自己画的。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from betterpp import vision, visit
from betterpp.config import AppConfig
from betterpp.engine import Engine
from betterpp.visit import VK_ALT, VisitPlanet, find_code

CODE = "USA-ABCD1234"
Lines = list[tuple[str, tuple[int, int, int, int]]]
WINDOW: Lines = [
    ("使用星空码", (400, 200, 100, 20)),
    ("我的星空码", (600, 200, 100, 20)),
    ("前往拜访", (515, 527, 80, 20)),
]
PANEL: Lines = [("联机设置", (100, 600, 80, 20)), ("星空码", (300, 600, 60, 20))]


class Game:
    """认字器 + 输入 + 时钟；lines 是现在画面上的字。"""

    def __init__(self) -> None:
        self.now = 0.0
        self.shown: Lines = []
        self.did: list[object] = []
        self.logs: list[str] = []
        self.clipboard = ""
        self.frame = np.full((1440, 2560, 3), 120, np.uint8)
        self.job = VisitPlanet(CODE, self, self.set_clipboard, self, clock=lambda: self.now, log=self.logs.append)

    def lines(self, frame: np.ndarray) -> Lines:
        return self.shown

    def set_clipboard(self, text: str) -> bool:
        self.clipboard = text
        return True

    def click(self, x: int, y: int) -> bool:
        self.did.append((x, y))
        return True

    def key_down(self, vk: int) -> bool:
        self.did.append(f"down{vk}")
        return True

    def key_up(self, vk: int) -> None:
        self.did.append(f"up{vk}")

    def step(self, seconds: float = 2.0) -> str | None:
        self.now += seconds
        return self.job.on_frame(self.frame)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
    state = [True]
    monkeypatch.setattr(vision, "hud_phone_visible", lambda _frame: state[0])
    return lambda on: state.__setitem__(0, on)


@pytest.mark.parametrize(
    ("text", "code"),
    [
        (" usa-abcd1234\r\n", CODE),
        ("EUR-A1B2C3D4", "EUR-A1B2C3D4"),
        ("来 USA-ABCD1234 玩", None),
        ("USA-ABC", None),
        (None, None),
    ],
)
def test_find_code(text: str | None, code: str | None) -> None:
    assert find_code(text) == code


def test_whole_visit(world: Callable[[bool], None]) -> None:
    g = Game()
    assert g.step() is None and g.did == [f"down{VK_ALT}"]
    assert g.step() == "visit-icon"
    assert g.did[1:] == [visit.PLANET_ICON, f"up{VK_ALT}"]
    world(False)
    g.shown = PANEL
    assert g.step() == "visit-code" and g.did[-1] == (660, 1220)
    g.shown = WINDOW
    assert g.step() == "visit-paste" and g.clipboard == CODE
    paste = g.did[-1]
    assert isinstance(paste, tuple) and paste[0] > 1500 and 420 < paste[1] < 1074
    g.frame[1000:1150, 900:1500] = visit.ACTIVE_BGR
    assert g.step() == "visit-go" and g.did[-1] == (1110, 1074)
    g.shown = []
    g.step()
    assert g.job.done and g.job.ok


def test_grey_button_is_never_clicked(world: Callable[[bool], None]) -> None:
    """粘贴后按钮还是灰的（没粘上）：再粘几次就停下，不点「前往拜访」。"""
    world(False)
    g = Game()
    g.shown = WINDOW
    while not g.job.done:
        assert g.step() in ("visit-paste", None)
    assert not g.job.ok and g.did.count(g.did[0]) == visit.MAX_TRIES


def test_stops_when_visit_is_refused_or_lost(world: Callable[[bool], None]) -> None:
    world(False)
    g = Game()
    g.shown = WINDOW
    g.frame[1000:1150, 900:1500] = visit.ACTIVE_BGR
    g.step()
    assert g.step() == "visit-go"
    g.step(visit.LEAVE_SECONDS + 1)
    assert g.job.done and not g.job.ok
    lost = Game()
    lost.step(visit.STUCK_SECONDS + 1)
    assert lost.job.done and not lost.job.ok


def test_engine_starts_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    logs: list[str] = []
    monkeypatch.setattr("betterpp.engine.play_chime", lambda: None)
    monkeypatch.setattr("betterpp.engine.win32.is_foreground", lambda _hwnd: True)
    engine = Engine(AppConfig(), log=logs.append)
    assert not engine.visit("随便一句话")
    assert engine.visit(CODE)
    engine._check_visit()
    assert not engine.status.visiting and "没找到游戏窗口" in logs[-1]
    engine._hwnd = 1
    engine.visit(CODE)
    engine._check_visit()
    assert engine.status.visiting and engine.status.banner == (1, "警报！检测到炫彩出售中，正在前往", CODE)
    engine.cancel_visit()
    engine._check_visit()
    assert not engine.status.visiting and engine._visit is None
