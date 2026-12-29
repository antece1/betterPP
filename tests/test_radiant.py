"""焕彩提醒：新捕获气泡里读到「焕彩」就提醒一次。用假的认字器和假的时钟。"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import engine as engine_mod
from betterpp.config import AppConfig, RadiantConfig
from betterpp.engine import Engine
from betterpp.radiant import RadiantAlert

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


BUBBLE = load("catch_bubble")
EMPTY = load("catch_popup")
WORLD = load("world_after_pick")


class Fake:
    def __init__(self, text: str = "", **config: bool) -> None:
        self.t = 100.0
        self.text = text
        self.reads = 0
        self.alerts: list[str] = []
        self.alert = RadiantAlert(
            RadiantConfig(**{"enabled": True, **config}), self, self.alerts.append, clock=lambda: self.t
        )

    def lines(self, _frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        self.reads += 1
        return [(self.text, (0, 0, 10, 10))]

    def feed(self, frame: np.ndarray, seconds: float) -> None:
        end = self.t + seconds
        while self.t < end:
            self.alert.on_frame(frame)
            self.t += 0.05


@pytest.mark.parametrize("text", ["钓到了！是草鱼的焕彩个体。", "这只身上焕发了新光彩", "草鱼的换彩个体"])
def test_alerts_once_per_bubble(text: str) -> None:
    f = Fake(text)
    f.feed(EMPTY, 0.5)  # 字还没出来：不认
    assert f.reads == 0
    f.feed(BUBBLE, 2)
    assert f.alerts == [text]
    f.feed(WORLD, 2)
    f.feed(BUBBLE, 1)  # 又抓到一只
    assert f.alerts == [text, text]


def test_normal_catch_does_not_alert_or_keep_reading() -> None:
    f = Fake("第一次抓到了会用管足吃生菜的海胆。")
    f.feed(BUBBLE, 10)
    assert f.alerts == [] and f.reads == 2  # 字没变就不再认
    f.feed(WORLD, 5)
    f.feed(load("dialogue_plain"), 5)
    assert f.reads == 2  # 大世界、普通对话都不认字


def test_reads_again_when_text_grows() -> None:
    """字是一个个打出来的：先读到半句，打完再读。"""
    half = BUBBLE.copy()
    half[600:] = EMPTY[600:]
    f = Fake("钓到了！")
    f.feed(half, 1)
    f.text = "钓到了！草鱼的焕彩个体"
    f.feed(BUBBLE, 0.3)
    assert f.alerts == [f.text]


def test_switch_off() -> None:
    f = Fake("焕彩个体", enabled=False)
    f.feed(BUBBLE, 1)
    assert f.reads == 0


def test_engine_alert_and_patrol(monkeypatch: pytest.MonkeyPatch) -> None:
    chimes: list[int] = []
    monkeypatch.setattr(engine_mod, "play_chime", lambda: chimes.append(1))
    logs: list[str] = []
    cfg = AppConfig()
    cfg.radiant.enabled = True
    engine = Engine(cfg, logs.append)
    engine.radiant.reader = Fake("草鱼的焕彩个体")
    monkeypatch.setattr(engine, "_daily_capture", lambda: BUBBLE)
    assert engine._patrol_capture() is BUBBLE  # 巡逻钓鱼自己截图时也看
    assert (
        engine.status.banner == (1, "✦ 焕彩！✦", "草鱼的焕彩个体")
        and logs[-1] == "焕彩！草鱼的焕彩个体"
        and chimes == [1]
    )
    cfg.radiant.sound = False
    engine.alert_radiant("再来")
    assert engine.status.banner[::2] == (2, "再来") and chimes == [1]
