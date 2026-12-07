"""自动吃饭：认「没有力气时无法使用工具…」提示，一条提示按一次 Z。用假的时钟和假的键盘。

world_hungry 是力气用光时大世界的截图（画面上方有这条提示）。
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision
from betterpp.auto_eat import VK_Z, AutoEat
from betterpp.config import AppConfig, AutoEatConfig
from betterpp.engine import Engine

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


HUNGRY = load("world_hungry")
WORLD = load("world_after_pick")


@pytest.mark.parametrize("width", [1280, 1920, 2560])
def test_toast_found_at_any_size(width: int) -> None:
    frame = cv2.resize(HUNGRY, (width, width * 9 // 16), interpolation=cv2.INTER_CUBIC)
    point = vision.find_hungry_toast(frame)
    assert point is not None
    s = width / 2560
    assert abs(point[0] - 865 * s) <= 4 and abs(point[1] - 349 * s) <= 4
    assert all(type(v) is int for v in point)


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.webp")), ids=lambda p: p.stem)
def test_no_toast_on_other_fixtures(path: Path) -> None:
    if path.stem == "world_hungry":
        return
    assert vision.find_hungry_toast(load(path.stem)) is None


class FakeSink:
    def __init__(self) -> None:
        self.keys: list[int] = []
        self.allow = True

    def press_key(self, vk: int) -> bool:
        if self.allow:
            self.keys.append(vk)
        return self.allow


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make() -> tuple[AutoEat, FakeSink, Clock, list[str]]:
    sink, clock, logs = FakeSink(), Clock(), []
    return AutoEat(AutoEatConfig(), sink, clock=clock, log=logs.append), sink, clock, logs


def feed(eat: AutoEat, clock: Clock, frame: np.ndarray, seconds: float, step: float = 0.1) -> list[str]:
    actions = []
    end = clock.t + seconds - 1e-9
    while clock.t < end:
        action = eat.on_frame(frame)
        if action:
            actions.append(action)
        clock.t += step
    return actions


def test_presses_z_once_per_toast() -> None:
    eat, sink, clock, logs = make()
    assert feed(eat, clock, HUNGRY, 0.1) == []  # 要连续两帧都看到
    assert feed(eat, clock, HUNGRY, 3.0) == ["eat"]  # 提示一直挂着：只按一次
    assert sink.keys == [VK_Z]
    assert "按 Z" in logs[-1]
    feed(eat, clock, WORLD, 1.0)  # 提示没了
    assert feed(eat, clock, HUNGRY, 0.5) == ["eat"]  # 又没力气了：再吃一次
    assert sink.keys == [VK_Z, VK_Z]


def test_cooldown_between_presses() -> None:
    eat, sink, clock, _ = make()
    feed(eat, clock, HUNGRY, 0.3)
    feed(eat, clock, WORLD, 0.2)  # 一两帧没认出来：还是同一条提示
    assert feed(eat, clock, HUNGRY, 4.0) == []  # 冷却过了也不再按，等它消失
    feed(eat, clock, WORLD, 1.0)  # 真的消失了
    assert feed(eat, clock, HUNGRY, 0.5) == ["eat"]
    assert len(sink.keys) == 2
    feed(eat, clock, WORLD, 1.0)
    assert feed(eat, clock, HUNGRY, 1.0) == []  # 刚吃过（冷却 3 秒）：提示又出来也先不按
    assert feed(eat, clock, HUNGRY, 2.0) == ["eat"]


def test_refused_press_retries() -> None:
    eat, sink, clock, _ = make()
    sink.allow = False  # 游戏不在前台
    assert feed(eat, clock, HUNGRY, 0.5) == []
    sink.allow = True
    assert feed(eat, clock, HUNGRY, 0.1) == ["eat"]


def test_engine_toggle_eat() -> None:
    logs: list[str] = []
    cfg = AppConfig()
    engine = Engine(cfg, logs.append)
    assert cfg.auto_eat.enabled and engine.status.eat_enabled
    engine.toggle_eat()
    assert not cfg.auto_eat.enabled and logs[-1] == "自动吃饭：关" and engine._reset_eat.is_set()
    engine.toggle_all()  # 别的开着 → 全关
    assert not cfg.auto_eat.enabled and not cfg.auto_dialogue.enabled
    engine.toggle_all()  # 都关着 → 全开，自动吃饭也开
    assert cfg.auto_eat.enabled and cfg.auto_dialogue.enabled
