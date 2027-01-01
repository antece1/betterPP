"""自动跳跃：认右边的黄色跳跃按钮，一个提示按一次空格。

没有按钮的真截图：按 MaaPetit 量过的大小和位置（1280x720 下中心约 (1225,462)、直径约 80，中间浅色图标、下面压着空格键）画上去。
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp.auto_jump import VK_SPACE, AutoJump, find_jump_prompt
from betterpp.config import AppConfig, AutoJumpConfig
from betterpp.engine import Engine

FIXTURES = Path(__file__).parent / "fixtures"
YELLOW = (51, 191, 242)
LIGHT = (245, 245, 245)


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)


def button(frame: np.ndarray, center: tuple[int, int] = (1225, 462), *, icon: bool = True) -> np.ndarray:
    out = frame.copy()
    cx, cy = center
    cv2.circle(out, center, 40, YELLOW, -1, cv2.LINE_AA)
    if icon:
        cv2.rectangle(out, (cx - 14, cy - 18), (cx + 14, cy + 13), LIGHT, -1)
        cv2.rectangle(out, (cx - 6, cy - 6), (cx + 6, cy + 3), YELLOW, -1)
    cv2.rectangle(out, (cx - 22, cy + 33), (cx + 22, cy + 42), (28, 28, 28), -1)
    return out


WORLD = load("world_after_pick")
PROMPT = button(WORLD)


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)])
@pytest.mark.parametrize("scene", ["world_after_pick", "world_prompt_inspect", "world_prompt_pick_sand", "world_beach"])
def test_finds_button_at_any_size(size: tuple[int, int], scene: str) -> None:
    frame = cv2.resize(button(load(scene)), size, interpolation=cv2.INTER_CUBIC)
    point = find_jump_prompt(frame)
    assert point is not None
    s = size[0] / 1280
    assert abs(point[0] - 1225 * s) <= 4 * s and abs(point[1] - 462 * s) <= 6 * s


def test_finds_small_button_and_16_10_window() -> None:
    small = WORLD.copy()
    cv2.circle(small, (1220, 502), 27, YELLOW, -1, cv2.LINE_AA)
    assert find_jump_prompt(small) is not None
    tall = np.vstack([np.zeros((80, 1280, 3), np.uint8), PROMPT])  # 16:10：界面贴着底边
    point = find_jump_prompt(tall)
    assert point is not None and abs(point[1] - 542) <= 6


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.webp")), ids=lambda p: p.stem)
def test_no_button_on_fixtures(path: Path) -> None:
    img = cv2.imread(str(path))
    assert find_jump_prompt(img) is None


def test_yellow_scenery_is_not_a_button() -> None:
    wall, grass, flowers, ball = (WORLD.copy() for _ in range(4))
    wall[390:560, 1150:1280] = YELLOW
    grass[390:560, 1150:1280] = YELLOW
    for y in range(394, 560, 9):
        cv2.line(grass, (1150, y), (1279, y + 4), (46, 92, 117), 2)
    for y in range(397, 558, 17):
        for x in range(1156 + (y % 3) * 5, 1279, 17):
            cv2.circle(flowers, (x, y), 4, YELLOW, -1)
    ball = button(ball, icon=False)
    block = WORLD.copy()
    block[430:500, 1185:1255] = YELLOW
    for frame in (wall, grass, flowers, ball, block):
        assert find_jump_prompt(frame) is None


class FakeSink:
    def __init__(self) -> None:
        self.keys: list[int] = []
        self.allow = True

    def press_key(self, vk: int) -> bool:
        if self.allow:
            self.keys.append(vk)
        return self.allow


def make() -> tuple[AutoJump, FakeSink, list[float]]:
    sink, now = FakeSink(), [100.0]
    return AutoJump(AutoJumpConfig(enabled=True), sink, lambda: now[0], lambda _m: None), sink, now


def feed(jump: AutoJump, now: list[float], *frames: np.ndarray, dt: float = 0.1) -> list[str]:
    out = []
    for frame in frames:
        now[0] += dt
        action = jump.on_frame(frame)
        if action:
            out.append(action)
    return out


def test_one_press_per_prompt() -> None:
    jump, sink, now = make()
    assert feed(jump, now, WORLD, *[PROMPT] * 20) == ["jump"]
    assert feed(jump, now, WORLD, PROMPT) == []  # 只有一帧没认出来：还是同一个提示
    assert feed(jump, now, WORLD, WORLD, PROMPT) == ["jump"]  # 消失过：新的一个
    assert feed(jump, now, WORLD, WORLD, PROMPT, dt=0.05) == []  # 离上一次太近
    assert feed(jump, now, PROMPT, dt=0.6) == ["jump"]  # 过了间隔、提示还在：补上
    assert set(sink.keys) == {VK_SPACE}


def test_retries_when_game_was_not_in_front() -> None:
    jump, sink, now = make()
    sink.allow = False
    assert feed(jump, now, PROMPT, PROMPT) == []
    sink.allow = True
    assert feed(jump, now, PROMPT) == ["jump"]


def test_not_in_dialogue() -> None:
    jump, sink, now = make()
    assert feed(jump, now, *[button(load("dialogue_plain"))] * 5) == [] and not sink.keys


def test_engine_toggle() -> None:
    logs: list[str] = []
    cfg = AppConfig()
    engine = Engine(cfg, logs.append)
    assert not cfg.auto_jump.enabled and not engine.status.jump_enabled
    engine.toggle_jump()
    assert cfg.auto_jump.enabled and engine.status.jump_enabled and logs[-1] == "自动跳跃：开"
    assert engine._reset_jump.is_set() and not engine._reset_eat.is_set()
    engine.toggle_all()  # 全关：不管自动跳跃
    assert cfg.auto_jump.enabled and not cfg.auto_eat.enabled
    engine.set_enabled(jump=False)
    engine.toggle_all()  # 全开：也不会把它打开
    assert not cfg.auto_jump.enabled and cfg.auto_eat.enabled


@pytest.mark.parametrize(
    ("hotkeys", "expected"),
    [({}, "F9"), ({"toggle_pick": "F9"}, ""), ({"toggle_jump": ""}, ""), ({"toggle_jump": "J"}, "J")],
)
def test_hotkey_default_does_not_clash(tmp_path: Path, hotkeys: dict[str, str], expected: str) -> None:
    """旧设置里没有这一项：给 F9；F9 已经用了就空着；自己清空 / 改过的照旧。"""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"hotkey_version": 2, "hotkeys": hotkeys}), encoding="utf-8")
    assert AppConfig.load(path).hotkeys.toggle_jump == expected
