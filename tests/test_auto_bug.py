"""半自动捕虫：识别虫子头上的黄色标记、换捕虫网、挥网的节奏。用假的时钟和假的键鼠。

world_bug_marker 是大世界测试图上贴了一块真实截图（虫子 + 黄色标记），tool_wheel_net 是按住 Tab 的工具轮盘截图。
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision
from betterpp.auto_bug import MAX_EQUIP_TRIES, VK_TAB, AutoBug
from betterpp.config import AppConfig, AutoBugConfig

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


MARKER = load("world_bug_marker")
WORLD = load("world_after_pick")
WHEEL = load("tool_wheel_net")
DIALOGUE = load("dialogue_plain")


class FakeSink:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.allow = True
        self.busy = False

    def input_busy(self) -> bool:
        return self.busy

    def left_click(self) -> bool:
        if self.allow:
            self.events.append(("click",))
        return self.allow

    def wheel_select(self, vk: int, center: tuple[int, int], target: tuple[int, int]) -> bool:
        if self.allow:
            self.events.append(("wheel", vk, center, target))
        return self.allow


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make(cfg: AutoBugConfig | None = None) -> tuple[AutoBug, FakeSink, Clock, list[str]]:
    sink, clock, logs = FakeSink(), Clock(), []
    return AutoBug(cfg or AutoBugConfig(enabled=True), sink, clock=clock, log=logs.append), sink, clock, logs


def run(bug: AutoBug, clock: Clock, frames: list[np.ndarray], dt: float = 0.05) -> list[str | None]:
    out = []
    for f in frames:
        clock.t += dt
        out.append(bug.on_frame(f))
    return out


# ---------------------------------------------------------------- 识别


def test_finds_marker() -> None:
    point = vision.find_bug_marker(MARKER)
    assert point is not None
    assert abs(point[0] - 540) <= 6 and abs(point[1] - 214) <= 6


@pytest.mark.parametrize("width", [1280, 1920, 2560])
def test_finds_marker_at_other_sizes(width: int) -> None:
    frame = cv2.resize(MARKER, (width, width * 9 // 16), interpolation=cv2.INTER_CUBIC)
    point = vision.find_bug_marker(frame)
    assert point is not None
    s = width / 1280
    assert abs(point[0] - 540 * s) <= 8 * s and abs(point[1] - 214 * s) <= 8 * s


def test_no_marker_on_tool_wheel() -> None:
    """轮盘上选中的捕虫网也是黄色的圆，但又大又不是圆形标记。"""
    assert vision.find_bug_marker(WHEEL) is None


@pytest.mark.parametrize("path", sorted(p.stem for p in FIXTURES.glob("*.webp") if p.stem != "world_bug_marker"))
def test_no_marker_elsewhere(path: str) -> None:
    """其它测试图（对话、开始界面、络米足迹、手机菜单……）里有不少黄色的圆，都不能认成虫子标记。"""
    assert vision.find_bug_marker(load(path)) is None


# ---------------------------------------------------------------- 流程


def test_equips_net_first() -> None:
    bug, sink, clock, logs = make()
    assert run(bug, clock, [WORLD]) == ["bug-equip"]
    _, vk, center, target = sink.events[0]
    assert vk == VK_TAB
    assert center == vision.scaled_point(WORLD, vision.TOOL_WHEEL_CENTER)
    assert target == vision.scaled_point(WORLD, vision.TOOL_WHEEL_NET)
    assert "捕虫网" in logs[-1]
    # 只换一次
    assert run(bug, clock, [WORLD, WORLD]) == [None, None]
    assert len(sink.events) == 1


def test_no_equip_when_turned_off() -> None:
    bug, sink, clock, _ = make(AutoBugConfig(enabled=True, equip_net=False))
    assert run(bug, clock, [WORLD]) == [None]
    assert sink.events == []


def test_equip_waits_for_world() -> None:
    """对话中不开轮盘，回到大世界再换。"""
    bug, sink, clock, _ = make()
    assert run(bug, clock, [DIALOGUE, DIALOGUE]) == [None, None]
    assert sink.events == []
    assert run(bug, clock, [WORLD]) == ["bug-equip"]


def test_equip_gives_up_after_failing() -> None:
    bug, sink, clock, logs = make()
    sink.allow = False
    run(bug, clock, [WORLD] * (MAX_EQUIP_TRIES + 1))
    assert any("换捕虫网没成功" in line for line in logs)
    sink.allow = True
    clock.t += 5
    assert run(bug, clock, [MARKER, MARKER])[-1] == "bug-swing"  # 换不上照样挥网


def test_swings_when_marker_is_stable() -> None:
    bug, sink, clock, logs = make(AutoBugConfig(enabled=True, equip_net=False))
    assert run(bug, clock, [MARKER, MARKER]) == ["bug-settling", "bug-swing"]
    assert sink.events == [("click",)]
    assert logs[-1].startswith("看到虫子头上的黄色标记 (")


def test_one_frame_marker_is_ignored() -> None:
    bug, sink, clock, _ = make(AutoBugConfig(enabled=True, equip_net=False))
    run(bug, clock, [MARKER, WORLD, MARKER, WORLD])
    assert sink.events == []


def test_swings_again_after_interval() -> None:
    cfg = AutoBugConfig(enabled=True, equip_net=False, interval_ms=1000)
    bug, sink, clock, logs = make(cfg)
    run(bug, clock, [MARKER] * 10)  # 0.5 秒
    assert len(sink.events) == 1
    run(bug, clock, [MARKER] * 14)  # 又过了 0.7 秒（第一次挥网在第 2 帧）
    assert len(sink.events) == 2
    assert "（第 2 次）" in logs[-1]


def test_marker_gone_resets_count() -> None:
    bug, _sink, clock, logs = make(AutoBugConfig(enabled=True, equip_net=False))
    run(bug, clock, [MARKER, MARKER, WORLD])
    assert logs[-1] == "黄色标记没了"
    clock.t += 2
    run(bug, clock, [MARKER, MARKER])
    assert "第 2 次" not in logs[-1]


def test_waits_for_equip_before_swinging() -> None:
    """刚换完网（轮盘刚收起）不马上挥。"""
    bug, _sink, clock, _ = make(AutoBugConfig(enabled=True, interval_ms=1200))
    assert run(bug, clock, [MARKER]) == ["bug-equip"]
    assert run(bug, clock, [MARKER, MARKER]) == ["bug-settling", None]
    clock.t += 1.2
    assert run(bug, clock, [MARKER]) == ["bug-swing"]


def test_not_in_dialogue(monkeypatch: pytest.MonkeyPatch) -> None:
    """不在大世界（对话中）就算看到标记也不挥：让识别「看到」标记，只靠大世界检查拦住。"""
    monkeypatch.setattr(vision, "find_bug_marker", lambda _f: (640, 360))
    assert not vision.world_ui_visible(DIALOGUE)
    bug, sink, clock, _ = make(AutoBugConfig(enabled=True, equip_net=False))
    assert run(bug, clock, [DIALOGUE] * 3) == [None] * 3
    assert sink.events == []
    assert run(bug, clock, [WORLD, WORLD])[-1] == "bug-swing"  # 同样「看到」标记，回到大世界就挥


def test_waits_while_player_holds_keys() -> None:
    """玩家按着 Tab（轮盘开着）/ Alt 等：不换网、不挥网，也不算换网失败。"""
    bug, sink, clock, _ = make()
    sink.busy = True
    assert run(bug, clock, [WORLD] * (MAX_EQUIP_TRIES + 2)) == [None] * (MAX_EQUIP_TRIES + 2)
    assert sink.events == [] and bug._equip_tries == 0
    sink.busy = False
    assert run(bug, clock, [WORLD]) == ["bug-equip"]
    clock.t += 2
    sink.busy = True
    assert run(bug, clock, [MARKER] * 5) == [None] * 5
    sink.busy = False
    assert run(bug, clock, [MARKER, MARKER]) == ["bug-settling", "bug-swing"]


def test_not_sent_when_sink_refuses() -> None:
    bug, sink, clock, logs = make(AutoBugConfig(enabled=True, equip_net=False))
    sink.allow = False
    assert run(bug, clock, [MARKER, MARKER, MARKER]) == ["bug-settling", None, None]
    assert logs == []


def test_reset_equips_again() -> None:
    bug, sink, clock, _ = make()
    run(bug, clock, [WORLD])
    bug.reset()
    assert run(bug, clock, [WORLD]) == ["bug-equip"]
    assert len(sink.events) == 2


# ---------------------------------------------------------------- 设置 / 引擎


def test_config_defaults_and_load(tmp_path: Path) -> None:
    import json

    cfg = AppConfig()
    assert (cfg.auto_bug.enabled, cfg.auto_bug.equip_net, cfg.hotkeys.toggle_bug) == (False, True, "")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"auto_bug": {"enabled": True, "interval_ms": 1}}), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert cfg.auto_bug.enabled and cfg.auto_bug.interval_ms == 50


def test_engine_toggle_bug_resets_and_is_not_in_toggle_all() -> None:
    from betterpp.engine import Engine

    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine.toggle_bug()
    assert engine.config.auto_bug.enabled and engine.status.bug_enabled
    assert engine._reset_bug.is_set() and logs[-1] == "半自动捕虫：开"
    engine.toggle_all()  # 其它三个开着 → 全关，捕虫不动
    assert not engine.config.auto_dialogue.enabled
    assert engine.config.auto_bug.enabled
