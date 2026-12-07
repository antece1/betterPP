"""自动拾取流程：用假的时钟和假的键鼠，看每帧做了什么。"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision
from betterpp.auto_pick import VK_F, AutoPick
from betterpp.config import AutoPickConfig

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


PICK = load("world_prompt_pick_grass")
EMPTY = load("world_after_pick")
INSPECT = load("world_prompt_inspect")


def with_extra_text(frame: np.ndarray) -> np.ndarray:
    """在「拾取」后面画两块浅色「字」，当作「拾取雪球」这种长提示。"""
    frame = frame.copy()
    s = vision.scale_of(frame)
    for x in (1890, 1930):
        cv2.rectangle(frame, (round(x * s), round(872 * s)), (round((x + 30) * s), round(905 * s)), (206, 237, 242), -1)
    return frame


LONG = with_extra_text(PICK)


class FakeSink:
    def __init__(self) -> None:
        self.keys: list[int] = []
        self.holds: list[float] = []  # 每次按 F 按了多久（0 = 点一下）
        self.allow = True
        self.hold_ok = True  # False：长按中途被打断

    def press_key(self, vk: int) -> bool:
        if self.allow:
            self.keys.append(vk)
            self.holds.append(0)
        return self.allow

    def hold_key(self, vk: int, seconds: float) -> bool:
        if not self.allow:
            return False
        self.keys.append(vk)
        self.holds.append(seconds)
        return self.hold_ok

    def click(self, x: int, y: int) -> bool:
        raise AssertionError("自动拾取不该点鼠标")


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class FakeReader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def read(self, frame: np.ndarray, rect: vision.Rect) -> str:
        self.calls += 1
        return self.text


def make(cfg: AutoPickConfig | None = None, reader=None) -> tuple[AutoPick, FakeSink, FakeClock, list[str]]:
    sink, clock, logs = FakeSink(), FakeClock(), []
    ap = AutoPick(cfg or AutoPickConfig(), sink, reader=reader, clock=clock, log=logs.append)
    return ap, sink, clock, logs


def run(ap: AutoPick, clock: FakeClock, frames: list[np.ndarray], dt: float = 0.05) -> list[str | None]:
    out = []
    for f in frames:
        clock.t += dt
        out.append(ap.on_frame(f))
    return out


def test_presses_f_once_after_prompt_is_stable() -> None:
    ap, sink, clock, logs = make()
    assert run(ap, clock, [PICK, PICK]) == ["pick-settling", "pick"]
    assert sink.keys == [VK_F]
    assert logs == ["自动拾取：拾取（长按 F 1000 ms）"]
    # 提示还在，但没到 repress_ms：不再按
    assert run(ap, clock, [PICK] * 5) == [None] * 5
    assert sink.keys == [VK_F]


def test_presses_again_when_prompt_stays() -> None:
    ap, sink, clock, _ = make(AutoPickConfig(repress_ms=400))
    run(ap, clock, [PICK, PICK])
    run(ap, clock, [PICK] * 7)  # 0.35 秒
    assert len(sink.keys) == 1
    assert run(ap, clock, [PICK], dt=0.1) == ["pick"]  # 0.45 秒
    assert len(sink.keys) == 2


def test_next_item_after_prompt_disappears() -> None:
    # 花丛里下一朵花：提示消失一帧，又出现在同一个位置
    ap, sink, clock, _ = make()
    run(ap, clock, [PICK, PICK, EMPTY, PICK, PICK], dt=0.1)
    assert len(sink.keys) == 2


def test_single_frame_prompt_is_not_pressed() -> None:
    ap, sink, clock, _ = make()
    run(ap, clock, [PICK, EMPTY, PICK, EMPTY])
    assert sink.keys == []


def test_stable_checks_one_presses_immediately() -> None:
    ap, sink, clock, _ = make(AutoPickConfig(stable_checks=1))
    assert run(ap, clock, [PICK]) == ["pick"]
    assert sink.keys == [VK_F]


def test_min_gap_between_presses() -> None:
    ap, sink, clock, _ = make(AutoPickConfig(stable_checks=1))
    run(ap, clock, [PICK, EMPTY, PICK], dt=0.05)
    assert len(sink.keys) == 1  # 第二次离上次只有 0.1 秒
    run(ap, clock, [PICK], dt=0.1)
    assert len(sink.keys) == 2


@pytest.mark.parametrize("name", ["world_prompt_inspect", "world_prompt_npc", "world_prompt_npc_long_name"])
def test_other_prompts_never_pressed(name: str) -> None:
    ap, sink, clock, _ = make()
    run(ap, clock, [load(name)] * 20)
    assert sink.keys == []


def test_dialogue_never_pressed() -> None:
    ap, sink, clock, _ = make()
    run(ap, clock, [load("dialogue_plain"), load("dialogue_two_options")] * 5)
    assert sink.keys == []


def test_switch_from_inspect_to_pick() -> None:
    ap, sink, clock, _ = make()
    run(ap, clock, [INSPECT, INSPECT, PICK, PICK])
    assert len(sink.keys) == 1


def test_not_sent_when_sink_refuses() -> None:
    # 游戏不在前台 / 已经关掉自动拾取：sink 不发，回到前台后照样能按
    ap, sink, clock, logs = make()
    sink.allow = False
    assert run(ap, clock, [PICK, PICK, PICK]) == ["pick-settling", None, None]
    assert logs == []
    sink.allow = True
    assert run(ap, clock, [PICK]) == ["pick"]


def test_long_text_without_ocr_is_skipped() -> None:
    ap, sink, clock, logs = make()
    assert run(ap, clock, [LONG] * 4)[-1] == "pick-unread"
    assert sink.keys == []
    assert len(logs) == 1  # 同一句只记一次


def test_long_text_blacklisted() -> None:
    reader = FakeReader("拾取雪球")
    ap, sink, clock, logs = make(reader=reader)
    assert run(ap, clock, [LONG] * 6)[-1] == "pick-blocked"
    assert sink.keys == []
    assert reader.calls == 1  # 同一张图不重复 OCR
    assert len(logs) == 1


def test_long_text_not_blacklisted_is_picked() -> None:
    ap, sink, clock, logs = make(reader=FakeReader("拾取海贝壳"))
    run(ap, clock, [LONG, LONG])
    assert sink.keys == [VK_F]
    assert logs == ["自动拾取：拾取海贝壳（长按 F 1000 ms）"]


def test_ocr_error_counts_as_unread() -> None:
    class Broken:
        def read(self, frame: np.ndarray, rect: vision.Rect) -> str:
            raise RuntimeError("boom")

    ap, sink, clock, _ = make(reader=Broken())
    assert run(ap, clock, [LONG, LONG])[-1] == "pick-unread"
    assert sink.keys == []


def test_reset_rearms() -> None:
    ap, sink, clock, _ = make()
    run(ap, clock, [PICK, PICK])
    ap.reset()
    run(ap, clock, [PICK, PICK])
    assert len(sink.keys) == 2


def test_long_press_by_default() -> None:
    ap, sink, clock, logs = make()
    run(ap, clock, [PICK, PICK])
    assert sink.keys == [VK_F] and sink.holds == [1.0]
    assert logs[-1] == "自动拾取：拾取（长按 F 1000 ms）"


def test_tap_when_long_press_off() -> None:
    ap, sink, clock, logs = make(AutoPickConfig(long_press=False))
    run(ap, clock, [PICK, PICK])
    assert sink.holds == [0] and logs[-1] == "自动拾取：拾取"


def test_hold_ms_setting() -> None:
    ap, sink, clock, _ = make(AutoPickConfig(hold_ms=1500))
    run(ap, clock, [PICK, PICK])
    assert sink.holds == [1.5]


def test_interrupted_hold_is_retried() -> None:
    """长按到一半被打断（切走了 / 关掉了）：不算捡过，下次看到还按。"""
    ap, sink, clock, logs = make()
    sink.hold_ok = False
    assert run(ap, clock, [PICK, PICK]) == ["pick-settling", None]
    assert logs == []
    sink.hold_ok = True
    assert run(ap, clock, [PICK])[-1] == "pick"
    assert len(sink.holds) == 2


def test_repress_counts_from_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """长按要时间：再按的间隔从松开算起，不从按下算。"""
    ap, sink, clock, _ = make()

    def hold(vk: int, seconds: float) -> bool:
        sink.keys.append(vk)
        clock.t += seconds  # 按住期间时间在走
        return True

    monkeypatch.setattr(sink, "hold_key", hold)
    run(ap, clock, [PICK, PICK])
    released = clock.t
    assert ap._last_press == released
