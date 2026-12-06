"""自动对话流程：用假的时钟和假的键鼠，看每帧做了什么。"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision
from betterpp.auto_dialogue import VK_F, VK_SPACE, AutoDialogue
from betterpp.config import ADVANCE_CLICK, ADVANCE_F, OPTION_LAST, OPTION_NONE, AutoDialogueConfig

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    return cv2.imread(str(FIXTURES / f"{name}.webp"))


class FakeSink:
    def __init__(self) -> None:
        self.events: list[tuple] = []

    def press_key(self, vk: int) -> None:
        self.events.append(("key", vk))

    def click(self, x: int, y: int) -> None:
        self.events.append(("click", x, y))


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class FakeReader:
    def __init__(self, texts: dict[int, str]) -> None:
        self.texts = texts

    def read(self, frame: np.ndarray, rect: vision.Rect) -> str:
        return self.texts[rect.y]


def make(cfg: AutoDialogueConfig | None = None, reader=None) -> tuple[AutoDialogue, FakeSink, FakeClock]:
    sink, clock = FakeSink(), FakeClock()
    ad = AutoDialogue(
        cfg or AutoDialogueConfig(), sink, reader=reader, clock=clock, sleep=lambda _: None, log=lambda _: None
    )
    return ad, sink, clock


def step(ad: AutoDialogue, clock: FakeClock, frame: np.ndarray, dt: float = 0.25) -> str | None:
    clock.t += dt
    return ad.on_frame(frame)


def test_advances_with_space_by_default() -> None:
    ad, sink, clock = make()
    assert step(ad, clock, load("dialogue_plain")) == "advance"
    assert sink.events == [("key", VK_SPACE)]


def test_throttled_to_interval() -> None:
    ad, sink, clock = make()
    frame = load("dialogue_plain")
    step(ad, clock, frame)
    # 50ms 后的下一帧不处理（200ms 最多处理一次）
    assert step(ad, clock, frame, dt=0.05) is None
    assert len(sink.events) == 1


@pytest.mark.parametrize(("mode", "expected"), [(ADVANCE_F, ("key", VK_F)), (ADVANCE_CLICK, "click")])
def test_advance_modes(mode: str, expected) -> None:
    ad, sink, clock = make(AutoDialogueConfig(advance=mode))
    step(ad, clock, load("dialogue_plain"))
    assert sink.events[0] == expected or sink.events[0][0] == expected


def test_nothing_outside_dialogue() -> None:
    ad, sink, clock = make()
    for name in ("world_beach", "world_two_interact_prompts", "catch_popup", "black_screen"):
        assert step(ad, clock, load(name)) is None
    assert sink.events == []


def test_picks_first_option_after_it_settles() -> None:
    ad, sink, clock = make()
    frame = load("dialogue_two_options")
    first = vision.analyze(frame).options[0]
    # 第一次看到选项先等一等，不点也不按空格
    assert step(ad, clock, frame) == "options-settling"
    assert sink.events == []
    assert step(ad, clock, frame) == "option 0"
    assert sink.events == [("click", *first.rect.center)]


def test_after_option_delay() -> None:
    ad, _sink, clock = make()
    frame = load("dialogue_two_options")
    step(ad, clock, frame)
    step(ad, clock, frame)
    # 点完 600ms 内不再操作
    assert step(ad, clock, load("dialogue_plain"), dt=0.3) is None
    assert step(ad, clock, load("dialogue_plain"), dt=0.4) == "advance"


def test_last_option_mode() -> None:
    ad, sink, clock = make(AutoDialogueConfig(option_mode=OPTION_LAST))
    frame = load("dialogue_two_options")
    last = vision.analyze(frame).options[-1]
    step(ad, clock, frame)
    assert step(ad, clock, frame) == "option 1"
    assert sink.events == [("click", *last.rect.center)]


def test_none_mode_never_clicks_or_advances_over_options() -> None:
    ad, sink, clock = make(AutoDialogueConfig(option_mode=OPTION_NONE))
    frame = load("dialogue_two_options")
    for _ in range(5):
        step(ad, clock, frame)
    assert sink.events == []


def _reader_for(frame: np.ndarray, texts: list[str]) -> FakeReader:
    opts = vision.analyze(frame).options
    return FakeReader({o.rect.y: t for o, t in zip(opts, texts, strict=True)})


def test_priority_keyword_wins() -> None:
    frame = load("dialogue_two_options")
    reader = _reader_for(frame, ["先等我安置好海鱼！", "想看，也不是不行。"])
    ad, _sink, clock = make(AutoDialogueConfig(priority_keywords=["想看"]), reader=reader)
    step(ad, clock, frame)
    assert step(ad, clock, frame) == "option 1"


def test_pause_keyword_stops() -> None:
    frame = load("dialogue_two_options")
    reader = _reader_for(frame, ["聊一聊", "再见"])
    ad, sink, clock = make(reader=reader)
    step(ad, clock, frame)
    assert step(ad, clock, frame) == "options-paused"
    assert sink.events == []


def test_ocr_disabled_ignores_reader() -> None:
    frame = load("dialogue_two_options")
    reader = _reader_for(frame, ["聊一聊", "再见"])
    ad, _sink, clock = make(AutoDialogueConfig(ocr_enabled=False), reader=reader)
    step(ad, clock, frame)
    assert step(ad, clock, frame) == "option 0"


def test_loop_guard_stops_after_repeated_same_options() -> None:
    ad, sink, clock = make(AutoDialogueConfig(option_loop_limit=3))
    frame = load("dialogue_two_options")
    results = []
    for _ in range(4):
        step(ad, clock, frame, dt=1.0)
        results.append(step(ad, clock, frame, dt=1.0))
    assert results[:3] == ["option 0"] * 3
    assert results[3] == "options-loop"
    clicks = [e for e in sink.events if e[0] == "click"]
    assert len(clicks) == 3


def test_black_screen_click_only_shortly_after_dialogue() -> None:
    black = load("black_screen").copy()
    # 测试图是纯黑（加载），做一张一半黑的
    black[:, : black.shape[1] // 3] = 120
    ad, _sink, clock = make(AutoDialogueConfig(click_black_screen=True))
    assert step(ad, clock, black) is None  # 没对话过
    step(ad, clock, load("dialogue_plain"))
    assert step(ad, clock, black) == "black"
    # 1.2 秒内不重复点
    assert step(ad, clock, black, dt=0.5) is None
    # 对话结束超过 10 秒不点
    clock.t += 11
    assert step(ad, clock, black) is None


def test_black_screen_off_by_default() -> None:
    black = load("black_screen").copy()
    black[:, : black.shape[1] // 3] = 120
    ad, _sink, clock = make()
    step(ad, clock, load("dialogue_plain"))
    assert step(ad, clock, black) is None
