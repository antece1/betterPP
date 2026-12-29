"""月卡奖励：认「点击任意位置继续」这类提示字，看到就点。用假的认字器和假的时钟。"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp.monthly_card import CLICK_WAIT, MAX_CLICKS, QUIET_SECONDS, MonthlyCard

FIXTURES = Path(__file__).parent / "fixtures"
FRAME = np.zeros((1440, 2560, 3), np.uint8)
PROMPT_BOX = (320, 570, 160, 26)  # 认字区域里的位置
PROMPT_AT = (2 * (240 + 400), 2 * (60 + 583))  # 2560 画面里该点的地方


class Fake:
    def __init__(self) -> None:
        self.t = 100.0
        self.text: list[tuple[str, tuple[int, int, int, int]]] = []
        self.clicks: list[tuple[int, int]] = []
        self.logs: list[str] = []
        self.reads = 0
        self.card = MonthlyCard(self, self, clock=lambda: self.t, log=self.logs.append)

    def lines(self, _frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        self.reads += 1
        return self.text

    def click(self, x: int, y: int) -> bool:
        self.clicks.append((x, y))
        return True

    def feed(self, seconds: float, frame: np.ndarray = FRAME) -> None:
        end = self.t + seconds
        while self.t < end:
            self.card.on_frame(frame)
            self.t += 0.1


@pytest.mark.parametrize("text", ["点击任意位置继续", "点击空白处领取奖励", "— 点击屏幕继续 —"])
def test_clicks_the_prompt_until_gone(text: str) -> None:
    f = Fake()
    f.text = [(text, PROMPT_BOX)]
    f.feed(CLICK_WAIT + 0.5)
    assert f.clicks == [PROMPT_AT, PROMPT_AT]  # 点完还有一层「获得物品」：接着点
    f.text = []
    f.feed(QUIET_SECONDS + 2)
    assert f.card.done and f.logs[-1] == "月卡奖励领完了"


def test_title_without_prompt_clicks_blank() -> None:
    f = Fake()
    f.text = [("种星月卡每日福利", (270, 82, 260, 40)), ("剩余3天可前往续费", (270, 500, 200, 30))]
    f.feed(0.1)
    assert f.clicks == [(320, 1080)]


@pytest.mark.parametrize(
    "text",
    [
        [("点击任意位置继续", PROMPT_BOX), ("确认购买", (300, 400, 80, 26))],
        [("点击任意位置继续", (320, 100, 160, 26))],  # 不在画面下方
        [("点击地面放置家具", PROMPT_BOX)],
    ],
)
def test_other_text_is_not_clicked(text: list[tuple[str, tuple[int, int, int, int]]]) -> None:
    f = Fake()
    f.text = text
    f.feed(3)
    assert f.clicks == [] and not f.card.done


def test_gives_up_when_click_does_nothing() -> None:
    f = Fake()
    f.text = [("点击任意位置继续", PROMPT_BOX)]
    f.feed(60)
    assert len(f.clicks) == MAX_CLICKS and f.card.done


@pytest.mark.parametrize("name", ["broadcast", "dialogue_plain"])
def test_does_not_read_text_during_dialogue(name: str) -> None:
    f = Fake()
    f.feed(3, cv2.imread(str(FIXTURES / f"{name}.webp")))
    assert f.reads == 0
