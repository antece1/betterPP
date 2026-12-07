"""半自动烹饪：认菜谱界面（左边三列卡片）、「开始烹饪」按钮、和煦花果茶卡片，以及「点菜 → 开始 → 点跳过」的循环。

cook_recipe_tea 是烹饪台菜谱界面的截图（和煦花果茶选中、按钮是黄的）。
没选菜（没有按钮）、灰按钮、找不到茶、画面变暗这几种画面是在它上面改出来的。用假的时钟、假的键鼠、假的 OCR。
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision
from betterpp.config import AppConfig
from betterpp.cook import (
    BACK_SECONDS,
    GONE_SECONDS,
    GREY_SECONDS,
    IDLE_TIMEOUT,
    MAX_SELECT_CLICKS,
    MAX_SKIP,
    MAX_START_CLICKS,
    NO_SCREEN_SECONDS,
    SELECT_WAIT,
    SKIP_DELAY,
    SKIP_INTERVAL,
    START_WAIT,
    VK_ESCAPE,
    AutoCook,
)
from betterpp.engine import Engine

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


COOK = load("cook_recipe_tea")
WORLD = load("world_after_pick")
ANIM = load("black_screen")  # 菜谱界面不见了、也不是大世界：在放做菜动画
BUTTON = (1025, 625, 1260, 700)  # 1280x720 坐标，「开始烹饪」按钮


def _grey_button() -> np.ndarray:
    frame = COOK.copy()
    x0, y0, x1, y1 = BUTTON
    grey = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    frame[y0:y1, x0:x1] = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    return frame


def _no_button() -> np.ndarray:
    """刚打开菜谱界面、还没选菜：右下角没有「开始烹饪」。"""
    frame = COOK.copy()
    x0, y0, x1, y1 = BUTTON
    frame[y0:y1, x0:x1] = (90, 80, 60)
    return frame


def _no_tea() -> np.ndarray:
    frame = _no_button()
    frame[95:235, 170:290] = (200, 190, 150)  # 把茶的卡片涂掉
    return frame


GREY = _grey_button()
NO_BUTTON = _no_button()
NO_TEA = _no_tea()
DIM = (COOK * 0.5).astype(np.uint8)  # 回到菜谱界面时的淡入 / 盖着弹窗
TEA = (230, 147)
START = (1172, 667)
SKIP = (1165, 35)


# ------------------------------------------------------------ 识别


@pytest.mark.parametrize("width", [1280, 1920, 2560])
def test_recipe_screen_found_at_any_size(width: int) -> None:
    frame = cv2.resize(COOK, (width, width * 9 // 16), interpolation=cv2.INTER_CUBIC)
    s = width / 1280
    assert vision.recipe_screen(frame)
    assert len(vision.recipe_cards(frame)) == 10  # 三列，最下面一行露出一截
    button = vision.cook_start_button(frame)
    assert button is not None and button.enabled
    assert abs(button.point[0] - START[0] * s) <= 4 * s and abs(button.point[1] - START[1] * s) <= 4 * s
    tea = vision.find_recipe(frame, "tea")
    assert tea is not None
    assert abs(tea[0] - TEA[0] * s) <= 4 * s and abs(tea[1] - TEA[1] * s) <= 4 * s
    assert all(type(v) is int for v in (*button.point, *tea))  # numpy 的整数传给 SetCursorPos 会报错


def test_recipe_screen_without_button() -> None:
    assert vision.recipe_screen(NO_BUTTON)
    assert vision.cook_start_button(NO_BUTTON) is None
    assert vision.find_recipe(NO_BUTTON, "tea") == TEA


def test_grey_button_is_not_enabled() -> None:
    button = vision.cook_start_button(GREY)
    assert button is not None and not button.enabled


def test_tea_not_confused_with_other_cup() -> None:
    assert vision.find_recipe(NO_TEA, "tea") is None  # 下面一行还有一杯很像的，不能认成茶


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.webp")), ids=lambda p: p.stem)
def test_no_recipe_screen_on_other_fixtures(path: Path) -> None:
    if path.stem.startswith("cook_"):
        return
    frame = load(path.stem)
    assert not vision.recipe_screen(frame)
    assert vision.cook_start_button(frame) is None
    assert vision.find_recipe(frame, "tea") is None


def test_ocr_finds_skip_text() -> None:
    pil = pytest.importorskip("PIL.Image")
    draw_mod = pytest.importorskip("PIL.ImageDraw")
    font_mod = pytest.importorskip("PIL.ImageFont")
    from betterpp.ocr import RapidOcrReader, ocr_available

    font_path = Path("C:/Windows/Fonts/msyhbd.ttc")
    if not ocr_available() or not font_path.exists():
        pytest.skip("没装 OCR 或者没有中文字体")
    img = pil.new("RGB", (2560, 1440), (60, 30, 20))
    draw = draw_mod.Draw(img)
    draw.text((2192, 45), "Esc", font=font_mod.truetype(str(font_path), 30), fill=(230, 230, 230))
    draw.text((2290, 38), "跳过", font=font_mod.truetype(str(font_path), 44), fill=(240, 235, 200))
    frame = np.ascontiguousarray(np.array(img)[:, :, ::-1])
    reader = RapidOcrReader()
    point = reader.find(frame, (0, 0, 2560, 300), "跳过")
    assert point is not None and 2280 <= point[0] <= 2390 and 40 <= point[1] <= 100
    assert reader.find(frame, (0, 0, 1200, 300), "跳过") is None


# ------------------------------------------------------------ 循环


class FakeSink:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.allow = True

    def click(self, x: int, y: int) -> bool:
        if self.allow:
            self.events.append(("click", x, y))
        return self.allow

    def press_key(self, vk: int) -> bool:
        if self.allow:
            self.events.append(("key", vk))
        return self.allow


class FakeOcr:
    """在上面一条里找「跳过」：found 为 None 时找不到。"""

    def __init__(self, found: tuple[int, int] | None = SKIP) -> None:
        self.found = found
        self.calls: list[tuple] = []

    def __call__(self, frame: np.ndarray, box: tuple[int, int, int, int], text: str) -> tuple[int, int] | None:
        self.calls.append((box, text))
        return self.found


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make(max_times: int = 0, ocr: FakeOcr | None = None) -> tuple[AutoCook, FakeSink, Clock, list[str]]:
    sink, clock, logs = FakeSink(), Clock(), []
    cook = AutoCook(sink, max_times=max_times, find_text=ocr or FakeOcr(), clock=clock, log=logs.append)
    return cook, sink, clock, logs


def feed(cook: AutoCook, clock: Clock, frame: np.ndarray, seconds: float, step: float = 0.1) -> list[str]:
    actions = []
    end = clock.t + seconds - 1e-9
    while clock.t < end and not cook.done:
        action = cook.on_frame(frame)
        if action:
            actions.append(action)
        clock.t += step
    return actions


def start_round(cook: AutoCook, clock: Clock, before: np.ndarray = NO_BUTTON) -> None:
    """点茶 → 按钮出来了点开始 → 菜谱界面不见了，点「跳过」。"""
    assert feed(cook, clock, before, 0.1) == ["cook-select"]
    assert feed(cook, clock, COOK, SELECT_WAIT + 0.1) == ["cook-start"]
    assert feed(cook, clock, ANIM, GONE_SECONDS + SKIP_DELAY + 0.3) == ["cook-skip"]
    assert cook.step == "cooking"


def test_full_round_clicks_tea_start_then_skip() -> None:
    cook, sink, clock, logs = make()
    start_round(cook, clock)
    assert sink.events == [("click", *TEA), ("click", *START), ("click", *SKIP)]
    assert feed(cook, clock, COOK, BACK_SECONDS + 0.2) == ["cook-select"]  # 回来了：做好一份，接着点茶
    assert cook.cooked == 1
    assert any("点菜谱「和煦花果茶」 (230,147)" in line for line in logs)
    assert any("点「跳过」 (1165,35)" in line for line in logs)


def test_cooks_until_button_turns_grey() -> None:
    cook, _, clock, logs = make()
    start_round(cook, clock)
    feed(cook, clock, COOK, BACK_SECONDS + 0.2)
    feed(cook, clock, COOK, SELECT_WAIT + 0.1)  # 第二份：点开始
    feed(cook, clock, ANIM, GONE_SECONDS + SKIP_DELAY + 0.3)
    feed(cook, clock, GREY, BACK_SECONDS + SELECT_WAIT + GREY_SECONDS + 0.5)  # 回来点了茶，按钮灰了：材料不够
    assert cook.done and cook.ok and cook.cooked == 2
    assert "灰的" in logs[-1] and "一共做了 2 份和煦花果茶" in logs[-1]


def test_stops_after_max_times() -> None:
    cook, sink, clock, logs = make(max_times=1)
    start_round(cook, clock)
    feed(cook, clock, COOK, 1.0)
    assert cook.done and cook.ok and cook.cooked == 1
    assert sink.events[-1] == ("click", *SKIP)  # 做够了就不再点茶
    assert "做够了" in logs[-1]


def test_ocr_miss_does_not_press_esc() -> None:
    """OCR 没找到「跳过」：不按 Esc（菜谱界面上按 Esc 会把烹饪台关掉），过一会儿再找。"""
    cook, sink, clock, logs = make(ocr=FakeOcr(found=None))
    assert feed(cook, clock, NO_BUTTON, 0.1) == ["cook-select"]
    assert feed(cook, clock, COOK, SELECT_WAIT + 0.1) == ["cook-start"]
    feed(cook, clock, ANIM, GONE_SECONDS + SKIP_DELAY + SKIP_INTERVAL + 0.3)
    assert sink.events == [("click", *TEA), ("click", *START)]
    assert "没找到「跳过」" in logs[-1] and cook._skips == 2
    feed(cook, clock, ANIM, SKIP_INTERVAL * MAX_SKIP)
    assert cook.done and not cook.ok and "找了 5 次" in logs[-1]


def test_no_ocr_presses_esc() -> None:
    sink, clock, logs = FakeSink(), Clock(), []
    cook = AutoCook(sink, find_text=None, clock=clock, log=logs.append)
    start_round(cook, clock)
    assert sink.events[-1] == ("key", VK_ESCAPE) and "没装 OCR" in logs[-1]


def test_skips_again_until_back_then_gives_up() -> None:
    cook, sink, clock, _ = make()
    start_round(cook, clock)
    actions = feed(cook, clock, ANIM, SKIP_INTERVAL * (MAX_SKIP - 1) + 0.5)
    assert actions == ["cook-skip"] * (MAX_SKIP - 1)
    feed(cook, clock, ANIM, SKIP_INTERVAL + 0.5)
    assert cook.done and not cook.ok
    assert sink.events.count(("click", *SKIP)) == MAX_SKIP


def test_no_skip_or_esc_once_recipe_screen_is_back() -> None:
    """回到菜谱界面后不能再按 Esc / 点跳过：Esc 会把烹饪台关掉。"""
    cook, sink, clock, _ = make()
    start_round(cook, clock)
    feed(cook, clock, COOK, SKIP_INTERVAL * 3)
    skips = [e for e in sink.events if e in (("click", *SKIP), ("key", VK_ESCAPE))]
    assert len(skips) == 1


def test_dim_frames_on_return_do_not_stop() -> None:
    """回到菜谱界面时淡入 / 盖着弹窗变暗：按钮会被认成灰的，不能当成做不了。"""
    cook, sink, clock, _ = make()
    start_round(cook, clock)
    assert vision.find_recipe(DIM, "tea") is not None and not vision.recipe_screen(DIM)
    feed(cook, clock, DIM, SKIP_INTERVAL * 3)  # 变暗了好一会儿：不再点跳过、不按 Esc
    assert sink.events.count(("click", *SKIP)) == 1 and ("key", VK_ESCAPE) not in sink.events
    assert feed(cook, clock, COOK, BACK_SECONDS + 0.2) == ["cook-select"]
    feed(cook, clock, GREY, SELECT_WAIT + GREY_SECONDS / 2)  # 按钮灰了一下又好了
    assert feed(cook, clock, COOK, 0.2) == ["cook-start"]
    assert not cook.done and cook.cooked == 1


def test_one_missing_frame_after_card_click_is_not_cooking() -> None:
    cook, sink, clock, _ = make()
    assert feed(cook, clock, NO_BUTTON, 0.1) == ["cook-select"]
    feed(cook, clock, ANIM, 0.1)  # 选菜时画面闪了一帧
    assert feed(cook, clock, COOK, SELECT_WAIT + 0.1) == ["cook-start"]
    assert cook.cooked == 0 and cook.step == "started"
    assert ("key", VK_ESCAPE) not in sink.events


def test_one_missing_frame_after_start_click_is_not_cooking() -> None:
    cook, sink, clock, logs = make()
    feed(cook, clock, NO_BUTTON, 0.1)
    feed(cook, clock, COOK, SELECT_WAIT + 0.1)
    feed(cook, clock, ANIM, 0.1)  # 点开始时按钮按下去闪了一帧
    actions = feed(cook, clock, COOK, START_WAIT * MAX_START_CLICKS + 0.5)
    assert actions == ["cook-start"] * (MAX_START_CLICKS - 1)
    assert cook.done and not cook.ok and cook.cooked == 0
    assert "都没反应" in logs[-1]
    assert not [e for e in sink.events if e[0] == "key"]


def test_grey_button_before_our_recipe_is_selected_is_ignored() -> None:
    """打开时选着别的菜、按钮是灰的：先点我们的菜，再看按钮。"""
    cook, sink, clock, _ = make()
    assert feed(cook, clock, GREY, 0.5) == ["cook-select"]
    assert sink.events == [("click", *TEA)]
    assert feed(cook, clock, COOK, SELECT_WAIT) == ["cook-start"]


def test_button_never_appears_after_card_click() -> None:
    cook, _sink, clock, logs = make()
    actions = feed(cook, clock, NO_BUTTON, (SELECT_WAIT + 0.1) * MAX_SELECT_CLICKS + 0.5)
    assert actions == ["cook-select"] * MAX_SELECT_CLICKS
    assert cook.done and not cook.ok
    assert "没出现「开始烹饪」按钮" in logs[-1]


def test_recipe_not_visible_stops() -> None:
    cook, sink, clock, logs = make()
    feed(cook, clock, NO_TEA, 0.5)
    assert cook.done and not cook.ok and sink.events == []
    assert "没看到和煦花果茶" in logs[-1]


def test_not_at_cooking_table() -> None:
    cook, sink, clock, logs = make()
    feed(cook, clock, WORLD, GONE_SECONDS + 0.3)
    assert cook.done and not cook.ok and sink.events == []
    assert "先走到烹饪台" in logs[-1]
    cook, sink, clock, logs = make()
    feed(cook, clock, ANIM, NO_SCREEN_SECONDS + 0.5)
    assert cook.done and not cook.ok and sink.events == []


def test_back_to_world_stops() -> None:
    cook, _, clock, logs = make()
    start_round(cook, clock)
    feed(cook, clock, WORLD, GONE_SECONDS + 0.3)  # 玩家自己把烹饪台关了
    assert cook.done and not cook.ok
    assert "回到了大世界" in logs[-1]


def test_click_refused_retries_next_frame() -> None:
    cook, sink, clock, _ = make()
    sink.allow = False  # 游戏不在前台
    assert feed(cook, clock, NO_BUTTON, 0.5) == []
    assert cook.step == "select" and not cook.done
    sink.allow = True
    assert feed(cook, clock, NO_BUTTON, 0.1) == ["cook-select"]


def test_time_in_background_does_not_count_as_stuck() -> None:
    cook, _, clock, _ = make()
    feed(cook, clock, NO_BUTTON, 0.1)
    clock.t += IDLE_TIMEOUT * 3  # 游戏切到后台，引擎不送帧
    assert feed(cook, clock, COOK, SELECT_WAIT + 0.2) == ["cook-start"]
    assert not cook.done


def test_background_right_after_start_counts_the_portion() -> None:
    """点完「开始烹饪」马上切走游戏，回来时已经做完了：不能当成没反应再点一次，份数上限照样管用。"""
    cook, sink, clock, _logs = make(max_times=1)
    feed(cook, clock, NO_BUTTON, 0.1)
    assert feed(cook, clock, COOK, SELECT_WAIT + 0.1) == ["cook-start"]
    clock.t += 10  # 游戏在后台，引擎不送帧
    feed(cook, clock, COOK, BACK_SECONDS + 0.3)
    assert cook.done and cook.ok and cook.cooked == 1
    assert sink.events.count(("click", *START)) == 1


def test_stuck_off_screen_before_start_stops() -> None:
    cook, _, clock, logs = make()
    feed(cook, clock, NO_BUTTON, 0.1)
    feed(cook, clock, ANIM, IDLE_TIMEOUT + 1)  # 点了菜以后画面一直不对：不点不按，超时停下
    assert cook.done and not cook.ok
    assert "卡住了" in logs[-1]


# ------------------------------------------------------------ 引擎


def test_engine_cook_request_without_window() -> None:
    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine.toggle_cook()
    engine._check_cook()
    assert engine._cook is None and not engine.status.cooking
    assert logs[-1] == "没找到游戏窗口，没法烹饪"


def test_engine_cook_claim_and_start_exclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp import win32

    monkeypatch.setattr(win32, "is_foreground", lambda _hwnd: True)
    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine._hwnd = 1234
    engine.cook()
    engine._check_cook()
    assert engine.status.cooking and engine._cook is not None
    assert "开始半自动烹饪：和煦花果茶，做到做不了为止" in logs[-1]
    engine.claim_footprint()
    engine._check_claim()
    assert engine._claim is None and "先停下烹饪" in logs[-1]
    engine.quick_start()
    engine._check_start()
    assert engine._enter is None and "先停下烹饪再启动游戏" in logs[-1]
    engine.toggle_cook()  # 正在做：停下
    engine._check_cook()
    assert engine._cook is None and not engine.status.cooking
    assert logs[-1] == "已停止半自动烹饪，一共做了 0 份"
