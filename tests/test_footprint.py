"""领取络米足迹：手机菜单 / 足迹页面的识别、领奖流程、引擎里的开始 / 停止 / 进游戏后自动领。"""

import ctypes
from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision
from betterpp.config import AppConfig
from betterpp.engine import Engine
from betterpp.footprint import (
    CARD_WAIT,
    CLOSED_SECONDS,
    EMPTY_SECONDS,
    HARD_TIMEOUT,
    IDLE_TIMEOUT,
    MAX_JUMPS_WITHOUT_CLAIM,
    MAX_NAV_WITHOUT_CLAIM,
    MAX_SAME_CARD_CLICKS,
    MAX_UNKNOWN_ESC,
    NAV_SCROLLS,
    OPEN_TIMEOUT,
    SCROLL_PLAN,
    UNKNOWN_ESC_SECONDS,
    VK_ESCAPE,
    FootprintClaim,
)

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


PHONE = load("phone_menu")
CLAIMABLE = load("footprint_resident_claimable")
CLAIMING = load("footprint_resident_claiming")
JUMP = load("footprint_resident_jump")
DAILY_GIFT = load("footprint_daily_gift")
DAILY_COUNTING = load("footprint_daily_counting")
WORLD = load("world_prompt_pick_grass")
BLACK = load("black_screen")


def big(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_CUBIC)


def without_jump(frame: np.ndarray) -> np.ndarray:
    """把右下角的大礼物按钮涂成背景色（= 所有分类都领完了）。"""
    out = frame.copy()
    x0, y0, x1, y1 = vision._scaled_box(out, vision.JUMP_GIFT_ROI)
    out[y0:y1, x0:x1] = out[y0 - 5, x0]
    return out


def without_badge(frame: np.ndarray) -> np.ndarray:
    """把「常驻」标签上的礼物角标涂掉（= 常驻全领完了）。"""
    out = frame.copy()
    x0, y0, x1, y1 = vision._scaled_box(out, vision.RESIDENT_BADGE_ROI)
    out[y0:y1, x0:x1] = out[y0:y1, x0 - 3 : x0 - 2]
    return out


# 当前分类领完了、也没有跳转按钮，但「常驻」上还有角标（能领的卡片在屏幕外）
def without_sidebar(frame: np.ndarray) -> np.ndarray:
    """把左边分类栏涂成一片底色（= 分类栏上没有礼物角标）。"""
    out = frame.copy()
    x0, y0, x1, y1 = vision._scaled_box(out, vision.SIDEBAR_ROI)
    out[y0:y1, x0:x1] = out[y0 - 2, 2]
    return out


OFFSCREEN = without_sidebar(without_jump(JUMP))
# 常驻全领完了
EMPTY = without_badge(OFFSCREEN)
# 当前分类领完了，分类栏上也没有角标，只剩右下角的礼物按钮
JUMP_ONLY = without_sidebar(JUMP)
DIALOGUE = load("dialogue_plain")
OTHER_FIXTURES = sorted(p.stem for p in FIXTURES.glob("*.webp") if not p.stem.startswith(("footprint_", "phone_menu")))


def near(point: tuple[int, int] | None, expected: tuple[int, int], frame: np.ndarray, tol: int = 25) -> bool:
    """point 和 2560 宽时的 expected 相差不超过 tol（也按 2560 宽算）。"""
    assert point is not None
    s = vision.scale_of(frame)
    return abs(point[0] / s - expected[0]) <= tol and abs(point[1] / s - expected[1]) <= tol


# ------------------------------------------------------------ 识别


@pytest.mark.parametrize("frame", [PHONE, big(PHONE)], ids=["720p", "1080p"])
def test_finds_footprint_icon_in_phone_menu(frame: np.ndarray) -> None:
    # 「络米足迹」是手机第一排第四个图标
    assert near(vision.footprint_entry(frame), (904, 428), frame)
    assert vision.footprint_tab(frame) is None


@pytest.mark.parametrize(
    ("name", "tab"),
    [
        ("footprint_resident_claimable", "resident"),
        ("footprint_resident_claiming", "resident"),
        ("footprint_resident_jump", "resident"),
        ("footprint_daily_gift", "daily"),
        ("footprint_daily_counting", "daily"),
    ],
)
@pytest.mark.parametrize("scale", ["720p", "1080p"])
def test_footprint_tab(name: str, tab: str, scale: str) -> None:
    frame = load(name) if scale == "720p" else big(load(name))
    assert vision.footprint_tab(frame) == tab
    assert vision.footprint_entry(frame) is None
    assert near(vision.close_button(frame), (2442, 81), frame)


@pytest.mark.parametrize("name", OTHER_FIXTURES)
def test_no_footprint_screens_elsewhere(name: str) -> None:
    frame = load(name)
    assert vision.footprint_tab(frame) is None
    assert vision.footprint_entry(frame) is None


@pytest.mark.parametrize("frame", [CLAIMABLE, big(CLAIMABLE)], ids=["720p", "1080p"])
def test_finds_claimable_cards(frame: np.ndarray) -> None:
    cards = vision.find_claimable_cards(frame)
    # 第一排右边「植物的渴望」、第二排左边「作物耕种家」（下半截在屏幕外）
    assert len(cards) == 2
    assert near(cards[0].center, (1776, 596), frame, tol=40)
    assert near(cards[1].center, (608, 1182), frame, tol=40)
    _x, y = vision.card_click_point(frame, cards[1])
    assert y < frame.shape[0]
    assert vision.find_jump_gift(frame) is None  # 当前分类还有能领的，右下角没有礼物按钮


@pytest.mark.parametrize("frame", [JUMP, big(JUMP)], ids=["720p", "1080p"])
def test_jump_gift_when_category_is_done(frame: np.ndarray) -> None:
    assert vision.find_claimable_cards(frame) == []  # 普通米色卡片不算
    assert near(vision.find_jump_gift(frame), (2380, 1301), frame)


def test_no_jump_gift_when_everything_is_claimed() -> None:
    assert vision.find_jump_gift(EMPTY) is None
    assert vision.find_claimable_cards(EMPTY) == []


@pytest.mark.parametrize("frame", [DAILY_GIFT, big(DAILY_GIFT)], ids=["720p", "1080p"])
def test_daily_gift_on_bubble(frame: np.ndarray) -> None:
    assert near(vision.find_daily_gift(frame), (2290, 970), frame)


def test_no_daily_gift_while_counting() -> None:
    assert vision.find_daily_gift(DAILY_COUNTING) is None


# ------------------------------------------------------------ 领奖流程


class FakeSink:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.allow = True

    def click(self, x: int, y: int) -> bool:
        if not self.allow:
            return False
        self.events.append(("click", x, y))
        return True

    def press_key(self, vk: int) -> bool:
        if not self.allow:
            return False
        self.events.append(("key", vk))
        return True

    def scroll(self, x: int, y: int, notches: int) -> bool:
        if not self.allow:
            return False
        self.events.append(("scroll", x, y, notches))
        return True


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make() -> tuple[FootprintClaim, FakeSink, Clock, list[str]]:
    sink, clock, logs = FakeSink(), Clock(), []
    return FootprintClaim(sink, clock=clock, log=logs.append), sink, clock, logs


def feed(claim: FootprintClaim, clock: Clock, frame: np.ndarray, seconds: float, step: float = 0.1) -> list[str]:
    """seconds 秒里每 step 秒喂一帧，返回做过的动作。"""
    actions = []
    end = clock.t + seconds
    while clock.t < end:
        action = claim.on_frame(frame)
        if action:
            actions.append(action)
        clock.t += step
    return actions


def test_full_claim_flow() -> None:
    claim, sink, clock, logs = make()
    # 大世界：按 Esc
    assert feed(claim, clock, WORLD, 1.5) == ["footprint-open"]
    assert sink.events[-1] == ("key", VK_ESCAPE)
    # 手机菜单：点络米足迹
    assert feed(claim, clock, PHONE, 1.5) == ["footprint-open"]
    assert near(sink.events[-1][1:], (904, 428), PHONE)
    clock.t += 1  # 等页面打开
    # 常驻页有能领的卡片：点第一张，等动画放完再看
    assert feed(claim, clock, CLAIMABLE, 0.5) == ["footprint-claim"]
    assert near(sink.events[-1][1:], (1776, 596 + 584 // 5), CLAIMABLE, tol=40)
    assert feed(claim, clock, CLAIMABLE, CARD_WAIT) == ["footprint-claim"]
    assert claim.claimed == 1  # 同一个位置又亮了（下一档奖励）：照样点，但不算新的一张
    clock.t += CARD_WAIT
    # 当前分类领完了：点分类栏上带礼物角标的第一个（最上面的斧头分组）
    assert feed(claim, clock, JUMP, 1.5) == ["footprint-nav"]
    assert near(sink.events[-1][1:], (157, 223), JUMP)
    clock.t += 1
    # 点过去又有能领的
    assert feed(claim, clock, CLAIMABLE, 0.5) == ["footprint-claim"]
    # 全领完了：等一会儿确认，再切到每日
    clock.t += CARD_WAIT
    assert feed(claim, clock, EMPTY, EMPTY_SECONDS + 0.5) == ["footprint-daily"]
    assert near(sink.events[-1][1:], vision.TAB_DAILY, EMPTY)
    # 每日：点 400 气泡上的礼物
    clock.t += 5
    assert feed(claim, clock, DAILY_GIFT, 0.5) == ["footprint-daily"]
    assert near(sink.events[-1][1:], (2290, 970), DAILY_GIFT)
    clock.t += CARD_WAIT
    # 礼物没了：关掉页面
    assert feed(claim, clock, DAILY_COUNTING, EMPTY_SECONDS + 0.5) == ["footprint-close"]
    assert near(sink.events[-1][1:], (2442, 81), DAILY_COUNTING)
    # 回到了手机菜单：按 Esc；回到大世界：结束
    clock.t += 5
    assert feed(claim, clock, PHONE, 0.5) == ["footprint-close"]
    assert sink.events[-1] == ("key", VK_ESCAPE)
    clock.t += 5
    feed(claim, clock, WORLD, 0.5)
    assert claim.done and claim.ok
    assert claim.claimed == 2 and claim.daily_clicks == 1
    assert logs[-1] == "络米足迹领完了，回到大世界"


def test_switches_to_resident_tab_first() -> None:
    claim, sink, clock, _ = make()
    assert feed(claim, clock, DAILY_GIFT, 0.5) == ["footprint-open"]
    assert claim.step == "resident"
    assert near(sink.events[-1][1:], vision.TAB_RESIDENT, DAILY_GIFT)


def test_stops_jumping_when_it_leads_nowhere() -> None:
    """右下角的礼物一直在，点了几次都没跳到能领的卡片（每次跳完还往下翻了翻）：不再点，去每日。"""
    claim, _sink, clock, logs = make()
    claim.step = "resident"
    actions = feed(claim, clock, JUMP_ONLY, 60)
    assert actions.count("footprint-jump") == MAX_JUMPS_WITHOUT_CLAIM
    assert actions[:3] == ["footprint-jump", "footprint-scroll", "footprint-scroll"]
    assert actions[-1] == "footprint-daily"
    assert any("先不领了" in line for line in logs)


def test_does_not_leave_resident_on_one_empty_frame() -> None:
    claim, _, clock, _ = make()
    feed(claim, clock, EMPTY, EMPTY_SECONDS / 2)
    assert claim.step == "resident"
    # 中间又看到卡片，计时重来
    assert feed(claim, clock, CLAIMABLE, 0.1) == ["footprint-claim"]
    clock.t += CARD_WAIT
    feed(claim, clock, EMPTY, EMPTY_SECONDS / 2)
    assert claim.step == "resident"


def test_no_daily_reward() -> None:
    claim, _sink, clock, logs = make()
    claim.step = "daily"
    actions = feed(claim, clock, DAILY_COUNTING, EMPTY_SECONDS + 0.5)
    assert actions == ["footprint-close"] and "每日没有能领的奖励" in logs


def test_waits_when_input_cannot_be_sent() -> None:
    claim, sink, clock, _ = make()
    sink.allow = False
    assert feed(claim, clock, WORLD, 1) == []
    assert claim.step == "open" and not claim.done
    sink.allow = True
    assert feed(claim, clock, WORLD, 0.1) == ["footprint-open"]


def test_reopens_when_page_gets_closed() -> None:
    claim, sink, clock, _ = make()
    feed(claim, clock, CLAIMABLE, 0.1)
    clock.t += CARD_WAIT
    # 页面被关掉，回到了大世界：重新按 Esc 打开
    assert feed(claim, clock, WORLD, 0.1) == ["footprint-open"]
    assert claim.step == "open" and sink.events[-1] == ("key", VK_ESCAPE)


def test_gives_up_after_reopening_too_often() -> None:
    claim, _, clock, logs = make()
    for _ in range(3):
        claim.step = "resident"
        clock.t += 5
        claim.on_frame(WORLD)
    assert claim.done and not claim.ok and "关掉好几次" in logs[-1]


def test_presses_esc_on_unknown_screen() -> None:
    claim, sink, clock, _ = make()
    claim.step = "resident"
    actions = feed(claim, clock, BLACK, UNKNOWN_ESC_SECONDS + 0.5)
    assert actions == ["footprint-close"] and sink.events == [("key", VK_ESCAPE)]


def test_stuck_on_unknown_screen_times_out() -> None:
    claim, sink, clock, logs = make()
    feed(claim, clock, BLACK, OPEN_TIMEOUT + 1)
    assert claim.done and not claim.ok and "卡住了" in logs[-1]
    assert claim.on_frame(WORLD) is None and sink.events == []


def test_waiting_while_dialogue_is_open() -> None:
    """还没打开手机时碰到对话：等它结束，并且告诉引擎可以让自动对话处理这一帧。"""
    claim, sink, clock, _ = make()
    assert claim.on_frame(DIALOGUE) is None
    assert claim.waiting and sink.events == []
    clock.t += 0.1
    assert claim.on_frame(WORLD) == "footprint-open"
    assert not claim.waiting


def test_time_in_background_does_not_count() -> None:
    """游戏切到后台（引擎不送帧）的时间不算进超时。"""
    claim, _, clock, _ = make()
    for _ in range(20):
        clock.t += 30  # 每次都隔了半分钟才来一帧
        claim.on_frame(DIALOGUE)
    assert not claim.done


def test_stuck_on_page_closes_it_before_stopping() -> None:
    claim, sink, clock, logs = make()
    claim.step = "resident"
    sink.allow = False  # 点什么都点不出去
    feed(claim, clock, CLAIMABLE, IDLE_TIMEOUT + 1)
    assert not claim.done and claim.step == "close"
    sink.allow = True
    assert feed(claim, clock, CLAIMABLE, 0.1) == ["footprint-close"]
    assert near(sink.events[-1][1:], (2442, 81), CLAIMABLE)
    clock.t += 3
    feed(claim, clock, WORLD, 0.5)
    assert claim.done and not claim.ok and "卡住了" in logs[-1]


def test_hard_timeout() -> None:
    claim, _, clock, _logs = make()
    claim.step = "resident"
    clock.t += 0.1
    claim._hard_deadline = clock.t - 0.01  # 一直在领（没有卡住），但总时间到了
    claim._last_progress = clock.t
    assert claim.on_frame(CLAIMABLE) == "footprint-close"
    assert claim.step == "close" and "超时" in (claim._failure or "")
    assert HARD_TIMEOUT > IDLE_TIMEOUT


def test_scrolls_when_rewards_are_off_screen() -> None:
    claim, sink, clock, logs = make()
    claim.step = "resident"
    actions = feed(claim, clock, OFFSCREEN, 30)
    assert actions.count("footprint-scroll") == len(SCROLL_PLAN)
    scrolls = [e for e in sink.events if e[0] == "scroll"]
    assert [e[3] for e in scrolls] == SCROLL_PLAN
    assert near(scrolls[0][1:3], (1450, 830), OFFSCREEN)
    assert actions[-1] == "footprint-daily"
    assert any("先不领了" in line for line in logs)


def test_scroll_finds_card_and_resets() -> None:
    claim, _sink, clock, _ = make()
    claim.step = "resident"
    assert feed(claim, clock, OFFSCREEN, EMPTY_SECONDS + 0.3) == ["footprint-scroll"]
    clock.t += 1
    assert feed(claim, clock, CLAIMABLE, 0.1) == ["footprint-claim"]
    assert claim._scrolls == 0


def test_unknown_screen_esc_is_limited() -> None:
    claim, sink, clock, _logs = make()
    claim.step = "resident"
    feed(claim, clock, BLACK, (UNKNOWN_ESC_SECONDS + 2.5) * (MAX_UNKNOWN_ESC + 2))
    assert sink.events == [("key", VK_ESCAPE)] * MAX_UNKNOWN_ESC
    assert claim.done and not claim.ok


def test_close_done_without_hud() -> None:
    """关掉以后回到的画面认不出大世界界面（比如没有界面的海边）：过一会儿也算关好了。"""
    claim, _, clock, _logs = make()
    claim.step = "close"
    assert feed(claim, clock, DAILY_COUNTING, 0.1) == ["footprint-close"]
    feed(claim, clock, BLACK, CLOSED_SECONDS + 3)
    assert claim.done and claim.ok


# ------------------------------------------------------------ 引擎


class FakeCapture:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame

    def grab(self, _win: object) -> np.ndarray:
        return self.frame


def make_engine(monkeypatch: pytest.MonkeyPatch) -> tuple[Engine, AppConfig, list[str], FakeSink, list[int]]:
    from betterpp import engine as engine_mod
    from betterpp import win32

    cfg = AppConfig()
    cfg.auto_dialogue.enabled = cfg.auto_pick.enabled = cfg.auto_catch.enabled = False
    logs: list[str] = []
    engine = Engine(cfg, logs.append)
    sink = FakeSink()
    engine._claim_sink = sink
    fronted: list[int] = []
    foreground = {"on": False}
    monkeypatch.setattr(engine_mod.win32, "is_foreground", lambda _h: foreground["on"])
    monkeypatch.setattr(engine_mod.win32, "is_minimized", lambda _h: False)
    monkeypatch.setattr(
        engine_mod.win32, "window_geometry", lambda h: win32.GameWindow(h, 0, 0, 1280, 720) if h else None
    )

    def bring(h: int) -> bool:
        fronted.append(h)
        foreground["on"] = True
        return True

    monkeypatch.setattr(engine_mod.win32, "bring_to_front", bring)
    monkeypatch.setattr(engine, "_refresh_window", lambda: None)
    engine._capture = FakeCapture(WORLD)
    return engine, cfg, logs, sink, fronted


def test_engine_claim_brings_game_to_front_and_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, sink, fronted = make_engine(monkeypatch)
    engine._hwnd = 42
    engine.claim_footprint()
    engine._tick()
    assert engine.status.claiming and fronted == [42]
    assert sink.events == [("key", VK_ESCAPE)]  # 大世界：按 Esc 打开手机
    engine.toggle_claim()  # 正在领：再按一次停下
    engine._tick()
    assert not engine.status.claiming and logs[-1] == "已停止领取络米足迹"


def test_custom_waits_are_used() -> None:
    sink, clock, logs = FakeSink(), Clock(), []
    claim = FootprintClaim(sink, clock=clock, log=logs.append, open_wait=4, card_wait=1, daily_wait=7)
    assert feed(claim, clock, PHONE, 0.5) == ["footprint-open"]
    assert logs[-1].endswith("等 4 秒")
    assert feed(claim, clock, PHONE, 3.0) == []  # 4 秒没到不再点
    clock.t += 1
    assert feed(claim, clock, CLAIMABLE, 0.5) == ["footprint-claim"]
    assert logs[-1].endswith("等 1 秒")
    assert feed(claim, clock, CLAIMABLE, 1.2) == ["footprint-claim"]  # 1 秒就点下一张，不等默认的 3 秒


def test_engine_uses_wait_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, cfg, _, _, _ = make_engine(monkeypatch)
    cfg.footprint.open_wait_s, cfg.footprint.card_wait_s, cfg.footprint.daily_wait_s = 3, 6, 9
    engine._hwnd = 42
    engine.claim_footprint()
    engine._tick()
    claim = engine._claim
    assert claim is not None
    assert (claim.open_wait, claim.card_wait, claim.daily_wait) == (3, 6, 9)


def test_engine_claim_without_game(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, _sink, _ = make_engine(monkeypatch)
    engine.toggle_claim()
    engine._tick()
    assert not engine.status.claiming and logs[-1].startswith("没找到游戏窗口")


def test_engine_claim_stops_when_window_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, _, _ = make_engine(monkeypatch)
    engine._hwnd = 42
    engine.claim_footprint()
    engine._tick()
    engine._hwnd = None
    engine._tick()
    assert not engine.status.claiming and "窗口关了" in logs[-1]


class FakeEnter:
    def __init__(self, clicks: int = 2) -> None:
        self.done = False
        self.clicks = clicks
        self.progress_at = 0.0  # 引擎拿它算超时
        self.entered_at: float | None = None  # 没点过「进入游戏」

    def on_frame(self, _frame: np.ndarray) -> str | None:
        self.done = True
        return "entered"


@pytest.mark.parametrize("how", ["setting", "requested-while-entering"])
def test_engine_claims_after_entering(monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    engine, cfg, logs, sink, _ = make_engine(monkeypatch)
    engine._hwnd = 42
    engine._enter = FakeEnter()  # type: ignore[assignment]
    engine._enter_deadline = 1e18
    if how == "setting":
        cfg.footprint.after_enter = True
    else:
        engine.claim_footprint()
        engine._check_claim()
        assert engine.status.claiming and logs[-1] == "进到游戏里以后再领络米足迹"
    engine._tick()  # 进到游戏了
    assert engine._enter is None
    engine._tick()  # 开始领
    assert engine.status.claiming and sink.events == [("key", VK_ESCAPE)]


def test_engine_daily_waiting_for_game_wins_over_claim_after_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    """每日一条龙自己启动游戏、又开着「进游戏后自动领」：进游戏后跑每日一条龙（它自己会领络米足迹），
    不能先单独领、把每日一条龙挤掉。"""
    engine, cfg, logs, _, _ = make_engine(monkeypatch)
    cfg.footprint.after_enter = True
    engine._hwnd = 42
    engine._enter = FakeEnter()  # type: ignore[assignment]
    engine._enter_deadline = 1e18
    engine._daily_after_enter = True
    engine.claim_footprint()  # 等进游戏时又按了领取络米足迹
    engine._check_claim()
    assert not engine._claim_after_enter and "这次不单独领" in logs[-1]
    engine._tick()  # 进到游戏了
    assert engine._enter is None
    assert engine._daily_request.is_set() and not engine._claim_request.is_set()


def test_engine_claim_waits_for_daily_without_footprint_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """每日一条龙里没勾领络米足迹：进游戏后先跑每日一条龙，跑完再领（不能丢掉）。"""
    engine, cfg, _logs, _, _ = make_engine(monkeypatch)
    cfg.footprint.after_enter = True
    cfg.daily.footprint = False
    engine._hwnd = 42
    engine._enter = FakeEnter()  # type: ignore[assignment]
    engine._enter_deadline = 1e18
    engine._daily_after_enter = True
    engine._tick()  # 进到游戏了
    assert engine._daily_request.is_set() and not engine._claim_request.is_set()
    assert engine._claim_after_daily

    class Done:
        stopped = False

        def summary(self) -> str:
            return "都做完了"

    engine._daily = Done()  # type: ignore[assignment]
    engine._end_daily()
    assert engine._claim_request.is_set() and not engine._claim_after_daily


def test_engine_pending_claim_dropped_when_entering_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, _logs, _, _ = make_engine(monkeypatch)
    engine._hwnd = 42
    engine._enter = FakeEnter()  # type: ignore[assignment]
    engine.claim_footprint()
    engine._check_claim()
    engine.cancel_start()
    engine._check_start()
    assert engine._claim_after_enter is False


def test_engine_after_enter_setting_needs_title_clicks(monkeypatch: pytest.MonkeyPatch) -> None:
    """点「启动游戏」时游戏本来就在大世界（没点过开始界面按钮）：设置里的「进游戏后自动领」不触发。"""
    engine, cfg, _, sink, _ = make_engine(monkeypatch)
    cfg.footprint.after_enter = True
    engine._hwnd = 42
    engine._enter = FakeEnter(clicks=0)  # type: ignore[assignment]
    engine._enter_deadline = 1e18
    engine._tick()
    engine._tick()
    assert not engine.status.claiming and sink.events == []


def test_engine_pending_claim_can_be_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, _, _ = make_engine(monkeypatch)
    engine._enter = FakeEnter()  # type: ignore[assignment]
    engine._enter_deadline = 1e18
    # 游戏窗口还没出来时点「领取足迹」：不丢掉，等进游戏
    engine.toggle_claim()
    engine._check_claim()
    assert engine.status.claiming and engine._claim_after_enter
    engine.toggle_claim()  # 显示的是「停止领取」：再按一次取消
    engine._check_claim()
    assert not engine.status.claiming and not engine._claim_after_enter
    assert logs[-1] == "已停止领取络米足迹"


def test_engine_lets_dialogue_run_while_claim_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, cfg, _, sink, _ = make_engine(monkeypatch)
    cfg.auto_dialogue.enabled = True
    seen: list[str] = []
    monkeypatch.setattr(engine.dialogue, "on_frame", lambda _f: seen.append("dialogue") or None)
    engine._capture = FakeCapture(DIALOGUE)
    engine._hwnd = 42
    engine.claim_footprint()
    engine._tick()
    assert engine.status.claiming and seen == ["dialogue"]  # 对话中：自动对话照常推
    engine._capture = FakeCapture(WORLD)
    engine._tick()
    assert sink.events == [("key", VK_ESCAPE)] and seen == ["dialogue"]  # 开始领了：自动对话停一下


@pytest.mark.parametrize("width", [960, 1024, 1600, 2560])
@pytest.mark.parametrize(
    ("name", "tab"),
    [("footprint_resident_claimable", "resident"), ("footprint_daily_gift", "daily")],
)
def test_footprint_tab_at_other_sizes(name: str, tab: str, width: int) -> None:
    frame = cv2.resize(load(name), (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
    assert vision.footprint_tab(frame) == tab


def test_resident_badge() -> None:
    assert vision.resident_has_rewards(CLAIMABLE)
    assert vision.resident_has_rewards(OFFSCREEN)
    assert not vision.resident_has_rewards(EMPTY)


def test_card_that_stays_yellow_is_skipped() -> None:
    """一张卡片点了好几次还亮着（点不动）：跳过它，去点别的；都点不动就当常驻领完了。"""
    claim, sink, clock, logs = make()
    claim.step = "resident"
    feed(claim, clock, CLAIMABLE, CARD_WAIT * MAX_SAME_CARD_CLICKS * 2 + 1)
    clicks = [e for e in sink.events if e[0] == "click"]
    first, second = clicks[0][1:], clicks[MAX_SAME_CARD_CLICKS][1:]
    assert clicks[:MAX_SAME_CARD_CLICKS] == [clicks[0]] * MAX_SAME_CARD_CLICKS
    assert first != second  # 第一张跳过以后点第二张
    assert logs.count("有一张卡片点了好几次还没领到，跳过它") == 2
    assert claim.claimed == 2
    # 两张都跳过了：分类栏、翻页都试一遍，然后去每日（不会一直点下去）
    feed(claim, clock, CLAIMABLE, 120)
    assert any(line.startswith("常驻领完了") for line in logs)


def test_engine_stops_claim_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, _, _ = make_engine(monkeypatch)
    engine._hwnd = 42
    engine.claim_footprint()
    engine._tick()

    def boom(_frame: np.ndarray) -> str | None:
        raise ValueError("坏了")

    monkeypatch.setattr(engine._claim, "on_frame", boom)
    engine._tick()
    assert engine._claim is None and not engine.status.claiming
    assert logs[-1].startswith("领取络米足迹出错")


def test_engine_cancel_wins_over_claim_after_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    """进游戏那一帧正好按了「停止领取」：不领。"""
    engine, cfg, _, _sink, _ = make_engine(monkeypatch)
    cfg.footprint.after_enter = True
    engine._hwnd = 42
    engine._enter = FakeEnter()  # type: ignore[assignment]
    engine._enter_deadline = 1e18
    engine._claim_cancel.set()  # 本帧开始以后才按的
    monkeypatch.setattr(engine, "_check_claim", lambda: None)
    engine._tick()
    assert not engine._claim_request.is_set()


def test_sidebar_badges() -> None:
    badges = vision.sidebar_badges(CLAIMABLE)
    s = vision.scale_of(CLAIMABLE)
    base = [((round(b.icon[0] / s), round(b.icon[1] / s)), b.header, b.selected) for b in badges]
    # 斧头分组、它下面的 02 04 两个分类、选中的种植分组、下面三个没展开的分组
    assert [(h, sel) for _, h, sel in base] == [
        (True, False),
        (False, False),
        (False, False),
        (True, True),
        (True, False),
        (True, False),
        (True, False),
    ]
    assert near(badges[1].icon, (133, 458), CLAIMABLE) and near(badges[2].icon, (133, 677), CLAIMABLE)
    assert vision.sidebar_badges(EMPTY) == []


def test_walks_sidebar_badges(monkeypatch: pytest.MonkeyPatch) -> None:
    """屏幕上没有能领的卡片：先点带角标的分类（点完往下翻翻），再点没选中的分组，选中的分组不点。"""
    monkeypatch.setattr(vision, "find_claimable_cards", lambda _f: [])
    claim, sink, clock, _ = make()
    claim.step = "resident"
    actions = feed(claim, clock, CLAIMABLE, 80)
    navs = [e[1:] for e, a in zip([e for e in sink.events if e[0] != "scroll"], range(99)) if e[0] == "click"]
    expected = [(133, 458), (133, 677), (157, 223), (157, 1078), (157, 1217), (157, 1357)]
    assert len(navs) >= len(expected)
    for got, want in zip(navs, expected, strict=False):
        assert near(got, want, CLAIMABLE)
    assert actions[:3] == ["footprint-nav", "footprint-scroll", "footprint-scroll"]
    assert actions.count("footprint-nav") == len(expected) <= MAX_NAV_WITHOUT_CLAIM
    assert actions.count("footprint-scroll") >= 2 * NAV_SCROLLS


def test_claim_resets_tried_sidebar() -> None:
    claim, _sink, clock, _ = make()
    claim.step = "resident"
    assert feed(claim, clock, JUMP, 1.5) == ["footprint-nav"]
    clock.t += 2
    assert feed(claim, clock, CLAIMABLE, 0.1) == ["footprint-claim"]
    assert claim._tried_nav == [] and claim._navs == 0


def _action_lines(logs: list[str]) -> list[str]:
    """日志里记操作的那几行：点 / 按 Esc / 滚轮。"""
    return [line for line in logs if line.startswith(("点", "按 Esc")) or "格，等" in line]


def test_every_action_is_logged_with_its_position() -> None:
    """走完整个流程：每一次点击 / 按键都有一行日志，点击写了点在哪。"""
    claim, sink, clock, logs = make()
    feed(claim, clock, WORLD, 1.5)
    feed(claim, clock, PHONE, 1.5)
    clock.t += 1
    feed(claim, clock, CLAIMABLE, 0.5)
    clock.t += CARD_WAIT
    feed(claim, clock, JUMP, 1.5)
    clock.t += 1
    feed(claim, clock, EMPTY, EMPTY_SECONDS + 0.5)
    clock.t += 5
    feed(claim, clock, DAILY_GIFT, 0.5)
    clock.t += CARD_WAIT
    feed(claim, clock, DAILY_COUNTING, EMPTY_SECONDS + 0.5)
    clock.t += 5
    feed(claim, clock, PHONE, 0.5)
    clock.t += 5
    feed(claim, clock, WORLD, 0.5)
    assert claim.done and claim.ok
    lines = _action_lines(logs)
    assert len(lines) == len(sink.events)
    for event, line in zip(sink.events, lines, strict=True):
        if event[0] == "click":
            assert f"({event[1]},{event[2]})" in line
        else:
            assert line.startswith("按 Esc")
    text = "\n".join(logs)
    for words in (
        "按 Esc 打开手机",
        "点「络米足迹」图标",
        "看到络米足迹页面（常驻）",
        "能领的卡片",
        "左边带礼物角标的分组",
    ):
        assert words in text
    for words in (
        "「每日」标签",
        "每日奖励气泡上的礼物",
        "右上角的 X",
        "按 Esc 关掉手机",
        "每日领完了（点了 1 次礼物）",
    ):
        assert words in text


def test_jump_and_scroll_are_logged() -> None:
    claim, sink, clock, logs = make()
    claim.step = "resident"
    feed(claim, clock, JUMP_ONLY, 8)
    assert any(line.startswith("点右下角的礼物按钮（第 1 次）") for line in logs)
    scroll = next(e for e in sink.events if e[0] == "scroll")
    assert any(f"在 ({scroll[1]},{scroll[2]}) 往下滚 3 格" in line for line in logs)


def test_repeated_observations_logged_once() -> None:
    """等画面 / 等游戏切回前台时每帧都会走到同一处：同一句只记一次。"""
    claim, sink, clock, logs = make()
    sink.allow = False
    feed(claim, clock, WORLD, 2)
    assert logs == ["在大世界", "想按 Esc 打开手机，但游戏不在前台，等切回来"]
    feed(claim, clock, DIALOGUE, 2)
    assert logs.count("还不在大世界（对话 / 过场 / 弹窗？），等它结束") == 1
    sink.allow = True
    feed(claim, clock, WORLD, 0.1)
    assert logs[-1] == "按 Esc 打开手机，等 2 秒"


def test_engine_reports_window_only_in_front(monkeypatch: pytest.MonkeyPatch) -> None:
    """日志浮窗跟着 status.window 放：游戏在前台时是客户区位置，不在前台是 None。"""
    engine, cfg, _logs, _sink, _ = make_engine(monkeypatch)
    cfg.auto_pick.enabled = True
    engine._hwnd = 42
    engine._tick()
    assert engine.status.window is None
    engine.claim_footprint()
    engine._tick()  # 领取时会把游戏提到前台
    assert engine.status.window == (0, 0, 1280, 720)
    engine._hwnd = None
    engine._tick()
    assert engine.status.window is None


POINT_FINDERS = [
    vision.footprint_entry,
    vision.find_jump_gift,
    vision.find_daily_gift,
    vision.find_bug_marker,
    lambda f: vision.close_button(f),
    lambda f: vision.tab_point(f, "daily"),
]


@pytest.mark.parametrize("name", sorted(p.stem for p in FIXTURES.glob("*.webp")))
def test_points_are_plain_ints(name: str) -> None:
    """要点的位置必须是 Python 的 int：numpy 的整数传给 Windows 的 SetCursorPos 会报 ArgumentError
    （实际碰到过：点每日礼物时报错停下）。"""
    frame = load(name)
    points = [finder(frame) for finder in POINT_FINDERS]
    points += [vision.card_click_point(frame, c) for c in vision.find_claimable_cards(frame)]
    points += [b.icon for b in vision.sidebar_badges(frame)]
    for point in points:
        if point is not None:
            assert all(type(v) is int for v in point), (name, point)


def test_sink_click_converts_numpy_ints(monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp import win32

    calls: list[tuple] = []

    def set_cursor(x: object, y: object) -> int:
        # 跟 ctypes 一样：不认识 numpy 的整数
        if type(x) is not int or type(y) is not int:
            raise ctypes.ArgumentError("argument 1: TypeError: Don't know how to convert parameter 1")
        calls.append((x, y))
        return 1

    monkeypatch.setattr(win32.user32, "SetCursorPos", set_cursor)
    monkeypatch.setattr(win32.user32, "GetCursorPos", lambda p: 1)
    monkeypatch.setattr(win32, "_send", lambda *inputs: None)
    monkeypatch.setattr(win32.time, "sleep", lambda s: None)
    sink = win32.SendInputSink(lambda: win32.GameWindow(1, 10, 20, 2560, 1440), lambda: True)
    assert sink.click(np.int32(2290), np.int32(971))
    assert sink.scroll(np.int64(1450), np.int64(830), -3)
    assert calls[0] == (2300, 991)


def test_daily_gift_on_200_bubble() -> None:
    """每日页另一种样子：走了 7 圈、200 足迹的气泡带礼物角标（玩家截图）。"""
    frame = load("footprint_daily_200")
    assert vision.footprint_tab(frame) == "daily"
    assert near(vision.find_daily_gift(frame), (2290, 971), frame)


def test_waits_five_seconds_after_daily_tab() -> None:
    """点完「每日」标签等 5 秒（页面动画）再点礼物。"""
    claim, sink, clock, logs = make()
    claim.step = "resident"
    feed(claim, clock, EMPTY, EMPTY_SECONDS + 0.5)
    assert claim.step == "daily" and "等 5 秒" in logs[-1]
    daily = load("footprint_daily_200")
    assert feed(claim, clock, daily, 4.5) == []
    assert feed(claim, clock, daily, 1.0) == ["footprint-daily"]
    assert near(sink.events[-1][1:], (2290, 971), daily)
