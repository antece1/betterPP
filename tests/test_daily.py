"""每日领奖（daily.py）：画面换算、找字规则、各项领奖流程、出错 / 停止时的行为。

这些画面还没有真截图，所以用假的游戏：每个画面是一张灰色噪点图（需要的模板 / 颜色画上去）加一份
「这张图上有哪些字」的清单。假的文字识别只返回落在它拿到的那块区域里的字，假的游戏按点击 / 按键切换画面。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np
import pytest

from betterpp import daily
from betterpp.daily import (
    EVENTS_CAT_POINTS,
    REDEEM_CLEAR_PT,
    REDEEM_CONFIRM_FALLBACK,
    REDEEM_GO_FALLBACK,
    REDEEM_INLINE_ERR_ROI,
    REDEEM_MODAL_CLOSE_PT,
    REDEEM_PASTE_PT,
    REDEEM_SUBMIT_FALLBACK,
    REWARD_DISMISS_PT,
    SEVEN_TEA_CARDS,
    VK_ESCAPE,
    VK_F2,
    DailyOptions,
    DailyRoutine,
    Screen,
    Stopped,
    TextHit,
)

Box = tuple[int, int, int, int]

_RNG = np.random.default_rng(7)
_GRAY = _RNG.integers(60, 120, (720, 1280), dtype=np.uint8)
BASE = np.dstack([_GRAY, _GRAY, _GRAY])  # 灰色噪点：没有颜色（不会被当成红点 / 角标），模板也不会乱配上


def T(text: str, cx: int, cy: int) -> tuple[str, Box]:
    """一行字，中心在 (cx, cy)，每个字 20 像素宽、20 像素高。"""
    w = 20 * len(text)
    return (text, (cx - w // 2, cy - 10, w, 20))


def paste(img: np.ndarray, name: str, center: tuple[int, int]) -> None:
    tpl = daily.load_template(name)
    h, w = tpl.shape[:2]
    x0, y0 = center[0] - w // 2, center[1] - h // 2
    img[y0 : y0 + h, x0 : x0 + w] = tpl


# 每张画面图（按 id）对应的字；假的文字识别从拿到的那块区域找回是哪张图、哪个位置
_SCENES: dict[int, Scene] = {}


@dataclass
class Scene:
    name: str
    lines: list[tuple[str, Box]]
    templates: list[tuple[str, tuple[int, int]]] = field(default_factory=list)
    paint: Callable[[np.ndarray], None] | None = None
    img: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.img = BASE.copy()
        for name, center in self.templates:
            paste(self.img, name, center)
        if self.paint is not None:
            self.paint(self.img)
        _SCENES[id(self.img)] = self


class FakeReader:
    """假的文字识别：只返回中心落在这块区域里的字，坐标换成这块区域的像素。"""

    def __init__(self) -> None:
        self.calls = 0

    def lines(self, frame: np.ndarray) -> list[tuple[str, Box]]:
        self.calls += 1
        root = frame
        while root.base is not None:
            root = root.base
        scene = _SCENES[id(root)]
        offset = frame.__array_interface__["data"][0] - root.__array_interface__["data"][0]
        y0, rest = divmod(offset, root.strides[0])
        x0 = rest // root.strides[1]
        h, w = frame.shape[:2]
        out = []
        for text, (x, y, bw, bh) in scene.lines:
            cx, cy = x + bw // 2, y + bh // 2
            if x0 <= cx < x0 + w and y0 <= cy < y0 + h:
                out.append((text, (x - x0, y - y0, bw, bh)))
        return out


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


def near(p: tuple[int, int], q: tuple[int, int], tol: int = 8) -> bool:
    return abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol


class World:
    """假的游戏：当前画面 + 记下所有操作；react(world, 操作, 参数) 决定切到哪个画面。"""

    def __init__(self, scene: Scene, react: Callable[[World, str, tuple], None]) -> None:
        self.scene = scene
        self.react = react
        self.clicks: list[tuple[int, int]] = []
        self.keys: list[int] = []
        self.clipboard: list[str] = []
        self.typed: list[str] = []
        self.grabs = 0

    def grab(self) -> np.ndarray | None:
        self.grabs += 1
        assert self.grabs < 5000, "流程停不下来"
        return self.scene.img

    def click(self, x: int, y: int) -> bool:
        self.clicks.append((x, y))
        self.react(self, "click", (x, y))
        return True

    def press_key(self, vk: int) -> bool:
        self.keys.append(vk)
        self.react(self, "key", (vk,))
        return True

    def scroll(self, x: int, y: int, notches: int) -> bool:
        self.react(self, "scroll", (x, y, notches))
        return True

    def drag(self, x0: int, y0: int, x1: int, y1: int, seconds: float) -> bool:
        return True

    def set_clipboard(self, text: str) -> bool:
        self.clipboard.append(text)
        return True

    def type_text(self, text: str) -> bool:
        self.typed.append(text)
        return True

    def clicked(self, point: tuple[int, int]) -> int:
        return sum(1 for c in self.clicks if near(c, point))


def make_routine(
    world: World,
    options: DailyOptions | None = None,
    redeemed: set[str] | None = None,
    should_stop: Callable[[], bool] = lambda: False,
) -> tuple[DailyRoutine, list[str], list[str]]:
    clock = Clock()
    screen = Screen(world, FakeReader(), should_stop, sleep=clock.sleep, clock=clock.now)
    logs: list[str] = []
    done: list[str] = []
    routine = DailyRoutine(options or DailyOptions(), screen, logs.append, redeemed or set(), done.append)
    return routine, logs, done


HUD = Scene("大世界", [], templates=[("tool_tab", (1220, 600))])
PHONE = Scene(
    "手机",
    [T("万象收藏", 200, 200), T("活动中心", 300, 200)],
    templates=[("phone_mail", (368, 615)), ("phone_settings", (163, 615))],
)
POPUP = Scene("奖励弹窗", [T("获得物品", 640, 150), T("点击屏幕继续", 640, 640)])


# ================================================================ 画面换算


class FrameIO:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame
        self.clicks: list[tuple[int, int]] = []

    def grab(self) -> np.ndarray | None:
        return self.frame

    def click(self, x: int, y: int) -> bool:
        self.clicks.append((x, y))
        return True


def plain_screen(io: object) -> Screen:
    clock = Clock()
    return Screen(io, None, lambda: False, sleep=clock.sleep, clock=clock.now)  # type: ignore[arg-type]


def test_16x9_frame_is_resized_and_clicks_map_back() -> None:
    frame = np.full((1440, 2560, 3), 90, np.uint8)
    frame[400:600, 1000:1200] = 255  # 1280x720 下是 (500..600, 200..300)
    vp = daily.viewport_of(frame)
    assert (vp.frame_size, vp.top, vp.height) == ((2560, 1440), 0, 1440)
    assert vp.to_native(640, 360) == (1280, 720)
    assert vp.to_native(1279, 719) == (2558, 1438)
    assert vp.to_native(5000, -3) == (2558, 0)  # 超出范围的点夹到画面里

    io = FrameIO(frame)
    screen = plain_screen(io)
    small = screen.grab()
    assert small.shape == (720, 1280, 3)
    assert small[250, 550].tolist() == [255, 255, 255]
    assert small[100, 100].tolist() == [90, 90, 90]
    screen.click(640, 360, post_delay=0)
    screen.click(100, 50, post_delay=0)
    assert io.clicks == [(1280, 720), (200, 100)]


def test_16x10_letterbox_is_cropped_and_clicks_skip_the_bar() -> None:
    frame = np.zeros((1600, 2560, 3), np.uint8)
    frame[80:1520] = 100  # 中间 16:9 的游戏画面，上下各 80 像素黑边
    frame[790:810, 1270:1290] = 255  # 游戏画面正中间
    vp = daily.viewport_of(frame)
    assert (vp.top, vp.height) == (80, 1440)
    assert vp.to_native(0, 0) == (0, 80)
    assert vp.to_native(640, 360) == (1280, 800)

    io = FrameIO(frame)
    screen = plain_screen(io)
    small = screen.grab()
    assert small.shape == (720, 1280, 3)
    assert small[360, 640].tolist() == [255, 255, 255]
    assert small[0, 0].tolist() == [100, 100, 100]  # 黑边切掉了
    screen.click(640, 360, post_delay=0)
    assert io.clicks == [(1280, 800)]

    # 16:10 但上下不是黑边（游戏铺满了）：整张缩放
    full = np.full((1600, 2560, 3), 100, np.uint8)
    assert (daily.viewport_of(full).top, daily.viewport_of(full).height) == (0, 1600)


def test_grab_waits_while_game_not_in_foreground() -> None:
    frames = [None, None, None, BASE]

    class Flaky:
        def grab(self) -> np.ndarray | None:
            return frames.pop(0)

    clock = Clock()
    screen = Screen(Flaky(), None, lambda: False, sleep=clock.sleep, clock=clock.now)  # type: ignore[arg-type]
    assert screen.grab().shape == (720, 1280, 3)
    assert clock.t == pytest.approx(3 * daily.NO_FRAME_RETRY)
    assert screen.now() == pytest.approx(0.0)  # 等截图的时间不算进超时

    stop = {"now": False}

    class Gone:
        def grab(self) -> np.ndarray | None:
            stop["now"] = True
            return None

    screen = Screen(Gone(), None, lambda: stop["now"], sleep=clock.sleep, clock=clock.now)  # type: ignore[arg-type]
    with pytest.raises(Stopped):
        screen.grab()


# ================================================================ 找字


def test_find_text_priority_exact_and_substring() -> None:
    scene = Scene(
        "找字",
        [T("领取", 500, 110), T("一键领取", 600, 50), T("领取全部", 100, 105), T("前往", 300, 400)],
    )
    world = World(scene, lambda *_: None)
    routine, _, _ = make_routine(world)
    screen = routine.screen

    # 先按要找的字的先后，同一个字再按从上到下、从左到右；每行只出现一次
    hits = screen.find_text(("一键领取", "领取"))
    assert [h.text for h in hits] == ["一键领取", "领取全部", "领取"]
    assert hits[0] == TextHit("一键领取", 600, 50)
    # exact：整行一样才算
    assert [h.text for h in screen.find_text("领取", exact=True)] == ["领取"]
    # 包含就算
    assert [h.text for h in screen.find_text("全部")] == ["领取全部"]
    # 只在区域里找
    assert [h.text for h in screen.find_text("领取", roi=(0, 0, 400, 200))] == ["领取全部"]
    assert screen.find_text("领取", roi=(0, 300, 1280, 400)) == []
    assert screen.first_text(("没有", "前往")) == TextHit("前往", 300, 400)
    assert screen.find_text(()) == []


# ================================================================ 飞件箱


def mail_world() -> tuple[World, dict[str, int]]:
    mail = Scene(
        "飞件箱",
        [
            T("飞件箱", 100, 40),
            T("日常飞件", 145, 92),
            T("系统飞件", 335, 92),
            T("领取全部", 326, 661),
            T("删除已读", 125, 661),
        ],
        templates=[("close_x", (1222, 40))],
    )
    confirm = Scene("删除确认", [T("确定删除已读飞件吗", 640, 380), T("确认", 740, 520)])
    stats = {"claims": 0, "deletes": 0}

    def react(w: World, kind: str, arg: tuple) -> None:
        s = w.scene
        if kind == "key" and arg[0] == VK_ESCAPE:
            w.scene = {HUD.name: PHONE, PHONE.name: HUD, mail.name: PHONE}.get(s.name, s)
            return
        if kind != "click":
            return
        p = arg
        if s is PHONE and near(p, (368, 615)):
            w.scene = mail
        elif s is mail and near(p, (326, 661)):
            stats["claims"] += 1
            w.scene = POPUP
        elif s is mail and near(p, (125, 661)):
            w.scene = confirm
        elif s is mail and near(p, (1222, 40)):
            w.scene = PHONE
        elif s is confirm and near(p, (740, 520)):
            stats["deletes"] += 1
            w.scene = mail
        elif s is POPUP and near(p, REWARD_DISMISS_PT):
            w.scene = mail

    return World(HUD, react), stats


@pytest.mark.parametrize("delete_read", [False, True])
def test_mail_claims_both_tabs_and_deletes_only_when_asked(delete_read: bool) -> None:
    world, stats = mail_world()
    routine, logs, _ = make_routine(world, DailyOptions(delete_read_mail=delete_read))
    assert routine.claim_mail() is True
    assert routine.last_result == "完成"
    assert world.keys[0] == VK_ESCAPE  # 大世界按 Esc 打开手机
    assert world.clicked((368, 615)) == 1  # 手机底栏的飞件箱
    assert world.clicked((145, 92)) == 1 and world.clicked((335, 92)) == 1  # 两个标签都点了
    assert stats["claims"] == 2
    assert world.clicked(REWARD_DISMISS_PT) == 2  # 每次领完都关了奖励弹窗
    assert stats["deletes"] == (2 if delete_read else 0)
    assert world.clicked((125, 661)) == (2 if delete_read else 0)
    assert world.scene is HUD  # 最后回到大世界
    assert any("飞件箱领完了" in line for line in logs)


# ================================================================ 活动中心


def olive_cards(img: np.ndarray) -> None:
    """七盏茶 1、2 号卡片已经领过（橄榄金色），3 号以后没领（背景色）。"""
    hsv = np.zeros((1, 1, 3), np.uint8)
    hsv[0, 0] = (25, 150, 150)
    olive = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    for cx, cy in SEVEN_TEA_CARDS[:2]:
        img[cy - 50 : cy + 40, cx - 45 : cx + 45] = olive


def events_world() -> tuple[World, dict[str, object]]:
    tea = (120, 160)
    fest = (120, 230)
    plain = (120, 300)
    grow = (120, 160)
    content = {
        "tea": [T("购买礼包", 500, 150), T("前往", 600, 150), T("兑换领取", 760, 150)],
        "fest": [T("领取", 900, 400), T("前往领取", 900, 500), T("充值领奖", 900, 560)],
        "plain": [T("领取", 900, 450)],
        "grow": [T("签到", 800, 300)],
    }
    state: dict[str, object] = {"cat": 0, "sel": None, "fest_done": False, "grow_done": False, "tea": []}
    cache: dict[tuple, Scene] = {}

    def paint(img: np.ndarray) -> None:
        olive_cards(img)
        cv2.circle(img, (195, 230), 6, (0, 0, 255), -1)  # 「庆典活动」标签上的小红点

    def scene() -> Scene:
        key = (state["cat"], state["sel"], state["fest_done"], state["grow_done"])
        if key not in cache:
            lines = [T("活动中心", 100, 50)]
            if state["cat"] == 0:
                lines += [T("树下七日七盏茶", *tea), T("庆典活动", *fest), T("普通活动", *plain)]
            else:
                lines += [T("新手成长礼", *grow)]
            for text, box in content.get(str(state["sel"]), []):
                if text == "领取" and state["sel"] == "fest" and state["fest_done"]:
                    continue
                if text == "签到" and state["grow_done"]:
                    continue
                lines.append((text, box))
            cache[key] = Scene(f"活动中心{key}", lines, templates=[("close_x", (1222, 40))], paint=paint)
        return cache[key]

    def react(w: World, kind: str, arg: tuple) -> None:
        s = w.scene
        if kind == "key":
            if s is HUD and arg[0] == VK_F2:
                w.scene = scene()
            return
        if kind != "click":
            return
        p = arg
        if s is POPUP:
            if near(p, REWARD_DISMISS_PT):
                w.scene = scene()
            return
        if s is HUD:
            return
        if near(p, (1222, 40)):
            w.scene = HUD
            return
        if near(p, EVENTS_CAT_POINTS[1]):
            state.update(cat=1, sel=None)
        elif state["cat"] == 0 and near(p, tea):
            state["sel"] = "tea"
        elif state["cat"] == 0 and near(p, fest):
            state["sel"] = "fest"
        elif state["cat"] == 0 and near(p, plain):
            state["sel"] = "plain"
        elif state["cat"] == 1 and near(p, grow):
            state["sel"] = "grow"
        elif state["sel"] == "tea" and any(near(p, c) for c in SEVEN_TEA_CARDS):
            state["tea"].append(p)  # type: ignore[union-attr]
            w.scene = POPUP
            return
        elif state["sel"] == "fest" and near(p, (900, 400)) and not state["fest_done"]:
            state["fest_done"] = True
            w.scene = POPUP
            return
        elif state["sel"] == "grow" and near(p, (800, 300)) and not state["grow_done"]:
            state["grow_done"] = True
            w.scene = POPUP
            return
        w.scene = scene()

    return World(HUD, react), state


def test_events_visits_red_dot_pills_skips_forbidden_and_claims_one_tea_card() -> None:
    world, state = events_world()
    routine, logs, _ = make_routine(world)
    assert routine.claim_events() is True
    assert world.keys[0] == VK_F2  # 大世界直接按 F2
    # 七盏茶只点了第一张没领的（3 号），一张
    assert state["tea"] == [SEVEN_TEA_CARDS[2]]
    # 有小红点的「庆典活动」进去领了，名字带成长礼的签到了
    assert state["fest_done"] is True
    assert state["grow_done"] is True
    # 没红点、名字也不像签到的「普通活动」没点进去，它里面的领取也没点
    assert world.clicked((120, 300)) == 0
    assert world.clicked((900, 450)) == 0
    # 带购买 / 前往 / 兑换 / 充值的按钮一个都没点
    for forbidden in [(500, 150), (600, 150), (760, 150), (900, 500), (900, 560)]:
        assert world.clicked(forbidden) == 0, forbidden
    assert world.scene is HUD
    assert any("活动中心领完了" in line for line in logs)


def test_tea_does_nothing_when_all_cards_claimed() -> None:
    def paint(img: np.ndarray) -> None:
        hsv = np.zeros((1, 1, 3), np.uint8)
        hsv[0, 0] = (25, 150, 150)
        olive = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        for cx, cy in SEVEN_TEA_CARDS:
            img[cy - 50 : cy + 40, cx - 45 : cx + 45] = olive

    scene = Scene("全领过", [T("活动中心", 100, 50)], paint=paint)
    assert all(daily.is_card_claimed(scene.img, cx, cy) for cx, cy in SEVEN_TEA_CARDS)
    assert not daily.is_card_claimed(BASE, *SEVEN_TEA_CARDS[0])
    world = World(scene, lambda *_: None)
    routine, _, _ = make_routine(world)
    assert routine._handle_seven_tea() == 0
    assert world.clicks == []


# ================================================================ 万象收藏


def test_encyclopedia_badge_maps_to_button_center() -> None:
    target = daily.encyclopedia_main_target
    # 角标在按钮右上方：点按钮中间
    assert target(614, 208) == ("植物", 584, 238)
    assert target(1044, 214) == ("杂物", 1014, 244)
    assert target(288, 448) == ("家具", 258, 478)
    assert target(902, 369) == ("服饰", 872, 399)
    assert target(628, 505) == ("生物", 598, 535)
    assert target(1025, 547) == ("菜肴", 995, 577)
    assert target(187, 630) == ("当前收藏值", 147, 655)
    # 按钮在角标右边太远（不是它的角标）、或者离哪个按钮都超过 150：点角标左下方一点
    assert target(560, 220) == ("分类", 514, 250)
    assert target(700, 100) == ("分类", 654, 130)
    assert target(20, 700) == ("分类", 40, 680)


def test_find_gift_badges_finds_each_badge_once() -> None:
    img = BASE.copy()
    paste(img, "gift_badge", (614, 208))
    paste(img, "gift_badge", (187, 630))
    assert daily.find_gift_badges(img, daily.ENCYCLOPEDIA_MAIN_BADGE_ROI, 0.76, prefilter=False) == [
        (187, 630),
        (614, 208),
    ]
    assert daily.find_gift_badges(img, daily.ENCYCLOPEDIA_MAIN_BADGE_ROI, 0.76) == [(187, 630), (614, 208)]
    assert daily.find_gift_badges(BASE, daily.ENCYCLOPEDIA_MAIN_BADGE_ROI, 0.76) == []


# ================================================================ 兑换码


def test_parse_redeem_codes_and_builtin_list() -> None:
    assert daily.parse_redeem_codes(" AAA, BBB，CCC;DDD；EEE|FFF、GGG\nHHH  AAA ") == [
        "AAA",
        "BBB",
        "CCC",
        "DDD",
        "EEE",
        "FFF",
        "GGG",
        "HHH",
    ]
    assert daily.parse_redeem_codes("") == []
    builtin = daily.load_builtin_codes()
    assert builtin and "XBGD666" in builtin


def test_terminal_redeem_messages() -> None:
    terminal = ["兑换成功", "该兑换码已被使用", "兑换码已过期", "兑换码不存在", "兑换次数已达上限", "兑换码无效"]
    temporary = ["网络繁忙，请稍后再试", "操作过于频繁", "活动尚未开启", "兑换未成功", "", "服务器连接超时"]
    assert all(daily.is_terminal_redeem_message(m) for m in terminal)
    assert not any(daily.is_terminal_redeem_message(m) for m in temporary)


def redeem_world() -> tuple[World, dict[str, object]]:
    settings = Scene(
        "设置",
        [T("设置", 100, 50)],
        templates=[("settings_account", (751, 44)), ("close_x", (1222, 40))],
    )
    account_lines = [T("设置", 100, 50), T("前往兑换", *REDEEM_GO_FALLBACK)]
    account_tpl = [("settings_account", (751, 44)), ("close_x", (1222, 40))]
    account = Scene("账号", account_lines, templates=account_tpl)
    modal_lines = [*account_lines, T("请输入兑换码", 640, 215), T("兑换", *REDEEM_SUBMIT_FALLBACK)]
    modal = Scene("兑换框", modal_lines, templates=account_tpl)

    def red(img: np.ndarray) -> None:
        x, y = REDEEM_INLINE_ERR_ROI[:2]
        img[y + 20 : y + 40, x + 100 : x + 280] = (0, 0, 230)

    modal_err = Scene("兑换框红字", [*modal_lines, T("兑换码已过期", 640, 268)], templates=account_tpl, paint=red)

    def dialog(body: str) -> Scene:
        return Scene(
            f"兑换提示 {body}",
            [T("兑换提示", 640, 220), T(body, 640, 320), T("确认", *REDEEM_CONFIRM_FALLBACK)],
        )

    outcomes = {
        "AAA": dialog("兑换成功，奖励已发往飞件箱"),
        "CCC": dialog("网络繁忙，请稍后再试"),
        "DDD": modal_err,
    }
    state: dict[str, object] = {"input": "", "clip": "", "submitted": []}

    def react(w: World, kind: str, arg: tuple) -> None:
        s = w.scene
        if kind == "key":
            if arg[0] == VK_ESCAPE:
                w.scene = {HUD.name: PHONE, PHONE.name: HUD}.get(s.name, s)
            return
        if kind != "click":
            return
        p = arg
        if s is PHONE and near(p, (163, 615)):
            w.scene = settings
        elif s in (settings, account) and near(p, (1222, 40)):
            w.scene = PHONE
        elif s is settings and near(p, (751, 44)):
            w.scene = account
        elif s is account and near(p, REDEEM_GO_FALLBACK):
            w.scene = modal
        elif s in (modal, modal_err):
            if near(p, REDEEM_CLEAR_PT, 3):
                state["input"] = ""
            elif near(p, REDEEM_PASTE_PT, 3):
                state["input"] = w.clipboard[-1]
            elif near(p, REDEEM_SUBMIT_FALLBACK, 3):
                code = str(state["input"])
                state["submitted"].append(code)  # type: ignore[union-attr]
                w.scene = outcomes[code]
            elif near(p, REDEEM_MODAL_CLOSE_PT, 3):
                w.scene = account
        elif s.name.startswith("兑换提示") and near(p, REDEEM_CONFIRM_FALLBACK, 3):
            w.scene = account

    return World(HUD, react), state


def test_redeem_skips_done_codes_and_records_only_finished_ones() -> None:
    world, state = redeem_world()
    options = DailyOptions(redeem=True, builtin_codes=False, custom_codes="DDD AAA, BBB；CCC|AAA")
    redeemed = {"BBB"}
    routine, logs, done = make_routine(world, options, redeemed)
    assert routine.redeem_codes() is True
    assert routine.last_result == "完成"
    # BBB 兑换过了，不再提交；AAA 只提交一次
    assert world.clipboard == ["DDD", "AAA", "CCC"]
    assert state["submitted"] == ["DDD", "AAA", "CCC"]
    # 过期（红字）和成功（对话框）记下来；网络繁忙不记
    assert done == ["DDD", "AAA"]
    assert redeemed == {"BBB", "DDD", "AAA"}
    # DDD 出红字后输入框还开着：下一个码先点 × 清空
    assert world.clicked(REDEEM_CLEAR_PT) == 1
    assert world.clicked(REDEEM_PASTE_PT) == 3
    assert world.clicked(REDEEM_MODAL_CLOSE_PT) == 0  # 最后一个是对话框，框已经关了
    assert world.scene is HUD
    assert any("成功 1 个" in line for line in logs)


def slow_redeem_world(delay_grabs: dict[str, int]) -> tuple[World, dict[str, object]]:
    """服务器慢：delay_grabs 里的码点了「兑换」以后，再截这么多次图结果才出来，这期间画面不变（上一个码的红字还在）。"""
    world, state = redeem_world()
    react = world.react
    pending: dict[str, object] = {}

    def slow_react(w: World, kind: str, arg: tuple) -> None:
        before = w.scene
        react(w, kind, arg)
        submitted = state["submitted"]
        if kind == "click" and near(arg, REDEEM_SUBMIT_FALLBACK, 3) and submitted:  # type: ignore[arg-type]
            code = submitted[-1]  # type: ignore[index]
            if code in delay_grabs:
                pending["scene"], pending["left"] = w.scene, delay_grabs[code]
                w.scene = before

    class Slow(World):
        def grab(self) -> np.ndarray | None:
            if pending and int(pending["left"]) <= 0:  # type: ignore[call-overload]
                self.scene = pending.pop("scene")  # type: ignore[assignment]
                pending.clear()
            elif pending:
                pending["left"] = int(pending["left"]) - 1  # type: ignore[call-overload]
            return super().grab()

    slow = Slow(world.scene, slow_react)
    return slow, state


def test_redeem_does_not_take_old_red_text_as_new_result() -> None:
    """DDD 出了红字（过期）；AAA 点了「兑换」以后服务器慢，红字还是 DDD 的：不能把 AAA 记成过期，要等它自己的成功对话框。"""
    world, state = slow_redeem_world({"AAA": 4})
    routine, logs, done = make_routine(world, DailyOptions(redeem=True, builtin_codes=False, custom_codes="DDD AAA"))
    assert routine.redeem_codes() is True
    assert state["submitted"] == ["DDD", "AAA"]
    assert done == ["DDD", "AAA"]
    assert any("AAA：兑换成功" in line for line in logs)
    assert any("成功 1 个" in line for line in logs)


def test_redeem_same_red_text_for_whole_wait_is_not_recorded() -> None:
    """两个码连着兑换，等满了也只看到上一个码那句红字：分不清是不是它的结果（服务器可能还没回），不记，下次再试。"""
    world, state = redeem_world()
    routine, logs, done = make_routine(world, DailyOptions(redeem=True, builtin_codes=False, custom_codes="DDD EEE"))
    orig = world.react

    def react(w: World, kind: str, arg: tuple) -> None:
        if kind == "click" and near(arg, REDEEM_SUBMIT_FALLBACK, 3) and state["input"] == "EEE":
            state["submitted"].append("EEE")  # type: ignore[union-attr]
            return  # EEE 也过期：画面不变，还是同一句红字
        orig(w, kind, arg)

    world.react = react
    assert routine.redeem_codes() is True
    assert done == ["DDD"]
    assert any("EEE：只看到和上一个码一样的" in line for line in logs)


def test_redeem_late_dialog_is_confirmed_before_next_code() -> None:
    """AAA 的成功对话框等了 4.5 秒都没来（红字还是 DDD 的），到下一个码时才弹出来：先点「确认」关掉，再兑换下一个。"""
    # 13 次截图：AAA 等满 4.5 秒（这期间截的图）以后、下一个码开始前那一次截图时对话框正好弹出来
    world, state = slow_redeem_world({"AAA": 13})
    routine, logs, done = make_routine(
        world, DailyOptions(redeem=True, builtin_codes=False, custom_codes="DDD AAA CCC")
    )
    assert routine.redeem_codes() is True
    assert state["submitted"] == ["DDD", "AAA", "CCC"]
    assert any("AAA 的结果晚到了：兑换成功" in line for line in logs)
    assert done == ["DDD", "AAA"]  # 不重复记
    assert world.clicked(REDEEM_CONFIRM_FALLBACK) == 2  # AAA 晚到的对话框、CCC 的对话框
    assert world.scene is HUD


def test_redeem_late_dialog_for_last_code() -> None:
    """最后一个码的成功对话框等满了才来：读结果、点「确认」，不在对话框上点兑换框的 ×。"""
    world, _ = slow_redeem_world({"AAA": 13})
    routine, logs, done = make_routine(world, DailyOptions(redeem=True, builtin_codes=False, custom_codes="DDD AAA"))
    assert routine.redeem_codes() is True
    assert any("AAA 的结果晚到了：兑换成功" in line for line in logs)
    assert done == ["DDD", "AAA"]
    assert world.clicked(REDEEM_MODAL_CLOSE_PT) == 0
    assert any("成功 1 个" in line for line in logs)
    assert world.scene is HUD


def test_redeem_skips_when_everything_already_redeemed() -> None:
    world = World(HUD, lambda *_: None)
    redeemed = set(daily.load_builtin_codes())
    routine, _, done = make_routine(world, DailyOptions(redeem=True), redeemed)
    assert routine.redeem_codes() is True
    assert routine.last_result.startswith("跳过：") and str(len(redeemed)) in routine.last_result
    assert world.clicks == [] and world.keys == [] and done == []


# ================================================================ 星空街市 / 没有文字识别


def test_bazaar_skips_when_not_in_bazaar() -> None:
    world = World(HUD, lambda *_: None)
    routine, _, _ = make_routine(world)
    assert routine.claim_bazaar_daily() is True
    assert routine.last_result.startswith("跳过：不在星空街市")
    assert world.keys == [] and world.clicks == []


def test_without_ocr_every_module_is_skipped() -> None:
    world = World(HUD, lambda *_: None)
    clock = Clock()
    screen = Screen(world, None, lambda: False, sleep=clock.sleep, clock=clock.now)
    routine = DailyRoutine(DailyOptions(bazaar=True, redeem=True), screen, lambda _: None, set(), lambda _: None)
    results = routine.run()
    assert set(results.values()) == {"跳过：没有文字识别（OCR）"}
    assert world.clicks == [] and world.keys == []


# ================================================================ 出错 / 停止


def test_failing_module_does_not_stop_the_rest() -> None:
    world = World(HUD, lambda *_: None)
    routine, logs, _ = make_routine(world, DailyOptions(redeem=True, builtin_codes=False))
    ran: list[str] = []

    def boom() -> bool:
        ran.append("mail")
        raise RuntimeError("坏了")

    def no() -> bool:
        ran.append("events")
        return routine._fail("故意失败")

    def yes() -> bool:
        ran.append("encyclopedia")
        return True

    routine._claim_mail = boom  # type: ignore[method-assign]
    routine._claim_events = no  # type: ignore[method-assign]
    routine._claim_encyclopedia = yes  # type: ignore[method-assign]
    results = routine.run()
    assert ran == ["mail", "events", "encyclopedia"]
    assert list(results) == ["飞件箱", "活动中心", "万象收藏", "星空街市每日交游", "兑换码"]
    assert results["飞件箱"].startswith("失败：出错了") and "坏了" in results["飞件箱"]
    assert results["活动中心"] == "失败：故意失败"
    assert results["万象收藏"] == "完成"
    assert results["星空街市每日交游"] == "跳过：没勾选"
    assert results["兑换码"].startswith("跳过：没有要兑换的码")
    assert any("每日领奖结束" in line for line in logs)


def test_stopped_stops_everything() -> None:
    stop = {"now": False}
    world = World(HUD, lambda *_: None)
    routine, _, _ = make_routine(world, should_stop=lambda: stop["now"])
    ran: list[str] = []

    def mail() -> bool:
        ran.append("mail")
        stop["now"] = True
        routine.screen.wait(1.0)
        return True

    def later() -> bool:
        ran.append("later")
        return True

    routine._claim_mail = mail  # type: ignore[method-assign]
    routine._claim_events = later  # type: ignore[method-assign]
    routine._claim_encyclopedia = later  # type: ignore[method-assign]
    with pytest.raises(Stopped):
        routine.run()
    assert ran == ["mail"]
    assert world.clicks == [] and world.keys == []  # 停下以后没有再去关页面


# ---------------------------------------------------------------- 剪贴板


def _game_io(
    monkeypatch: pytest.MonkeyPatch, text: str | None, has_data: bool, plain: bool = True
) -> tuple[object, list[str]]:
    from betterpp import daily_runner, win32

    calls: list[str] = []
    monkeypatch.setattr(win32, "get_clipboard", lambda: text)
    monkeypatch.setattr(win32, "clipboard_has_data", lambda: has_data)
    monkeypatch.setattr(win32, "clipboard_is_plain_text", lambda: plain and text is not None)
    monkeypatch.setattr(win32, "set_clipboard", lambda t: calls.append(f"set:{t}") or True)
    monkeypatch.setattr(win32, "clear_clipboard", lambda: calls.append("clear") or True)
    return daily_runner.GameIO(None, lambda: None), calls  # type: ignore[arg-type]


def test_clipboard_with_image_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """剪贴板里是图片 / 文件（读不出文字但有东西）：不动它，让兑换码改成直接打字。"""
    io, calls = _game_io(monkeypatch, None, has_data=True)
    assert io.set_clipboard("CODE1") is False  # type: ignore[attr-defined]
    io.restore_clipboard()  # type: ignore[attr-defined]
    assert calls == []


def test_clipboard_with_formatted_text_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """从 Word / 网页复制的（有文字也有格式）：放回去只剩文字，格式会丢，所以也不动它。"""
    io, calls = _game_io(monkeypatch, "带格式的字", has_data=True, plain=False)
    assert io.set_clipboard("CODE1") is False  # type: ignore[attr-defined]
    io.restore_clipboard()  # type: ignore[attr-defined]
    assert calls == []


def test_clipboard_text_is_put_back(monkeypatch: pytest.MonkeyPatch) -> None:
    io, calls = _game_io(monkeypatch, "原来的字", has_data=True)
    assert io.set_clipboard("CODE1") and io.set_clipboard("CODE2")  # type: ignore[attr-defined]
    io.restore_clipboard()  # type: ignore[attr-defined]
    assert calls == ["set:CODE1", "set:CODE2", "set:原来的字"]


def test_empty_clipboard_is_emptied_again(monkeypatch: pytest.MonkeyPatch) -> None:
    io, calls = _game_io(monkeypatch, None, has_data=False)
    assert io.set_clipboard("CODE1")  # type: ignore[attr-defined]
    io.restore_clipboard()  # type: ignore[attr-defined]
    assert calls == ["set:CODE1", "clear"]
