"""一键领取：礼物角标的识别，和「一直点礼物、没了就 Esc 退回手机菜单」的流程。用假的游戏、假的时钟。

礼物角标的样子取自 phone_menu（手机菜单里应用图标上的角标：上面那个在络米足迹上，下面那个在小栖地上）；
页面是拼出来的：随便画点东西，再贴几个角标。
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision
from betterpp.collect import (
    IDLE_TIMEOUT,
    MAX_CLICKS,
    MAX_ESC_IN_A_ROW,
    MAX_OPENS,
    MAX_TRIES,
    VK_ESCAPE,
    CollectAll,
)

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


MENU = load("phone_menu")  # 1280x720，络米足迹和小栖地的图标上有礼物角标
WORLD = load("world_after_pick")  # 大世界：左上角手机图标上也有礼物角标（不能点）
FOOTPRINT = load("footprint_resident_claimable")  # 络米足迹页面：标签、分类上都有角标（不在这里点）
MENU_GIFTS = [(480, 185), (480, 405)]  # 截图里的两个角标（1280 画面）
FOOT = MENU_GIFTS[0]  # 络米足迹图标上的
APP_A = MENU_GIFTS[1]  # 小栖地图标上的
APP_B = (205, 296)  # 万象收藏图标上（贴上去的）
R = 14  # 角标半径（1280 画面）


def cut_gift() -> np.ndarray:
    x, y = MENU_GIFTS[1]
    return MENU[y - R - 2 : y + R + 3, x - R - 2 : x + R + 3].copy()


GIFT = cut_gift()


def erase(img: np.ndarray, point: tuple[int, int]) -> None:
    x, y = point
    img[y - R - 3 : y + R + 4, x - R - 3 : x + R + 4] = img[y - R - 6, x - R - 6]


def paste(img: np.ndarray, point: tuple[int, int]) -> None:
    x, y = point
    h, w = GIFT.shape[:2]
    img[y - h // 2 : y - h // 2 + h, x - w // 2 : x - w // 2 + w] = GIFT


def page(gifts: list[tuple[int, int]], mark: int = 0) -> np.ndarray:
    """拼出来的页面。mark 不一样画出来的内容就不一样（换了标签之类）。"""
    img = np.full((720, 1280, 3), (200, 222, 236), np.uint8)
    cv2.rectangle(img, (100, 100), (1180, 620), (90, 120, 150), -1)  # 随便画点内容
    cv2.rectangle(img, (150 + 200 * mark, 450), (300 + 200 * mark, 580), (240, 240, 240), -1)
    for g in gifts:
        paste(img, g)
    return img


def menu(gifts: list[tuple[int, int]]) -> np.ndarray:
    img = MENU.copy()
    for g in MENU_GIFTS:
        erase(img, g)
    for g in gifts:
        paste(img, g)
    return img


def near(clicks: list[tuple[int, int]], point: tuple[int, int]) -> int:
    return sum(abs(x - point[0]) <= 4 and abs(y - point[1]) <= 4 for x, y in clicks)


# ---------------------------------------------------------------- 识别


@pytest.mark.parametrize("width", [640, 960, 1280, 1920, 2560])
def test_menu_gifts_at_any_size(width: int) -> None:
    interp = cv2.INTER_AREA if width < 1280 else cv2.INTER_CUBIC
    frame = cv2.resize(MENU, (width, width * 9 // 16), interpolation=interp)
    s = width / 1280
    found = vision.find_reward_gifts(frame)
    assert len(found) == 2
    for (x, y), (ex, ey) in zip(found, MENU_GIFTS, strict=True):
        assert abs(x - ex * s) <= 3 * s + 1 and abs(y - ey * s) <= 3 * s + 1
    assert all(type(v) is int for p in found for v in p)


def test_erased_menu_has_no_gifts() -> None:
    assert vision.find_reward_gifts(menu([])) == []
    assert vision.footprint_entry(menu([])) is not None  # 还认得出是手机菜单
    assert len(vision.find_reward_gifts(menu([APP_A, APP_B]))) == 2


@pytest.mark.parametrize("name", ["chapter_banner", "world_hungry", "world_bug_marker", "catch_popup"])
def test_only_the_real_badge_in_the_world(name: str) -> None:
    """大世界里只有左上角手机图标、右上角背包图标上的礼物角标；「篇章完成」的橙色字、星湾的「!」角标都不算。"""
    frame = load(name)
    s = frame.shape[1] / 2560
    for x, y in vision.find_reward_gifts(frame):
        assert y < 90 * s and (x < 300 * s or x > 2200 * s), (name, x, y)


def test_footprint_badges_are_gifts() -> None:
    found = vision.find_reward_gifts(FOOTPRINT)
    assert len(found) >= 5


# ---------------------------------------------------------------- 流程


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class FakeGame:
    """假的游戏：手机菜单上两个应用有礼物（络米足迹上也有一个，不该点），点开各是一页礼物；
    点一个领一个，Esc 退一层，在手机菜单上按 Esc 回到大世界。"""

    def __init__(self, start: str = "menu") -> None:
        self.gifts: dict[str, list[tuple[int, int]]] = {
            "menu": [APP_B, APP_A],
            "a": [(300, 200), (700, 200)],
            "b": [(640, 400)],
        }
        self.footprint = True  # 络米足迹上有礼物
        self.opens = {APP_A: "a", APP_B: "b", FOOT: "foot"}  # 点菜单上的哪个打开哪一页
        self.stack = (
            ["world", "menu"] if start == "menu" else ["world"] if start == "world" else ["world", "menu", start]
        )
        self.stuck: set[tuple[int, int]] = set()  # 点了没反应的礼物
        self.allow = True
        self.clicks: list[tuple[int, int]] = []
        self.keys: list[int] = []

    @property
    def screen(self) -> str:
        return self.stack[-1]

    def press_key(self, vk: int) -> bool:
        if not self.allow:
            return False
        self.keys.append(vk)
        if vk == VK_ESCAPE:
            if self.screen == "world":
                self.stack.append("menu")
            else:
                self.stack.pop()
                if self.screen == "menu":
                    # 这个应用领完了：菜单上它的角标也没了
                    for g, name in self.opens.items():
                        if name in self.gifts and not self.gifts[name] and g in self.gifts["menu"]:
                            self.gifts["menu"].remove(g)
        return True

    def click(self, x: int, y: int) -> bool:
        if not self.allow:
            return False
        self.clicks.append((x, y))
        assert self.screen not in ("world", "foot"), f"{self.screen} 里不能点"
        assert not (self.screen == "menu" and near([(x, y)], FOOT)), "络米足迹的角标不该点"
        for g in list(self.gifts.get(self.screen, [])):
            if near([(x, y)], g):
                if g in self.stuck:
                    return True
                if self.screen == "menu":
                    self.stack.append(self.opens[g])
                else:
                    self.gifts[self.screen].remove(g)
                return True
        return True

    def frame(self) -> np.ndarray:
        if self.screen == "world":
            return WORLD
        if self.screen == "menu":
            return menu(self.gifts["menu"] + ([FOOT] if self.footprint else []))
        if self.screen == "foot":
            return FOOTPRINT
        if self.screen == "blank":
            return page([])
        return page(self.gifts[self.screen], mark=ord(self.screen[0]) % 4)


def run(game: FakeGame, seconds: float = 120.0, frame=None) -> tuple[CollectAll, list[str]]:
    clock, logs = Clock(), []
    job = CollectAll(game, clock=clock, log=logs.append)
    end = clock.t + seconds
    while not job.done and clock.t < end:
        job.on_frame(frame() if frame else game.frame())
        clock.t += 0.05
    return job, logs


def test_claims_everything_and_returns_to_menu() -> None:
    game = FakeGame()
    job, logs = run(game)
    assert job.done and job.ok
    assert job.clicks == 5 and len(game.clicks) == 5
    assert game.keys == [VK_ESCAPE, VK_ESCAPE]  # 两个应用领完各退一层
    assert game.screen == "menu" and not game.gifts["a"] and not game.gifts["b"] and not game.gifts["menu"]
    assert near(game.clicks, FOOT) == 0
    assert job.footprint_left and any("络米足迹上也有礼物" in line for line in logs)
    assert logs[-1] == "手机菜单里没有礼物了，一键领取结束（一共点了 5 下）"


def test_no_footprint_gift_means_no_chain() -> None:
    game = FakeGame()
    game.footprint = False
    job, _ = run(game)
    assert job.ok and job.clicks == 5 and not job.footprint_left


def test_starts_in_world_by_opening_phone() -> None:
    game = FakeGame(start="world")
    job, logs = run(game)
    assert job.ok and job.clicks == 5
    assert game.keys[0] == VK_ESCAPE and "先打开手机菜单" in logs[0]


def test_never_clicks_in_world() -> None:
    game = FakeGame(start="world")
    game.press_key = lambda vk: game.keys.append(vk) or True  # type: ignore[method-assign]  # Esc 打不开菜单
    job, logs = run(game)
    assert job.done and not job.ok and game.clicks == [] and game.keys == [VK_ESCAPE] * MAX_OPENS
    assert "都没打开手机菜单" in logs[-1]


def test_footprint_page_is_left_alone() -> None:
    """进到了络米足迹页面（比如自己点开的）：一下都不点，Esc 退出来，交给领取络米足迹。"""
    game = FakeGame(start="foot")
    job, logs = run(game)
    assert job.ok and job.footprint_left and job.clicks == 5
    assert game.keys[0] == VK_ESCAPE and any("络米足迹页面" in line for line in logs[:3])


def test_stuck_gift_is_given_up() -> None:
    game = FakeGame()
    game.stuck.add((700, 200))  # a 页上第二个礼物点了没反应
    job, logs = run(game)
    assert job.done and job.ok
    assert near(game.clicks, (700, 200)) == MAX_TRIES
    assert game.gifts["a"] == [(700, 200)] and game.gifts["b"] == []  # 别的都领了
    assert "没再点" in logs[-1]


def test_same_spot_on_a_changed_screen_keeps_going() -> None:
    """列表里领完一个，下一个挪到同一个位置：画面变了，不算点了没反应，多少个都领完。"""
    game = FakeGame(start="a")
    game.gifts["menu"] = []  # 菜单上没有别的礼物：领完退回菜单就结束
    game.footprint = False
    left = [25]  # 还剩几个

    def click(x: int, y: int) -> bool:
        game.clicks.append((x, y))
        if game.screen == "a" and left[0] and near([(x, y)], (300, 200)):
            left[0] -= 1
        return True

    def frame() -> np.ndarray:
        if game.screen != "a":
            return game.frame()
        img = page([(300, 200)] if left[0] else [])
        # 挪上来的是另一件东西：礼物旁边的图标不一样了
        icon = np.random.default_rng(left[0]).integers(0, 256, (6, 6, 3), dtype=np.uint8)
        img[180:222, 252:282] = cv2.resize(icon, (30, 42), interpolation=cv2.INTER_NEAREST)
        return img

    game.click = click  # type: ignore[method-assign]
    job, logs = run(game, seconds=200, frame=frame)
    assert job.ok and left[0] == 0 and near(game.clicks, (300, 200)) == 25
    assert "没再点" not in logs[-1]


def test_tab_badges_do_not_loop_and_content_is_claimed() -> None:
    """页面最上面两个标签都带角标：点另一个标签会切过去，切回来画面一模一样。内容里的礼物先点、都领到，不会来回切个没完。"""
    tabs = [(300, 25), (600, 25)]
    state = {"tab": 0, "content": {0: [(400, 300)], 1: [(800, 300), (900, 400)]}}
    game = FakeGame(start="t")
    game.gifts["menu"] = []
    game.footprint = False
    game.gifts["t"] = []

    def click(x: int, y: int) -> bool:
        game.clicks.append((x, y))
        if game.screen != "t":
            return True
        for i, tab in enumerate(tabs):
            if near([(x, y)], tab):
                state["tab"] = i
        content = state["content"][state["tab"]]
        for g in list(content):
            if near([(x, y)], g):
                content.remove(g)
        return True

    def frame() -> np.ndarray:
        if game.screen != "t":
            return game.frame()
        return page(tabs + state["content"][state["tab"]], mark=state["tab"])

    game.click = click  # type: ignore[method-assign]
    job, _ = run(game, seconds=200, frame=frame)
    assert job.ok and state["content"] == {0: [], 1: []}
    assert job.clicks <= 15


def test_tab_highlight_does_not_restart_the_count() -> None:
    """左边一列标签都带角标（领奖要点里面的按钮，角标一直在），选中的标签底色会变：
    每个标签选中 / 没选中两种样子各自最多点 MAX_TRIES 次，不会因为颜色变来变去一直重新数。"""
    tabs = [(150, 150 + 90 * i) for i in range(5)]
    state = {"tab": 0}
    game = FakeGame(start="t")
    game.gifts["menu"] = []
    game.footprint = False
    game.gifts["t"] = []

    def click(x: int, y: int) -> bool:
        game.clicks.append((x, y))
        for i, tab in enumerate(tabs):
            if game.screen == "t" and near([(x, y)], tab):
                state["tab"] = i
        return True

    def frame() -> np.ndarray:
        if game.screen != "t":
            return game.frame()
        img = page([])
        for i, (x, y) in enumerate(tabs):
            color = (60, 200, 250) if i == state["tab"] else (70, 70, 70)  # 选中的标签是黄色
            cv2.rectangle(img, (x - 120, y - 30), (x - 5, y + 30), color, -1)
            paste(img, (x, y))
        return img

    game.click = click  # type: ignore[method-assign]
    job, logs = run(game, seconds=300, frame=frame)
    assert job.done and job.ok, logs[-3:]
    for tab in tabs:
        assert near(game.clicks, tab) <= 2 * MAX_TRIES, (tab, near(game.clicks, tab))
    assert "没再点" in logs[-1]


def test_live_background_behind_menu_still_gives_up() -> None:
    """手机菜单后面是会动的大世界：整个画面每次回来都不一样。小栖地里的礼物领不掉、菜单上它的角标一直在，
    点几次就不再点了，不会一直开开关关到点满 MAX_CLICKS。"""
    game = FakeGame()
    game.stuck.add((700, 200))
    calls = [0]

    def frame() -> np.ndarray:
        calls[0] += 1
        img = game.frame()
        if game.screen == "menu":
            # 每 3 秒大世界换一个样子（右半边是大世界）
            shift = (calls[0] // 60) % 7 * 9
            img = img.copy()
            img[:, 560:] = np.roll(WORLD[:, 560:], shift, axis=1)
        return img

    job, logs = run(game, seconds=300, frame=frame)
    assert job.done and job.ok, logs[-3:]
    assert near(game.clicks, APP_A) <= MAX_TRIES and near(game.clicks, (700, 200)) <= 2 * MAX_TRIES
    assert job.clicks < 15 and "没再点" in logs[-1]


def test_no_menu_after_many_escapes_stops() -> None:
    game = FakeGame(start="blank")
    game.press_key = lambda vk: game.keys.append(vk) or True  # type: ignore[method-assign]  # Esc 没反应
    job, logs = run(game)
    assert job.done and not job.ok
    assert game.keys == [VK_ESCAPE] * MAX_ESC_IN_A_ROW and game.clicks == []
    assert "还没回到手机菜单" in logs[-1]


def test_escaping_into_world_reopens_the_phone() -> None:
    """从大世界直接打开的页面：领完 Esc 退回了大世界。再按 Esc 打开手机菜单，把别的应用的礼物也领了。"""
    game = FakeGame(start="a")
    game.stack = ["world", "a"]
    job, logs = run(game)
    assert job.done and job.ok and not game.gifts["a"] and not game.gifts["b"]
    assert any("再打开手机菜单" in line for line in logs)
    assert game.screen == "menu"


def test_refused_input_retries() -> None:
    game = FakeGame()
    game.allow = False
    clock, logs = Clock(), []
    job = CollectAll(game, clock=clock, log=logs.append)
    for _ in range(40):
        job.on_frame(game.frame())
        clock.t += 0.05
    assert game.clicks == [] and not job.done
    game.allow = True
    while not job.done and clock.t < 300:
        job.on_frame(game.frame())
        clock.t += 0.05
    assert job.ok and job.clicks == 5


def test_refused_esc_in_world_keeps_trying() -> None:
    """在大世界里按 Esc 没发出去（游戏不在前台）：不能当成「打开过了」。"""
    game = FakeGame(start="world")
    game.allow = False
    clock, logs = Clock(), []
    job = CollectAll(game, clock=clock, log=logs.append)
    for _ in range(40):
        job.on_frame(game.frame())
        clock.t += 0.05
    assert not job.done and game.keys == []
    game.allow = True
    while not job.done and clock.t < 300:
        job.on_frame(game.frame())
        clock.t += 0.05
    assert job.ok and job.clicks == 5


def test_waits_for_a_steady_screen_before_esc() -> None:
    """点开页面以后画面还在变（加载 / 淡入，暂时看不到礼物）：等画面停下来再决定，不会马上按 Esc。"""
    game = FakeGame(start="a")
    n = [0]

    def frame() -> np.ndarray:
        n[0] += 1
        if n[0] <= 20:  # 前 20 帧在淡入：每帧都不一样、还看不到礼物
            return page([], mark=n[0] % 4)
        return game.frame()

    job, _ = run(game, frame=frame)
    assert job.ok and game.keys.count(VK_ESCAPE) == 2 and job.clicks == 5 - 1


def test_click_cap() -> None:
    """每点一下就在别的地方冒出一个新的：点到上限停下。"""
    game = FakeGame()
    game.click = lambda x, y: game.clicks.append((x, y)) or True  # type: ignore[method-assign]
    spots = [(100 + (i % 20) * 50, 160 + (i // 20) * 90) for i in range(MAX_CLICKS + 1)]
    job, logs = run(game, seconds=MAX_CLICKS * 3, frame=lambda: page([spots[len(game.clicks)]]))
    assert job.done and not job.ok and job.clicks == MAX_CLICKS
    assert "先停下" in logs[-1]


def test_idle_timeout() -> None:
    game = FakeGame(start="blank")
    game.press_key = lambda vk: False  # type: ignore[method-assign]  # 一直发不出去
    job, logs = run(game, seconds=IDLE_TIMEOUT + 5)
    assert job.done and not job.ok and "没有进展" in logs[-1]


# ---------------------------------------------------------------- 引擎


def test_engine_collect_request_without_window() -> None:
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine.toggle_collect()
    engine._check_collect()
    assert engine._collect is None and not engine.status.collecting
    assert logs[-1] == "没找到游戏窗口，没法一键领取"


def test_engine_collect_exclusive_with_other_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp import win32
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    monkeypatch.setattr(win32, "is_foreground", lambda _hwnd: True)
    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine._hwnd = 1234
    engine.collect_all()
    engine._check_collect()
    assert engine.status.collecting and engine._collect is not None
    assert "开始一键领取" in logs[-1]
    engine.cook()
    engine._check_cook()
    assert engine._cook is None and "领完再烹饪" in logs[-1]
    engine.claim_footprint()
    engine._check_claim()
    assert engine._claim is None and "领完再领络米足迹" in logs[-1]
    engine.buy_anchor()
    engine._check_buy()
    assert engine._buy is None and "领完再买星锚" in logs[-1]
    engine.quick_start()
    engine._check_start()
    assert engine._enter is None and "领完再启动游戏" in logs[-1]
    engine.toggle_collect()  # 正在领：停下
    engine._check_collect()
    assert engine._collect is None and not engine.status.collecting
    assert logs[-1] == "已停止一键领取（一共点了 0 下）"
    engine.buy_anchor()
    engine._check_buy()
    assert engine._buy is not None
    engine.collect_all()
    engine._check_collect()
    assert engine._collect is None and "买完再一键领取" in logs[-1]


def test_engine_chains_footprint_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    """一键领取看到络米足迹有礼物、正常结束：接着领络米足迹。被停下的不接。"""
    from betterpp import win32
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    monkeypatch.setattr(win32, "is_foreground", lambda _hwnd: True)
    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine._hwnd = 1234
    engine.collect_all()
    engine._check_collect()
    assert engine._collect is not None
    engine._collect.footprint_left = True
    engine._collect._finish(True, "结束")
    engine._collect_done()
    assert engine._collect is None and engine.status.collecting  # 接着领的时候还算在一键领取
    assert engine._claim is not None and engine.status.claiming
    assert logs[-2:] == ["接着领络米足迹", "开始领取络米足迹"]

    engine._end_claim()
    engine.collect_all()
    engine._check_collect()
    engine._collect.footprint_left = True
    engine._collect._finish(False, "出错")
    engine._collect_done()
    assert engine._claim is None


def test_engine_stopping_collect_also_stops_the_chained_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    """接着领络米足迹时界面上还是「停止领取」：按一键领取的热键 / 按钮能停下它。"""
    from betterpp import win32
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    monkeypatch.setattr(win32, "is_foreground", lambda _hwnd: True)
    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine._hwnd = 1234
    engine.collect_all()
    engine._check_collect()
    engine._collect.footprint_left = True
    engine._collect._finish(True, "结束")
    engine._collect_done()
    assert engine._claim is not None and engine.status.collecting and engine.status.claiming
    engine.toggle_collect()  # 一键领取的热键
    engine._check_claim()
    engine._check_collect()
    assert engine._claim is None and not engine.status.collecting and not engine.status.claiming
    assert "已停止领取络米足迹" in logs

    # 络米足迹自己领完：一键领取的状态也跟着回去
    engine.collect_all()
    engine._check_collect()
    engine._collect.footprint_left = True
    engine._collect._finish(True, "结束")
    engine._collect_done()
    assert engine.status.collecting
    engine._end_claim()
    assert not engine.status.collecting

    # 和结束同一下按了停下：不接着领
    engine.collect_all()
    engine._check_collect()
    engine._collect.footprint_left = True
    engine._collect._finish(True, "结束")
    engine.cancel_collect()
    engine._collect_done()
    assert engine._claim is None and not engine.status.collecting
