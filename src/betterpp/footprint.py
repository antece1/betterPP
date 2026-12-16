"""自动领取络米足迹：按 Esc 打开手机 → 点「络米足迹」→ 常驻页领完所有亮黄色卡片 → 每日页点 400 气泡上的礼物 → 关掉回到大世界。

常驻页：屏幕上有亮黄色（能领）的卡片就点。没有了就看左边分类栏：带礼物角标的分类（01 02 …）点过去领，
没展开的分组带角标就点开它；分类栏都试过了再点右下角的大礼物按钮（它会跳到别的分类里能领的卡片）；
最后「常驻」标签上还有礼物角标的话用滚轮上下翻一翻再找。领奖励不会弹窗，只在左边飘一条「足迹 ×300」，不用关。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from betterpp import vision

VK_ESCAPE = 0x1B

# 多久没有任何进展就算卡住了。进展 = 领了卡片 / 跳了分类 / 翻了页 / 领了每日 / 进到下一步；
# 切标签、点 X、按 Esc 这种点了没反应会一直重复的不算
IDLE_TIMEOUT = 40.0
# 还没打开手机、在等对话之类的画面结束时，最多等多久（这时别的自动功能照常跑，不耽误事）
OPEN_TIMEOUT = 180.0
# 整个流程最多多久（卡片很多时一张张领也够用）
HARD_TIMEOUT = 600.0
# 超时 / 出错以后，最多花多久把页面关掉
CLOSE_TIMEOUT = 15.0
# 关页面以后这么久既没看到页面也没看到手机菜单，就算已经关好了（回到的画面不一定认得出大世界界面）
CLOSED_SECONDS = 5.0
# 两帧之间隔了超过这么久 = 游戏不在前台 / 暂停了，超出的部分不算进超时
# （截图间隔最长 1 秒，正常两帧之间不会超过这个）
FRAME_GAP = 2.0
# 点完以后等多久再看（默认值；前三个在设置 footprint 里能改，见 FootprintClaim 的参数）
# 打开 / 关掉手机和页面、点跳转按钮、点分类栏：有动画
OPEN_WAIT = 2.0
# 点完卡片以后卡片要翻面、冒星星，等它放完再看
CARD_WAIT = 3.0
# 每日页一打开数字和进度条要滚一会儿，气泡上的礼物最后才出来
DAILY_WAIT = 5.0
TAB_WAIT = 1.5
SCROLL_WAIT = 1.0
# 卡片、礼物按钮都看不到，要连续这么久才算领完（画面在动时可能刚好一两帧没认出来）
EMPTY_SECONDS = 0.8
# 连着点了几次跳转按钮都没领到卡片就不再点（别的分类的卡片在屏幕外够不着等）
MAX_JUMPS_WITHOUT_CLAIM = 3
# 点了分类栏 / 礼物按钮跳过去以后，屏幕上没有能领的卡片：往下翻几次再看
NAV_SCROLLS = 2
NAV_SCROLL = -3
# 上次领到卡片以后，最多点几次分类栏（防止一直在几个点不出卡片的分类之间来回点）
MAX_NAV_WITHOUT_CLAIM = 12
# 「常驻」上还有角标但屏幕上没有能领的：先往下翻几次，再往上翻（翻回顶上再多翻几下）
SCROLL_PLAN = [-3, -3, -3, 3, 3, 3, 3, 3, 3]
# 在卡片区域中间滚（2560 宽时的坐标）
SCROLL_POINT = (1450, 830)
# 同一个位置的卡片连着点了这么多次还在（多档奖励一般两三档），就当它点不动，不再点它
MAX_SAME_CARD_CLICKS = 5
# 卡片位置差多少算同一张（2560 宽时的像素）
SAME_CARD_DISTANCE = 60
# 每日页最多点几次礼物
MAX_DAILY_CLICKS = 3
# 在领奖的时候看不出是哪个画面（弹了个没见过的窗？），这么久以后按一次 Esc，最多按几次
UNKNOWN_ESC_SECONDS = 4.0
MAX_UNKNOWN_ESC = 3
# 领到一半回到了大世界 / 手机菜单，最多重新打开几次
MAX_REOPEN = 2


class ClaimSink(Protocol):
    def click(self, x: int, y: int) -> bool: ...

    def press_key(self, vk: int) -> bool: ...

    def scroll(self, x: int, y: int, notches: int) -> bool: ...


class FootprintClaim:
    """每帧调一次 on_frame。done 变成 True 后流程结束，ok 表示是不是正常走完的。

    waiting 为 True 时表示还没开始操作、正在等一个认不出的画面结束（对话、新捕获气泡等），
    这时别的自动功能可以照常处理这一帧（帮着把对话推完）。
    """

    def __init__(
        self,
        sink: ClaimSink,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = lambda _: None,
        open_wait: float = OPEN_WAIT,
        card_wait: float = CARD_WAIT,
        daily_wait: float = DAILY_WAIT,
    ) -> None:
        self.sink = sink
        self.clock = clock
        self.log = log
        # 等待间隔（秒），设置里能改：打开 / 关页面和跳转、点完卡片、点完「每日」标签
        self.open_wait = open_wait
        self.card_wait = card_wait
        self.daily_wait = daily_wait
        self.done = False
        self.ok = False
        self.waiting = False
        self.claimed = 0  # 常驻页点了几张卡片
        self.daily_clicks = 0
        self.step = "open"  # open → resident → daily → close
        now = clock()
        self._hard_deadline = now + HARD_TIMEOUT
        self._last_progress = now
        self._last_frame = now
        self._close_deadline = 0.0
        self._failure: str | None = None  # 出错了正在关页面：关完以后报这个
        self._wait_until = 0.0
        self._empty_since: float | None = None
        self._jumps = 0
        self._scrolls = 0
        self._navs = 0  # 上次领到卡片以后点了几次分类栏
        self._tried_nav: list[tuple[int, int]] = []  # 这些位置的分类栏图标点过了（2560 宽坐标）
        self._nav_scrolls_left = 0
        self._last_card: tuple[int, int] | None = None  # 上一次点的卡片位置（2560 宽坐标）
        self._same_card = 0
        self._stuck_cards: list[tuple[int, int]] = []
        self._reopen = 0
        self._unknown_since: float | None = None
        self._unknown_escapes = 0
        self._world_seen = 0
        self._notes: set[str] = set()  # 上次操作以后记过的「看到了什么」，同一句只记一次

    # ------------------------------------------------------------ 内部

    def _finish(self, ok: bool, message: str) -> None:
        self.done = True
        self.ok = ok
        self.waiting = False
        self.log(message)

    def _fail(self, message: str, frame: np.ndarray, tab: str | None) -> str | None:
        """出错 / 超时：页面还开着的话先关掉再停。"""
        if self.step == "close" or (tab is None and vision.footprint_entry(frame) is None):
            self._finish(False, message)
            return None
        self.log(f"出问题了，先关掉页面再停（{message}）")
        self._failure = message
        self._close_deadline = self.clock() + CLOSE_TIMEOUT
        self._goto("close")
        return self._close(frame, tab)

    def _acted(self, wait: float, progress: bool) -> None:
        now = self.clock()
        self._wait_until = now + wait
        self._empty_since = None  # 点完以后要重新确认「什么都没有」
        if progress:
            self._last_progress = now

    def _note(self, text: str) -> None:
        """记下看到了什么。上次操作以后记过的就不再记（等画面的时候每帧都会走到这里）。"""
        if text not in self._notes:
            self._notes.add(text)
            self.log(text)

    def _click(self, point: tuple[int, int], wait: float, what: str, progress: bool = False) -> bool:
        if not self.sink.click(*point):
            self._note(f"想点{what}，但游戏不在前台，等切回来")
            return False  # 游戏不在前台等，下一帧再试
        self._acted(wait, progress)
        self._notes.clear()
        self.log(f"点{what} ({point[0]},{point[1]})，等 {wait:g} 秒")
        return True

    def _key(self, vk: int, wait: float, what: str) -> bool:
        if not self.sink.press_key(vk):
            self._note(f"想按 Esc {what}，但游戏不在前台，等切回来")
            return False
        self._acted(wait, progress=False)
        self._notes.clear()
        self.log(f"按 Esc {what}，等 {wait:g} 秒")
        return True

    def _goto(self, step: str) -> None:
        self.step = step
        self._empty_since = None
        self._last_progress = self.clock()

    def _still_empty(self) -> bool:
        """什么都没看到：第一次开始计时，连续 EMPTY_SECONDS 都没看到才返回 False（= 真的空了）。"""
        now = self.clock()
        if self._empty_since is None:
            self._empty_since = now
        return now - self._empty_since < EMPTY_SECONDS

    # ------------------------------------------------------------ 每帧

    def on_frame(self, frame: np.ndarray) -> str | None:
        """处理一帧，返回做了什么（"footprint-open" / "footprint-claim" / "footprint-jump" / "footprint-scroll" /
        "footprint-daily" / "footprint-close"），没做事返回 None。"""
        if self.done:
            return None
        now = self.clock()
        gap = now - self._last_frame
        self._last_frame = now
        if gap > FRAME_GAP:
            # 游戏切到后台 / 暂停了一会儿：多出来的这段时间不算进超时
            extra = gap - FRAME_GAP
            self._hard_deadline += extra
            self._last_progress += extra
            self._close_deadline += extra
        if now < self._wait_until:
            return None
        self.waiting = False
        tab = vision.footprint_tab(frame)
        if self._failure is not None:
            if now > self._close_deadline:
                self._finish(False, f"{self._failure}（页面可能还开着）")
                return None
        elif now > self._hard_deadline:
            return self._fail(f"领取络米足迹超时（{round(HARD_TIMEOUT / 60)} 分钟），停下了", frame, tab)
        elif now - self._last_progress > (OPEN_TIMEOUT if self.step == "open" else IDLE_TIMEOUT):
            return self._fail("领取络米足迹卡住了（好一会儿没有进展），停下了", frame, tab)
        if self.step == "open":
            return self._open(frame, tab)
        if self.step == "close":
            return self._close(frame, tab)
        if tab is None:
            return self._lost(frame, tab, now)
        self._unknown_since = None
        self._unknown_escapes = 0
        if self.step == "resident":
            return self._resident(frame, tab)
        return self._daily(frame, tab)

    def _open(self, frame: np.ndarray, tab: str | None) -> str | None:
        if tab is not None:
            self.log(f"看到络米足迹页面（{_TAB_NAMES[tab]}）")
            self._goto("resident")
            return self._resident(frame, tab)
        entry = vision.footprint_entry(frame)
        if entry is not None:
            self._note("看到手机菜单")
            return "footprint-open" if self._click(entry, self.open_wait, "「络米足迹」图标") else None
        if vision.world_ui_visible(frame):
            self._note("在大世界")
            return "footprint-open" if self._key(VK_ESCAPE, self.open_wait, "打开手机") else None
        # 正在对话、过场等：等它结束。这期间别的自动功能照常跑（帮着推对话），卡太久按超时停
        self._note("还不在大世界（对话 / 过场 / 弹窗？），等它结束")
        self.waiting = True
        return None

    def _lost(self, frame: np.ndarray, tab: str | None, now: float) -> str | None:
        """领奖途中看不到络米足迹页面了。"""
        if vision.footprint_entry(frame) is not None or vision.world_ui_visible(frame):
            # 被关掉了（或者刚才那下 Esc 把页面关了）：重新打开，从常驻页再来一遍
            if self._reopen >= MAX_REOPEN:
                return self._fail("络米足迹被关掉好几次了，停下了", frame, tab)
            self.log("络米足迹页面不见了（回到了手机 / 大世界），重新打开")
            self._reopen += 1
            self._goto("open")
            return self._open(frame, None)
        if self._unknown_since is None:
            self._unknown_since = now
            self._note(f"看不出是什么画面，等 {UNKNOWN_ESC_SECONDS:g} 秒还这样就按 Esc")
            return None
        if now - self._unknown_since < UNKNOWN_ESC_SECONDS:
            return None
        if self._unknown_escapes >= MAX_UNKNOWN_ESC:
            return self._fail(
                "领络米足迹时出现了认不出的画面，按了几次 Esc 也没回来，停下了（页面可能还开着）", frame, tab
            )
        # 可能弹了个窗（奖励详情之类），按 Esc 关掉
        if not self._key(VK_ESCAPE, self.open_wait, "关掉认不出的画面（可能是弹窗）"):
            return None
        self._unknown_since = None
        self._unknown_escapes += 1
        return "footprint-close"

    def _resident(self, frame: np.ndarray, tab: str) -> str | None:
        if tab != "resident":
            point = vision.tab_point(frame, "resident")
            return "footprint-open" if self._click(point, TAB_WAIT, "「常驻」标签") else None
        s = vision.scale_of(frame)
        cards = []
        for card in vision.find_claimable_cards(frame):
            x, y = vision.card_click_point(frame, card)
            base = (round(x / s), round(y / s))
            if not any(_near(base, p) for p in self._stuck_cards):
                cards.append(((x, y), base))
        if cards:
            self._empty_since = None
            point, base = cards[0]
            same = self._last_card is not None and _near(base, self._last_card)
            what = "同一张卡片的下一档" if same else f"能领的卡片（屏幕上能领的 {len(cards)} 张）"
            if not self._click(point, self.card_wait, what, progress=not same):
                return None
            self._same_card = self._same_card + 1 if same else 1
            self._last_card = base
            if self._same_card >= MAX_SAME_CARD_CLICKS:
                # 点了好几次还是亮黄色：点不动（被挡住、半截在屏幕外等），后面不再点它
                self._stuck_cards.append(base)
                self._last_card = None
                self.log("有一张卡片点了好几次还没领到，跳过它")
            if not same:
                # 领到新的一张：分类栏、礼物按钮、翻页都可以重新试
                self.claimed += 1
                self._jumps = 0
                self._scrolls = 0
                self._navs = 0
                self._tried_nav.clear()
                self._nav_scrolls_left = 0
            return "footprint-claim"
        if self._still_empty():
            return None
        self._note("屏幕上没有能领的卡片了")
        # 1. 刚跳到一个分类，屏幕上却没有能领的：往下翻一点（能领的卡片可能在下面）
        if self._nav_scrolls_left > 0:
            self._nav_scrolls_left -= 1
            return self._scroll(frame, NAV_SCROLL, "刚切过来的分类里没看到能领的，往下翻")
        # 2. 左边分类栏上带礼物角标的图标：先点分类（01 02 …），再点没选中的分组（点开以后它的分类就露出来了）
        if self._navs < MAX_NAV_WITHOUT_CLAIM:
            badges = sorted((b for b in vision.sidebar_badges(frame) if not b.selected), key=lambda b: b.header)
            todo = [b for b in badges if not any(_near(_base(b.icon, s), p) for p in self._tried_nav)]
            if todo:
                badge = todo[0]
                base = _base(badge.icon, s)
                kind = "分组" if badge.header else "分类"
                what = f"左边带礼物角标的{kind}（还没点过的 {len(todo)} 个）"
                if not self._click(badge.icon, self.open_wait, what, progress=True):
                    return None
                self._tried_nav.append(base)
                self._navs += 1
                self._last_card = None  # 换了分类：同一个位置的是另一张卡片
                self._nav_scrolls_left = 0 if badge.header else NAV_SCROLLS
                return "footprint-nav"
        # 3. 右下角的大礼物按钮：跳到别的分类里能领的卡片
        jump = vision.find_jump_gift(frame)
        if jump is not None and self._jumps < MAX_JUMPS_WITHOUT_CLAIM:
            what = f"右下角的礼物按钮（第 {self._jumps + 1} 次）"
            if not self._click(jump, self.open_wait, what, progress=True):
                return None
            self._jumps += 1
            self._last_card = None
            self._nav_scrolls_left = NAV_SCROLLS
            return "footprint-jump"
        # 4. 「常驻」上还有角标：能领的卡片在屏幕外面，上下翻一翻
        if vision.resident_has_rewards(frame):
            if self._scrolls < len(SCROLL_PLAN):
                self._scrolls += 1
                why = f"「常驻」上还有礼物角标，翻一翻找（{self._scrolls}/{len(SCROLL_PLAN)}）"
                return self._scroll(frame, SCROLL_PLAN[self._scrolls - 1], why)
            self.log("常驻还有没领到的（分类、礼物按钮都点过了，也翻过了，还是没找到能点的卡片），先不领了")
        self.log(f"常驻领完了（点了 {self.claimed} 张能领的卡片）")
        self._goto("daily")
        point = vision.tab_point(frame, "daily")
        return "footprint-daily" if self._click(point, self.daily_wait, "「每日」标签") else None

    def _scroll(self, frame: np.ndarray, notches: int, why: str) -> str | None:
        x, y = vision.scaled_point(frame, SCROLL_POINT)
        if not self.sink.scroll(x, y, notches):
            self._note("想翻页，但游戏不在前台，等切回来")
            return None
        self._acted(SCROLL_WAIT, progress=True)
        self._last_card = None
        self._notes.clear()
        direction = "下" if notches < 0 else "上"
        self.log(f"{why}：在 ({x},{y}) 往{direction}滚 {abs(notches)} 格，等 {SCROLL_WAIT:g} 秒")
        return "footprint-scroll"

    def _daily(self, frame: np.ndarray, tab: str) -> str | None:
        if tab != "daily":
            point = vision.tab_point(frame, "daily")
            return "footprint-daily" if self._click(point, self.daily_wait, "「每日」标签") else None
        gift = vision.find_daily_gift(frame) if self.daily_clicks < MAX_DAILY_CLICKS else None
        if gift is not None:
            self._empty_since = None
            if self._click(gift, self.card_wait, "每日奖励气泡上的礼物", progress=True):
                self.daily_clicks += 1
                return "footprint-daily"
            return None
        if self._still_empty():
            return None
        if self.daily_clicks == 0:
            self.log("每日没有能领的奖励")
        else:
            self.log(f"每日领完了（点了 {self.daily_clicks} 次礼物）")
        self._goto("close")
        return self._close(frame, tab)

    def _close(self, frame: np.ndarray, tab: str | None) -> str | None:
        if tab is not None:
            self._world_seen = 0
            point = vision.close_button(frame)
            return "footprint-close" if self._click(point, self.open_wait, "右上角的 X 关掉络米足迹") else None
        if vision.footprint_entry(frame) is not None:
            self._world_seen = 0
            return "footprint-close" if self._key(VK_ESCAPE, self.open_wait, "关掉手机") else None
        if vision.world_ui_visible(frame):
            self._world_seen += 1
        if self._world_seen >= 2 or self.clock() - self._last_progress > CLOSED_SECONDS:
            if self._failure is not None:
                self._finish(False, self._failure)
            else:
                self._finish(True, "络米足迹领完了，回到大世界")
        return None


_TAB_NAMES = {"resident": "常驻", "daily": "每日"}


def _base(point: tuple[int, int], s: float) -> tuple[int, int]:
    """画面坐标换算成 2560 宽时的坐标。"""
    return round(point[0] / s), round(point[1] / s)


def _near(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return abs(a[0] - b[0]) <= SAME_CARD_DISTANCE and abs(a[1] - b[1]) <= SAME_CARD_DISTANCE
