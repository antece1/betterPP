"""递茶：按 E 打开背包 → 在「消耗品」里点和煦花果茶 → 点「拿在手上」→ 按 T 分享，一直递到设置的杯数。

按 T 以后角色头上会冒出一个表情气泡（白色小人在挥手）；别的玩家接过茶，气泡就没了。
所以：看到气泡 → 等它消失 = 这杯被接走了 → 等 1 秒再按 T 递下一杯。

步骤：
1. 在大世界里按 E 打开背包（背包已经开着、看得到花果茶就不按）
2. 背包里找花果茶的图案，点它；用 OCR 读右边的名字，是「花果茶」才往下走，不是就试下一个
   （背包开在别的分类上就点「消耗品」；这一屏没有就往下翻几次）
3. 用 OCR 找「拿在手上」按钮，点它
4. 回到大世界以后按 T；看到表情气泡就等它消失，消失了算递出去一杯，等 1 秒再按 T

什么时候停：
- 递够了设置的杯数（`tea.count`，默认 10）
- 没装 OCR（要读名字和按钮上的字）
- 不在大世界、按 E 背包没打开、背包里没找到花果茶、找不到「拿在手上」
- 按了两次 T 都没看到表情气泡（茶没拿在手上？）
- 一杯茶等了太久没人接（`TAKE_TIMEOUT`）
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from betterpp import vision

VK_E = 0x45
VK_T = 0x54
VK_ESCAPE = 0x1B

# 下面的坐标都是 2560x1440 画面的
BAG_TITLE_ROI = (1700, 0, 2350, 130)  # 背包右上角分类名字（「消耗品」）
BAG_TITLE_TEXT = "消耗品"
CONSUMABLES_TAB = (2444, 436)  # 背包右边分类栏第一个图标：消耗品
GRID_SCROLL_POINT = (2060, 800)  # 在物品格子中间滚
GRID_SCROLL = -3
MAX_SCROLLS = 3  # 这一屏没有花果茶时最多往下翻几次
NAME_ROI = (1100, 300, 1900, 600)  # 左边详情里的物品名字
NAME_TEXT = "果茶"  # 「和煦花果茶」：只看后两个字，前面的字 OCR 可能读错
HOLD_ROI = (1200, 950, 1950, 1350)  # 「食用」「摆放装饰」「拿在手上」三个按钮
HOLD_TEXT = "手上"

NOT_WORLD_TIMEOUT = 5.0  # 开始时这么久既不在大世界、背包也没开着：停下
OPEN_WAIT = 1.5  # 按完 E 等背包出来
MAX_E_PRESSES = 2
TAB_WAIT = 1.0
SCROLL_WAIT = 0.8
PICK_WAIT = 0.8  # 点完格子等详情换过来再读名字
CHECK_SECONDS = 2.0  # 点完格子这么久都没读到「果茶」：点的不是花果茶
NO_BUTTON_SECONDS = 2.0  # 一直找不到「拿在手上」这么久就停
HOLD_WAIT = 1.5  # 点完「拿在手上」等背包收起来
BACK_TIMEOUT = 8.0  # 拿在手上以后这么久没回到大世界：停下
BAG_STILL_OPEN = 2.0  # 拿在手上以后背包还开着这么久：按一次 Esc 关掉
BUBBLE_CHECK = 0.3  # 多久看一次表情气泡（找一次一百毫秒左右，不用每帧都找）
BUBBLE_TIMEOUT = 3.0  # 按完 T 这么久没看到气泡：再按一次 / 停下
MAX_T_WITHOUT_BUBBLE = 2
GONE_SECONDS = 0.6  # 气泡连续看不到这么久才算消失了（闪一下不算）
SAME_BUBBLE = 150  # 气泡离记下的位置这么近（2560 宽像素）算同一个：旁边别的玩家也在分享时，只看自己的
# 镜头跟着自己的角色，左右方向角色在画面正中：自己的气泡离画面中线不会超过这么远（2560 宽像素）
MINE_FROM_CENTRE = 500
TITLE_CHECK = 0.5  # 开始时不在大世界：多久用 OCR 看一次是不是背包开着
TAKE_TIMEOUT = 180.0  # 一杯茶等这么久没人接就停下
NEXT_WAIT = 1.0  # 一杯被接走以后等多久再按 T
FRAME_GAP = 2.0  # 两帧隔了这么久以上（游戏切到后台）：多出来的时间不算进超时


class TeaSink(Protocol):
    """递茶往游戏发操作的接口。坐标是游戏画面坐标。"""

    def click(self, x: int, y: int) -> bool: ...

    def press_key(self, vk: int) -> bool: ...

    def scroll(self, x: int, y: int, notches: int) -> bool: ...


class TextFinder(Protocol):
    """在一块区域（画面像素坐标 x0, y0, x1, y1）里找含某几个字的一行，返回那行字的中心。"""

    def find(self, frame: np.ndarray, box: tuple[int, int, int, int], text: str) -> tuple[int, int] | None: ...


def _box(frame: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    s = vision.scale_of(frame)
    return round(box[0] * s), round(box[1] * s), round(box[2] * s), round(box[3] * s)


class ShareTea:
    """每帧调用 on_frame；返回这一帧做了什么（给日志和测试看），没做事返回 None。done 为 True 时结束了。"""

    def __init__(
        self,
        sink: TeaSink,
        count: int = 10,
        reader: TextFinder | None = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.sink = sink
        self.count = max(1, count)
        self.reader = reader
        self.clock = clock
        self.log = log
        self.done = False
        self.ok = False
        self.shared = 0  # 已经被接走几杯
        # open（打开背包）→ pick（点花果茶）→ check（读名字）→ hold（点「拿在手上」）
        # → ready（回到大世界、按 T）→ bubble（等气泡出来）→ take（等气泡消失）→ ready …
        self.step = "open"
        now = clock()
        self._step_since = now
        self._last_frame = now
        self._wait_until = 0.0
        self._e_presses = 0
        self._tab_clicked = False
        self._scrolls = 0
        self._tried: list[tuple[int, int]] = []  # 点过、名字不是花果茶的格子（2560 宽坐标）
        self._picked: tuple[int, int] | None = None
        self._esc_pressed = False
        self._t_without_bubble = 0
        self._bubble_at = 0.0  # 上次看气泡的时间
        self._bubbles: list[tuple[int, int]] = []  # 上次看到的所有气泡（画面坐标）
        self._before: list[tuple[int, int]] = []  # 按 T 之前就在的气泡（别的玩家的）
        self._mine: tuple[int, int] | None = None  # 自己的气泡在哪
        self._gone_since: float | None = None
        self._notes: set[str] = set()

    # ------------------------------------------------------------ 内部

    def _finish(self, ok: bool, message: str) -> None:
        self.done = True
        self.ok = ok
        self.log(message)

    def _note(self, text: str) -> None:
        """同一句话在同一步里只记一次（等画面的时候每帧都会走到这里）。"""
        if text not in self._notes:
            self._notes.add(text)
            self.log(text)

    def _goto(self, step: str, wait: float = 0.0) -> None:
        now = self.clock()
        self.step = step
        self._step_since = now
        self._wait_until = now + wait
        self._notes.clear()

    def _wait(self, seconds: float) -> None:
        """从现在起等一会儿再看画面。读字（OCR）要花零点几秒到一两秒，从这一帧开始时算的话，
        读完字、刚滚动完就已经「等够了」，会点到还在滑动的格子上。"""
        self._wait_until = self.clock() + seconds

    def _shift(self, extra: float) -> None:
        """游戏切到后台的这段时间不算进各种等待。"""
        self._step_since += extra
        self._wait_until += extra
        self._bubble_at += extra
        if self._gone_since is not None:
            self._gone_since += extra

    def _key(self, vk: int, what: str) -> bool:
        if not self.sink.press_key(vk):
            self._note(f"想按 {what}，但游戏不在前台，等切回来")
            return False
        return True

    def _click(self, point: tuple[int, int], what: str) -> bool:
        if not self.sink.click(*point):
            self._note(f"想点{what}，但游戏不在前台，等切回来")
            return False
        return True

    def _look_bubbles(self, frame: np.ndarray, now: float) -> list[tuple[int, int]]:
        """画面上的气泡；一百毫秒左右才找一次，所以隔 BUBBLE_CHECK 才重新找。"""
        if now - self._bubble_at >= BUBBLE_CHECK:
            self._bubble_at = now
            self._bubbles = vision.find_share_bubbles(frame)
        return self._bubbles

    def _cups(self, frame: np.ndarray) -> list[tuple[int, int]]:
        """背包开着时里面的花果茶。大世界里 Z 快捷栏放的花果茶不算（看得到大世界界面 = 背包没开）。"""
        if vision.world_ui_visible(frame):
            return []
        return vision.find_tea_cups(frame)

    # ------------------------------------------------------------ 每帧

    def on_frame(self, frame: np.ndarray) -> str | None:
        if self.done:
            return None
        now = self.clock()
        gap = now - self._last_frame - FRAME_GAP
        self._last_frame = now
        if gap > 0:
            self._shift(gap)
        if self.reader is None:
            self._finish(False, "递茶要用文字识别（OCR）读物品名字和「拿在手上」按钮：这个版本没有 OCR，没法递茶")
            return None
        if now < self._wait_until:
            return None
        return getattr(self, f"_on_{self.step}")(frame, now)

    def _on_open(self, frame: np.ndarray, now: float) -> str | None:
        if self._cups(frame):
            self.log("背包开着，看到花果茶了")
            self._goto("pick")
            return None
        assert self.reader is not None
        if vision.world_ui_visible(frame):
            if self._e_presses >= MAX_E_PRESSES:
                self._finish(False, f"按了 {MAX_E_PRESSES} 次 E 背包都没打开，停下了")
                return None
            if not self._key(VK_E, "E 打开背包"):
                return None
            self._e_presses += 1
            again = "背包没打开，再" if self._e_presses > 1 else ""
            self.log(f"{again}按 E 打开背包，等 {OPEN_WAIT:g} 秒")
            self._wait(OPEN_WAIT)
            return "tea-open"
        on_consumables = self.reader.find(frame, _box(frame, BAG_TITLE_ROI), BAG_TITLE_TEXT) is not None
        if self._e_presses == 0 and not on_consumables:
            # 还没按过 E，也不是开在「消耗品」的背包：对话、菜单之类，等一会儿，不乱按
            if now - self._step_since > NOT_WORLD_TIMEOUT:
                self._finish(False, "不在大世界（也没看到开在「消耗品」的背包），先回到大世界再递茶")
            else:
                self._note("还不在大世界，等一下")
                self._wait(TITLE_CHECK)
            return None
        if not on_consumables:
            # 按 E 打开的背包开在别的分类上（或者还在打开）：点一次「消耗品」
            if self._tab_clicked:
                self._finish(False, "背包里没切到「消耗品」，停下了")
                return None
            if not self._click(vision.scaled_point(frame, CONSUMABLES_TAB), "「消耗品」分类"):
                return None
            self._tab_clicked = True
            self.log(f"背包不在「消耗品」，点一下「消耗品」，等 {TAB_WAIT:g} 秒")
            self._wait(TAB_WAIT)
            return "tea-tab"
        if self._scrolls >= MAX_SCROLLS:
            self._finish(False, f"「消耗品」里往下翻了 {MAX_SCROLLS} 次都没看到和煦花果茶，停下了")
            return None
        x, y = vision.scaled_point(frame, GRID_SCROLL_POINT)
        if not self.sink.scroll(x, y, GRID_SCROLL):
            self._note("想往下翻背包，但游戏不在前台，等切回来")
            return None
        self._scrolls += 1
        self.log(f"这一屏没有花果茶，往下翻（{self._scrolls}/{MAX_SCROLLS}）")
        self._wait(SCROLL_WAIT)
        return "tea-scroll"

    def _on_pick(self, frame: np.ndarray, now: float) -> str | None:
        s = vision.scale_of(frame)
        cups = [p for p in self._cups(frame) if not any(_near((p[0] / s, p[1] / s), t) for t in self._tried)]
        if not cups:
            if self._tried:
                self._finish(False, "背包里像花果茶的杯子点过了，名字都不是「和煦花果茶」，停下了")
            else:
                self._goto("open")
            return None
        point = cups[0]
        if not self._click(point, "花果茶"):
            return None
        self._picked = (point[0] / s, point[1] / s)
        self.log(f"点花果茶 ({point[0]},{point[1]})，等 {PICK_WAIT:g} 秒看名字")
        self._goto("check", PICK_WAIT)
        return "tea-pick"

    def _on_check(self, frame: np.ndarray, now: float) -> str | None:
        assert self.reader is not None
        if self.reader.find(frame, _box(frame, NAME_ROI), NAME_TEXT) is not None:
            self._goto("hold")
            return None
        if now - self._step_since < CHECK_SECONDS:
            return None  # 详情可能还没换过来，再读一次
        if self._picked is not None:
            self._tried.append(self._picked)
        self.log("点的不是和煦花果茶，试下一个")
        self._goto("pick")
        return None

    def _on_hold(self, frame: np.ndarray, now: float) -> str | None:
        assert self.reader is not None
        point = self.reader.find(frame, _box(frame, HOLD_ROI), HOLD_TEXT)
        if point is None:
            if now - self._step_since > NO_BUTTON_SECONDS:
                self._finish(False, "没找到「拿在手上」按钮，停下了")
            return None
        if not self._click(point, "「拿在手上」"):
            return None
        self.log(f"点「拿在手上」 ({point[0]},{point[1]})，等 {HOLD_WAIT:g} 秒")
        self._goto("ready", HOLD_WAIT)
        return "tea-hold"

    def _on_ready(self, frame: np.ndarray, now: float) -> str | None:
        if not vision.world_ui_visible(frame):
            if now - self._step_since > BACK_TIMEOUT:
                self._finish(False, "拿在手上以后没回到大世界，停下了")
                return None
            if (
                not self._esc_pressed
                and now - self._step_since > BAG_STILL_OPEN
                and self._cups(frame)
                and self._key(VK_ESCAPE, "Esc 关掉背包")
            ):
                self._esc_pressed = True
                self.log("背包还开着，按 Esc 关掉")
                self._wait(OPEN_WAIT)
                return "tea-close"
            return None
        # 按 T 之前就在的气泡是旁边别的玩家的，后面不算
        before = vision.find_share_bubbles(frame)
        if not self._key(VK_T, "T 分享"):
            return None
        self._before = before
        self._mine = None
        self.log(f"按 T 分享花果茶（第 {self.shared + 1} 杯）")
        self._bubble_at = 0.0
        self._goto("bubble")
        return "tea-share"

    def _on_bubble(self, frame: np.ndarray, now: float) -> str | None:
        s = vision.scale_of(frame)
        centre = frame.shape[1] / 2
        new = [
            b
            for b in self._look_bubbles(frame, now)
            if abs(b[0] - centre) <= MINE_FROM_CENTRE * s and not any(_close(b, o, s) for o in self._before)
        ]
        if new:
            # 好几个的话，离画面中线最近的是自己的
            self._mine = min(new, key=lambda b: abs(b[0] - centre))
            self._t_without_bubble = 0
            self._gone_since = None
            self.log("看到分享的表情了，等别人接茶")
            self._goto("take")
            return None
        if now - self._step_since < BUBBLE_TIMEOUT:
            return None
        self._t_without_bubble += 1
        if self._t_without_bubble >= MAX_T_WITHOUT_BUBBLE:
            self._finish(False, f"按了 {MAX_T_WITHOUT_BUBBLE} 次 T 都没看到分享的表情（茶没拿在手上？），停下了")
            return None
        self.log("按了 T 没看到分享的表情，再按一次")
        self._goto("ready")
        return None

    def _on_take(self, frame: np.ndarray, now: float) -> str | None:
        s = vision.scale_of(frame)
        mine = self._mine
        near = [b for b in self._look_bubbles(frame, now) if mine is not None and _close(b, mine, s)]
        if near:
            self._mine = near[0]  # 角色挪了一点，气泡跟着挪
            self._gone_since = None
            if now - self._step_since > TAKE_TIMEOUT:
                self._finish(False, f"等了 {round(TAKE_TIMEOUT / 60)} 分钟没人接茶，停下了（递出去 {self.shared} 杯）")
            return None
        if self._gone_since is None:
            self._gone_since = now
        if now - self._gone_since < GONE_SECONDS:
            return None
        self.shared += 1
        if self.shared >= self.count:
            self._finish(True, f"递完了：{self.shared} 杯茶都被接走了")
            return "tea-taken"
        self.log(f"第 {self.shared} 杯茶被接走了（{self.shared}/{self.count}），等 {NEXT_WAIT:g} 秒递下一杯")
        self._goto("ready", NEXT_WAIT)
        return "tea-taken"


def _close(a: tuple[int, int], b: tuple[int, int], s: float) -> bool:
    """两个气泡（画面坐标）离得够近，算同一个。"""
    return abs(a[0] - b[0]) <= SAME_BUBBLE * s and abs(a[1] - b[1]) <= SAME_BUBBLE * s


def _near(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return abs(a[0] - b[0]) <= 40 and abs(a[1] - b[1]) <= 40
