"""一键领取（测试中）：一直找画面上的礼物角标（橙色圆、中间米白色礼物盒）点下去，直到找不到；
再按 Esc 一层层退回手机菜单。随时可以再点一次按钮（或热键）停下。

- 在大世界里开始的：先按一次 Esc 打开手机菜单
- 找得到礼物就点，等一会儿再看：点开的页面里往往还有下一层礼物。
  从上到下、从左到右点，页面最上面一条（多半是标签栏上的角标）放到最后
- 同一个礼物最多点 MAX_TRIES 次：点了没反应的礼物、或者点了在两个标签之间来回切（A → B → A），试够了就不再点它。
  「同一个」= 画面上所有礼物的位置都一样、这个礼物周围一小块（PATCH）也一样。同一个位置上见过的每种样子各数各的
  （标签选中 / 没选中颜色不一样，来回切也各自最多 MAX_TRIES 次）。
  不比整个画面：手机菜单后面是会动的大世界，整个画面每次都不一样。
  礼物少了一个、列表往上挪了（没见过的新东西挪到同一个位置）都算新的，重新算
- 这一页没有礼物（或者都试过了）：按 Esc 退一层（领奖的弹窗也是 Esc 关掉）再找；
  在手机菜单里（看得到「络米足迹」）就结束。点和按 Esc 之前，画面都要连着 SETTLE_CHECKS 帧不变
- 络米足迹不在这里领（它的角标只是提示，礼物要点卡片）：手机菜单上络米足迹图标的角标不点，
  进到络米足迹页面也直接 Esc 退出来；看到过它有礼物时 footprint_left 为 True，引擎接着用「领取络米足迹」领
- 在大世界里永远不点（大世界里左键是用工具）。退着退着回到了大世界：再按 Esc 打开手机菜单看看还有没有，
  一共最多打开 MAX_OPENS 次

什么时候停：回到手机菜单且没有礼物、打开手机菜单的次数用完了、连按几次 Esc 都没回到菜单、点够了 MAX_CLICKS 次、
好一会儿没进展。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from betterpp import vision

VK_ESCAPE = 0x1B
CLICK_WAIT = 1.5  # 点完礼物等多久再看（页面切换 / 领奖动画）
ESC_WAIT = 1.2  # 按完 Esc 等多久再看
OPEN_WAIT = 1.5  # 在大世界里按 Esc 打开手机菜单，等多久
SETTLE_CHECKS = 2  # 连续几帧画面都一样才动手（页面切换时画面在动）
MAX_TRIES = 2  # 同一个画面上同一个礼物最多点几次
TOP_STRIP = 120  # 画面最上面这么高（2560 宽时）的礼物放到最后点：多半是标签栏
THUMB_SIZE = (256, 144)  # 比较「画面一样不一样」时缩到这么大的灰度图
THUMB_PIXEL = 30  # 缩略图上一个像素亮度差这么多算变了
THUMB_SAME = 0.003  # 等画面停下来：变了的像素少于这个比例算没在动
PATCH = (100, 60)  # 礼物周围多大一块（2560 宽时，左右 / 上下各这么多）用来认「是不是同一个东西」
PATCH_SIZE = (64, 40)  # 这一块缩到这么大的灰度图来比
PATCH_PIXEL = 25
PATCH_SAME = 0.02  # 变了的像素少于这个比例算一样
SAME_PLACE = 25  # 两个礼物中心相差这么多像素以内（2560 宽时）算同一个
FOOTPRINT_BADGE = (54, -60)  # 手机菜单上络米足迹图标的角标，相对图标中心（2560 宽时）
FOOTPRINT_BADGE_MARGIN = 30
MAX_ESC_IN_A_ROW = 4  # 没礼物时连按这么多次 Esc 还没回到手机菜单：停下
MAX_OPENS = 3  # 在大世界里最多按几次 Esc 打开手机菜单
MAX_CLICKS = 100  # 一次最多点这么多下
IDLE_TIMEOUT = 30.0  # 这么久没有进展算卡住
FRAME_GAP = 2.0  # 两帧隔了这么久以上（游戏切到后台，引擎不送帧）：多出来的时间不算进超时


def _thumb(frame: np.ndarray) -> np.ndarray:
    """缩小的灰度图：比较两帧是不是同一个画面。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.int16)


def _changed(a: np.ndarray, b: np.ndarray, pixel: int) -> float:
    """两张缩略图里变了的像素的比例。"""
    return float((np.abs(a - b) > pixel).mean())


def _steady(a: np.ndarray, b: np.ndarray) -> bool:
    return _changed(a, b, THUMB_PIXEL) < THUMB_SAME


def _patch(frame: np.ndarray, point: tuple[int, int], s: float) -> np.ndarray:
    """礼物周围一小块的灰度缩略图。"""
    h, w = frame.shape[:2]
    dx, dy = round(PATCH[0] * s), round(PATCH[1] * s)
    x0, y0 = max(0, point[0] - dx), max(0, point[1] - dy)
    x1, y1 = min(w, point[0] + dx + 1), min(h, point[1] + dy + 1)
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, PATCH_SIZE, interpolation=cv2.INTER_AREA).astype(np.int16)


@dataclass
class _Look:
    """某个位置上的礼物周围的一种样子，和这种样子下点了几次。"""

    patch: np.ndarray
    times: int
    given_up: bool = False  # 试够了（只算一次）


@dataclass
class _Try:
    """点过的一个位置：点的时候画面上所有礼物在哪，和它周围见过的每种样子。"""

    layout: list[tuple[int, int]]
    point: tuple[int, int]
    looks: list[_Look]


class CollectSink(Protocol):
    """一键领取往游戏发操作的接口。坐标是游戏画面坐标。"""

    def click(self, x: int, y: int) -> bool: ...

    def press_key(self, vk: int) -> bool: ...


class CollectAll:
    """每帧调用 on_frame；返回这一帧做了什么（给日志和测试看），没做事返回 None。done 为 True 时结束了。"""

    def __init__(
        self,
        sink: CollectSink,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.sink = sink
        self.clock = clock
        self.log = log
        self.done = False
        self.ok = False
        self.clicks = 0
        self.footprint_left = False  # 看到过络米足迹有礼物（这里不领，交给「领取络米足迹」）
        now = clock()
        self._last_progress = now
        self._last_frame = now
        self._wait_until = 0.0
        self._opens = 0  # 在大世界里按 Esc 打开手机菜单的次数
        self._esc_in_a_row = 0
        self._last_thumb: np.ndarray | None = None  # 上一帧的画面
        self._steady_frames = 0  # 连着几帧画面一样
        self._tries: list[_Try] = []
        self._gave_up = 0  # 试够了次数、不再点的礼物个数

    # ------------------------------------------------------------ 内部

    def _finish(self, ok: bool, message: str) -> None:
        self.done = True
        self.ok = ok
        self.log(message)

    def _summary(self) -> str:
        text = f"一共点了 {self.clicks} 下"
        if self._gave_up:
            text += f"，{self._gave_up} 个礼物点了还在、没再点"
        return text

    def _same(self, a: tuple[int, int], b: tuple[int, int], s: float) -> bool:
        return abs(a[0] - b[0]) <= SAME_PLACE * s and abs(a[1] - b[1]) <= SAME_PLACE * s

    def _after_action(self, now: float, wait: float) -> None:
        self._wait_until = now + wait
        self._last_progress = now
        self._last_thumb = None
        self._steady_frames = 0

    def _press_esc(self, now: float, wait: float, why: str) -> str | None:
        if not self.sink.press_key(VK_ESCAPE):
            return None  # 游戏不在前台等：下一帧再试
        self._after_action(now, wait)
        self.log(f"{why}：按 Esc，等 {wait:g} 秒")
        return "collect-esc"

    def _same_layout(self, a: list[tuple[int, int]], b: list[tuple[int, int]], s: float) -> bool:
        if len(a) != len(b):
            return False
        left = list(b)
        for p in a:
            q = next((q for q in left if self._same(p, q, s)), None)
            if q is None:
                return False
            left.remove(q)
        return True

    def _look(self, layout: list[tuple[int, int]], point: tuple[int, int], patch: np.ndarray, s: float) -> _Look | None:
        """在同样的礼物布局、同一个位置、周围同一种样子下点过的记录；没点过返回 None。"""
        spot = self._spot(layout, point, s)
        if spot is None:
            return None
        return next((k for k in spot.looks if _changed(k.patch, patch, PATCH_PIXEL) < PATCH_SAME), None)

    def _spot(self, layout: list[tuple[int, int]], point: tuple[int, int], s: float) -> _Try | None:
        return next(
            (t for t in self._tries if self._same(t.point, point, s) and self._same_layout(t.layout, layout, s)), None
        )

    def _remember(self, layout: list[tuple[int, int]], point: tuple[int, int], patch: np.ndarray, s: float) -> None:
        """记下点了一次。"""
        look = self._look(layout, point, patch, s)
        if look is not None:
            look.times += 1
            return
        spot = self._spot(layout, point, s)
        if spot is None:
            self._tries.append(_Try(list(layout), point, [_Look(patch, 1)]))
        else:
            spot.looks.append(_Look(patch, 1))

    def _note_footprint(self) -> None:
        if not self.footprint_left:
            self.footprint_left = True
            self.log("络米足迹上也有礼物：这里不点，一键领取完了接着用「领取络米足迹」领")

    def _gifts(self, frame: np.ndarray, s: float) -> list[tuple[int, int]]:
        """能点的礼物：去掉手机菜单上络米足迹的角标，最上面一条（标签栏）放到最后。"""
        gifts = vision.find_reward_gifts(frame)
        entry = vision.footprint_entry(frame)
        if entry is not None:
            fx, fy = entry[0] + FOOTPRINT_BADGE[0] * s, entry[1] + FOOTPRINT_BADGE[1] * s
            m = FOOTPRINT_BADGE_MARGIN * s
            kept = [g for g in gifts if not (abs(g[0] - fx) <= m and abs(g[1] - fy) <= m)]
            if len(kept) < len(gifts):
                self._note_footprint()
            gifts = kept
        top = TOP_STRIP * s
        return [g for g in gifts if g[1] >= top] + [g for g in gifts if g[1] < top]

    def _back(self, frame: np.ndarray, now: float, why: str) -> str | None:
        """这一页没有要点的了：在手机菜单里就结束，不然按 Esc 退一层。"""
        if vision.footprint_entry(frame) is not None:
            self._finish(True, f"手机菜单里没有礼物了，一键领取结束（{self._summary()}）")
            return None
        if self._esc_in_a_row >= MAX_ESC_IN_A_ROW:
            self._finish(False, f"按了 {self._esc_in_a_row} 次 Esc 还没回到手机菜单，停下了（{self._summary()}）")
            return None
        done = self._press_esc(now, ESC_WAIT, why)
        if done:
            self._esc_in_a_row += 1
        return done

    def _world(self, now: float) -> str | None:
        """在大世界里：不点，按 Esc 打开手机菜单（次数用完就结束）。"""
        if self._opens >= MAX_OPENS:
            if self.clicks:
                self._finish(True, f"回到大世界了，一键领取结束（{self._summary()}）")
            else:
                self._finish(False, f"在大世界里按了 {self._opens} 次 Esc 都没打开手机菜单，停下了")
            return None
        first = not self._opens and not self.clicks
        why = "在大世界里，先打开手机菜单" if first else "回到大世界了，再打开手机菜单看看还有没有礼物"
        done = self._press_esc(now, OPEN_WAIT, why)
        if done:
            self._opens += 1
            self._esc_in_a_row = 0
        return done

    # ------------------------------------------------------------ 每帧

    def on_frame(self, frame: np.ndarray) -> str | None:
        if self.done:
            return None
        now = self.clock()
        gap = now - self._last_frame - FRAME_GAP
        if gap > 0:
            # 中间没有帧（游戏在后台）：超时和等待都往后挪
            self._last_progress += gap
            self._wait_until += gap
        self._last_frame = now
        if now - self._last_progress > IDLE_TIMEOUT:
            self._finish(False, f"一键领取 {IDLE_TIMEOUT:g} 秒没有进展，停下了（{self._summary()}）")
            return None
        if now < self._wait_until:
            return None

        if vision.world_ui_visible(frame):
            # 大世界里不点：左键是用工具
            self._last_thumb, self._steady_frames = None, 0
            return self._world(now)

        # 画面要连着 SETTLE_CHECKS 帧一样才动手：页面切换、领奖动画时画面在动
        thumb = _thumb(frame)
        same = self._last_thumb is not None and _steady(self._last_thumb, thumb)
        self._steady_frames = self._steady_frames + 1 if same else 1
        self._last_thumb = thumb
        if self._steady_frames < SETTLE_CHECKS:
            return None

        if vision.footprint_tab(frame) is not None:
            self._note_footprint()
            return self._back(frame, now, "这是络米足迹页面，不在这里领，退出来")

        s = vision.scale_of(frame)
        gifts = self._gifts(frame, s)
        if not gifts:
            return self._back(frame, now, "这一页没有礼物了，退一层")
        found = [(g, _patch(frame, g, s)) for g in gifts]
        tries = [self._look(gifts, g, patch, s) for g, patch in found]
        pick = next((i for i, t in enumerate(tries) if t is None or t.times < MAX_TRIES), None)
        if pick is None:
            for t in tries:
                if t is not None and not t.given_up:
                    t.given_up = True
                    self._gave_up += 1
            return self._back(frame, now, f"这一页的 {len(gifts)} 个礼物都点过 {MAX_TRIES} 次了还在，退一层")
        if self.clicks >= MAX_CLICKS:
            self._finish(False, f"已经点了 {MAX_CLICKS} 下，先停下（{self._summary()}）")
            return None
        target, patch = found[pick]
        if not self.sink.click(*target):
            return None
        self._remember(gifts, target, patch, s)
        self.clicks += 1
        self._esc_in_a_row = 0
        self._after_action(now, CLICK_WAIT)
        self.log(f"点礼物 ({target[0]},{target[1]})，等 {CLICK_WAIT:g} 秒")
        return "collect-click"
