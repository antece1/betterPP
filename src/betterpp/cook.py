"""半自动烹饪：在烹饪台上，反复「点右上角「Esc 跳过」→ 回到菜谱界面 → 点开始烹饪」，直到做不了为止。

菜由玩家自己选：先走到烹饪台、打开菜谱界面、点好要做的菜，再点「半自动烹饪」按钮或按热键。
也可以自己先点一次「开始烹饪」，在放做菜动画时再开始：从点「跳过」接着做。

一轮：
1. 在菜谱界面上：右下角黄色「开始烹饪」按钮亮着就点（选着的菜还是玩家选的那道）
2. 菜谱界面不见了（在放做菜的动画）：用 OCR 在画面上方找「跳过」两个字，用鼠标点一下；
   没找到就隔一会儿再找（不按 Esc：菜谱界面上按 Esc 会把烹饪台关掉）。只有没装 OCR 时才改按 Esc
3. 回到菜谱界面 = 做好一份，从 1 再来

画面一闪（一两帧没认出来）不算数：菜谱界面要连续不见 GONE_SECONDS 才算开始做了 / 被关掉了，
回来也要连续看到 BACK_SECONDS 才算做好一份；按钮要一直是灰的 GREY_SECONDS 才算做不了（画面变暗时按钮也会被认成灰的）。
画面变暗时卡片认不出来，但菜的图案和「开始烹饪」几个字还认得出：看到它们就是菜谱界面在淡入 / 盖着弹窗，不点跳过也不按 Esc。

什么时候停：
- 「开始烹饪」按钮是灰的（材料不够了），或者点了两次都没反应
- 菜谱界面上一直没有「开始烹饪」按钮（还没选菜）
- 做够了设置里的份数
- 回到了大世界（菜谱界面被关掉了）、好一会儿没进展、跳过点了好几次还回不到菜谱界面
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from betterpp import vision

VK_ESCAPE = 0x1B
START_WAIT = 3.0  # 点完「开始烹饪」等多久看有没有反应
SKIP_DELAY = 1.0  # 菜谱界面不见了以后，等多久点第一下「跳过」（动画开始放）
SKIP_INTERVAL = 2.0  # 点完「跳过」还没回到菜谱界面，隔多久再点
MAX_SKIP = 5  # 一轮里最多找几次 / 点几次「跳过」
NO_BUTTON_SECONDS = 1.0  # 菜谱界面上一直没有「开始烹饪」按钮这么久：还没选菜
MAX_START_CLICKS = 2  # 点了几次「开始烹饪」都没反应就当做不了
GONE_SECONDS = 0.4  # 菜谱界面连续不见这么久才算真的不见了
BACK_SECONDS = 0.3  # 菜谱界面连续看到这么久才算回来了
GREY_SECONDS = 0.5  # 「开始烹饪」按钮一直是灰的这么久才算做不了
IDLE_TIMEOUT = 40.0  # 这么久没有进展算卡住
MAX_COOK = 999  # 怎么都不会超过这么多份
NO_SCREEN_SECONDS = 5.0  # 一开始既不在菜谱界面、也没看到做菜动画的「跳过」：这么久以后停下
LOOK_INTERVAL = 0.5  # 一开始不在菜谱界面时，隔多久用 OCR 找一次「跳过」
FRAME_GAP = 2.0  # 两帧隔了这么久以上（游戏切到后台，引擎不送帧）：多出来的时间不算进超时

# 找字：(画面, 画面像素范围 x0 y0 x1 y1, 要找的字) → 字的中心，找不到 None
FindText = Callable[[np.ndarray, tuple[int, int, int, int], str], "tuple[int, int] | None"]


class CookSink(Protocol):
    """半自动烹饪往游戏发操作的接口。坐标是游戏画面坐标。"""

    def click(self, x: int, y: int) -> bool: ...

    def press_key(self, vk: int) -> bool: ...


class AutoCook:
    """每帧调用 on_frame；返回这一帧做了什么（给日志和测试看），没做事返回 None。done 为 True 时结束了。"""

    def __init__(
        self,
        sink: CookSink,
        max_times: int = 0,
        find_text: FindText | None = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.sink = sink
        self.max_times = max_times if max_times > 0 else MAX_COOK
        self.find_text = find_text
        self.clock = clock
        self.log = log
        self.done = False
        self.ok = False
        self.cooked = 0
        # ready（在菜谱界面上，看按钮）→ started（点了开始，等界面不见）→ cooking（放动画）→ ready …
        self.step = "ready"
        now = clock()
        self._started = now
        self._last_progress = now
        self._last_frame = now
        self._wait_until = 0.0
        self._seen_screen = False
        self._on_since: float | None = None  # 菜谱界面从什么时候开始一直看得到
        self._off_since: float | None = None  # 菜谱界面从什么时候开始一直看不到
        self._grey_since: float | None = None  # 「开始烹饪」从什么时候开始一直是灰的
        self._no_button_since: float | None = None  # 菜谱界面上从什么时候开始一直没有「开始烹饪」按钮
        self._start_clicks = 0
        self._left_at = 0.0  # 开始做菜（菜谱界面不见了）的时间
        self._skips = 0
        self._last_skip = 0.0
        self._next_look = 0.0  # 一开始不在菜谱界面时，下次找「跳过」的时间

    # ------------------------------------------------------------ 内部

    def _finish(self, ok: bool, message: str) -> None:
        self.done = True
        self.ok = ok
        self.log(message)

    def _summary(self) -> str:
        return f"一共做了 {self.cooked} 份"

    def _click(self, point: tuple[int, int], wait: float, what: str) -> bool:
        if not self.sink.click(*point):
            return False  # 游戏不在前台等：下一帧再试
        self._wait_until = self.clock() + wait
        self.log(f"点{what} ({point[0]},{point[1]})，等 {wait:g} 秒")
        return True

    def _shift(self, gap: float) -> None:
        """中间没有帧（游戏在后台）：超时和「一直看得到 / 看不到 / 是灰的」的计时都往后挪。"""
        self._started += gap
        self._last_progress += gap
        if self._on_since is not None:
            self._on_since += gap
        if self._off_since is not None:
            self._off_since += gap
        if self._grey_since is not None:
            self._grey_since += gap
        if self._no_button_since is not None:
            self._no_button_since += gap

    # ------------------------------------------------------------ 每帧

    def on_frame(self, frame: np.ndarray) -> str | None:
        if self.done:
            return None
        now = self.clock()
        gap = now - self._last_frame - FRAME_GAP
        if gap > 0:
            self._shift(gap)
            if self.step == "started":
                # 点了「开始烹饪」以后游戏切到了后台：可能已经做完回到菜谱界面了，不能当成没反应再点一次。
                # 当作开始做了：回到菜谱界面就算一份（份数上限照样管用）
                self.step = "cooking"
                self._wait_until = 0.0
                self._left_at = now
                self._skips = 0
                self.log("点完「开始烹饪」游戏切到了后台，当作已经开始做了")
        self._last_frame = now
        if now - self._last_progress > IDLE_TIMEOUT:
            self._finish(False, f"烹饪卡住了（{IDLE_TIMEOUT:g} 秒没有进展），停下了。{self._summary()}")
            return None
        screen = vision.recipe_screen(frame)
        if screen:
            self._off_since = None
            if self._on_since is None:
                self._on_since = now
        else:
            self._on_since = None
            if self._off_since is None:
                self._off_since = now
        # 点完「开始烹饪」在等反应时，菜谱界面不见了要接着看，不用等满 START_WAIT
        if now < self._wait_until and not (self.step == "started" and not screen):
            return None
        if screen:
            return self._on_screen(frame, now)
        return self._off_screen(frame, now)

    def _on_screen(self, frame: np.ndarray, now: float) -> str | None:
        """在菜谱界面上。"""
        self._seen_screen = True
        if self.step == "cooking":
            if self._on_since is None or now - self._on_since < BACK_SECONDS:
                return None  # 刚看到：等它稳定（可能还在淡入）
            # 放完动画回来了：做好一份
            self.cooked += 1
            self._last_progress = now
            self.log(f"回到菜谱界面，做好了第 {self.cooked} 份")
            self.step = "ready"
            self._start_clicks = 0
            self._grey_since = None
            self._no_button_since = None
            if self.cooked >= self.max_times:
                self._finish(True, f"做够了，{self._summary()}")
                return None
        if self.step == "started":
            # 点过「开始烹饪」，等完 START_WAIT 菜谱界面还在：没反应，回去再看一次按钮
            self.step = "ready"
        # step == "ready"：看右下角的「开始烹饪」（菜是玩家选好的）
        button = vision.cook_start_button(frame)
        if button is None:
            self._grey_since = None
            if self._no_button_since is None:
                self._no_button_since = now
            if now - self._no_button_since < NO_BUTTON_SECONDS:
                return None  # 可能在淡入：再等等
            self._finish(self.cooked > 0, f"菜谱界面上没有「开始烹饪」按钮：先点一道菜再开始。{self._summary()}")
            return None
        self._no_button_since = None
        if not button.enabled:
            # 画面变暗（弹窗、淡入淡出）时按钮也会被认成灰的：要一直是灰的才算做不了
            if self._grey_since is None:
                self._grey_since = now
            if now - self._grey_since < GREY_SECONDS:
                return None
            self._finish(self.cooked > 0, f"「开始烹饪」按钮是灰的，做不了了（材料不够？）。{self._summary()}")
            return None
        self._grey_since = None
        if self._start_clicks >= MAX_START_CLICKS:
            self._finish(
                self.cooked > 0,
                f"点了 {MAX_START_CLICKS} 次「开始烹饪」都没反应，做不了了（材料不够？）。{self._summary()}",
            )
            return None
        if not self._click(button.point, START_WAIT, "「开始烹饪」"):
            return None
        self.step = "started"
        self._start_clicks += 1
        self._last_progress = now
        return "cook-start"

    def _off_screen(self, frame: np.ndarray, now: float) -> str | None:
        """不在菜谱界面上：在放做菜的动画，或者别的画面。"""
        if self._off_since is None or now - self._off_since < GONE_SECONDS:
            return None  # 一两帧没认出来：先等等
        if vision.world_ui_visible(frame):
            if not self._seen_screen:
                self._finish(False, "没看到烹饪台的菜谱界面：先走到烹饪台、打开菜谱界面再开始")
            else:
                self._finish(self.cooked > 0, f"菜谱界面关掉了，回到了大世界，停下了。{self._summary()}")
            return None
        if not self._seen_screen and self.step == "ready":
            # 一开始就不在菜谱界面、也不在大世界：可能是玩家自己点了「开始烹饪」，正在放做菜动画；
            # 也可能是手机菜单、商店之类别的画面。看到画面上方有「跳过」才算是在做菜，不然别乱按 Esc / 点跳过
            if self.find_text is None or now < self._next_look:
                looked = None
            else:
                self._next_look = now + LOOK_INTERVAL
                s = vision.scale_of(frame)
                x0, y0, x1, y1 = vision.COOK_SKIP_ROI
                box = (round(x0 * s), round(y0 * s), round(x1 * s), round(y1 * s))
                looked = self.find_text(frame, box, vision.COOK_SKIP_TEXT)
            if looked is None:
                if now - self._started > NO_SCREEN_SECONDS:
                    self._finish(False, "没看到烹饪台的菜谱界面：先走到烹饪台、打开菜谱界面再开始")
                return None
            self.step = "cooking"
            self._wait_until = 0.0
            self._left_at = self._off_since
            self._skips = 0
            self._last_progress = now
            self.log("正在放做菜的动画（自己点的「开始烹饪」），接着点「跳过」")
            return None
        if self.step == "started":
            # 点了「开始烹饪」以后菜谱界面不见了：开始做了
            self.step = "cooking"
            self._wait_until = 0.0
            self._left_at = self._off_since
            self._skips = 0
            self._last_progress = now
            self.log("开始做了（菜谱界面不见了），等动画开始再点「跳过」")
            return None
        if self.step != "cooking":
            return None  # 还没点「开始烹饪」时画面变了：等它回来（太久没回来算卡住）
        if now - self._left_at < SKIP_DELAY or (self._skips and now - self._last_skip < SKIP_INTERVAL):
            return None
        if vision.cook_start_button(frame) is not None or any(
            vision.find_recipe(frame, key) is not None for key in vision.RECIPES
        ):
            return None  # 菜谱界面在淡入 / 盖着弹窗（变暗了卡片认不出来）：不点跳过、不按 Esc，等它亮起来
        if self._skips >= MAX_SKIP:
            self._finish(False, f"找了 {MAX_SKIP} 次「跳过」还没回到菜谱界面，停下了。{self._summary()}")
            return None
        if self.find_text is None:
            if not self.sink.press_key(VK_ESCAPE):
                return None
            self._skips += 1
            self._last_skip = now
            self.log(f"按 Esc（没装 OCR，找不了「跳过」），跳过做菜动画（第 {self._skips} 次）")
            return "cook-skip"
        s = vision.scale_of(frame)
        x0, y0, x1, y1 = vision.COOK_SKIP_ROI
        box = (round(x0 * s), round(y0 * s), round(x1 * s), round(y1 * s))
        point = self.find_text(frame, box, vision.COOK_SKIP_TEXT)
        if point is None:
            self._skips += 1
            self._last_skip = now
            self.log(f"画面上方没找到「跳过」，{SKIP_INTERVAL:g} 秒后再找（第 {self._skips} 次）")
            return None
        if not self.sink.click(*point):
            return None
        self._skips += 1
        self._last_skip = now
        self.log(f"点「跳过」 ({point[0]},{point[1]})，跳过做菜动画（第 {self._skips} 次）")
        return "cook-skip"
