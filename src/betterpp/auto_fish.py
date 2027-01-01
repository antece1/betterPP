# SPDX-License-Identifier: AGPL-3.0-only
# 流程和拉线规则移植自 MaaPetit（https://github.com/architect9331/MaaPetit）agent/action/fishing.py、
# agent/fishing_vision.py 里的定点钓鱼（原作者 architect9331 及贡献者，AGPL-3.0-only；MaaPetit 又参考了
# mywen35-beep/XXB，GPL-3.0）。改动：拆成 BetterPP 每帧调用的状态机，吃东西、关气泡用 BetterPP 自己的识别，
# 去掉了自动瞄准鱼影、切换鱼竿、渔获名字统计。
"""自动钓鱼（定点）：站在水边、拿着鱼竿、面朝水面，点「自动钓鱼」或按热键。

一竿：
1. 抛竿：按住左键 cast_hold_ms 再松开。抛出去以后右下角的「Tab」工具标记会消失
2. 等咬钩：画面上出现金色鱼钩图标。等 bite_timeout_s 还没咬钩就点一下左键收竿，重新抛
3. 拉线：一直按住左键收线；水面上出现细红线（线太紧）就马上松开一下，红线在的时候每按 0.16 秒松开 0.045 秒
   （红线时一直按 0.8 秒线就断，中间只要有一帧没按就重新算）
4. 右下角「Tab」标记回来了 = 钓上来了；弹出「钓到了！」气泡就按空格关掉

没力气（弹出「没有力气时无法使用工具」）时按 Z 吃快捷栏里的食物（设置里能关）。
什么时候停：钓够了设置的竿数、连着 3 竿都抛不出去（手上不是鱼竿 / 离水太远）、吃了 2 次还是没力气、
好一会儿看不到右下角的工具栏（打开了别的界面）。再按一次按钮 / 热键随时停下。

拉线那一段（最多 reel_timeout_s 秒）在截图线程里一口气做完，不等下一帧：松开 / 按下要准到几十毫秒。
左键的松开写在 finally 里，不管怎么结束都一定松开。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from betterpp import fishing_vision as fv
from betterpp import vision
from betterpp.config import FishConfig

VK_SPACE = 0x20
VK_Z = 0x5A

CAST_CONFIRM_S = 2.2  # 抛竿后这么久内 Tab 标记要消失，不然算没抛出去
MAX_CAST_FAILS = 3  # 连着这么多竿没抛出去就停
CANCEL_AFTER_S = 1.8  # 抛出去这么久以后 Tab 标记又回来了 = 线被收回去了
TAB_BACK_FRAMES = 3  # Tab 标记连续回来这么多帧才算
RETRACT_WAIT_S = 2.4  # 点了收竿等多久回到空闲
RETRACT_TRIES = 2
DISMISS_INTERVAL_S = 0.45  # 关气泡按空格的间隔
MAX_DISMISS = 8
MAX_EAT_TRIES = 2  # 连着吃了这么多次还是没力气就停
EAT_WAIT_S = 2.0  # 按 Z 以后至少等这么久（吃的动画）
TOAST_GONE_S = 0.5  # 按 Z 以后「没力气」提示连续这么久看不到，才算吃完了（提示还挂着时不再按 Z）
TOAST_STUCK_S = 8.0  # 按 Z 以后「没力气」提示这么久都不消失就停
NO_TAB_TIMEOUT_S = 8.0  # 认得出鱼竿、却这么久都没看到 Tab 标记（没法判断能不能抛竿）就停
NO_HUD_TIMEOUT_S = 6.0  # 这么久看不到右下角工具栏（Tab 标记 / 鱼竿图标）就停
FRAME_GAP = 2.0  # 两帧隔了这么久以上（游戏切到后台，引擎不送帧）：多出来的时间不算进各种超时
CAUGHT_IDLE_AFTER_S = 0.8  # 拉线这么久以后才开始看有没有回到空闲
# 「离水面近一点」之类的提示在画面中上方（1280x720 下的 x0, y0, x1, y1）
CENTER_TOAST_BOX = (260, 110, 1020, 360)
REJECT_TEXT = "水面"

# 找字：(画面, 画面像素范围 x0 y0 x1 y1, 要找的字) → 字的中心，找不到 None
FindText = Callable[[np.ndarray, tuple[int, int, int, int], str], "tuple[int, int] | None"]


class FishSink(Protocol):
    """自动钓鱼往游戏发操作的接口。"""

    def press_key(self, vk: int) -> bool: ...

    def left_click(self) -> bool: ...

    def hold_left(self, seconds: float) -> bool: ...

    def left_down(self) -> bool: ...

    def left_up(self) -> None: ...


@dataclass
class FishView:
    """一帧画面上和钓鱼有关的东西。base 是缩成 1280x720 的画面（找红线用）。"""

    tab: bool  # 右下角「Tab」工具标记在（空闲）
    rod_idle: bool  # 空闲位置的鱼竿图标在（手上拿的是鱼竿）
    rod_active: bool  # 鱼竿图标挪到右边了（瞄准中 / 线在水里）
    bubble: bool  # 「钓到了！」这种没有名字牌的气泡
    hungry: bool  # 「没有力气时无法使用工具」提示
    bite: fv.BiteHit | None = None
    base: Any = None

    @property
    def idle(self) -> bool:
        return self.tab or self.rod_idle

    @property
    def hud(self) -> bool:
        """右下角工具栏看得到（在大世界里）。"""
        return self.tab or self.rod_idle or self.rod_active


class Eyes:
    """真正看画面的部分；测试里换成假的。"""

    def __init__(self) -> None:
        self.fish = fv.FishingVision()

    @property
    def ready(self) -> bool:
        return self.fish.ready

    def look(self, frame: np.ndarray, bite: bool = False) -> FishView:
        base = fv.to_base(frame)
        tab = self.fish.is_tool_visible(base)
        return FishView(
            tab=tab,
            rod_idle=self.fish.is_rod_equipped(base),
            rod_active=self.fish.is_rod_active(base, tab_visible=tab),
            bubble=vision.find_nameless_bubble(frame) is not None,
            hungry=vision.find_hungry_toast(frame) is not None,
            bite=self.fish.detect_bite(base) if bite else None,
            base=base,
        )

    red_roi: fv.Region = fv.RED_LINE_ROI  # 找红线的范围

    def red_line(
        self,
        view: FishView,
        region: fv.Region | None,
        ignore: list[fv.Segment],
        background: fv.ReelBackgroundModel | None = None,
    ) -> fv.Segment | None:
        return self.fish.detect_red_line(view.base, region or self.red_roi, ignore, background)


@dataclass
class ReelResult:
    outcome: str  # caught / new_catch / timeout / focus_lost / stopped
    red_events: int


class AutoFish:
    """每帧调用 on_frame；返回这一帧做了什么（给日志和测试看），没做事返回 None。done 为 True 时结束了。"""

    def __init__(
        self,
        config: FishConfig,
        sink: FishSink,
        capture: Callable[[], np.ndarray | None],
        should_stop: Callable[[], bool] = lambda: False,
        find_text: FindText | None = None,
        eyes: Eyes | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.config = config
        self.sink = sink
        self.capture = capture
        self.should_stop = should_stop
        self.find_text = find_text
        self.eyes = eyes or Eyes()
        self.clock = clock
        self.sleep = sleep
        self.log = log
        self.done = False
        self.casts = 0
        self.catches = 0
        self.eats = 0
        self.bite_timeouts = 0
        self.reel_failures = 0
        # start（看手上拿的是什么）→ ready（要抛竿）→ casting → waiting（等咬钩）→ 拉线 → ready / dismiss（关气泡）
        # 等咬钩超时 → retracting（收竿）→ ready
        self.step = "start"
        now = clock()
        self._last_frame = now
        self._wait_until = 0.0
        self._deadline = 0.0
        self._hud_seen_at = now
        self._cast_at = 0.0
        self._cast_fails = 0
        self._eat_tries = 0
        self._eat_at = 0.0  # 上次按 Z 的时间
        self._toast_gone_at: float | None = None  # 按 Z 以后「没力气」提示从什么时候起看不到了
        self._ready_since = 0.0  # 进 ready（要抛竿）的时间：太久没看到 Tab 标记就停
        self._tab_streak = 0
        self._retract_tries = 0
        self._dismiss_count = 0
        self._bubble_gone_at: float | None = None
        self._warned_rod = False
        if not self.eyes.ready:
            self._finish("缺少钓鱼用的图片（assets/fishing），没法自动钓鱼")

    # ------------------------------------------------------------ 内部

    def _finish(self, message: str) -> None:
        if self.done:
            return
        self.done = True
        self.log(f"{message}。{self.summary()}")

    def summary(self) -> str:
        eat = f"，吃了 {self.eats} 次东西" if self.eats else ""
        return f"一共抛了 {self.casts} 竿，钓上来 {self.catches} 条{eat}"

    def _shift(self, gap: float) -> None:
        """中间没有帧（游戏在后台）：各种超时往后挪。"""
        self._wait_until += gap
        self._deadline += gap
        self._hud_seen_at += gap
        self._cast_at += gap
        self._eat_at += gap
        self._ready_since += gap
        if self._toast_gone_at is not None:
            self._toast_gone_at += gap

    def _goto(self, step: str, wait: float = 0.0) -> None:
        self.step = step
        self._wait_until = self.clock() + wait
        if step == "ready":
            self._ready_since = self._wait_until

    # ------------------------------------------------------------ 每帧

    def on_frame(self, frame: np.ndarray) -> str | None:
        if self.done:
            return None
        now = self.clock()
        gap = now - self._last_frame - FRAME_GAP
        if gap > 0:
            self._shift(gap)
        self._last_frame = now
        if now < self._wait_until:
            return None
        view = self.eyes.look(frame, bite=self.step == "waiting")
        if view.hud:
            self._hud_seen_at = now
        elif not view.bubble and now - self._hud_seen_at > NO_HUD_TIMEOUT_S:
            self._finish(f"{NO_HUD_TIMEOUT_S:g} 秒没看到右下角的工具栏（打开了别的界面？），停下了")
            return None
        handler = getattr(self, f"_on_{self.step}")
        result = handler(frame, view, now)
        # 拉线、抛竿时会在处理函数里停留好几秒（自己截图）：这段时间不是游戏切到后台，下一帧别算成空档
        self._last_frame = self.clock()
        return result

    def _on_start(self, frame: np.ndarray, view: FishView, now: float) -> str | None:
        if view.rod_active and not view.tab:
            self.log("线已经在水里了，直接等咬钩")
            self._start_waiting(now)
            return None
        if not view.hud:
            return None  # 等工具栏出来（太久看不到上面会停）
        if view.tab and not view.rod_idle:
            self.log("没认出手上拿的是鱼竿，先抛一竿试试（抛不出去会停下）")
            self._warned_rod = True
        self._goto("ready")
        return None

    def _on_ready(self, frame: np.ndarray, view: FishView, now: float) -> str | None:
        if view.bubble:
            return self._dismiss_bubble(now)
        if view.hungry:
            return self._eat(view)
        if view.rod_active and not view.tab:
            self._start_waiting(now)  # 线还在水里（比如吃东西前收竿没收成）
            return None
        if not view.tab:
            # 还没回到空闲（收竿动画、Tab 标记在淡入）。一直认得出鱼竿却看不到 Tab：没法判断能不能抛，停下
            if now - self._ready_since > NO_TAB_TIMEOUT_S:
                self._finish(
                    f"{NO_TAB_TIMEOUT_S:g} 秒认得出鱼竿，但没看到右下角的 Tab 标记，没法判断能不能抛竿，停下了"
                )
            return None
        limit = self.config.max_casts
        if limit > 0 and self.casts >= limit:
            self._finish(f"钓够 {limit} 竿了")
            return None
        if not self.sink.hold_left(self.config.cast_hold_ms / 1000):
            return None  # 游戏不在前台 / 按着 Tab 之类：下一帧再试
        self.casts += 1
        self._cast_at = self.clock()
        self._deadline = self._cast_at + CAST_CONFIRM_S
        self.step = "casting"
        return "fish-cast"

    def _on_casting(self, frame: np.ndarray, view: FishView, now: float) -> str | None:
        if view.hungry:
            self.casts -= 1  # 没力气抛不出去，这竿不算
            return self._eat(view)
        if not view.tab:
            self._cast_fails = 0
            self._start_waiting(now)
            return None
        if now < self._deadline:
            return None
        # Tab 标记一直在：没抛出去
        if self.find_text is not None:
            s = frame.shape[1] / fv.BASE_SIZE[0]
            box = tuple(round(v * s) for v in CENTER_TOAST_BOX)
            if self.find_text(frame, box, REJECT_TEXT) is not None:
                self._finish("游戏提示离水面太远：走到水边、面朝水面再开始")
                return None
        self._cast_fails += 1
        if self._cast_fails >= MAX_CAST_FAILS:
            rod = "（也没认出手上拿的是鱼竿）" if self._warned_rod else ""
            self._finish(f"连着 {MAX_CAST_FAILS} 竿都没抛出去{rod}：确认手上拿着鱼竿、站在水边、面朝水面，再开始")
            return None
        self.log(f"第 {self.casts} 竿没抛出去，再抛一次")
        self._goto("ready", 0.6)
        return None

    def _start_waiting(self, now: float) -> None:
        self.step = "waiting"
        self._deadline = now + self.config.bite_timeout_s
        self._tab_streak = 0
        if self._cast_at == 0.0:
            self._cast_at = now

    def _on_waiting(self, frame: np.ndarray, view: FishView, now: float) -> str | None:
        if view.bite is not None:
            self._eat_tries = 0
            self.log(f"第 {self.casts} 竿咬钩了，按住左键收线")
            return self._reel()
        if view.bubble:
            self.catches += 1
            return self._dismiss_bubble(now)
        if now - self._cast_at >= CANCEL_AFTER_S:
            if view.tab:
                self._tab_streak += 1
                if self._tab_streak >= TAB_BACK_FRAMES:
                    if view.hungry:
                        self.casts -= 1
                        return self._eat(view)
                    self.log(f"第 {self.casts} 竿的线收回去了，重新抛")
                    self._goto("ready", 0.5)
                    return None
            else:
                self._tab_streak = 0
        if now < self._deadline:
            return None
        self.bite_timeouts += 1
        self._eat_tries = 0  # 抛出去等满了都没出「没力气」：上次吃的东西管用，重新数
        self.log(f"第 {self.casts} 竿等了 {self.config.bite_timeout_s} 秒没咬钩，收竿重抛")
        return self._retract(now)

    def _retract(self, now: float) -> str | None:
        if not self.sink.left_click():
            return None
        self._retract_tries = 1
        self._deadline = now + RETRACT_WAIT_S
        self.step = "retracting"
        return "fish-retract"

    def _on_retracting(self, frame: np.ndarray, view: FishView, now: float) -> str | None:
        if view.idle:
            self._goto("ready", 0.45)  # 鱼竿图标比 Tab 标记早一点回来，等 Tab 淡入
            return None
        if now < self._deadline:
            return None
        if self._retract_tries >= RETRACT_TRIES:
            self._goto("ready")
            return None
        if not self.sink.left_click():
            return None
        self._retract_tries += 1
        self._deadline = now + RETRACT_WAIT_S
        return "fish-retract"

    def _dismiss_bubble(self, now: float) -> str | None:
        """开始关「钓到了！」气泡。"""
        self._dismiss_count = 0
        self._bubble_gone_at = None
        self.step = "dismiss"
        return self._on_dismiss(None, FishView(False, False, False, True, False), now)

    def _on_dismiss(self, frame: np.ndarray | None, view: FishView, now: float) -> str | None:
        if view.tab and not view.bubble:
            self._goto("ready", 0.3)
            return None
        if not view.bubble:
            if self._bubble_gone_at is None:
                self._bubble_gone_at = now
            if now - self._bubble_gone_at >= 0.35:
                self._goto("ready", 0.3)
            return None
        self._bubble_gone_at = None
        if self._dismiss_count >= MAX_DISMISS:
            self._finish(f"按了 {MAX_DISMISS} 次空格气泡还在，停下了")
            return None
        if not self.sink.press_key(VK_SPACE):
            return None
        self._dismiss_count += 1
        self._wait_until = self.clock() + DISMISS_INTERVAL_S
        return "fish-dismiss"

    def _eat(self, view: FishView) -> str | None:
        if not self.config.auto_eat:
            self._finish("没有力气了（设置里没开「没力气时吃东西」），停下了")
            return None
        if self._eat_tries >= MAX_EAT_TRIES:
            self._finish(f"吃了 {MAX_EAT_TRIES} 次还是没力气（快捷栏里没有食物了？），停下了")
            return None
        if view.rod_active and not view.tab:
            # 线还在水里：先收竿再吃
            return self._retract(self.clock())
        if not self.sink.press_key(VK_Z):
            return None
        self._eat_tries += 1
        self.eats += 1
        self.log("没有力气了：按 Z 吃快捷栏里的食物")
        self._eat_at = self.clock()
        self._toast_gone_at = None
        self._goto("eating", 0.3)
        return "fish-eat"

    def _on_eating(self, frame: np.ndarray, view: FishView, now: float) -> str | None:
        """按了 Z：等「没力气」提示消失。提示还挂着就再按 Z 会多吃一份，还会被算成「吃了也没用」。"""
        if view.hungry:
            self._toast_gone_at = None
            if now - self._eat_at > TOAST_STUCK_S:
                self._finish(f"按了 Z 以后「没力气」提示 {TOAST_STUCK_S:g} 秒都不消失，停下了")
            return None
        if self._toast_gone_at is None:
            self._toast_gone_at = now
        if now - self._toast_gone_at >= TOAST_GONE_S and now - self._eat_at >= EAT_WAIT_S:
            self._goto("ready")
        return None

    # ------------------------------------------------------------ 拉线

    def _reel(self) -> str | None:
        result = self.reel()
        if result.outcome == "stopped":
            return "fish-reel"
        red = f"（线太紧松开了 {result.red_events} 次）" if result.red_events else ""
        if result.outcome == "caught":
            self.catches += 1
            self.log(f"第 {self.casts} 竿钓上来了{red}")
            self._goto("ready", 0.65)
        elif result.outcome == "new_catch":
            self.catches += 1
            self.log(f"第 {self.casts} 竿钓上来了，弹出了「钓到了！」气泡{red}")
            self._dismiss_bubble(self.clock())
        elif result.outcome == "focus_lost":
            self.reel_failures += 1
            self.log("拉线的时候游戏不在前台了，已经松开左键")
            self._goto("ready", 0.65)
        else:
            self.reel_failures += 1
            self.log(f"第 {self.casts} 竿拉了 {self.config.reel_timeout_s} 秒还没拉上来，松开左键{red}")
            self._goto("ready", 0.65)
        return "fish-reel"

    def reel(self) -> ReelResult:
        """按住左键收线，直到钓上来 / 弹出气泡 / 超时 / 停下。一定会松开左键。"""
        hdr = self.config.hdr_safe
        start = self.clock()
        deadline = start + self.config.reel_timeout_s
        line_lock = fv.RoundLineLock(self.eyes.red_roi)
        background = fv.ReelBackgroundModel(self.eyes.red_roi)
        bg_ignore: list[fv.Segment] = []
        last_bg_sample = float("-inf")
        idle_streak = 0
        red_active = False
        red_events = 0
        last_red_seen = float("-inf")
        hold_started: float | None = None
        held = False

        def hold(want: bool) -> bool:
            nonlocal hold_started, held
            if not want:
                self.sink.left_up()
                held = False
                hold_started = None
                return True
            if not self.sink.left_down():
                held = False
                hold_started = None
                return False
            if not held:
                held = True
                hold_started = self.clock()
            return True

        def nap(seconds: float) -> bool:
            self.sleep(seconds)
            return not self.should_stop()

        def look() -> FishView | None:
            frame = self.capture()
            return None if frame is None else self.eyes.look(frame)

        def flush(release_s: float) -> str | None:
            """松开 release_s 秒（让游戏看到至少一帧没按），没钓上来就再按住。返回结果（要结束时）或 None。"""
            hold(False)
            if not nap(release_s):
                return "stopped"
            v = look()
            if v is not None:
                if v.bubble:
                    return "new_catch"
                if self.clock() - start >= CAUGHT_IDLE_AFTER_S and v.idle:
                    return "caught"  # 回到空闲了：别再按左键（会从空闲开始瞄准抛竿）
            if not hold(True):
                return "stopped" if self.should_stop() else "focus_lost"
            return None

        outcome = "timeout"
        try:
            if not hold(True):
                return ReelResult("stopped" if self.should_stop() else "focus_lost", 0)
            while self.clock() < deadline:
                if self.should_stop():
                    outcome = "stopped"
                    break
                view = look()
                if view is None:
                    outcome = "focus_lost"
                    break
                now = self.clock()
                elapsed = now - start
                if view.bubble:
                    outcome = "new_catch"
                    break
                if elapsed >= CAUGHT_IDLE_AFTER_S:
                    if view.idle:
                        idle_streak += 1
                        if idle_streak >= 2:
                            outcome = "caught"
                            break
                    else:
                        idle_streak = 0
                if elapsed < fv.INITIAL_LIFT_HOLD_S:
                    # 刚拉起来：一直按着。这段时间看到的「红线」都是背景（红衣服、栏杆），记下来这一轮不再理它
                    sampling = 0.35 <= elapsed <= min(0.95, fv.INITIAL_LIFT_HOLD_S - 0.10)
                    if elapsed >= 0.50:
                        background.observe_safe(now, view.base)
                    if sampling and len(bg_ignore) < 6 and now - last_bg_sample >= 0.20:
                        last_bg_sample = now
                        seg = self.eyes.red_line(view, None, bg_ignore)
                        if seg is not None:
                            bg_ignore.append(seg)
                    if not hold(True):
                        outcome = "stopped" if self.should_stop() else "focus_lost"
                        break
                    if not nap(0.05):
                        outcome = "stopped"
                        break
                    continue
                if idle_streak > 0:
                    # 这一帧看到回到空闲了：别松开再按（会开始新的瞄准），按着等下一帧确认
                    if not nap(0.05):
                        outcome = "stopped"
                        break
                    continue
                if line_lock.region is not None:
                    red = self.eyes.red_line(view, line_lock.region, bg_ignore, background)
                    if red is None:
                        red = self.eyes.red_line(view, None, bg_ignore, background)
                        if red is not None:
                            line_lock.reset()
                else:
                    red = self.eyes.red_line(view, None, bg_ignore, background)
                if red is not None:
                    line_lock.observe(red)
                    held_s = now - hold_started if hold_started is not None else 0.0
                    if not red_active:
                        red_active = True
                        if now - last_red_seen >= fv.RED_EVENT_DEBOUNCE_S:
                            red_events += 1
                        last_red_seen = now
                        if held_s >= fv.RED_ENTRY_MIN_HOLD_S:
                            end = flush(fv.RED_RELEASE_S)
                            if end is not None:
                                outcome = end
                                break
                            if not nap(min(0.05, fv.RED_HOLD_S)):
                                outcome = "stopped"
                                break
                            continue
                    else:
                        last_red_seen = now
                    if held_s >= fv.RED_HOLD_S:
                        end = flush(fv.RED_RELEASE_S)
                        if end is not None:
                            outcome = end
                            break
                        if not nap(min(0.05, fv.RED_HOLD_S)):
                            outcome = "stopped"
                            break
                    else:
                        if not hold(True):
                            outcome = "stopped" if self.should_stop() else "focus_lost"
                            break
                        if not nap(min(0.05, max(0.015, fv.RED_HOLD_S - held_s))):
                            outcome = "stopped"
                            break
                    continue
                if red_active:
                    red_active = False
                    line_lock.reset()
                else:
                    background.observe_safe(now, view.base)
                if hdr:
                    held_s = now - hold_started if hold_started is not None else 0.0
                    if held_s >= fv.HDR_HEARTBEAT_HOLD_S:
                        end = flush(fv.HDR_HEARTBEAT_RELEASE_S)
                        if end is not None:
                            outcome = end
                            break
                        if not nap(0.05):
                            outcome = "stopped"
                            break
                        continue
                if not hold(True):
                    outcome = "stopped" if self.should_stop() else "focus_lost"
                    break
                # 扣掉这一轮识别花掉的时间：红线 0.3 秒左右就断，看得越勤越好
                if not nap(max(0.005, 0.055 - (self.clock() - now))):
                    outcome = "stopped"
                    break
        finally:
            self.sink.left_up()
        return ReelResult(outcome, red_events)
