"""自动钓鱼的流程：用假的「眼睛」（每帧直接给出看到了什么）和假时钟，测抛竿、等咬钩、拉线、关气泡、吃东西、停下。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from betterpp import fishing_vision as fv
from betterpp.auto_fish import (
    CAST_CONFIRM_S,
    MAX_CAST_FAILS,
    NO_HUD_TIMEOUT_S,
    VK_SPACE,
    VK_Z,
    AutoFish,
    FishView,
)
from betterpp.config import FishConfig

RED = (400, 250, 800, 450)
IDLE = FishView(tab=True, rod_idle=True, rod_active=False, bubble=False, hungry=False)
IDLE_NO_ROD = FishView(tab=True, rod_idle=False, rod_active=False, bubble=False, hungry=False)
CAST = FishView(tab=False, rod_idle=False, rod_active=True, bubble=False, hungry=False)
BITE = replace(CAST, bite=fv.BiteHit(1.0, 0.9, 0.9, (600, 300, 21, 22)))
REELING = CAST
REELING_RED = replace(CAST, base=RED)
BUBBLE = FishView(tab=False, rod_idle=False, rod_active=False, bubble=True, hungry=False)
HUNGRY = replace(IDLE, hungry=True)
MENU = FishView(tab=False, rod_idle=False, rod_active=False, bubble=False, hungry=False)


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


class FakeEyes:
    ready = True
    red_roi = fv.RED_LINE_ROI

    def look(self, frame: FishView, bite: bool = False) -> FishView:
        return frame if bite else replace(frame, bite=None)

    def red_line(
        self, view: FishView, region: fv.Region | None, ignore: list[fv.Segment], background: object = None
    ) -> fv.Segment | None:
        seg = view.base
        if seg is None or seg in ignore:
            return None
        return seg


class Sink:
    """记下每一次操作和时间；left_down / left_up 记成按下、松开的时间段。"""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.events: list[tuple[float, str]] = []
        self.held = False
        self.can_send = True
        self.holds: list[list[float]] = []  # 每段 [按下时间, 松开时间]

    def press_key(self, vk: int) -> bool:
        if not self.can_send:
            return False
        self.events.append((self.clock.t, f"key{vk:02X}"))
        return True

    def left_click(self) -> bool:
        if not self.can_send:
            return False
        self.events.append((self.clock.t, "click"))
        return True

    def hold_left(self, seconds: float) -> bool:
        if not self.can_send:
            return False
        self.events.append((self.clock.t, f"cast{seconds:.2f}"))
        return True

    def left_down(self) -> bool:
        if not self.can_send:
            return False
        if not self.held:
            self.held = True
            self.holds.append([self.clock.t, float("inf")])
            self.events.append((self.clock.t, "down"))
        return True

    def left_up(self) -> None:
        if self.held:
            self.held = False
            self.holds[-1][1] = self.clock.t
            self.events.append((self.clock.t, "up"))

    def names(self) -> list[str]:
        return [name for _, name in self.events if name not in ("down", "up")]


Scene = Callable[[float], FishView]


def make(
    scene: Scene, config: FishConfig | None = None, stop: Callable[[], bool] = lambda: False
) -> tuple[AutoFish, Sink, Clock, list[str]]:
    clock = Clock()
    sink = Sink(clock)
    logs: list[str] = []
    fish = AutoFish(
        config or FishConfig(),
        sink,
        capture=lambda: scene(clock.t),
        should_stop=stop,
        eyes=FakeEyes(),  # type: ignore[arg-type]
        clock=clock,
        sleep=clock.sleep,
        log=logs.append,
    )
    return fish, sink, clock, logs


def run(fish: AutoFish, clock: Clock, scene: Scene, seconds: float, step: float = 0.05) -> list[str]:
    actions = []
    end = clock.t + seconds
    while clock.t < end and not fish.done:
        action = fish.on_frame(scene(clock.t))  # type: ignore[arg-type]
        if action:
            actions.append(action)
        clock.t += step
    return actions


class Script:
    """按「抛竿以后过了多久」给画面：抛竿前空闲，抛竿后 bite_at 秒咬钩，咬钩后 catch_after 秒钓上来。"""

    def __init__(
        self, sink: Sink, bite_at: float = 1.0, catch_after: float = 3.0, red: tuple[float, float] | None = None
    ):
        self.sink = sink
        self.bite_at = bite_at
        self.catch_after = catch_after
        self.red = red  # 咬钩后这段时间里有红线
        self.reel_started: float | None = None

    def cast_time(self) -> float | None:
        casts = [t for t, n in self.sink.events if n.startswith("cast")]
        return casts[-1] if casts else None

    def __call__(self, t: float) -> FishView:
        cast = self.cast_time()
        if cast is None or t < cast + 0.1:
            return IDLE
        since = t - cast
        if since < self.bite_at:
            return CAST
        bite_time = cast + self.bite_at
        if not self.sink.holds or self.sink.holds[0][0] < bite_time:
            return BITE
        reel = t - self.sink.holds[0][0]
        if reel >= self.catch_after:
            return IDLE
        if self.red and self.red[0] <= reel < self.red[1]:
            return REELING_RED
        return REELING


def test_one_full_catch() -> None:
    holder: dict[str, Script] = {}
    fish, sink, clock, logs = make(lambda t: holder["s"](t), FishConfig(max_casts=1))
    holder["s"] = Script(sink)
    actions = run(fish, clock, holder["s"], 20)
    assert actions[:2] == ["fish-cast", "fish-reel"]
    assert fish.casts == 1 and fish.catches == 1
    assert fish.done and "钓够 1 竿" in logs[-1]
    assert not sink.held  # 左键松开了
    assert sink.names() == ["cast0.35"]
    assert len(sink.holds) == 1  # 没有红线：一直按着没松过


def test_red_line_releases_before_snap() -> None:
    holder: dict[str, Script] = {}
    fish, sink, clock, logs = make(lambda t: holder["s"](t), FishConfig(max_casts=1))
    holder["s"] = Script(sink, catch_after=5.0, red=(1.5, 3.5))
    run(fish, clock, holder["s"], 20)
    assert fish.catches == 1 and not sink.held
    assert any("线太紧松开了 1 次" in line for line in logs)
    start = sink.holds[0][0]
    red_from, red_to = start + 1.5, start + 3.5
    during = [(a, b) for a, b in sink.holds if b > red_from and a < red_to]
    assert len(during) > 5  # 红线的时候一直在按一下松一下
    # 红线期间每一段按住都远短于断线的 0.8 秒
    assert max(min(b, red_to) - max(a, red_from) for a, b in during) < 0.3
    # 每次松开都至少 RED_RELEASE_S（游戏要看到一帧没按）
    gaps = [b[0] - a[1] for a, b in zip(sink.holds, sink.holds[1:], strict=False)]
    assert min(gaps) >= fv.RED_RELEASE_S - 1e-9


def test_red_line_during_lift_is_background() -> None:
    """刚拉起来就看到的红色线段是背景（红衣服之类），这一轮不再因为它松开。"""
    holder: dict[str, Script] = {}
    fish, sink, clock, _ = make(lambda t: holder["s"](t), FishConfig(max_casts=1))
    holder["s"] = Script(sink, catch_after=4.0, red=(0.0, 4.0))
    run(fish, clock, holder["s"], 20)
    assert fish.catches == 1
    assert len(sink.holds) == 1


def test_hdr_safe_never_holds_long() -> None:
    holder: dict[str, Script] = {}
    fish, sink, clock, _ = make(lambda t: holder["s"](t), FishConfig(max_casts=1, hdr_safe=True))
    holder["s"] = Script(sink, catch_after=5.0)
    run(fish, clock, holder["s"], 20)
    assert fish.catches == 1
    lift_end = sink.holds[0][0] + fv.INITIAL_LIFT_HOLD_S
    assert all(b - max(a, lift_end) < 0.6 for a, b in sink.holds if b > lift_end)


def test_keeps_fishing() -> None:
    """不限竿数：钓上来一条接着抛下一竿。"""
    state = {"cast": None}

    def scene(t: float) -> FishView:
        cast = state["cast"]
        if cast is None:
            return IDLE
        since = t - cast
        if since < 0.1:
            return IDLE
        if since < 1.0:
            return CAST
        if not sink.holds or sink.holds[-1][0] < cast:
            return BITE
        return IDLE if t - sink.holds[-1][0] >= 2.0 else REELING

    fish, sink, clock, _ = make(scene)
    orig = sink.hold_left

    def hold_left(seconds: float) -> bool:
        state["cast"] = clock.t
        return orig(seconds)

    sink.hold_left = hold_left  # type: ignore[method-assign]
    run(fish, clock, scene, 30)
    assert fish.catches >= 4 and fish.casts in (fish.catches, fish.catches + 1)
    assert not fish.done


def test_bite_timeout_retracts_and_recasts() -> None:

    def scene(t: float) -> FishView:
        casts = [x for x, n in sink.events if n.startswith("cast")]
        clicks = [x for x, n in sink.events if n == "click"]
        if clicks and t > clicks[-1] + 0.3 and (not casts or casts[-1] < clicks[-1]):
            return IDLE
        if casts and t > casts[-1] + 0.1:
            return CAST
        return IDLE

    fish, sink, clock, logs = make(scene, FishConfig(bite_timeout_s=8))
    run(fish, clock, scene, 12)
    assert sink.names()[:3] == ["cast0.35", "click", "cast0.35"]
    assert fish.bite_timeouts == 1
    assert any("没咬钩，收竿重抛" in line for line in logs)


def test_cast_fails_stop() -> None:
    fish, sink, clock, logs = make(lambda t: IDLE_NO_ROD)
    run(fish, clock, lambda t: IDLE_NO_ROD, 30)
    assert fish.done
    assert sink.names() == ["cast0.35"] * MAX_CAST_FAILS
    assert "没抛出去" in logs[-1] and "也没认出手上拿的是鱼竿" in logs[-1]


def test_reject_toast_stops_with_hint() -> None:
    fish, _sink, clock, logs = make(lambda t: IDLE)
    fish.find_text = lambda frame, box, text: (640, 200)
    frame = type("F", (), {"shape": (720, 1280, 3)})()

    class Eyes(FakeEyes):
        def look(self, f: object, bite: bool = False) -> FishView:
            return IDLE

    fish.eyes = Eyes()  # type: ignore[assignment]
    for _ in range(int((CAST_CONFIRM_S + 0.5) / 0.05)):
        fish.on_frame(frame)  # type: ignore[arg-type]
        clock.t += 0.05
    assert fish.done and "离水面太远" in logs[-1]


def test_hungry_eats_then_stops_after_two() -> None:
    """每次抛竿都出「没力气」（提示挂 1.5 秒）：吃两次还是这样就停。"""

    def scene(t: float) -> FishView:
        casts = [x for x, n in sink.events if n.startswith("cast")]
        return HUNGRY if casts and 0.1 < t - casts[-1] < 1.6 else IDLE

    fish, sink, clock, logs = make(scene)
    run(fish, clock, scene, 20)
    z = f"key{VK_Z:02X}"
    assert sink.names() == ["cast0.35", z, "cast0.35", z, "cast0.35"]
    assert fish.eats == 2 and fish.done and "还是没力气" in logs[-1]


def test_long_toast_is_eaten_once() -> None:
    """「没力气」提示在按 Z 以后还挂 4 秒：只按一次 Z，提示消失了再抛竿，不算吃了没用。"""

    def scene(t: float) -> FishView:
        casts = [x for x, n in sink.events if n.startswith("cast")]
        return HUNGRY if len(casts) == 1 and 0.1 < t - casts[0] < 4.5 else IDLE

    fish, sink, clock, logs = make(scene, FishConfig(max_casts=1))
    run(fish, clock, scene, 15)
    z = f"key{VK_Z:02X}"
    assert sink.names()[:3] == ["cast0.35", z, "cast0.35"]
    assert sink.names().count(z) == 1
    assert not any("还是没力气" in line for line in logs)


def test_toast_that_never_goes_stops() -> None:
    fish, sink, clock, logs = make(lambda t: HUNGRY)
    run(fish, clock, lambda t: HUNGRY, 15)
    assert sink.names() == [f"key{VK_Z:02X}"]
    assert fish.done and "不消失" in logs[-1]


def test_rod_without_tab_stops() -> None:
    """认得出鱼竿、Tab 标记一直认不出：不能一直干等，过一会儿停下说明原因。"""
    rod_only = replace(IDLE, tab=False)
    fish, sink, clock, logs = make(lambda t: rod_only)
    run(fish, clock, lambda t: rod_only, 20)
    assert fish.done and sink.names() == [] and "Tab 标记" in logs[-1]


def test_next_cast_soon_after_a_long_reel() -> None:
    """拉线拉了 15 秒（在处理函数里截图、没回到 on_frame）：拉完不算游戏切到后台，很快抛下一竿。"""
    holder: dict[str, Script] = {}
    fish, sink, clock, _ = make(lambda t: holder["s"](t), FishConfig(max_casts=2))
    holder["s"] = Script(sink, catch_after=15.0)
    run(fish, clock, holder["s"], 40)
    casts = [t for t, n in sink.events if n.startswith("cast")]
    up = [t for t, n in sink.events if n == "up"]
    assert len(casts) == 2 and up
    assert casts[1] - up[0] < 1.5


def test_hungry_without_auto_eat_stops() -> None:
    fish, sink, clock, logs = make(lambda t: HUNGRY, FishConfig(auto_eat=False))
    run(fish, clock, lambda t: HUNGRY, 2)
    assert fish.done and sink.names() == [] and "没有力气" in logs[-1]


def test_hungry_after_cast_does_not_count() -> None:
    def scene(t: float) -> FishView:
        casts = [x for x, n in sink.events if n.startswith("cast")]
        eats = [x for x, n in sink.events if n == f"key{VK_Z:02X}"]
        if casts and not eats and t > casts[0] + 0.1:
            return HUNGRY
        return IDLE

    fish, sink, clock, _ = make(scene, FishConfig(max_casts=5))
    run(fish, clock, scene, 3.5)
    assert sink.names()[:3] == ["cast0.35", f"key{VK_Z:02X}", "cast0.35"]
    assert fish.casts == 1


def test_new_catch_bubble_is_dismissed() -> None:

    def scene(t: float) -> FishView:
        casts = [x for x, n in sink.events if n.startswith("cast")]
        if not casts:
            return IDLE
        if t < casts[0] + 1.0:
            return CAST
        if not sink.holds:
            return BITE
        spaces = sum(1 for _, n in sink.events if n == f"key{VK_SPACE:02X}")
        if t - sink.holds[0][0] < 2.0:
            return REELING
        return BUBBLE if spaces < 2 else IDLE

    fish, sink, clock, logs = make(scene, FishConfig(max_casts=1))
    run(fish, clock, scene, 15)
    assert fish.catches == 1
    assert sink.names() == ["cast0.35", f"key{VK_SPACE:02X}", f"key{VK_SPACE:02X}"]
    assert any("钓到了" in line for line in logs)
    assert fish.done


def test_stop_during_reel_releases() -> None:
    holder: dict[str, Script] = {}
    flag = {"stop": False}
    fish, sink, clock, _ = make(lambda t: holder["s"](t), stop=lambda: flag["stop"])
    holder["s"] = Script(sink, catch_after=30.0)
    real_sleep = clock.sleep

    def sleep(seconds: float) -> None:
        real_sleep(seconds)
        if sink.holds and clock.t - sink.holds[0][0] > 2.0:
            flag["stop"] = True

    fish.sleep = sleep
    run(fish, clock, holder["s"], 8)
    assert flag["stop"] and not sink.held
    assert fish.catches == 0


def test_focus_lost_on_reel() -> None:
    holder: dict[str, Script] = {}
    fish, sink, clock, logs = make(lambda t: holder["s"](t))
    holder["s"] = Script(sink)
    real_down = sink.left_down
    sink.left_down = lambda: False  # type: ignore[method-assign]
    run(fish, clock, holder["s"], 3)
    # 按不下左键（游戏不在前台、鼠标不在游戏上）：不当成钓到，过一会儿再试
    assert fish.reel_failures >= 1 and fish.catches == 0 and not fish.done
    assert any("不在前台" in line for line in logs)
    sink.left_down = real_down  # type: ignore[method-assign]
    run(fish, clock, holder["s"], 10)  # 又能按了：接着拉上来
    assert fish.catches == 1


def test_resume_when_line_already_in_water() -> None:
    fish, sink, clock, logs = make(lambda t: CAST)
    run(fish, clock, lambda t: CAST, 0.2)
    assert fish.step == "waiting" and sink.names() == []
    assert "线已经在水里了" in logs[0]


def test_no_hud_stops() -> None:
    fish, sink, clock, logs = make(lambda t: MENU)
    run(fish, clock, lambda t: MENU, NO_HUD_TIMEOUT_S + 1)
    assert fish.done and "工具栏" in logs[-1] and sink.names() == []


def test_line_retracted_by_player_recasts() -> None:
    """抛出去以后 Tab 标记又回来了（线被收回去）：重新抛。"""

    def scene(t: float) -> FishView:
        casts = [x for x, n in sink.events if n.startswith("cast")]
        if casts and casts[-1] + 0.1 < t < casts[-1] + 1.0:
            return CAST
        return IDLE

    fish, sink, clock, logs = make(scene)
    run(fish, clock, scene, 4)
    assert sink.names()[:2] == ["cast0.35", "cast0.35"]
    assert any("线收回去了" in line for line in logs)


def test_game_in_background_pauses_timers() -> None:
    fish, sink, clock, _logs = make(lambda t: CAST, FishConfig(bite_timeout_s=8))
    run(fish, clock, lambda t: CAST, 1)
    clock.t += 60  # 游戏切到后台一分钟
    run(fish, clock, lambda t: CAST, 1)
    assert sink.names() == []  # 没当成等咬钩超时


def test_missing_assets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(fv, "ASSETS", tmp_path)
    logs: list[str] = []
    fish = AutoFish(FishConfig(), Sink(Clock()), capture=lambda: None, log=logs.append)
    assert fish.done and "缺少钓鱼用的图片" in logs[0]


def test_eat_counter_resets_after_a_full_wait() -> None:
    """吃了一次、抛出去等满都没咬钩（力气够用），之后又没力气：还能再吃，不算「吃了 2 次还没力气」。"""

    def scene(t: float) -> FishView:
        casts = [x for x, n in sink.events if n.startswith("cast")]
        clicks = [x for x, n in sink.events if n == "click"]
        eats = [x for x, n in sink.events if n == f"key{VK_Z:02X}"]
        if casts and t > casts[-1] + 0.1 and not (clicks and clicks[-1] > casts[-1]):
            return CAST
        if len(eats) < 3 and (not casts or (clicks and t > clicks[-1] + 0.3) or len(casts) == len(eats)):
            return HUNGRY if len(eats) <= len(clicks) else IDLE
        return IDLE

    fish, sink, clock, logs = make(scene, FishConfig(bite_timeout_s=8))
    run(fish, clock, scene, 40)
    assert fish.eats >= 2
    assert not any("还是没力气" in line for line in logs)
