"""海岸巡逻顺带照看的事：弹窗、来电、饿了吃东西、渔获统计、领足迹、追踪友邻返海。画面都是画出来的假图。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from betterpp import coastal_fishing as cf
from betterpp import coastal_watch as cw
from betterpp import map_return
from betterpp.fish_aim import CastOutcome, FishCtx
from betterpp.maapetit import ui_overlays
from betterpp.maapetit.stamina.models import EatFailure, StaminaBlocked, StaminaReady


def plain() -> np.ndarray:
    return np.full((720, 1280, 3), (100, 90, 40), np.uint8)


def incoming_call() -> np.ndarray:
    frame = plain()
    frame[120:202, 884:1237] = (232, 240, 246)
    cv2.circle(frame, (1146, 160), 18, (60, 68, 232), -1)
    cv2.circle(frame, (1204, 160), 18, (60, 196, 120), -1)
    return frame


def friend_summary() -> np.ndarray:
    frame = np.full((720, 1280, 3), (120, 85, 18), np.uint8)
    frame[90:635, 180:1100] = (78, 52, 28)
    frame[210:580, 210:455] = (153, 117, 50)
    frame[205:595, 480:1045] = (210, 230, 232)
    frame[538:582, 690:910] = (46, 52, 58)
    frame[68:156, 1036:1088] = (118, 112, 38)
    cv2.circle(frame, (1062, 123), 17, (44, 48, 48), -1)
    cv2.line(frame, (1055, 116), (1069, 130), (225, 245, 248), 4)
    cv2.line(frame, (1055, 130), (1069, 116), (225, 245, 248), 4)
    return frame


class IO:
    """点一下就换下一张图。"""

    def __init__(self, *frames: np.ndarray) -> None:
        self.frames = list(frames)
        self.t = 1000.0
        self.clicks: list[tuple[int, int]] = []
        self.keys: list[int] = []
        self.down: set[int] = set()

    def clock(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.001, seconds)

    def grab(self) -> np.ndarray:
        return self.frames[0]

    def _next(self) -> None:
        if len(self.frames) > 1:
            self.frames.pop(0)

    def click(self, x: int, y: int) -> bool:
        self.clicks.append((x, y))
        self._next()
        return True

    def press_key(self, vk: int) -> bool:
        self.keys.append(vk)
        self._next()
        return True

    def key_down(self, vk: int) -> bool:
        self.down.add(vk)
        return True

    def key_up(self, vk: int) -> None:
        self.down.discard(vk)

    def move_relative(self, dx: int, dy: int) -> bool:
        return True

    def left_up(self) -> None: ...

    def release_all(self) -> None:
        self.down.clear()


class Reader:
    """弹窗还开着（后面还有下一张图）时才读得到字。"""

    def __init__(self, io: IO, *lines: str) -> None:
        self.io = io
        self.texts = lines

    def lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        if len(self.io.frames) == 1:
            return []
        return [(text, (5, 5 + 20 * i, 40, 16)) for i, text in enumerate(self.texts)]


def watch(io: IO, tmp_path: Path, *texts: str, **options: object) -> tuple[cw.CoastalWatch, list[str]]:
    logs: list[str] = []
    ctx = FishCtx(io, lambda: False, logs.append, None, io.sleep, io.clock)  # type: ignore[arg-type]
    return cw.CoastalWatch(ctx, Reader(io, *texts), stats_root=tmp_path, **options), logs  # type: ignore[arg-type]


# ------------------------------------------------------------ 来电、弹窗


def test_hangs_up_an_incoming_call(tmp_path: Path) -> None:
    io = IO(incoming_call(), plain())
    w, _ = watch(io, tmp_path)
    point = w.incoming_call(w.ctx.capture())
    assert point is not None
    w.hang_up(point)
    assert io.clicks == [(1146, 160)]
    assert not io.down  # Alt 松开了
    io.t += 2
    assert w.incoming_call(w.ctx.capture()) is None


def test_incoming_call_is_checked_every_second_and_a_half(tmp_path: Path) -> None:
    w, _ = watch(IO(incoming_call()), tmp_path)
    assert w.incoming_call(incoming_call()) is not None
    assert w.incoming_call(incoming_call()) is None


def test_closes_the_friend_summary(tmp_path: Path) -> None:
    io = IO(friend_summary(), plain())
    w, _ = watch(io, tmp_path, "好友互动总结")
    frame = w.ctx.capture()
    assert w.popup_cue(frame)
    cleared, _ = w.dismiss_popup(frame)
    assert cleared
    x, y = io.clicks[0]
    assert abs(x - 1062) <= 3 and abs(y - 123) <= 3


def test_a_popup_that_would_not_close_is_left_alone_for_a_while(tmp_path: Path) -> None:
    io = IO(friend_summary())
    w, _ = watch(io, tmp_path)
    w.popup_missed()
    assert not w.popup_cue(friend_summary())
    io.t += 6
    assert w.popup_cue(friend_summary())


def test_popup_during_reeling_lets_go_of_the_mouse_first(tmp_path: Path) -> None:
    io = IO(friend_summary(), plain())
    w, _ = watch(io, tmp_path, "好友互动总结")
    ups: list[int] = []
    w.reel_started()
    assert not w.reel_frame(io.grab(), lambda: ups.append(1))  # 刚开始收线先不管
    io.t += 1
    assert w.reel_frame(io.grab(), lambda: ups.append(1))
    assert ups == [1]


# ------------------------------------------------------------ 渔获


def test_harvest_is_counted_and_saved(tmp_path: Path) -> None:
    w, _ = watch(IO(plain()), tmp_path)
    w.note_cast(CastOutcome("caught", name="鲈鱼", rarity="purple", is_radiant=True, is_new=True), casts=1, catches=1)
    w.note_cast(CastOutcome("caught", name="鲈鱼"), casts=2, catches=2)
    w.note_cast(CastOutcome("escaped"), casts=3, catches=2, escaped=1)
    w.finish_stats(stopped=False, reason="", casts=3, catches=2, escaped=1)
    assert w.harvest == {"鲈鱼": 2}
    assert "鲈鱼" in w.summary(2) and "焕彩 1 条" in w.summary(2)
    saved = [p for p in tmp_path.rglob("*.json") if "鲈鱼" in p.read_text("utf8", "ignore")]
    assert saved


def test_harvest_can_be_turned_off(tmp_path: Path) -> None:
    w, _ = watch(IO(plain()), tmp_path, record_harvest=False)
    w.note_cast(CastOutcome("caught"), casts=1, catches=1)
    w.finish_stats(stopped=True, reason="", casts=1, catches=1)
    assert w.summary(1) == ""
    assert not list(tmp_path.rglob("*.json"))


# ------------------------------------------------------------ 领足迹


def test_footprints_are_off_by_default(tmp_path: Path) -> None:
    w, _ = watch(IO(plain()), tmp_path)
    assert not w.footprints_due()
    assert not w.claim_footprints(lambda: None)


def test_footprints_without_a_gift_badge_are_left_alone(tmp_path: Path) -> None:
    io = IO(plain())
    w, _ = watch(io, tmp_path, footprints=True)
    assert not w.claim_footprints(lambda: None)
    assert not io.clicks and not io.keys
    assert not w.footprints_due()  # 没填时间 = 不按点领


# ------------------------------------------------------------ 巡逻主循环


def patrol(monkeypatch: pytest.MonkeyPatch, io: IO, **options: object) -> tuple[cf.CoastalFishing, list[str]]:
    sea = np.zeros((720, 1280), np.uint8)
    sea[:, :500] = 255
    monkeypatch.setattr(cf, "segment_coastal_scene", lambda _f, **_k: (sea, np.zeros_like(sea)))
    monkeypatch.setattr(cf, "detect_fish_shadows", lambda *_a, **_k: [])
    monkeypatch.setattr(cf.fish_models, "models_ready", lambda *_a: "")
    monkeypatch.setattr(cf.ReticleVision, "ready", property(lambda _s: True))
    logs: list[str] = []
    end = io.t + 20
    opts = cf.CoastalOptions(**options)  # type: ignore[arg-type]
    bot = cf.CoastalFishing(
        opts,
        io,
        lambda: io.t > end,
        logs.append,
        None,
        io.sleep,
        io.clock,
        reader=Reader(io),  # type: ignore[arg-type]
    )
    ctx = bot.ctx
    ctx.ensure_rod_equipped = lambda *_a, **_k: True  # type: ignore[method-assign]
    ctx.is_idle_hud = lambda _b: True  # type: ignore[method-assign]
    ctx.catch_bubble = lambda _b: False  # type: ignore[method-assign]
    ctx.stamina_toast = lambda *_a, **_k: False  # type: ignore[method-assign]
    return bot, logs


def test_patrol_hangs_up_and_walks_on(monkeypatch: pytest.MonkeyPatch) -> None:
    io = IO(incoming_call(), plain())
    bot, logs = patrol(monkeypatch, io)
    bot.run()
    assert io.clicks[0] == (1146, 160)
    assert any("来电" in line for line in logs)
    assert bot.stop_reason == ""


def test_patrol_eats_when_the_hunger_bar_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    bot, _ = patrol(monkeypatch, IO(plain()))
    left = [1]

    def ensure(frame: np.ndarray, _release: object) -> object:
        if left:
            left.pop()
            return StaminaReady(frame, eats_added=1)
        return SimpleNamespace(eats_added=0, released=False)

    monkeypatch.setattr(bot.watch, "ensure_stamina", ensure)
    bot.run()
    assert bot.eats == 1
    assert bot.stop_reason == ""


def test_patrol_stops_when_there_is_nothing_to_eat(monkeypatch: pytest.MonkeyPatch) -> None:
    bot, _ = patrol(monkeypatch, IO(plain()))
    monkeypatch.setattr(
        bot.watch, "ensure_stamina", lambda frame, _r: StaminaBlocked(frame, "背包里没有食物", EatFailure.BAG)
    )
    bot.run()
    assert "背包里没有食物" in bot.stop_reason


def test_patrol_stops_behind_an_unknown_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    bot, _ = patrol(monkeypatch, IO(plain()))
    bot.ctx.is_idle_hud = lambda _b: False  # type: ignore[method-assign]
    bot.ctx.is_cast_line_active = lambda _b: False  # type: ignore[method-assign]
    monkeypatch.setattr(ui_overlays, "recover_unknown_fishing_overlay", lambda *_a, **_k: False)
    bot.run()
    assert "挡" in bot.stop_reason


# ------------------------------------------------------------ 追踪友邻返海


@pytest.mark.parametrize("arrives", [True, False])
def test_tracks_a_friend_back_to_the_coast(monkeypatch: pytest.MonkeyPatch, arrives: bool) -> None:
    """地图上找不到自己：开了才去追踪友邻；不管走没走到，追踪都要取消。"""
    bot, _ = patrol(monkeypatch, IO(plain()), track_friend=True, track_friend_name="莫白")
    calls: list[tuple[str, str]] = []
    nowhere = {
        "map_open": True, "player_name": None, "reason": "miss", "xy": None,
        "frame": None, "found": False, "swipes": [], "mode": None,
    }  # fmt: skip
    nav = map_return.beacon_nav
    monkeypatch.setattr(map_return, "locate_player_on_map_4way", lambda *_a, **_k: nowhere)
    monkeypatch.setattr(nav, "start_map_tracking", lambda _r, name, **_k: calls.append(("start", name)) or True)
    monkeypatch.setattr(nav, "cancel_map_tracking", lambda _r, target_name: calls.append(("cancel", target_name)))
    monkeypatch.setattr(nav.BeaconNavigator, "navigate_to", lambda *_a, **_k: arrives)
    assert bot._return_via_map() == ("left" if arrives else None)
    assert calls == [("start", "莫白"), ("cancel", "莫白")]


def test_friend_tracking_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    bot, _ = patrol(monkeypatch, IO(plain()))
    seen: list[object] = []
    monkeypatch.setattr(cf, "return_to_coast_via_map", lambda *_a, **k: seen.append(k["nav"]) or (None, False, None))
    assert bot._return_via_map() is None
    assert seen == [None]


def test_navigator_walks_to_the_beacon_and_lets_go(tmp_path: Path) -> None:
    """信标在正前方：按着 W 走；看到海岸就停，键都松开。"""
    frame = plain()
    beacon = map_return.beacon_nav._load_bgr("nav/beacon_bullseye.png")
    assert beacon is not None
    h, w = beacon.shape[:2]
    frame[300 : 300 + h, 640 - w // 2 : 640 - w // 2 + w] = beacon
    io = IO(frame)
    wat, _ = watch(io, tmp_path)
    held: list[bool] = []

    def coast(_f: np.ndarray) -> bool:
        held.append(0x57 in io.down)
        return len(held) >= 3

    assert map_return.beacon_nav.BeaconNavigator(wat.runtime).navigate_to("艾莎莎尼", arrival_check_fn=coast)
    assert any(held)
    assert not io.down


# ------------------------------------------------------------ 抛竿 → 等咬钩 → 收线


def test_a_cast_reports_popups_and_the_fish_it_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """等咬钩时关弹窗、收线时每帧都看、钓上来认鱼名；收线中关了弹窗要重新截图接着收。"""
    from betterpp import auto_fish, fish_aim

    io = IO(plain())
    io.left_down = lambda: True  # type: ignore[attr-defined]
    ctx = FishCtx(io, lambda: False, lambda _m: None, None, io.sleep, io.clock)  # type: ignore[arg-type]
    start = io.t
    monkeypatch.setattr(ctx.fish, "is_tool_visible", lambda _f: False)
    monkeypatch.setattr(ctx.fish, "detect_bite", lambda _f: (1, 1, 1.0) if io.t > start + 4 else None)
    for name in ("catch_bubble", "is_idle_hud", "stamina_toast"):
        monkeypatch.setattr(ctx, name, lambda *_a, **_k: False)
    monkeypatch.setattr(ctx, "is_cast_line_active", lambda _f: True)
    seen: list[str] = []

    def reel(self: auto_fish.AutoFish) -> auto_fish.ReelResult:
        for _ in range(3):
            assert self.capture() is not None
        return auto_fish.ReelResult("caught", 0)

    monkeypatch.setattr(auto_fish.AutoFish, "reel", reel)
    watcher = SimpleNamespace(
        bite_wait_popup=lambda _f: bool(seen.append("bite")),
        dismiss_popup=lambda f: (False, f),
        reel_started=lambda: seen.append("start"),
        reel_frame=lambda _f, left_up: seen.append("reel") or left_up() or True,
        settle=lambda *, bubble: seen.append(f"settle {bubble}") or CastOutcome("caught", name="鲈鱼"),
    )
    res = fish_aim.finish_cast_and_reel(
        ctx,
        bite_timeout=10,
        reel_timeout=10,
        cast_idx=1,
        red_roi=(0, 0, 1280, 720),
        watch=watcher,  # type: ignore[arg-type]
    )
    assert res.name == "鲈鱼"
    assert seen[0] == "bite" and seen[-5:] == ["start", "reel", "reel", "reel", "settle False"]
