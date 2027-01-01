"""海边 / 街市钓鱼共用的瞄准部分：准星增益、每步挪多少、取消方向、拆分大步、鱼影挑选、截图等待、奔跑光晕。"""

from __future__ import annotations

import numpy as np
import pytest

from betterpp import fish_aim as fa
from betterpp.fish_aim import FishShadow


def fish(cx: float, cy: float, *, gold: bool = False) -> FishShadow:
    return FishShadow(
        cx=cx, cy=cy, area_px=400, peak_contrast=50.0, box=(0, 0, 10, 10), dist_to_player=100.0, is_gold=gold
    )


# ------------------------------------------------------------ 准星增益


def test_split_reticle_move() -> None:
    assert fa.split_reticle_move(0, 0) == []
    assert fa.split_reticle_move(100, 260) == [(100, 260)]
    parts = fa.split_reticle_move(101, -400)
    assert len(parts) == 2
    assert sum(p[0] for p in parts) == 101
    assert sum(p[1] for p in parts) == -400
    assert all(abs(p[1]) <= 300 for p in parts)


# ------------------------------------------------------------ 鱼影


def test_select_fish_shadows_policies() -> None:
    a, g, b = fish(1, 1), fish(2, 2, gold=True), fish(3, 3)
    assert fa.select_fish_shadows([a, g, b], "all") == [a, g, b]
    assert fa.select_fish_shadows([a, g, b], "gold_priority") == [g, a, b]
    assert fa.select_fish_shadows([a, g, b], "gold_only") == [g]
    assert fa.select_fish_shadows([a, g, b], "nonsense") == [a, g, b]
    assert fa.normalize_fish_target_quality(None) == "all"


def test_match_fish_shadow_nearest_within_radius() -> None:
    near, far, gold = fish(110, 100), fish(300, 100), fish(105, 100, gold=True)
    assert fa.match_fish_shadow([far, near], (100, 100), max_distance=50) is near
    assert fa.match_fish_shadow([far, near, gold], (100, 100), max_distance=50) is gold
    assert fa.match_fish_shadow([far, near, gold], (100, 100), max_distance=50, is_gold=False) is near
    assert fa.match_fish_shadow([far], (100, 100), max_distance=50) is None


def test_is_sprinting_blank_frames() -> None:
    assert fa.is_sprinting(None) is False
    assert fa.is_sprinting(np.zeros((720, 1280, 3), np.uint8)) is False
    assert fa.is_sprinting(np.zeros((10, 10, 3), np.uint8)) is False


# ------------------------------------------------------------ FishCtx


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class _IO:
    def __init__(self, frames: list[np.ndarray | None]) -> None:
        self.frames = frames
        self.moves: list[tuple[int, int]] = []
        self.keys: list[str] = []

    def grab(self) -> np.ndarray | None:
        return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]

    def press_key(self, vk: int) -> bool:
        self.keys.append(f"press{vk:02X}")
        return True

    def hold_key(self, vk: int, seconds: float) -> bool:
        return True

    def key_down(self, vk: int) -> bool:
        self.keys.append(f"down{vk:02X}")
        return True

    def key_up(self, vk: int) -> None:
        self.keys.append(f"up{vk:02X}")

    def move_relative(self, dx: int, dy: int) -> bool:
        self.moves.append((dx, dy))
        return True

    def left_down(self) -> bool:
        return True

    def left_up(self) -> None:
        pass

    def click(self, x: int, y: int) -> bool:
        return True

    def release_all(self) -> None:
        self.keys.append("release_all")


def _ctx(io: _IO, stop: list[bool] | None = None) -> tuple[fa.FishCtx, _Clock]:
    clock = _Clock()
    flag = stop if stop is not None else [False]
    return fa.FishCtx(io, lambda: flag[0], lambda _m: None, None, clock.sleep, clock), clock


def test_capture_waits_while_no_frame_and_scales_to_base() -> None:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    io = _IO([None, None, frame])
    ctx, clock = _ctx(io)
    base = ctx.capture()
    assert base.shape[:2] == (720, 1280)
    assert clock.t == pytest.approx(0.4)
    assert ctx.vscale == pytest.approx(1.0)


class _FocusIO(_IO):
    """左键按得下 / 按不下可以设，记下左键按下、松开。"""

    def __init__(self, frames: list[np.ndarray | None], left_ok: bool = True) -> None:
        super().__init__(frames)
        self.left_ok = left_ok

    def left_down(self) -> bool:
        if self.left_ok:
            self.keys.append("left_down")
        return self.left_ok

    def left_up(self) -> None:
        self.keys.append("left_up")


def test_capture_releases_held_input_while_game_in_background() -> None:
    """游戏切到后台（拿不到图）：先松开 W 和左键，别按死在别的程序里；回来以后 W 按回去，左键不按回去。"""
    frame = np.zeros((720, 1280, 3), np.uint8)
    io = _FocusIO([None, None, frame])
    ctx, _ = _ctx(io)
    ctx.key_down(0x57)
    assert ctx.left_down()
    io.keys.clear()
    ctx.capture()
    assert io.keys == ["up57", "left_up", "down57"]
    assert not ctx.left_held


def test_capture_with_frame_keeps_input() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    io = _FocusIO([frame])
    ctx, _ = _ctx(io)
    ctx.key_down(0x57)
    ctx.left_down()
    io.keys.clear()
    ctx.capture()
    assert io.keys == [] and ctx.left_held


def test_capture_raises_stopped_when_user_stops() -> None:
    stop = [True]
    ctx, _ = _ctx(_IO([None]), stop)
    with pytest.raises(fa.Stopped):
        ctx.capture()


def test_camera_rejects_too_large_moves() -> None:
    io = _IO([None])
    ctx, _ = _ctx(io)
    assert ctx.camera(9000, 0) is False
    assert ctx.camera(0, 301) is False
    assert ctx.camera(120, -300) is True
    assert io.moves == [(120, -300)]


def test_hold_keys_always_releases() -> None:
    io = _IO([None])
    stop = [False]
    ctx, clock = _ctx(io, stop)

    def stop_soon(s: float) -> None:
        clock.t += s
        if clock.t > 0.1:
            stop[0] = True

    ctx._sleep = stop_soon
    with pytest.raises(fa.Stopped):
        ctx.hold_keys(("forward", "left"), 1.0)
    assert io.keys == ["down57", "down41", "up41", "up57"]
    assert not ctx._held


def test_log_every_throttles() -> None:
    lines: list[str] = []
    clock = _Clock()
    ctx = fa.FishCtx(_IO([None]), lambda: False, lines.append, None, clock.sleep, clock)
    ctx.log_every("k", "a")
    ctx.log_every("k", "b")
    clock.t += 9
    ctx.log_every("k", "c")
    assert lines == ["a", "c"]
