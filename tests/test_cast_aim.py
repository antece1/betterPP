"""瞄准抛竿的闭环：用一个假游戏（按住左键后镜头挪一下、鼠标移动量按倍率变成落点位移）把整个流程跑一遍。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from betterpp import cast_aim as ca
from betterpp.fish_aim import CastReticle, FishCtx, FishShadow

HIT_RADIUS = 36  # 落点离鱼这么近虚线就变实线；瞄准逻辑走到 34 像素内还是虚线才会往外试探


def fish(x: float, y: float, gold: bool = False) -> FishShadow:
    return FishShadow(
        x, y, 400, 60.0, (int(x) - 20, int(y) - 20, 40, 40), 100.0, gold, "ai_gold" if gold else "ai_fish"
    )


class Game:
    """假游戏 + FishIO + 准星识别 + 找鱼，都看同一份状态。画面只拿来区分是不是新的一帧。"""

    def __init__(self, fish_xy: tuple[float, float], gain: float = 4.0, real: bool = True) -> None:
        self.t = 0.0
        self.fish_xy = fish_xy
        self.gain = gain
        self.real = real  # False：看着像鱼，其实是反光，准星永远是虚线
        self.reticle = [640.0, 300.0]
        self.reach = 420.0  # 最远抛竿距离
        self.land_y = 520.0  # 再往下就是陆地
        self.held = False
        self.left_ok = True
        self.background_at: float | None = None
        self.moves: list[tuple[int, int]] = []
        self.released_on: list[str] = []
        self.visible = True
        self.n = 0

    # FishIO
    def grab(self) -> np.ndarray | None:
        if self.background_at is not None and self.background_at <= self.t < self.background_at + 1.0:
            return None
        self.n += 1
        self.t += 0.03
        return np.full((720, 1280, 3), self.n % 200, np.uint8)

    def press_key(self, vk: int) -> bool:
        return True

    def hold_key(self, vk: int, seconds: float) -> bool:
        return True

    def key_down(self, vk: int) -> bool:
        return True

    def key_up(self, vk: int) -> None:
        pass

    def click(self, x: int, y: int) -> bool:
        return True

    def release_all(self) -> None:
        pass

    def left_down(self) -> bool:
        if self.left_ok and not self.held:
            self.held = True
            self.reticle = [640.0, 300.0]
        return self.left_ok

    def left_up(self) -> None:
        if self.held:
            self.released_on.append(self.state())
        self.held = False

    def move_relative(self, dx: int, dy: int) -> bool:
        self.moves.append((dx, dy))
        if self.held:
            x, y = self.reticle[0] + dx / self.gain, self.reticle[1] + dy / self.gain
            d = math.hypot(x - 640, y - 420)
            if d > self.reach:
                x, y = 640 + (x - 640) * self.reach / d, 420 + (y - 420) * self.reach / d
            self.reticle = [x, y]
        return True

    # 识别
    def state(self) -> str:
        x, y = self.reticle
        if y > self.land_y:
            return "red"
        near = math.hypot(x - self.fish_xy[0], y - self.fish_xy[1]) <= HIT_RADIUS
        return "hit" if near and self.real else "miss"

    def detect(self, img: np.ndarray, *, hint_xy: object = None, vertical_scale: float = 1.0) -> CastReticle | None:
        if not self.held or not self.visible:
            return None
        return CastReticle(self.state(), round(self.reticle[0]), round(self.reticle[1]), 0.9, 0.9, 2, 10)

    def scan(self, img: np.ndarray, exclude: object) -> list[FishShadow]:
        return [fish(*self.fish_xy)]


def run(game: Game, target: FishShadow | None = None, **kw: object) -> tuple[ca.AimResult, FishCtx]:
    def sleep(s: float) -> None:
        game.t += s

    ctx = FishCtx(game, lambda: False, lambda _m: None, None, sleep, lambda: game.t)
    ctx.is_idle_hud = lambda _b: True  # type: ignore[method-assign]
    ctx.is_rod_active = lambda _b: False  # type: ignore[method-assign]
    ctx.stamina_toast = lambda _b, ocr=False: False  # type: ignore[method-assign]
    options: dict[str, object] = {"ocean_side": "left", "exclude_in_detector": True, **kw}
    tracker = options.get("tracker")
    flick = bool(options.get("direct_first_move"))
    if flick and isinstance(tracker, ca.AimTracker):
        ctx.capture()
        tracker.begin_flick(ctx, "coastal")
    res = ca.aim_and_cast_reticle(
        ctx,
        game,  # type: ignore[arg-type]
        initial_target=target or fish(*game.fish_xy),
        fish_detector=game.scan,
        **options,  # type: ignore[arg-type]
    )
    if flick and isinstance(tracker, ca.AimTracker):
        tracker.finish_flick(ctx, res)
    return res, ctx


STEP = {"verify_fish_before_release": True, "predictive_lead": False}
FLICK = {**STEP, "direct_first_move": True}


@pytest.mark.parametrize("gain", [1.5, 3.2, 4.5, 6.0])
@pytest.mark.parametrize("target", [(420.0, 260.0), (860.0, 330.0), (600.0, 180.0)])
@pytest.mark.parametrize("mode", [{}, STEP, FLICK], ids=["bazaar", "recheck", "flick"])
def test_aim_locks_fish_at_any_mouse_gain(
    tmp_path: Path, gain: float, target: tuple[float, float], mode: dict[str, object]
) -> None:
    """不管鼠标倍率多少，都能挪到鱼上、在实线圈上松手。"""
    game = Game(target, gain)
    res, ctx = run(game, tracker=ca.AimTracker(tmp_path), **mode)
    assert res.status == "hit_cast", res.cancel_reason
    assert game.released_on == ["hit"]
    assert not ctx.left_held


def test_flick_reaches_far_fish_sooner_once_calibrated(tmp_path: Path) -> None:
    """甩狙学到倍率以后，第一下就到；新开一次巡逻也能从本地文件接着用。"""
    far = (300.0, 300.0)  # 远处的鱼逐步挪要好几下，甩狙才省得出时间
    tracker = ca.AimTracker(tmp_path)
    for _ in range(4):
        assert run(Game(far), tracker=tracker, **FLICK)[0].status == "hit_cast"
    assert tracker.reticle_gain == pytest.approx((4.0, 4.0), rel=0.2)
    assert list(tmp_path.glob("coastal-1280x720.json"))
    fresh = Game(far)
    assert run(fresh, tracker=ca.AimTracker(tmp_path), **FLICK)[0].status == "hit_cast"
    slow = Game(far)
    assert run(slow, tracker=ca.AimTracker(tmp_path), **STEP)[0].status == "hit_cast"
    assert fresh.t < slow.t


def test_camera_shift_reanchors_to_live_fish() -> None:
    """按住左键后镜头会挪：鱼影离原来的位置 300 多像素也要重新对上，不能往旧位置瞄。"""
    game = Game((700.0, 260.0))
    res, _ = run(game, target=fish(380.0, 300.0), **STEP)
    assert res.status == "hit_cast"


@pytest.mark.parametrize("mode", [{}, STEP, FLICK], ids=["bazaar", "recheck", "flick"])
def test_not_a_fish_is_cancelled_on_land(tmp_path: Path, mode: dict[str, object]) -> None:
    """一直是虚线（反光、浪影）：拖到陆地上变红圈再松手，不会真抛出去。"""
    game = Game((560.0, 260.0), real=False)
    res, _ = run(game, tracker=ca.AimTracker(tmp_path), **mode)
    assert res.status == "cancelled" and res.cancel_reason in ("on_target_miss", "timeout")
    assert game.released_on == ["red"]


@pytest.mark.parametrize("mode", [STEP, FLICK], ids=["recheck", "flick"])
def test_too_far_fish_is_cancelled_out_of_range(tmp_path: Path, mode: dict[str, object]) -> None:
    game = Game((120.0, 200.0))
    res, _ = run(game, tracker=ca.AimTracker(tmp_path), **mode)
    assert res.status == "cancelled" and res.cancel_reason == "out_of_range"
    assert game.released_on == ["red"]


def test_cancelled_flick_does_not_teach_gain(tmp_path: Path) -> None:
    tracker = ca.AimTracker(tmp_path)
    run(Game((560.0, 260.0), real=False), tracker=tracker, **FLICK)
    assert tracker.reticle_gain is None
    assert not list(tmp_path.iterdir())


def test_no_reticle_cancels() -> None:
    game = Game((560.0, 260.0))
    game.visible = False
    assert run(game, **STEP)[0].cancel_reason == "no_reticle"


def test_left_button_blocked_does_not_move_camera() -> None:
    """按不下左键（按着 Alt 之类）：不瞄准，也不去转镜头（没按着左键时转的是真的镜头）。"""
    game = Game((560.0, 260.0))
    game.left_ok = False
    res, _ = run(game, **STEP)
    assert res.status == "cancelled" and res.cancel_reason == "input_busy"
    assert game.moves == []


@pytest.mark.parametrize("mode", [{}, STEP, FLICK], ids=["bazaar", "recheck", "flick"])
def test_game_in_background_stops_moving(tmp_path: Path, mode: dict[str, object]) -> None:
    """瞄准时切到后台：左键松开了，之后一下鼠标都不能再挪。"""
    game = Game((420.0, 200.0), gain=6.0)
    game.background_at = 0.45
    sent: list[int] = []
    grab = game.grab

    def watch() -> np.ndarray | None:
        frame = grab()
        if frame is None:
            sent.append(len(game.moves))
        return frame

    game.grab = watch  # type: ignore[method-assign]
    res, _ = run(game, tracker=ca.AimTracker(tmp_path), **mode)
    assert res.status == "cancelled" and res.cancel_reason == "left_lost"
    assert sent and len(game.moves) == sent[-1]


def test_abort_check_cancels_without_casting() -> None:
    game = Game((420.0, 260.0))
    res, _ = run(game, abort_check=lambda _f, _r: "other_player_cast", cancel_direction="down")
    assert res.cancel_reason == "other_player_cast"
    assert game.released_on == ["red"]


def test_route_recast_waits_until_closer() -> None:
    far = FishShadow(400, 200, 400, 60.0, (0, 0, 1, 1), 480.0)
    near = FishShadow(430, 230, 400, 60.0, (0, 0, 1, 1), 440.0)
    retry = ca.RouteRecast(far, start_walk=1.0, started_at=10.0)
    assert retry.observe([near], 1.05) is None  # 还没走几步
    assert retry.observe([near], 1.30) is near
    assert not retry.expired(1.3, 11.0)
    assert retry.expired(2.7, 11.0) and retry.expired(1.3, 14.0)


def test_strategy_unknown_falls_back() -> None:
    assert ca.resolve_cast_strategy("flick_cast").direct_first_move
    assert ca.resolve_cast_strategy("whatever").key == ca.DEFAULT_CAST_STRATEGY


@pytest.mark.parametrize("text", ["", "[]", '{"version": 1, "x": 3, "y": 3}', '{"version": 2, "x": 99, "y": 3}'])
def test_broken_calibration_file_is_ignored(tmp_path: Path, text: str) -> None:
    (tmp_path / "coastal-1280x720.json").write_text(text, encoding="utf-8")
    assert ca.FlickCalibration(("coastal", 1280, 720), tmp_path).load() is None
