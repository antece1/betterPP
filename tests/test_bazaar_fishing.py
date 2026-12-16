"""星空街市绕桥钓鱼：桥坐标换算、H 形路线、别人浮漂的颜色规则，用假定位器走路 / 转身，以及用假输入跑一遍能干净停下。"""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
import pytest

from betterpp import bazaar_fishing as bz
from betterpp import fish_models
from betterpp.bazaar_fishing import BazaarBridgeFishing, BazaarOptions, BazaarPose
from betterpp.fish_aim import AimResult, CastOutcome, FishShadow

# ------------------------------------------------------------ 桥坐标


def test_world_delta_to_camera() -> None:
    # 面朝北（0°）：往北 = 往前，往东 = 往右
    assert bz.world_delta_to_camera(0, 100, 0) == pytest.approx((0, 100))
    assert bz.world_delta_to_camera(100, 0, 0) == pytest.approx((100, 0))
    # 面朝南（180°）：往北 = 往后，往东 = 往左
    assert bz.world_delta_to_camera(0, 100, 180) == pytest.approx((0, -100), abs=1e-9)
    assert bz.world_delta_to_camera(100, 0, 180) == pytest.approx((-100, 0), abs=1e-9)
    # 面朝东（+90°）：往东 = 往前，往北 = 往左
    assert bz.world_delta_to_camera(100, 0, 90) == pytest.approx((0, 100), abs=1e-9)
    assert bz.world_delta_to_camera(0, 100, 90) == pytest.approx((-100, 0), abs=1e-9)


def test_wrap_angle() -> None:
    assert bz.wrap_angle_deg(190) == pytest.approx(-170)
    assert bz.wrap_angle_deg(-190) == pytest.approx(170)
    assert bz.wrap_angle_deg(360) == pytest.approx(0)


# ------------------------------------------------------------ H 形路线


def test_h_route_order() -> None:
    assert bz.spot_route(0, 0, 6) == ["南岸西角", "南岸东角", "北岸东角", "北岸西角", "南岸西角", "南岸东角"]
    assert bz.spot_route(0, 1, 3) == ["南岸东角", "北岸东角", "北岸西角"]
    assert bz.spot_route(1, 1, 2) == ["北岸西角", "南岸西角"]


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (-200.0, -250.0, (0, 0)),  # 南岸偏西 → 南岸西角
        (150.0, -250.0, (0, 1)),  # 南岸偏东 → 南岸东角
        (150.0, 250.0, (1, 0)),  # 北岸偏东 → 北岸东角
        (-150.0, 250.0, (1, 1)),  # 北岸偏西 → 北岸西角
    ],
)
def test_initial_spot(x: float, y: float, expected: tuple[int, int]) -> None:
    assert bz.initial_spot(BazaarPose(x, y, 0.0, 30, "k")) == expected


def test_spot_sides_face_away_from_bridge() -> None:
    # 每个岸先去的西 / 东角，桥在它的右 / 左边
    sides = [(s.label, s.side) for p in bz.BANK_PLANS for s in p.spots]
    assert sides == [("南岸西角", "left"), ("南岸东角", "right"), ("北岸东角", "left"), ("北岸西角", "right")]


def test_cast_ellipse_and_candidate_order() -> None:
    assert bz.bazaar_cast_ellipse_ratio(*bz.BAZAAR_CAST_ORIGIN) == pytest.approx(0.0)
    assert bz.bazaar_cast_ellipse_ratio(640.0 + bz.BAZAAR_CAST_RX, bz.BAZAAR_CAST_ORIGIN[1]) == pytest.approx(1.0)

    def f(cx: float, cy: float, gold: bool = False) -> FishShadow:
        return FishShadow(cx, cy, 300, 50.0, (0, 0, 1, 1), 100.0, gold)

    near, far, gold_far = f(640, 330), f(900, 250), f(950, 250, True)
    assert sorted([far, near, gold_far], key=bz.bazaar_candidate_order) == [gold_far, near, far]


# ------------------------------------------------------------ 浮漂颜色


def canal(dot_bgr: tuple[int, int, int] | None, *, xy: tuple[int, int] = (500, 300)) -> np.ndarray:
    """合成的水道画面：中间一条星空街市那种饱和蓝的水，上面一个半径 6 的小圆点。"""
    img = np.full((720, 1280, 3), (90, 110, 120), np.uint8)
    img[100:480, :] = (200, 120, 0)
    if dot_bgr is not None:
        cv2.circle(img, xy, 6, dot_bgr, -1)
    return img


def test_canal_segmentation() -> None:
    water = bz.segment_bazaar_canal(canal(None))
    assert water[300, 640] > 0
    assert water[600, 640] == 0


def test_coral_red_bobber_is_another_players_cast() -> None:
    img = canal((60, 80, 240))
    hit = bz.detect_bazaar_other_player_cast(img, active_side="left")
    assert hit is not None
    assert hit.kind == "bobber"
    assert (hit.cx, hit.cy) == pytest.approx((500, 300), abs=2)
    assert bz.detect_bazaar_bobber(img) == pytest.approx((500, 300), abs=2)


@pytest.mark.parametrize(
    "dot",
    [
        None,  # 没东西
        (40, 225, 230),  # 黄色名字（R≈G）
        (60, 230, 180),  # 金边鱼（G > R）
        (60, 70, 120),  # 暗红（不够亮）
    ],
)
def test_non_bobber_colours_are_ignored(dot: tuple[int, int, int] | None) -> None:
    img = canal(dot)
    assert bz.detect_bazaar_other_player_cast(img, active_side="left") is None
    assert bz.detect_bazaar_bobber(img) is None


def test_red_dot_on_land_is_ignored() -> None:
    img = canal((60, 80, 240), xy=(500, 600))
    assert bz.detect_bazaar_other_player_cast(img, active_side="left") is None


def test_same_other_cast() -> None:
    a = bz.BazaarOtherCastHit("bobber", 100.0, 100.0, 50.0)
    assert bz.same_other_cast(a, bz.BazaarOtherCastHit("bobber", 180.0, 150.0, 40.0))
    assert not bz.same_other_cast(a, bz.BazaarOtherCastHit("bobber", 300.0, 100.0, 40.0))


# ------------------------------------------------------------ 假输入 / 假定位


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class FakeIO:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.down: set[int] = set()
        self.moves: list[tuple[int, int]] = []
        self.frame = np.full((720, 1280, 3), 90, np.uint8)

    def grab(self) -> np.ndarray | None:
        return self.frame

    def press_key(self, vk: int) -> bool:
        self.events.append(f"press{vk:02X}")
        return True

    def hold_key(self, vk: int, seconds: float) -> bool:
        self.events.append(f"hold{vk:02X}")
        return True

    def key_down(self, vk: int) -> bool:
        self.events.append(f"down{vk:02X}")
        self.down.add(vk)
        return True

    def key_up(self, vk: int) -> None:
        self.events.append(f"up{vk:02X}")
        self.down.discard(vk)

    def move_relative(self, dx: int, dy: int) -> bool:
        self.events.append("move")
        self.moves.append((dx, dy))
        return True

    def left_down(self) -> bool:
        self.events.append("ldown")
        return True

    def left_up(self) -> None:
        self.events.append("lup")

    def click(self, x: int, y: int) -> bool:
        self.events.append("click")
        return True

    def release_all(self) -> None:
        self.events.append("release_all")
        self.down.clear()


class SimLocalizer:
    """假的拱桥定位：每次定位前按当前按着的 WASD 走一步（每次 12 单位），镜头横向 8.2 = 1°。"""

    ready = True
    keyframe_count = 1

    def __init__(self, io: FakeIO, x: float, y: float, yaw: float) -> None:
        self.io = io
        self.x, self.y, self.yaw = x, y, yaw
        self.seen_moves = 0
        self.calls = 0

    def estimate_pose(
        self, bgr: np.ndarray, *, hint_xy: tuple[float, float] | None = None, min_inliers: int = 10
    ) -> BazaarPose | None:
        del bgr, hint_xy, min_inliers
        self.calls += 1
        for dx, _ in self.io.moves[self.seen_moves :]:
            self.yaw = bz.wrap_angle_deg(self.yaw + dx / 8.2)
        self.seen_moves = len(self.io.moves)
        right = (68 in self.io.down) - (65 in self.io.down)  # D / A
        fwd = (87 in self.io.down) - (83 in self.io.down)  # W / S
        if right or fwd:
            norm = math.hypot(right, fwd)
            r, f = 12.0 * right / norm, 12.0 * fwd / norm
            c, s = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
            # world_delta_to_camera 的逆变换
            self.x += r * c + f * s
            self.y += -r * s + f * c
        return BazaarPose(self.x, self.y, self.yaw, 40, "sim")


def make(
    io: FakeIO, should_stop: Callable[[], bool], loc: SimLocalizer | None, opts: BazaarOptions | None = None
) -> tuple[BazaarBridgeFishing, list[str]]:
    clock = Clock()
    lines: list[str] = []
    bot = BazaarBridgeFishing(
        opts or BazaarOptions(), io, should_stop, lines.append, None, clock.sleep, clock, localizer=loc
    )  # type: ignore[arg-type]
    return bot, lines


def test_rotate_to_world_yaw_half_turn() -> None:
    io = FakeIO()
    loc = SimLocalizer(io, 0.0, -300.0, 0.0)
    bot, _ = make(io, lambda: False, loc)
    pose = bot.rotate_to_world_yaw(180.0, (0.0, -300.0))
    assert pose is not None
    assert abs(bz.wrap_angle_deg(pose.yaw_deg - 180.0)) <= 5.0
    assert not io.down  # 原地转，不按 WASD


@pytest.mark.parametrize(
    ("start", "target", "yaw"),
    [
        ((0.0, -300.0), (-255.0, -210.0), 0.0),  # 南岸桥头 → 南岸西角
        ((0.0, 300.0), (275.0, 235.0), 180.0),  # 北岸桥头 → 北岸东角（面朝南，左右反过来）
    ],
)
def test_move_to_world_xy_arrives(start: tuple[float, float], target: tuple[float, float], yaw: float) -> None:
    io = FakeIO()
    loc = SimLocalizer(io, start[0], start[1], yaw)
    bot, _ = make(io, lambda: False, loc)
    pose = bot.move_to_world_xy(target[0], target[1], yaw, start, tol_x=45.0, tol_y=40.0, max_seconds=8.0)
    assert pose is not None
    assert abs(pose.x - target[0]) <= 45.0
    assert abs(pose.y - target[1]) <= 40.0
    assert not io.down  # 到了松开所有键


def test_move_gives_up_when_pose_lost() -> None:
    io = FakeIO()

    class Lost(SimLocalizer):
        def estimate_pose(self, bgr: np.ndarray, **_: object) -> BazaarPose | None:  # type: ignore[override]
            return None

    bot, _ = make(io, lambda: False, Lost(io, 0, 0, 0))
    assert bot.move_to_world_xy(100.0, 100.0, 0.0, (0.0, 0.0)) is None
    assert not io.down


# ------------------------------------------------------------ 一个钓点上的钓鱼循环


def test_fish_current_spot_catches_until_spot_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    fish = FishShadow(600.0, 320.0, 400, 60.0, (580, 300, 40, 40), 110.0, True, "ai_gold")
    monkeypatch.setattr(bz, "detect_bazaar_canal_fish", lambda *a, **k: [fish])
    monkeypatch.setattr(
        bz, "aim_and_cast_reticle", lambda *a, **k: AimResult("hit_cast", None, (600, 320), target_is_gold=True)
    )
    monkeypatch.setattr(bz, "finish_cast_and_reel", lambda *a, **k: CastOutcome("caught"))
    io = FakeIO()
    bot, _ = make(io, lambda: False, SimLocalizer(io, 0, 0, 0))
    spot = bz.BANK_PLANS[0].spots[0]
    assert bot.fish_current_spot(spot) == "done"
    assert bot.catches == bz.MAX_CATCHES_PER_SPOT
    assert bot.casts == bz.MAX_CATCHES_PER_SPOT
    assert bot.summary() == "钓到 8 条（金边 8），抛了 8 竿"


def test_fish_current_spot_three_misses_moves_on(monkeypatch: pytest.MonkeyPatch) -> None:
    fish = FishShadow(600.0, 320.0, 400, 60.0, (580, 300, 40, 40), 110.0, False)
    monkeypatch.setattr(bz, "detect_bazaar_canal_fish", lambda *a, **k: [fish])
    monkeypatch.setattr(bz, "aim_and_cast_reticle", lambda *a, **k: AimResult("hit_cast", None))
    monkeypatch.setattr(bz, "finish_cast_and_reel", lambda *a, **k: CastOutcome("miss"))
    io = FakeIO()
    bot, _ = make(io, lambda: False, SimLocalizer(io, 0, 0, 0))
    assert bot.fish_current_spot(bz.BANK_PLANS[0].spots[0]) == "done"
    assert bot.catches == 0
    assert bot.casts == 3


def test_fish_current_spot_gives_up_on_fish_slide_cannot_reach(monkeypatch: pytest.MonkeyPatch) -> None:
    """鱼在斜前方太远（要挪过去才抛得到），但被桥挡着挪不动：不能一直挑中同一条鱼，要去下一个钓点。"""
    fish = FishShadow(400.0, 230.0, 400, 60.0, (380, 210, 40, 40), 322.0, False)
    assert bz.bazaar_depth_reachable(fish) and bz.bazaar_cast_ellipse_ratio(fish.cx, fish.cy) > 1.14
    monkeypatch.setattr(bz, "detect_bazaar_canal_fish", lambda *a, **k: [fish])
    monkeypatch.setattr(bz.BazaarBridgeFishing, "micro_slide_for_fish", lambda self, side, f: None)
    io = FakeIO()
    checks = {"n": 0}

    def should_stop() -> bool:
        checks["n"] += 1
        return checks["n"] > 2000  # 旧代码在这里会一直转：到 2000 次就让它停下，测试会失败而不是卡死

    bot, lines = make(io, should_stop, SimLocalizer(io, 0, 0, 0))
    assert bot.fish_current_spot(bz.BANK_PLANS[0].spots[0]) == "done"
    assert bot.casts == 0
    assert any("去下一个钓点" in line for line in lines)


def test_fish_current_spot_yields_to_other_player(monkeypatch: pytest.MonkeyPatch) -> None:
    fish = FishShadow(600.0, 320.0, 400, 60.0, (580, 300, 40, 40), 110.0, False)
    monkeypatch.setattr(bz, "detect_bazaar_canal_fish", lambda *a, **k: [fish])
    monkeypatch.setattr(
        bz, "aim_and_cast_reticle", lambda *a, **k: AimResult("cancelled", None, cancel_reason="other_player_cast")
    )
    io = FakeIO()
    bot, _ = make(io, lambda: False, SimLocalizer(io, 0, 0, 0))
    assert bot.fish_current_spot(bz.BANK_PLANS[0].spots[0]) == "avoided"
    assert bot.casts == 0


# ------------------------------------------------------------ 整个流程


def stop_after(n: int) -> tuple[list[int], Callable[[], bool]]:
    calls = [0]

    def should_stop() -> bool:
        calls[0] += 1
        return calls[0] > n

    return calls, should_stop


def test_stop_before_start_releases_everything() -> None:
    io = FakeIO()
    bot, _ = make(io, lambda: True, SimLocalizer(io, 0, -300, 0))
    bot.run()
    assert io.events[-1] == "release_all"
    assert bot.stop_reason == ""


def test_missing_models_stops_with_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fish_models, "models_ready", lambda need=("fish", "seg", "reticle"): "没装 onnxruntime")
    io = FakeIO()
    bot, _ = make(io, lambda: False, SimLocalizer(io, 0, -300, 0))
    bot.run()
    assert "onnxruntime" in bot.stop_reason
    assert io.events == ["lup", "release_all"]


@pytest.mark.parametrize("n", [50, 3000])
def test_patrol_loop_stops_cleanly(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    """拿着鱼竿、水道里没鱼：在四个钓点之间转圈，直到用户停下；停下时什么键都没按着。"""
    monkeypatch.setattr(bz, "detect_bazaar_canal_fish", lambda *a, **k: [])
    io = FakeIO()
    _, should_stop = stop_after(n)
    loc = SimLocalizer(io, -150.0, -320.0, 0.0)
    bot, lines = make(io, should_stop, loc)
    monkeypatch.setattr(bot.ctx, "ensure_rod_equipped", lambda max_attempts=3: True)
    bot.run()
    assert io.events[-1] == "release_all"
    assert not io.down
    assert bot.stop_reason == ""
    if n >= 3000:
        text = "\n".join(lines)
        assert "去南岸西角" in text
        assert "去南岸东角" in text
        assert "过桥去对岸" in text
        assert bot.crossings >= 1
