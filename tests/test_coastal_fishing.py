"""海边巡逻钓鱼：沿岸转向（合成的海面掩码）、转向 / 跑步规则，以及用假输入跑一遍能干净停下。"""

from __future__ import annotations

import numpy as np
import pytest

from betterpp import coastal_fishing as cf
from betterpp import fish_models
from betterpp.coastal_fishing import CoastalFishing, CoastalOptions, Contour2DPlan
from betterpp.fish_aim import VK_LSHIFT, FishCtx


def sea_left_mask() -> np.ndarray:
    m = np.zeros((720, 1280), np.uint8)
    m[:, :480] = 255
    return m


def slanted_sea_left_mask() -> np.ndarray:
    """海在左边，岸线越往上越往右偏（往前走要往右拐一点才能贴着岸）。"""
    m = np.zeros((720, 1280), np.uint8)
    for y in range(720):
        m[y, : int(300 + (720 - y) * 0.4)] = 255
    return m


# ------------------------------------------------------------ 海在哪边 / 沿岸转向


def test_detect_ocean_side() -> None:
    m = sea_left_mask()
    assert cf.detect_ocean_side(m) == "left"
    assert cf.detect_ocean_side(m[:, ::-1].copy()) == "right"
    assert cf.detect_ocean_side(np.zeros((720, 1280), np.uint8)) is None


@pytest.mark.parametrize("make", [sea_left_mask, slanted_sea_left_mask])
def test_contour_plan_mirrors_between_sides(make: object) -> None:
    left = make()  # type: ignore[operator]
    right = left[:, ::-1].copy()
    p_left = cf.plan_coastal_contour_2d(left, "left")
    p_right = cf.plan_coastal_contour_2d(right, "right")
    assert p_left is not None
    assert p_right is not None
    # 海在左 / 海在右是镜像：转向方向相反、大小差不多
    assert p_left.bearing_deg * p_right.bearing_deg < 0
    assert abs(p_left.bearing_deg + p_right.bearing_deg) < 5.0
    # 目标点都在海那一侧（比角色更靠海）
    assert p_left.target_xy[0] < 640 < p_right.target_xy[0]


def test_straight_coast_steers_toward_sea() -> None:
    # 岸在左边 480，角色在 640：离海 160 > 55，要往海那边（左）收
    p_left = cf.plan_coastal_contour_2d(sea_left_mask(), "left")
    assert p_left is not None
    assert p_left.bearing_deg < 0
    st_left = cf.analyze_coastline(sea_left_mask(), "left")
    st_right = cf.analyze_coastline(sea_left_mask()[:, ::-1].copy(), "right")
    assert st_left.steer_err_x is not None
    assert st_right.steer_err_x is not None
    assert st_left.steer_err_x < 0 < st_right.steer_err_x


def test_contour_plan_without_mask() -> None:
    assert cf.plan_coastal_contour_2d(None, "left") is None


# ------------------------------------------------------------ 转向规则


def test_contour_steer_step_limits() -> None:
    # 大于 55° 原地转，最多 ±260
    assert cf.contour_2d_steer_step("left", -80.0, 0.0) == (True, True, -260)
    assert cf.contour_2d_steer_step("right", 80.0, 0.0) == (True, True, 260)
    assert cf.contour_2d_steer_step("left", 80.0, 0.0) == (True, False, 260)
    # 5.5° 以内不转
    assert cf.contour_2d_steer_step("left", 5.0, 0.0) == (False, False, 0)
    # 一直同向弯：增益 3.6，最多 195
    assert cf.contour_2d_steer_step("left", 50.0, 40.0) == (False, False, 180)
    assert cf.contour_2d_steer_step("left", 54.0, 40.0) == (False, False, 194)
    # 左右来回摆：增益 2.0
    assert cf.contour_2d_steer_step("left", 20.0, -10.0) == (False, False, 40)
    # 普通：增益 2.6，最多 155
    assert cf.contour_2d_steer_step("left", 10.0, 0.0) == (False, False, 26)
    # 算出来不到 12 就不转
    assert cf.contour_2d_steer_step("left", 5.6, -10.0) == (False, False, 0)
    assert cf.contour_2d_steer_step("left", 6.0, -10.0) == (False, False, 12)


def _plan(dist: float, bearing: float, preview: float) -> Contour2DPlan:
    return Contour2DPlan(
        ocean_side="left",
        bearing_deg=bearing,
        preview_bearing_deg=preview,
        dist_to_lane_px=dist,
        player_ocean_dist_px=100.0,
        target_xy=(600.0, 250.0),
        nearest_xy=(600.0, 420.0),
        preview_xy=(600.0, 140.0),
        arc_ahead_px=165.0,
    )


def test_sprint_hysteresis() -> None:
    plan = _plan(130.0, 15.0, 20.0)
    # 还没在跑：距离 130 > 110、夹角 15 > 12 → 不跑
    assert not cf.should_contour_2d_sprint(walking=True, plan=plan, ocean_ratio=0.16, currently_sprinting=False)
    # 已经在跑：门槛放宽（150 / 18 / 25 / 0.14）→ 继续跑
    assert cf.should_contour_2d_sprint(walking=True, plan=plan, ocean_ratio=0.16, currently_sprinting=True)
    good = _plan(60.0, 5.0, 5.0)
    assert cf.should_contour_2d_sprint(walking=True, plan=good, ocean_ratio=0.3)
    # 直线巡逻还不够 5 帧
    assert not cf.should_contour_2d_sprint(walking=True, plan=good, ocean_ratio=0.3, straight_patrol_ticks=4)
    # 看到鱼 / 不在走 / 没规划 / 脚前有深水 → 不跑
    assert not cf.should_contour_2d_sprint(walking=True, plan=good, ocean_ratio=0.3, has_fish_candidate=True)
    assert not cf.should_contour_2d_sprint(walking=False, plan=good, ocean_ratio=0.3)
    assert not cf.should_contour_2d_sprint(walking=True, plan=None, ocean_ratio=0.3)
    assert not cf.should_contour_2d_sprint(walking=True, plan=good, ocean_ratio=0.3, ahead_corridor_ratio=0.2)


def test_small_rules() -> None:
    assert cf.cancel_fish_cooldown_s("no_reticle") == 0.35
    assert cf.cancel_fish_cooldown_s("on_target_miss") == 1.5
    assert cf.cancel_fish_cooldown_s(None) == 2.4
    assert cf.next_quick_stall_streak(10.0, 2.0, 1) == 2
    assert cf.next_quick_stall_streak(10.0, 2.0, 3) == 3
    assert cf.next_quick_stall_streak(20.0, 2.0, 2) == 0
    assert cf.rewind_scan_steps(3, 10) == 7
    assert cf.rewind_scan_steps(0, 10) == 9


def test_patrol_sprint_debounce() -> None:
    io = FakeIO()
    clock = Clock()
    ctx = FishCtx(io, lambda: False, lambda _m: None, None, clock.sleep, clock)
    sprint = cf.PatrolSprint(ctx)
    blank = np.zeros((720, 1280, 3), np.uint8)  # 没有金色光晕 = 没在跑
    assert sprint.sync(blank, 10.0, want=True)
    assert io.events.count(f"down{VK_LSHIFT:02X}") == 1
    assert not sprint.sync(blank, 20.0, want=True)  # 同一帧不再按
    assert not sprint.sync(blank.copy(), 11.0, want=True)  # 1.8 秒内不再开跑
    assert not sprint.sync(blank.copy(), 30.0, want=False)  # 已经是没在跑
    assert io.events.count(f"down{VK_LSHIFT:02X}") == 1


# ------------------------------------------------------------ 假输入跑一遍


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class FakeIO:
    """记下每次操作；截图一直给一张灰图。"""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.down: set[int] = set()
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


def stop_after(n: int) -> tuple[list[int], object]:
    calls = [0]

    def should_stop() -> bool:
        calls[0] += 1
        return calls[0] > n

    return calls, should_stop


def make(io: FakeIO, should_stop: object, lines: list[str]) -> CoastalFishing:
    clock = Clock()
    return CoastalFishing(CoastalOptions(), io, should_stop, lines.append, None, clock.sleep, clock)  # type: ignore[arg-type]


def test_stop_before_start_releases_everything() -> None:
    io = FakeIO()
    lines: list[str] = []
    bot = make(io, lambda: True, lines)
    bot.run()
    assert io.events[-1] == "release_all"
    assert bot.stop_reason == ""


@pytest.mark.parametrize("n", [5, 40, 200])
def test_user_stop_mid_run_is_clean(n: int) -> None:
    io = FakeIO()
    lines: list[str] = []
    _, should_stop = stop_after(n)
    bot = make(io, should_stop, lines)
    bot.run()
    assert io.events[-1] == "release_all"
    assert not io.down
    # 停下来要么是用户停的（原因为空），要么是开局就发现没法钓（灰图上没有鱼竿）
    assert bot.stop_reason == "" or "鱼竿" in bot.stop_reason or "海" in bot.stop_reason
    assert bot.summary().startswith("钓到 0 条，抛了 0 竿")


def test_missing_models_falls_back_to_colours(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fish_models, "models_ready", lambda need=("fish", "seg", "reticle"): "没装 onnxruntime")
    io = FakeIO()
    lines: list[str] = []
    bot = make(io, lambda: False, lines)
    bot.run()
    assert any("onnxruntime" in line and "颜色" in line for line in lines)
    assert "onnxruntime" not in bot.stop_reason
    assert not io.down


def test_patrol_walks_along_coast_and_stops_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """拿着鱼竿、海一直在画面左边、没有鱼：按 W 沿岸走，卡住就掉头；用户停下时什么键都没按着。"""
    sea = sea_left_mask()
    monkeypatch.setattr(cf, "segment_coastal_scene", lambda bgr, **_k: (sea, np.zeros_like(sea)))
    monkeypatch.setattr(cf, "detect_fish_shadows", lambda *a, **k: [])
    io = FakeIO()
    lines: list[str] = []
    _, should_stop = stop_after(1500)
    bot = make(io, should_stop, lines)
    monkeypatch.setattr(bot.ctx, "ensure_rod_equipped", lambda max_attempts=3: True)
    monkeypatch.setattr(bot.ctx, "is_idle_hud", lambda base: True)
    bot.run()
    assert "海在画面左侧" in "\n".join(lines)
    assert "down57" in io.events  # 按过 W
    assert io.events[-1] == "release_all"
    assert not io.down
    assert bot.stop_reason == ""
