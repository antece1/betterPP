# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）
# agent/action/inland_lake_fishing.py。改动：接到 BetterPP 的 FishCtx / FishIO 上，主循环重写成一个类；
# 去掉统计、上传样本、断线重连、领足迹、弹窗自动关闭；白线和水面只用分割模型，不再按颜色和游戏时间找白线。
"""鱼塘巡逻钓鱼：沿鱼塘边的白线（耕种土路 + 印花「绿茵场」）走，看到鱼影就停下来钓，钓完回到线上接着走。

- 按住 W 连续走、边走边转镜头，急弯先走到拐点再原地转，直道自动跑；白线到头掉头往回走（也可以选到头就停）；
- 看到鱼影先往水边靠到走不动，再瞄准抛竿；附近还有鱼就接着钓，最多连钓 5 条；
- 抛不到的鱼记下来，沿白线走近了再补抛一次。
"""

from __future__ import annotations

import logging
import math
import statistics
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from betterpp import fish_models
from betterpp.cast_aim import (
    DEFAULT_CAST_STRATEGY,
    AimTracker,
    RouteRecast,
    aim_and_cast_reticle,
    resolve_cast_strategy,
)
from betterpp.coastal_fishing import COAST_RED_LINE_ROI, PatrolSprint
from betterpp.fish_aim import (
    BAG_FULL_TEXTS,
    CENTER_TOAST_ROI,
    VK_SPACE,
    VK_W,
    AimResult,
    FindText,
    FishCtx,
    FishIO,
    FishShadow,
    PatrolLimits,
    ReticleVision,
    Stopped,
    finish_cast_and_reel,
    is_sprinting,
    match_fish_shadow,
    normalize_fish_target_quality,
    reacquire_nearby_fish,
)
from betterpp.pond_vision import (
    INLAND_AI_ESCAPE_CONF_FISH,
    INLAND_LOWER_READY_MIN_Y,
    INLAND_READY_MAX_DIST_PX,
    SKIP_ZONE_OUT_OF_RANGE_TTL_S,
    SKIP_ZONE_TTL_S,
    LinePlan,
    PondScene,
    SkipZone,
    detect_inland_bobber,
    detect_inland_bobber_ripple,
    detect_inland_fish_shadows,
    filter_castable_inland_fishes,
    infer_cancel_hint,
    inland_cancel_cooldown_s,
    is_fish_separated_by_land_barrier,
    is_ready_to_cast_inland,
    plan_white_line,
    segment_pond,
    shift_skip_zones,
    should_white_line_sprint,
    white_line_corner_ahead_px,
    white_line_corner_leg_slope,
    white_line_pivot_dx,
    white_line_steer_step,
)

PATROL_TICK_S: float = 0.12

FISH_CONFIRM_SETTLE_S: float = 0.12


FISH_CONFIRM_MATCH_PX: float = 95.0

RIPPLE_CHECK_AFTER_S: float = 1.0  # Start observing the float, not yet protecting the cast.

RIPPLE_SPLASH_END_S: float = 1.35  # Only the first burst can be the landing splash.

ESCAPE_CHECK_AFTER_S: float = 2.6

ESCAPE_EMPTY_CHECK_AFTER_S: float = 11.5

ESCAPE_STALE_CHECK_AFTER_S: float = 7.5

ESCAPE_CHECK_INTERVAL_S: float = 0.35

ESCAPE_CHECK_RADIUS_PX: float = 105.0

ESCAPE_STALE_RADIUS_PX: float = 75.0

ESCAPE_APPROACHING_MAX_RADIUS_PX: float = 165.0

ESCAPE_APPROACHING_MIN_STEP_PX: float = 12.0

ESCAPE_MISS_STREAK: int = 3

ESCAPE_EMPTY_MISS_STREAK: int = 5

ESCAPE_MIN_WATER_PX_FOR_EMPTY: int = 10000

ESCAPE_WEAK_RECHECK_CONF_FISH: float = 0.16

RECAST_SEARCH_RADIUS_PX: float = 300.0

MAX_CHAINED_SCHOOL_CATCHES: int = 5

MAX_MISSING_LINE_TICKS: int = 12

MAX_TURNAROUND_STREAK: int = 2

DEAD_END_CONFIRM_TICKS: int = 3

# Near a bend or the end of the line, walk in pulses and let go of `W` before the next capture: holding it
# through 0.1-0.3 s of capture + segmentation + fish detection carried the character ~1 tile past corners
# (onto the pond side, or round the wrong way at the next corner, issue #619).
CAREFUL_PREVIEW_DEG: float = 26.0

CAREFUL_BEARING_DEG: float = 20.0

CAREFUL_REACH_PX: float = 200.0

CAREFUL_PULSE_S: float = 0.22

# Once turning in place, keep turning until the line is this close to straight ahead. Walking off at ~18 deg
# left the last fifth of a 90 deg corner to the walking steer, which turns only a few degrees a step: the
# character set off diagonally and drifted about one path width to the outside of the bend (issue #619).
PIVOT_EXIT_DEG: float = 6.0

PIVOT_SETTLE_S: float = 0.10

# The walking steer's gains are camera `dx` per degree of bearing, so on a less sensitive camera it turns less per
# step: at ~20 px/deg it corrected 1-2 deg a step, and after a corner the character crossed the line and walked on
# ~70 px past it on the outside of the bend for 2-3 s (issue #619). Turning in place measures the camera (the
# character stands still, so the bearing changes only with the camera), and the walking gains are scaled to
# correct as much per step as on the most sensitive camera expected.
STEER_REF_PX_PER_DEG: float = 8.0

STEER_MAX_SCALE: float = 3.0

CAM_CALIBRATION_MIN_SAMPLES: int = 3

CAM_CALIBRATION_MIN_DX: int = 40

CAM_CALIBRATION_MIN_TURN_DEG: float = 2.0

CAM_CALIBRATION_MIN_PX_PER_DEG: float = 1.5

CAM_CALIBRATION_MAX_PX_PER_DEG: float = 60.0

CAM_CALIBRATION_MAX_SYNTH_BEARING_DEG: float = 91.5

CAM_CALIBRATION_MAX_DIST_JUMP_PX: float = 60.0

PIVOT_DAMPED_MIN_DX: int = 12

PIVOT_ESCAPE_FLIP_STREAK: int = 3

PIVOT_ESCAPE_FLIP_MAX_BEARING_DEG: float = 22.0

PIVOT_ESCAPE_MAX_TICKS: int = 10

PIVOT_ESCAPE_MAX_BEARING_DEG: float = 35.0

MISSING_LINE_RESET_STREAK: int = 2

MISSING_LINE_STABLE_BEARING_DEG: float = 45.0

MAX_NON_PROGRESS_SEARCH_TICKS: int = 16

_MISSING_SECTOR_SWEEP_STEPS: tuple[int, ...] = (1, 1, -3, -1, -1, 4, 1, 1, -5, -1)

# Once the camera is measured, the second step of a turn in place covers most of the bearing left in one move,
# and measured steps finish it closer to the line ahead: at ~20 px/deg the turn otherwise took 7 steps and ~3 s a
# corner and set off ~5 deg short (issue #619). The first step stays the usual one, so a single frame that misreads
# something as the line turns the camera no farther than before. The move goes out in pieces no larger than the
# steps the camera was measured with.
PIVOT_EXIT_MEASURED_DEG: float = 3.0

PIVOT_ONE_SHOT_FRACTION: float = 0.9

PIVOT_ONE_SHOT_MIN_DEG: float = 15.0

PIVOT_ONE_SHOT_PIECE_DX: int = 300

PIVOT_ONE_SHOT_PIECE_GAP_S: float = 0.03

PIVOT_ONE_SHOT_SETTLE_S: float = 0.20

# Walk straight on to a sharp corner (`white_line_corner_ahead_px`) and turn in place there. Turning as soon as the
# point ahead swung past 58 deg started the turn ~40-70 px (screen) short of the corner, and the character then
# walked the next leg on the grass inside the bend (issue #619). It goes on in standing `W` taps, which move
# ~300 px/s for at least ~0.12 s (tree chopping's `STAND_W_TAP_MIN_PX`), so it stops within about half a tap of the
# corner. Still walking from the frame before, it lets go first: the frame lags the character, which glides on.
# Farther than `CORNER_MAX_AHEAD_PX` the near point may still be on the leg walked, which reads ~209 px wherever
# the corner is.
CORNER_TAP_PX_PER_S: float = 300.0

CORNER_TAP_PX_PER_S_MIN: float = 150.0

CORNER_TAP_PX_PER_S_MAX: float = 450.0

CORNER_TAP_MIN_S: float = 0.12

# One tap goes ~100 px at most and the rest is measured again: in one longer tap, a reading taken just after letting
# go (the character still gliding) or a speed learned low walked 35-55 px past the corner.
CORNER_TAP_MAX_S: float = 0.30

# The shortest tap goes ~40-55 px with its glide: closer than about half that, turn where it stands (from 17-23 px
# one more tap ended 23-33 px past the corner).
CORNER_ARRIVED_PX: float = 25.0

CORNER_SETTLE_S: float = 0.10

CORNER_TAP_FRESH_S: float = 1.5

# Patrol steps this far apart had a pause between them (a cast, a popup). The character often does not take the first
# tap after one, in whole or in part: that tap says nothing about being held up or about how fast it walks.
CORNER_PAUSE_S: float = 1.0

CORNER_MAX_AHEAD_PX: float = 200.0

CORNER_MIN_PROGRESS_PX: float = 8.0

# Taps in a row that get no nearer before it takes itself to be held up and turns where it stands. After a single one
# it turned 27-49 px short of the corner: the frame before had read the next leg tilted, the corner nearer than it was,
# or the character had not taken the tap.
CORNER_STALL_TAPS: int = 2

CORNER_MAX_STEPS: int = 6

# A bend seen this recently decides which arm to take when two are in view, and which way to search.
TURN_HINT_PREVIEW_DEG: float = 26.0

TURN_HINT_BEARING_DEG: float = 20.0

TURN_HINT_TICKS: int = 10

# Losing the line is only walked through on a long straight; elsewhere look for it standing still.
BLIND_WALK_TICKS: int = 2

SEARCH_STEP_DX: int = 260

# The zone around the character hides the last ~2.5 tiles of a line, so creep on toward an end that was
# seen ahead (further when the line ran straight) before turning round or stopping.
DEAD_END_CREEP_TICKS: int = 2

DEAD_END_CREEP_STRAIGHT_TICKS: int = 3

SHORE_APPROACH_MAX_PULSES: int = 6

SHORE_APPROACH_FIRST_PULSE_S: float = 0.36

SHORE_APPROACH_PULSE_S: float = 0.24

SHORE_APPROACH_SETTLE_S: float = 0.04

SHORE_AIRWALL_STALL_PX: float = 9.0

SHORE_AIRWALL_CONFIRM_STREAK: int = 2

SHORE_ALREADY_AT_EDGE_PX: float = 90.0

SHORE_APPROACH_MAX_DISPLACEMENT_PX: float = 220.0

SHORE_APPROACH_MAX_LINE_DIST_PX: float = 290.0

SHORE_APPROACH_CLOSE_FISH_PX: float = 155.0

SHORE_RETURN_FIRST_PULSE_S: float = 0.34

SHORE_RETURN_PULSE_S: float = 0.22

SHORE_RETURN_DONE_LINE_DIST_PX: float = 55.0

PlanLineFn = Callable[[np.ndarray], LinePlan]

_MIN_WATER_PX = 2000  # 水面比这还小就当没认出来
_MIN_LINE_PX = 600
_OPPOSITE_KEY = {"left": "right", "right": "left", "forward": "backward", "backward": "forward"}
_LOG = logging.getLogger(__name__)


def _trace(message: str) -> None:
    _LOG.debug(message)


@dataclass
class PondOptions:
    max_catches: int = 0  # 钓到这么多条就停（0 = 不限）
    target_quality: str = "all"  # all 全钓 | gold_priority 优先金边 | gold_only 只钓金边
    bite_timeout_s: int = 18
    reel_timeout_s: int = 45
    auto_eat: bool = True
    cast_strategy: str = DEFAULT_CAST_STRATEGY  # center_recheck 落点复核微调 | flick_cast 甩狙
    no_catch_stop_min: int = 0  # 连续这么多分钟没钓到就停（0 = 不限）
    max_minutes: int = 0  # 最多钓这么多分钟（0 = 不限）
    turn_at_end: bool = True  # 白线到头掉头往回走；关掉 = 到头就停


@dataclass
class _AimWindow:
    """最近几次都瞄得很快，就把普通鱼的瞄准时限缩短一点；超时一次就恢复。"""

    recent: deque[float] = field(default_factory=lambda: deque(maxlen=6))

    @staticmethod
    def eligible(target: FishShadow) -> bool:
        return (
            not target.is_gold
            and target.dist_to_player <= INLAND_READY_MAX_DIST_PX
            and target.cy < INLAND_LOWER_READY_MIN_Y
        )

    def timeout(self, target: FishShadow) -> float:
        if not self.eligible(target) or len(self.recent) < 4:
            return 4.5
        return min(4.5, max(3.0, max(self.recent) + 1.0))

    def observe(self, target: FishShadow, result: AimResult, elapsed: float) -> None:
        if result.cancel_reason == "timeout":
            self.recent.clear()
        elif self.eligible(target) and result.status == "hit_cast" and elapsed > 0:
            self.recent.append(elapsed)


@dataclass(frozen=True)
class _Approach:
    """往水边靠的结果：靠完以后的鱼（没了是 None）、画面、按了哪些键、走了几步、画面累计挪了多少。"""

    target: FishShadow | None
    frame: np.ndarray
    keys: tuple[str, ...] = ()
    pulses: int = 0
    dx: float = 0.0
    dy: float = 0.0


def _measure_ground_shift_px(prev_frame: np.ndarray, cur_frame: np.ndarray) -> tuple[float, float]:
    """两帧之间地面挪了多少（1280x720 像素），挖掉界面和角色自己。"""
    if prev_frame.ndim < 2 or cur_frame.ndim < 2 or prev_frame.shape[:2] != cur_frame.shape[:2]:
        return (0.0, 0.0)
    h, w = prev_frame.shape[:2]
    y0, y1 = round(h * 120.0 / 720.0), round(h * 600.0 / 720.0)
    x0, x1 = round(w * 200.0 / 1280.0), round(w * 1080.0 / 1280.0)
    if y1 <= y0 + 20 or x1 <= x0 + 20:
        return (0.0, 0.0)

    def _prep(img: np.ndarray) -> np.ndarray:
        crop = img[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        small = cv2.resize(gray, (440, 240), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Mask out the center player body so running-in-place leg/hair animation doesn't read as motion.
        med = float(np.median(small))
        small[92:182, 182:258] = med
        return small

    p1 = _prep(prev_frame)
    p2 = _prep(cur_frame)
    win = cv2.createHanningWindow((440, 240), cv2.CV_32F)
    (sx, sy), response = cv2.phaseCorrelate(p1, p2, window=win)
    if not (math.isfinite(sx) and math.isfinite(sy)) or response < 0.05:
        return (0.0, 0.0)
    scale_x = float(x1 - x0) / 440.0 * (1280.0 / max(1, w))
    scale_y = float(y1 - y0) / 240.0 * (720.0 / max(1, h))
    return (float(sx) * scale_x, float(sy) * scale_y)


def _choose_shore_approach_keys(
    target: FishShadow,
    water_mask: np.ndarray | None = None,
) -> tuple[str, ...]:
    """朝最近的水边走要按哪个（哪两个）方向键。"""
    aim_x, aim_y = float(target.cx), float(target.cy)
    if water_mask is not None and water_mask.ndim >= 2 and water_mask.size > 0:
        h, w = water_mask.shape[:2]
        for i in range(1, 25):
            t = i / 25.0
            rx = 640.0 + (aim_x - 640.0) * t
            ry = 450.0 + (aim_y - 450.0) * t
            ix = max(0, min(w - 1, round(rx * w / 1280.0)))
            iy = max(0, min(h - 1, round(ry * h / 720.0)))
            if water_mask[iy, ix] > 0:
                aim_x, aim_y = rx, ry
                break

    dx = aim_x - 640.0
    dy = aim_y - 450.0
    keys: list[str] = []
    if dx < -65.0:
        keys.append("left")
    elif dx > 65.0:
        keys.append("right")
    if dy < -125.0:
        # When stepping sideways already reaches the adjacent bank, avoid stepping forward
        # prematurely so lower/beside fish do not scroll off the bottom of the frame.
        if (not keys) or (dy < -165.0 and abs(dy) > abs(dx) * 0.75):
            keys.append("forward")
    elif dy > 105.0:
        keys.append("backward")
    if not keys:
        if abs(dx) >= abs(dy):
            keys.append("left" if dx < 0.0 else "right")
        else:
            keys.append("forward" if dy <= 0.0 else "backward")
    return tuple(keys)


def _measure_shore_distance_px(
    target_xy: tuple[float, float],
    water_mask: np.ndarray | None,
    *,
    player_xy: tuple[float, float] = (640.0, 450.0),
) -> float | None:
    """从脚下朝鱼的方向，到第一块水面有多远。看不到水返回 None。"""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return None
    h, w = water_mask.shape[:2]
    px, py = float(player_xy[0]), float(player_xy[1])
    tx, ty = float(target_xy[0]), float(target_xy[1])
    total = math.hypot(tx - px, ty - py)
    if total < 1.0:
        return 0.0
    for i in range(1, 33):
        t = i / 32.0
        rx = px + (tx - px) * t
        ry = py + (ty - py) * t
        ix = max(0, min(w - 1, round(rx * w / 1280.0)))
        iy = max(0, min(h - 1, round(ry * h / 720.0)))
        if water_mask[iy, ix] > 0:
            return total * t
    return None


class LinePatrol:
    """沿白线连续走：按住 W、边走边转，急弯先走到拐点再原地转，直道跑起来，到头掉头。"""

    def __init__(self, ctx: FishCtx, plan_fn: PlanLineFn) -> None:
        self.ctx = ctx
        self._plan_fn = plan_fn
        self.sprint = PatrolSprint(ctx)
        self.walking: bool = False
        self.walk_seconds: float = 0.0
        self.last_bearing_deg: float = 0.0
        self.straight_ticks: int = 0
        self.missing_ticks: int = 0
        self.dead_end_ticks: int = 0
        self.turnaround_streak: int = 0
        self.currently_sprinting: bool = False
        self.pivot_lock_sign: int = 0
        self._pivot_lock_ticks: int = 0
        self._pivot_cum_dx: int = 0
        self.pivoting: bool = False
        # Last turn-in-place step: (dx, bearing before it, dist_to_line before it, made standing still since the step
        # before and not just after a pause).
        self._last_pivot: tuple[int, float, float, bool] | None = None
        self._cam_px_per_deg_samples: list[float] = []
        self._one_shot_done: bool = False
        self._pivot_ticks: int = 0
        self._pivot_flip_streak: int = 0
        self._pivot_last_sign: int = 0
        self._missing_recovery_streak: int = 0
        self._missing_search_step: int = 0
        self._non_progress_search_ticks: int = 0
        # Walking on to a corner: standing `W` speed, steps taken, the last tap (px ahead before it, seconds held,
        # when, made first after a pause), taps in a row that got no nearer, the next leg's slope in each frame since
        # the camera last moved, whether to leave this corner to the usual steering, and whether the character
        # stands at it.
        self._corner_tap_px_per_s: float = CORNER_TAP_PX_PER_S
        self._corner_steps: int = 0
        self._corner_last_tap: tuple[float, float, float, bool] | None = None
        self._corner_stalls: int = 0
        self._corner_slopes: list[float] = []
        self._corner_skip: bool = False
        self.at_corner: bool = False
        # When the last step began, and whether this one follows a pause (`CORNER_PAUSE_S`).
        self._last_step_at: float | None = None
        self._after_pause: bool = False
        self.turn_hint_sign: int = 0
        self._turn_hint_ticks: int = 0
        self._last_seen_straight: bool = False
        self._dead_end_creep_ticks: int = 0

    @property
    def preferred_side_sign(self) -> int:
        """Side the planner favors between two arms: the turn in progress, else the bend just seen."""
        if self.pivot_lock_sign != 0:
            return self.pivot_lock_sign
        return self.turn_hint_sign if self._turn_hint_ticks > 0 else 0

    @property
    def cam_px_per_deg(self) -> float | None:
        """Camera `dx` per degree of turn, measured while turning in place; `None` until a few turns are seen."""
        if len(self._cam_px_per_deg_samples) < CAM_CALIBRATION_MIN_SAMPLES:
            return None
        return float(statistics.median(self._cam_px_per_deg_samples))

    def _calibrate_camera(
        self,
        last_pivot: tuple[int, float, float, bool] | None,
        bearing_deg: float,
        dist_to_line_px: float = 0.0,
    ) -> None:
        """Learn `cam_px_per_deg` from the bearing change after a turn in place (the character stood still).

        The first step after walking is left out: the character is still sliding on, which also moves the bearing. So
        are a step from before a pause (fishing, a popup), synthetic ±92°/±95° reacquire bearings, and U-bend target
        jumps where `dist_to_line_px` shifts abruptly.
        """
        if last_pivot is None:
            return
        dx, before, dist_before, standing = last_pivot
        if not standing:
            return
        after = float(bearing_deg)
        if abs(before) >= CAM_CALIBRATION_MAX_SYNTH_BEARING_DEG or abs(after) >= CAM_CALIBRATION_MAX_SYNTH_BEARING_DEG:
            return
        if abs(float(dist_to_line_px) - dist_before) > CAM_CALIBRATION_MAX_DIST_JUMP_PX:
            return
        turned = after - before
        min_turn = max(CAM_CALIBRATION_MIN_TURN_DEG, 3.0 if abs(dx) < 80 else CAM_CALIBRATION_MIN_TURN_DEG)
        if abs(dx) < CAM_CALIBRATION_MIN_DX or abs(turned) < min_turn or dx * turned >= 0.0:
            return
        sample = -dx / turned
        if CAM_CALIBRATION_MIN_PX_PER_DEG <= sample <= CAM_CALIBRATION_MAX_PX_PER_DEG:
            self._cam_px_per_deg_samples = ([*self._cam_px_per_deg_samples, sample])[-15:]

    def _steer_scale(self) -> float:
        ppd = self.cam_px_per_deg
        if ppd is None:
            return 1.0
        return max(1.0, min(STEER_MAX_SCALE, ppd / STEER_REF_PX_PER_DEG))

    def _finish_turn_dx(self, bearing_deg: float) -> int:
        """Camera `dx` for a step that finishes a turn in place: measured once the camera is, else the usual step."""
        ppd = self.cam_px_per_deg
        if ppd is None:
            return white_line_pivot_dx(bearing_deg)
        dx = round(float(bearing_deg) * PIVOT_ONE_SHOT_FRACTION * ppd)
        return max(-PIVOT_ONE_SHOT_PIECE_DX, min(PIVOT_ONE_SHOT_PIECE_DX, dx))

    def _one_shot_dx(
        self,
        bearing_deg: float,
        yaw_dx: int,
        last_pivot: tuple[int, float, float, bool] | None,
    ) -> int | None:
        """Camera `dx` that turns most of `bearing_deg` at once, or `None` to take the usual step."""
        b = float(bearing_deg)
        ppd = self.cam_px_per_deg
        if (
            ppd is None
            or self._one_shot_done
            or last_pivot is None
            or last_pivot[0] * b <= 0.0
            or yaw_dx * b <= 0.0
            or abs(b) < PIVOT_ONE_SHOT_MIN_DEG
        ):
            return None
        dx = round(abs(b) * PIVOT_ONE_SHOT_FRACTION * ppd)
        if dx <= abs(yaw_dx):
            return None
        return dx if b > 0.0 else -dx

    def _turn_in_pieces(self, dx: int) -> None:
        """Turn the camera by `dx` in moves of at most `PIVOT_ONE_SHOT_PIECE_DX`."""
        sign = 1 if dx > 0 else -1
        left = abs(int(dx))
        while left > 0:
            piece = min(PIVOT_ONE_SHOT_PIECE_DX, left)
            self.ctx.camera(sign * piece, 0)
            left -= piece
            if left > 0:
                self.ctx.wait(PIVOT_ONE_SHOT_PIECE_GAP_S)

    def _reset_pivot_lock(self) -> None:
        self.pivot_lock_sign = 0
        self._pivot_lock_ticks = 0
        self._pivot_cum_dx = 0

    def _approach_corner(
        self,
        frame: np.ndarray,
        plan: LinePlan,
        *,
        now: float,
    ) -> tuple[Literal["moved"], float] | None:
        """Walk straight on toward a sharp corner ahead; `None` to steer and turn as usual (see `at_corner`)."""
        last_tap, self._corner_last_tap = self._corner_last_tap, None
        self.at_corner = False
        slope = white_line_corner_leg_slope(plan) if (not self.pivoting) else None
        # Pale ground beside the line (sand, flowers) pulls a look-ahead point 10-15 px off it in some frames: the next
        # leg then reads tilted, which ~185 px out to the side put the corner 20-50 px off, and one more tap walked past
        # it. The camera stays still through a walk-on (not across a pause), so the leg keeps its slope: take the
        # median of its frames, counting level (a right angle) once.
        slopes = ([] if self._after_pause else self._corner_slopes) + ([] if slope is None else [slope])
        self._corner_slopes = []
        ahead = None if slope is None else white_line_corner_ahead_px(plan, leg_slope=statistics.median([*slopes, 0.0]))
        if ahead is None:
            self._corner_steps = 0
            self._corner_stalls = 0
            self._corner_skip = False
            return None
        # A tap from before a pause (fishing, a popup) says nothing about this frame, nor the first one after a pause
        # about being held up or the speed (`CORNER_PAUSE_S`).
        if last_tap is not None and now - last_tap[2] <= CORNER_TAP_FRESH_S and not last_tap[3]:
            before, held_s, _, _ = last_tap
            moved = before - ahead
            if moved < CORNER_MIN_PROGRESS_PX:
                # Held up: turn from here as before. A single such tap is tapped on from this frame's reading.
                self._corner_stalls += 1
                if self._corner_stalls >= CORNER_STALL_TAPS:
                    self._corner_skip = True
            else:
                self._corner_stalls = 0
                sample = max(CORNER_TAP_PX_PER_S_MIN, min(CORNER_TAP_PX_PER_S_MAX, moved / held_s))
                self._corner_tap_px_per_s = 0.5 * (self._corner_tap_px_per_s + sample)
        if self._corner_skip or ahead > CORNER_MAX_AHEAD_PX:
            return None
        # Close enough: one more tap would end farther past the corner than this is short of it.
        if ahead <= CORNER_ARRIVED_PX:
            self.at_corner = True
            return None
        self._corner_steps += 1
        if self._corner_steps > CORNER_MAX_STEPS:
            self._corner_skip = True
            return None
        self._corner_slopes = slopes
        if self._corner_steps == 1:
            self.ctx.log_every("corner", "前面白线拐弯，先走到拐点再原地转", 6.0)
        self.last_bearing_deg = plan.bearing_deg
        self._reset_pivot_lock()
        self.straight_ticks = 0
        self.sync_sprint(frame, now, want=False)
        if self.walking:
            # Still walking since the frame was taken: stop and look again standing still.
            self.stop_walk()
            self.ctx.wait(CORNER_SETTLE_S)
            return ("moved", 30.0)
        held_s = max(CORNER_TAP_MIN_S, min(CORNER_TAP_MAX_S, ahead / self._corner_tap_px_per_s))
        self.start_walk()
        self.ctx.wait(held_s)
        self.stop_walk()
        self.walk_seconds += held_s
        self._corner_last_tap = (ahead, held_s, float(now), self._after_pause)
        self.ctx.wait(CORNER_SETTLE_S)  # Let the glide end before the next frame measures it.
        return ("moved", held_s * self._corner_tap_px_per_s)

    def _note_plan(self, plan: LinePlan) -> None:
        """Remember the latest bend direction and whether the line ran on ahead (for losses and ends)."""
        b = float(plan.bearing_deg)
        pb = float(plan.preview_bearing_deg)
        if abs(pb) >= TURN_HINT_PREVIEW_DEG or abs(b) >= TURN_HINT_BEARING_DEG:
            bend = pb if abs(pb) >= abs(b) else b
            self.turn_hint_sign = 1 if bend > 0.0 else -1
            self._turn_hint_ticks = TURN_HINT_TICKS
        elif self._turn_hint_ticks > 0:
            self._turn_hint_ticks -= 1
        self._last_seen_straight = abs(b) <= 12.0 and abs(pb) <= 18.0 and float(plan.reach_px) >= 235.0
        if abs(b) <= 12.0 and abs(pb) <= 18.0:
            self._dead_end_creep_ticks = DEAD_END_CREEP_STRAIGHT_TICKS
        elif abs(b) <= 35.0 and abs(pb) <= 45.0:
            self._dead_end_creep_ticks = DEAD_END_CREEP_TICKS
        else:
            self._dead_end_creep_ticks = 0

    def _pulse_forward(self, tick_s: float) -> float:
        """Walk one pulse and let go, so the next capture and inference happen standing still."""
        from_rest = not self.walking
        self.start_walk()
        dur = max(float(tick_s), CAREFUL_PULSE_S) if from_rest else float(tick_s)
        self.ctx.wait(dur)
        self.stop_walk()
        self.walk_seconds += dur
        return dur

    def start_walk(self) -> None:
        if not self.walking:
            self.ctx.key_down(VK_W)
            self.walking = True

    def stop_walk(self) -> None:
        if self.walking:
            self.ctx.key_up(VK_W)
            self.walking = False

    def sync_sprint(self, frame: np.ndarray, now: float, *, want: bool) -> None:
        self.currently_sprinting = is_sprinting(frame)
        if self.sprint.sync(frame, now, want=want):
            self.currently_sprinting = want

    def restore_pitch_quick(self) -> None:
        self.ctx.pitch_to_top_down(steps=3, dy_step=180)

    def turn_around(self) -> None:
        """原地平滑转大约 180 度，直到往回走的白线在正前方。"""
        ppd = self.cam_px_per_deg
        sign = self.preferred_side_sign or 1
        if ppd is not None and ppd > 0.0:
            step = max(80, min(260, round(18.0 * ppd)))
            min_dx = max(240, round(135.0 * ppd))
            max_dx = max(min_dx + step * 2, round(260.0 * ppd))
        else:
            step, min_dx, max_dx = 180, 900, 3800
        total = 0
        while total < max_dx:
            self.ctx.camera(sign * step, 0)
            total += step
            self.ctx.wait(0.055)
            if total < min_dx:
                continue
            plan = self._plan_fn(self.ctx.capture())
            if plan.found and not plan.at_dead_end and plan.reach_px >= 135.0 and abs(plan.bearing_deg) <= 24.0:
                break
        self.ctx.pitch_to_top_down(steps=2, dy_step=160)

    def startup(self) -> str:
        """压低镜头、找到白线并转到白线朝前。成功返回空字符串，不然返回原因。"""
        self.ctx.pitch_to_top_down(steps=7, dy_step=200)
        frame = self.ctx.capture()
        self.sync_sprint(frame, self.ctx.clock(), want=False)
        plan = self._plan_fn(frame)
        # If starting sideways or at a dead end, smoothly rotate up to 360° to lock onto a forward ribbon.
        if not plan.found or plan.at_dead_end or abs(plan.bearing_deg) > 40.0:
            scanned = 0
            self.pivot_lock_sign = (
                (1 if plan.bearing_deg >= 0.0 else -1)
                if (plan.found and not plan.at_dead_end and abs(plan.bearing_deg) > 40.0)
                else 1
            )
            self._pivot_lock_ticks = 0
            prev_startup_bearing: float | None = None
            startup_flips = 0
            while scanned < 24:
                if plan.found and not plan.at_dead_end and abs(plan.bearing_deg) <= 22.0 and plan.reach_px >= 90.0:
                    break
                if plan.found and not plan.at_dead_end:
                    if prev_startup_bearing is not None and prev_startup_bearing * plan.bearing_deg < 0.0:
                        startup_flips += 1
                    else:
                        startup_flips = 0
                    prev_startup_bearing = float(plan.bearing_deg)
                    gain = self.cam_px_per_deg * 0.85 if self.cam_px_per_deg is not None else 5.0
                    damp = 0.5**startup_flips
                    dx = int(max(-240, min(240, round(plan.bearing_deg * gain * damp))))
                    if (
                        startup_flips == 0
                        and self.pivot_lock_sign != 0
                        and abs(plan.bearing_deg) > 40.0
                        and dx * self.pivot_lock_sign < 0
                    ):
                        dx = self.pivot_lock_sign * max(160, abs(dx))
                    min_step = PIVOT_DAMPED_MIN_DX if startup_flips > 0 else 24
                    if abs(dx) < min_step:
                        dx = min_step if plan.bearing_deg >= 0.0 else -min_step
                else:
                    prev_startup_bearing = None
                    startup_flips = 0
                    dx = 210 * (self.pivot_lock_sign if self.pivot_lock_sign != 0 else 1)
                self.ctx.camera(dx, 0)
                self.ctx.wait(0.07)
                scanned += 1
                frame = self.ctx.capture()
                plan = self._plan_fn(frame)
            self.pivot_lock_sign = 0
            self._pivot_lock_ticks = 0
            self.ctx.pitch_to_top_down(steps=2, dy_step=160)

        if not plan.found or plan.at_dead_end:
            return "脚下没找到白线：先沿鱼塘边铺一格宽的「耕种土路」，路中间印上「绿茵场」，站在白线上再开始"
        self.last_bearing_deg = plan.bearing_deg
        return ""

    def step(
        self,
        frame: np.ndarray,
        plan: LinePlan,
        *,
        now: float,
        loop_at_end: bool,
        has_fish_candidate: bool,
        enable_sprint: bool,
        tick_s: float = PATROL_TICK_S,
    ) -> tuple[Literal["moved", "pivoted", "turned_around", "route_end", "line_lost"], float]:
        """Execute one continuous Pure Pursuit step; returns `(status, approx_forward_px)`."""
        last_pivot, self._last_pivot = self._last_pivot, None
        self._after_pause = self._last_step_at is not None and float(now) - self._last_step_at > CORNER_PAUSE_S
        self._last_step_at = float(now)
        if self._after_pause:
            # Fishing or a popup since the last step may have moved the camera or the character: the bearing now is
            # not that step's doing. A turn under way still ends standing, but starts again with the usual step.
            last_pivot = None
            self._one_shot_done = False
            self._reset_pivot_lock()
        if not self.pivoting:
            self._one_shot_done = False
            self._pivot_ticks = 0
            self._pivot_flip_streak = 0
            self._pivot_last_sign = 0
        if plan.at_dead_end:
            self._corner_last_tap = None
            self._corner_slopes = []
            self._reset_pivot_lock()
            self.pivoting = False
            self._pivot_ticks = 0
            self._pivot_flip_streak = 0
            self._pivot_last_sign = 0
            self.dead_end_ticks += 1
            self.straight_ticks = 0
            self.sync_sprint(frame, now, want=False)
            if self.dead_end_ticks <= self._dead_end_creep_ticks:
                self._pulse_forward(tick_s)
                return ("moved", 30.0)
            if self.dead_end_ticks < max(DEAD_END_CONFIRM_TICKS, self._dead_end_creep_ticks + 1):
                self.stop_walk()
                self.ctx.wait(0.06)
                return ("pivoted", 0.0)
            self.stop_walk()
            if loop_at_end:
                if self.turnaround_streak >= MAX_TURNAROUND_STREAK:
                    return ("route_end", 0.0)
                self.turnaround_streak += 1
                self.dead_end_ticks = 0
                self.missing_ticks = 0
                self._missing_recovery_streak = 0
                self._missing_search_step = 0
                self._non_progress_search_ticks = 0
                self.last_bearing_deg = 0.0
                self.ctx.log("白线到头了，掉头往回走")
                self.turn_around()
                # Facing back now: the bend and the straight seen before are behind the character.
                self.turn_hint_sign = 0
                self._turn_hint_ticks = 0
                self._last_seen_straight = False
                self._dead_end_creep_ticks = 0
                return ("turned_around", 0.0)
            return ("route_end", 0.0)

        self.dead_end_ticks = 0
        if not plan.found:
            self._corner_last_tap = None
            self._corner_slopes = []
            self._reset_pivot_lock()
            self.pivoting = False
            self._pivot_ticks = 0
            self._pivot_flip_streak = 0
            self._pivot_last_sign = 0
            self.missing_ticks += 1
            self._missing_recovery_streak = 0
            self._non_progress_search_ticks += 1
            self.straight_ticks = 0
            self.sync_sprint(frame, now, want=False)
            if self._last_seen_straight and self.missing_ticks <= BLIND_WALK_TICKS:
                # A brief dropout on a long straight: the line is still under the character.
                self._pulse_forward(tick_s)
                return ("moved", 26.0)
            self.stop_walk()
            if (
                self.missing_ticks > MAX_MISSING_LINE_TICKS
                or self._non_progress_search_ticks > MAX_NON_PROGRESS_SEARCH_TICKS
            ):
                return ("line_lost", 0.0)
            if self.missing_ticks <= 10:
                # Lost on a bend (overshot it): look round toward the bend. Lost on a straight: progressive sector
                # sweep instead of alternating left-right head shaking.
                hint = self.preferred_side_sign
                if hint != 0:
                    peek_dx = hint * SEARCH_STEP_DX
                else:
                    base_step = (
                        max(90, min(240, round(18.0 * self.cam_px_per_deg))) if self.cam_px_per_deg is not None else 140
                    )
                    idx = min(self._missing_search_step, len(_MISSING_SECTOR_SWEEP_STEPS) - 1)
                    peek_dx = _MISSING_SECTOR_SWEEP_STEPS[idx] * base_step
                    self._missing_search_step += 1
                self.ctx.camera(peek_dx, 0)
                self.ctx.wait(0.07)
                return ("pivoted", 0.0)
            self.ctx.wait(0.06)
            return ("pivoted", 0.0)

        if self.missing_ticks > 0 or self._non_progress_search_ticks > 0:
            if abs(plan.bearing_deg) <= MISSING_LINE_STABLE_BEARING_DEG:
                self._missing_recovery_streak += 1
                if self._missing_recovery_streak >= MISSING_LINE_RESET_STREAK:
                    self.missing_ticks = 0
                    self._missing_search_step = 0
                else:
                    self.missing_ticks = max(0, self.missing_ticks - 1)
            else:
                self._missing_recovery_streak = 0
                self.missing_ticks = max(0, self.missing_ticks - 1)
                self._non_progress_search_ticks += 1
                if self._non_progress_search_ticks > MAX_NON_PROGRESS_SEARCH_TICKS:
                    self.stop_walk()
                    return ("line_lost", 0.0)
        if plan.reach_px >= 120.0:
            self.turnaround_streak = 0
        self._note_plan(plan)
        self._calibrate_camera(last_pivot, plan.bearing_deg, plan.dist_to_line_px)
        approach = self._approach_corner(frame, plan, now=now)
        if approach is not None:
            self.missing_ticks = 0
            self._missing_recovery_streak = 0
            self._missing_search_step = 0
            self._non_progress_search_ticks = 0
            return approach

        need_pivot, yaw_dx = white_line_steer_step(plan.bearing_deg, self.last_bearing_deg, scale=self._steer_scale())
        exit_deg = PIVOT_EXIT_DEG if self.cam_px_per_deg is None else PIVOT_EXIT_MEASURED_DEG
        if not need_pivot and (self.pivoting or self.at_corner) and abs(plan.bearing_deg) > exit_deg:
            # Finish the turn standing still instead of walking off diagonally at up to 58 deg; at a corner walked on
            # to, turn there even when it is not quite that sharp.
            need_pivot, yaw_dx = True, self._finish_turn_dx(plan.bearing_deg)
        self.last_bearing_deg = plan.bearing_deg
        if need_pivot:
            cur_sign = 1 if plan.bearing_deg >= 0.0 else -1
            if self.pivoting and self._pivot_last_sign != 0 and cur_sign != self._pivot_last_sign:
                self._pivot_flip_streak += 1
            elif not self.pivoting:
                self._pivot_ticks = 0
                self._pivot_flip_streak = 0
            self._pivot_ticks += 1
            # Escape breaker: prevent infinite in-place oscillation if mouse sensitivity / lag causes a limit cycle.
            if self.pivoting and (
                (
                    self._pivot_flip_streak >= PIVOT_ESCAPE_FLIP_STREAK
                    and abs(plan.bearing_deg) <= PIVOT_ESCAPE_FLIP_MAX_BEARING_DEG
                )
                or (
                    self._pivot_ticks >= PIVOT_ESCAPE_MAX_TICKS
                    and abs(plan.bearing_deg) <= PIVOT_ESCAPE_MAX_BEARING_DEG
                )
            ):
                need_pivot = False
                yaw_dx = 0
        if need_pivot:
            if self.pivot_lock_sign == 0:
                self.pivot_lock_sign = 1 if plan.bearing_deg >= 0.0 else -1
                self._pivot_lock_ticks = 0
                self._pivot_cum_dx = 0
            self._pivot_lock_ticks += 1
            if yaw_dx * self.pivot_lock_sign < 0:
                # Only hold monotonic direction during genuine ~80-90° symmetric horizontal-line
                # flip-flops within a single corner budget (~700 dx / <= 5 ticks). Beyond that,
                # unlock immediately so Z-bends (L->R) or slight 90° overshoots NEVER spin 180°!
                if abs(plan.bearing_deg) >= 75.0 and self._pivot_cum_dx < 700 and self._pivot_lock_ticks <= 5:
                    yaw_dx = self.pivot_lock_sign * max(160, abs(yaw_dx))
                else:
                    self.pivot_lock_sign = 1 if plan.bearing_deg >= 0.0 else -1
                    self._pivot_lock_ticks = 1
                    self._pivot_cum_dx = 0
            if self._pivot_flip_streak > 0:
                damp = 0.5**self._pivot_flip_streak
                damped = round(yaw_dx * damp)
                if abs(damped) < PIVOT_DAMPED_MIN_DX:
                    damped = PIVOT_DAMPED_MIN_DX if yaw_dx >= 0 else -PIVOT_DAMPED_MIN_DX
                yaw_dx = damped
                one_shot_dx = None
            else:
                one_shot_dx = self._one_shot_dx(plan.bearing_deg, yaw_dx, last_pivot)
            if one_shot_dx is not None:
                yaw_dx = one_shot_dx
            self._pivot_cum_dx += abs(yaw_dx)
            if self._pivot_lock_ticks >= 6 or self._pivot_cum_dx >= 900:
                self._reset_pivot_lock()
            # Left out of the camera measure like the first step after walking: just after a pause the character
            # may still be settling where fishing left it.
            standing = self.pivoting and not self._after_pause
            self.pivoting = True
            self._pivot_last_sign = 1 if plan.bearing_deg >= 0.0 else -1
            self.stop_walk()
            self.straight_ticks = 0
            self.sync_sprint(frame, now, want=False)
            if one_shot_dx is not None:
                self._one_shot_done = True
                self._turn_in_pieces(yaw_dx)
            else:
                self.ctx.camera(yaw_dx, 0)
            self._last_pivot = (int(yaw_dx), float(plan.bearing_deg), float(plan.dist_to_line_px), standing)
            self.ctx.wait(PIVOT_ONE_SHOT_SETTLE_S if one_shot_dx is not None else PIVOT_SETTLE_S)
            return ("pivoted", 0.0)

        self.pivoting = False
        self._pivot_ticks = 0
        self._pivot_flip_streak = 0
        self._pivot_last_sign = 0
        self.missing_ticks = 0
        self._missing_recovery_streak = 0
        self._missing_search_step = 0
        self._non_progress_search_ticks = 0
        if abs(plan.bearing_deg) <= 38.0:
            self._reset_pivot_lock()

        careful = (
            abs(plan.preview_bearing_deg) >= CAREFUL_PREVIEW_DEG
            or abs(plan.bearing_deg) >= CAREFUL_BEARING_DEG
            or plan.reach_px < CAREFUL_REACH_PX
        )
        from_rest = not self.walking
        self.start_walk()
        if (
            abs(plan.bearing_deg) <= 10.0
            and abs(plan.preview_bearing_deg) <= 16.0
            and plan.dist_to_line_px <= 75.0
            and plan.reach_px >= 235.0
        ):
            self.straight_ticks += 1
        else:
            self.straight_ticks = 0

        want_sprint = enable_sprint and should_white_line_sprint(
            walking=self.walking,
            plan=plan,
            has_fish_candidate=has_fish_candidate,
            turn_in_place=False,
            stall_ticks=0,
            currently_sprinting=self.currently_sprinting,
            straight_ticks=self.straight_ticks,
        )
        self.sync_sprint(frame, now, want=want_sprint)
        if yaw_dx != 0:
            self.ctx.camera(yaw_dx, 0)
        dur = max(float(tick_s), CAREFUL_PULSE_S) if (careful and from_rest) else float(tick_s)
        self.ctx.wait(dur)
        if careful:
            self.stop_walk()
        self.walk_seconds += dur
        approx_px = 52.0 if self.currently_sprinting else 30.0
        return ("moved", approx_px)


def make_escape_check(
    drop_xy: tuple[int, int] | None, *, gold_target: bool = False, log: Callable[[str], None] = _trace
) -> Callable[[np.ndarray, float], bool]:
    """等咬钩时判断鱼是不是游走了（给 finish_cast_and_reel 用，返回 True = 提前收竿）。

    有真的浮漂就以浮漂为准，不然用瞄准时的落点。要连续几次都没有鱼靠近、再复核一帧才收竿；
    浮漂边上出现过水波纹（鱼碰钩了）以后，这一竿就不再提前收。
    """
    no_fish_streak = 0
    last_check_at: float | None = None
    prev_nearest_dist: float | None = None
    anchored_bobber_xy: tuple[int, int] | None = None
    pending_bobber_xy: tuple[int, int] | None = None
    ripple_seen = False
    landing_ring = False
    splash_seen = remote_logged = False
    recent_water: np.ndarray | None = None
    water_at = -1.0
    next_ripple_at = RIPPLE_CHECK_AFTER_S
    previous_water_view: np.ndarray | None = None
    pending_escape = False
    empty_streak = 0

    def _reset() -> None:
        nonlocal no_fish_streak, prev_nearest_dist, previous_water_view, pending_escape, empty_streak
        nonlocal pending_bobber_xy, recent_water
        recent_water = None
        no_fish_streak = empty_streak = 0
        prev_nearest_dist = previous_water_view = pending_bobber_xy = None
        pending_escape = False

    def _decision(ready: bool) -> bool:
        nonlocal pending_escape
        # Defer to the normal bite loop instead of running a second capture loop.
        # Its next frame checks the hook, dialogue, stop and popup before this callback.
        pending_escape = ready
        return False

    def _contact(frame: np.ndarray, water: np.ndarray, elapsed: float) -> bool:
        nonlocal ripple_seen, landing_ring, splash_seen
        center = anchored_bobber_xy or drop_xy
        if center is None:
            return False
        ring = detect_inland_bobber_ripple(frame, water, center)
        if not ring and drop_xy is not None and math.dist(center, drop_xy) > 45:
            # The estimated drop may veto a retraction even after locking a distant float.
            ring = detect_inland_bobber_ripple(frame, water, drop_xy)
        if ring and not splash_seen:
            splash_seen = True
            landing_ring = elapsed < RIPPLE_SPLASH_END_S
            if landing_ring:
                log(f"记录浮漂首圈落水波纹（{elapsed:.1f}s），继续观察后续波纹。")
        if not ring:
            landing_ring = False
        elif not landing_ring:
            ripple_seen = True
            log(f"浮漂周围检测到水波纹（{elapsed:.1f}s），本竿不再按鱼影游走提前收竿，继续等咬钩。")
        return ripple_seen

    def _check(frame: np.ndarray, elapsed: float) -> bool:
        nonlocal no_fish_streak, last_check_at, prev_nearest_dist, anchored_bobber_xy, pending_bobber_xy
        nonlocal ripple_seen, next_ripple_at, recent_water, water_at, remote_logged
        nonlocal previous_water_view, pending_escape, empty_streak
        if ripple_seen:
            return False
        # Sample before the first fish check, then reuse each fish check's segmentation.
        # Do not delay a scheduled escape check or skip its final frame.
        if elapsed < ESCAPE_CHECK_AFTER_S:
            due = elapsed >= next_ripple_at
        else:
            due = pending_escape or last_check_at is None or elapsed - last_check_at >= ESCAPE_CHECK_INTERVAL_S
        if not due:
            # Contact can be shorter than the AI sampling interval. Inspect each
            # bite frame with the last mask, never a cached image or extra inference.
            if recent_water is not None and elapsed - water_at <= ESCAPE_CHECK_INTERVAL_S:
                _contact(frame, recent_water, elapsed)
            return False

        # Exclude the HUD and the clock. Compare the image itself, not capture timestamps.
        h, w = frame.shape[:2]
        view = frame[h // 6 : 7 * h // 8 : 3, w // 8 : 7 * w // 8 : 3]
        if previous_water_view is not None and np.array_equal(view, previous_water_view):
            return False
        previous_water_view = view.copy()
        confirming = pending_escape
        pending_escape = False
        if elapsed >= ESCAPE_CHECK_AFTER_S:
            last_check_at = elapsed

        water_mask: np.ndarray | None = None
        water_px = 0
        seg = segment_pond(frame, refine_white_line=False)
        if seg is not None and seg.water_px >= 2000:
            water_mask = seg.water_mask
            water_px = int(seg.water_px)
            if anchored_bobber_xy is None:
                cand = detect_inland_bobber(frame, water_mask)
                if cand is not None and drop_xy is not None and math.dist(cand, drop_xy) > ESCAPE_CHECK_RADIUS_PX:
                    # A distant red object cannot prove the original fish left.
                    if not remote_logged:
                        log(f"浮漂候选 {cand} 超出落点 {drop_xy} 保护范围，继续按原落点复核。")
                        remote_logged = True
                    cand = None
                if cand is not None:
                    near_drop = drop_xy is not None and math.hypot(cand[0] - drop_xy[0], cand[1] - drop_xy[1]) <= 90.0
                    confirmed_static = (
                        pending_bobber_xy is not None
                        and math.hypot(cand[0] - pending_bobber_xy[0], cand[1] - pending_bobber_xy[1]) <= 30.0
                    )
                    if confirmed_static:
                        anchored_bobber_xy = cand
                        no_fish_streak = empty_streak = 0
                        confirming = False
                        prev_nearest_dist = None
                        if drop_xy is not None and not near_drop:
                            log(
                                f"实测浮标位置 ({cand[0]},{cand[1]}) 与瞄准落点 ({drop_xy[0]},{drop_xy[1]}) 偏差较大，已改用真实浮标监控脱钩。",
                            )
                    else:
                        pending_bobber_xy = cand
                else:
                    pending_bobber_xy = None

            recent_water, water_at = water_mask, elapsed
            if _contact(frame, water_mask, elapsed):
                return False

        if elapsed < ESCAPE_CHECK_AFTER_S:
            next_ripple_at = elapsed + (0.12 if landing_ring else 0.25)
        if water_mask is None:
            _reset()
            return False
        if elapsed < ESCAPE_CHECK_AFTER_S:
            return False
        ref_xy = anchored_bobber_xy if anchored_bobber_xy is not None else drop_xy
        if ref_xy is None:
            return False
        dx0, dy0 = ref_xy
        if confirming and water_mask is not None:
            # Replace (not repeat) this frame's normal model pass. Weak detections
            # may veto an escape locally, but must never supply distant evidence.
            candidates = detect_inland_fish_shadows(
                frame, conf_fish=ESCAPE_WEAK_RECHECK_CONF_FISH, water_mask=water_mask
            )
            detected = []
            for fish in candidates:
                if fish.is_gold or fish.peak_contrast >= 100 * INLAND_AI_ESCAPE_CONF_FISH:
                    detected.append(fish)
                elif math.hypot(fish.cx - dx0, fish.cy - dy0) <= ESCAPE_STALE_RADIUS_PX:
                    log("收竿前在浮漂附近复核到较弱鱼影，继续等咬钩。")
                    no_fish_streak = empty_streak = 0
                    prev_nearest_dist = None
                    return False
        else:
            detected = detect_inland_fish_shadows(frame, conf_fish=INLAND_AI_ESCAPE_CONF_FISH, water_mask=water_mask)
        if not detected:
            no_fish_streak = 0
            prev_nearest_dist = None
            # Empty detection lacks positive proof of escape (sunset/night or bobber ripples can briefly hide
            # a biting fish); never retract early when water segmentation collapsed, and wait much longer otherwise.
            if water_px < ESCAPE_MIN_WATER_PX_FOR_EMPTY:
                no_fish_streak = empty_streak = 0
                return False
            if elapsed < ESCAPE_EMPTY_CHECK_AFTER_S:
                return False
            empty_streak += 1
            if confirming and empty_streak > ESCAPE_EMPTY_MISS_STREAK:
                return True
            return _decision(empty_streak >= ESCAPE_EMPTY_MISS_STREAK)

        empty_streak = 0
        nearest_dist = min(math.hypot(f.cx - dx0, f.cy - dy0) for f in detected)
        stale = elapsed >= ESCAPE_STALE_CHECK_AFTER_S and not gold_target
        eff_radius = ESCAPE_STALE_RADIUS_PX if stale else ESCAPE_CHECK_RADIUS_PX
        if nearest_dist <= eff_radius:
            # Splash and contact can overlap without a clean gap. Require actual
            # proximity to the hook before promoting a continuous ring.
            if landing_ring and water_mask is not None and nearest_dist <= ESCAPE_STALE_RADIUS_PX:
                ripple_seen = True
                log(f"连续波纹且浮漂附近已确认鱼影（{elapsed:.1f}s），继续等咬钩。")
            no_fish_streak = 0
            prev_nearest_dist = nearest_dist
            return False

        # If a fish just outside the bobber radius is actively swimming closer, give it time to bite.
        approaching = (
            not stale
            and nearest_dist <= ESCAPE_APPROACHING_MAX_RADIUS_PX
            and prev_nearest_dist is not None
            and (prev_nearest_dist - nearest_dist) >= ESCAPE_APPROACHING_MIN_STEP_PX
        )
        prev_nearest_dist = nearest_dist
        if approaching:
            no_fish_streak = 0
            return False
        no_fish_streak += 1
        required = ESCAPE_MISS_STREAK + int(gold_target)
        if confirming and no_fish_streak > required:
            return True
        return _decision(no_fish_streak >= required)

    return _check


class PondFishing:
    """鱼塘巡逻钓鱼。run() 一直跑到停下（用户停止 / 钓够了 / 到时间 / 背包满 / 白线丢了或到头），结束时松开所有键。"""

    def __init__(
        self,
        options: PondOptions,
        io: FishIO,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        find_text: FindText | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.options = options
        self.io = io
        self.ctx = FishCtx(io, should_stop, log, find_text, sleep, clock)
        self.reticle = ReticleVision()
        self.tracker = AimTracker()
        self.strategy = resolve_cast_strategy(options.cast_strategy)
        self.limits = PatrolLimits(options.no_catch_stop_min, options.max_minutes)
        self.patrol = LinePatrol(self.ctx, self._plan)
        self.aim_window = _AimWindow()
        self.target_quality = normalize_fish_target_quality(options.target_quality)
        self.bite_timeout = max(8.0, min(40.0, float(options.bite_timeout_s)))
        self.reel_timeout = max(15.0, min(60.0, float(options.reel_timeout_s)))
        self.skip_zones: list[SkipZone] = []  # 刚放弃过的位置，过一会儿再钓
        self.skip_fish_until = 0.0
        self.range_retry: RouteRecast | None = None  # 够不着的那条鱼：沿线走近一点再补抛一次
        self.last_bag_check_at = -999.0
        self.retract_attempts = 0
        self.stop_reason = ""
        self.casts = 0
        self.catches = 0
        self.gold_catches = 0
        self.eats = 0
        self.turnarounds = 0

    # ------------------------------------------------------------ 对外

    def summary(self) -> str:
        gold = f"（金边 {self.gold_catches}）" if self.gold_catches else ""
        extra = ""
        if self.turnarounds:
            extra += f"，掉头 {self.turnarounds} 次"
        if self.eats:
            extra += f"，吃了 {self.eats} 次东西"
        return f"钓到 {self.catches} 条{gold}，抛了 {self.casts} 竿{extra}"

    def run(self) -> None:
        try:
            self._run()
        except Stopped:
            self.stop_reason = ""
        finally:
            self.patrol.walking = False
            try:
                self.ctx.release_keys()
                self.io.left_up()
            finally:
                self.io.release_all()

    # ------------------------------------------------------------ 小工具

    def _stop(self, reason: str) -> None:
        self.stop_reason = reason
        self.ctx.log(reason)

    def _limit_reached(self) -> str:
        n = int(self.options.max_catches)
        if n > 0 and self.catches >= n:
            return f"已经钓到 {self.catches} 条，到了设定的条数，停下"
        return self.limits.reached(self.ctx.clock())

    def _plan_scene(self, scene: PondScene | None, frame: np.ndarray) -> LinePlan:
        if scene is None or scene.white_line_px < _MIN_LINE_PX:
            return plan_white_line(np.zeros(frame.shape[:2], np.uint8))
        return plan_white_line(scene.white_line_mask, preferred_side_sign=self.patrol.preferred_side_sign)

    def _plan(self, frame: np.ndarray) -> LinePlan:
        return self._plan_scene(segment_pond(frame), frame)

    @staticmethod
    def _water_of(scene: PondScene | None) -> np.ndarray | None:
        return scene.water_mask if scene is not None and scene.water_px >= _MIN_WATER_PX else None

    def _detect(
        self, frame: np.ndarray, scene: PondScene | None, exclude: tuple[float, float] | None = None
    ) -> list[FishShadow]:
        """没认出水面就不找鱼：草地、土路上的假鱼影没东西能筛掉。"""
        water = self._water_of(scene)
        if scene is None or water is None:
            return []
        return detect_inland_fish_shadows(frame, exclude_xy=exclude, line_mask=scene.white_line_mask, water_mask=water)

    def _candidates(self, frame: np.ndarray, scene: PondScene | None = None) -> list[FishShadow]:
        scene = scene or segment_pond(frame, refine_white_line=False)
        return filter_castable_inland_fishes(
            self._detect(frame, scene),
            target_quality=self.target_quality,
            skip_zones=self.skip_zones,
            now=self.ctx.clock(),
        )

    def _aim_detect(self, frame: np.ndarray, exclude: tuple[float, float] | None) -> list[FishShadow]:
        return self._detect(frame, segment_pond(frame, refine_white_line=False), exclude)

    def _skip(self, fish: FishShadow, ttl_s: float) -> None:
        self.skip_zones.append((fish.cx, fish.cy, self.ctx.clock() + ttl_s))

    def _shift_zones(self, dx: float = 0.0, dy: float = 0.0) -> None:
        self.skip_zones = shift_skip_zones(self.skip_zones, shift_dx=dx, shift_dy=dy, now=self.ctx.clock())

    def _confirm(self, fish: FishShadow) -> tuple[FishShadow, np.ndarray] | None:
        """停稳以后再看一帧，鱼还在才算。"""
        self.ctx.wait(FISH_CONFIRM_SETTLE_S)
        frame = self.ctx.capture()
        found = match_fish_shadow(
            self._candidates(frame), (fish.cx, fish.cy), max_distance=FISH_CONFIRM_MATCH_PX, is_gold=fish.is_gold
        )
        return None if found is None else (found, frame)

    def _next_ready(self) -> tuple[FishShadow, np.ndarray] | None:
        """站在原地，附近还有没有抛得到的鱼。"""
        frame = self.ctx.capture()
        scene = segment_pond(frame, refine_white_line=False)
        water = self._water_of(scene)
        for fish in self._candidates(frame, scene):
            if is_ready_to_cast_inland(fish, water_mask=water):
                return self._confirm(fish)
        return None

    def _recover_stamina(self) -> bool:
        if not self.options.auto_eat:
            self._stop("没有力气了，没开自动吃东西，停下")
            return False
        if self.ctx.eat():
            self.eats += 1
            return True
        self._stop("没有力气了，吃东西也没恢复（快捷栏里有食物吗？），停下")
        return False

    # ------------------------------------------------------------ 靠岸 / 回到白线

    def _approach_shore(self, target: FishShadow, frame: np.ndarray, water: np.ndarray | None) -> _Approach:
        """朝水边走到走不动（贴着空气墙），再重新找到那条鱼。已经在水边就不动。"""
        ctx = self.ctx
        shore = _measure_shore_distance_px((target.cx, target.cy), water)
        if shore is not None and shore <= SHORE_ALREADY_AT_EDGE_PX:
            return _Approach(target, frame)
        if shore is None and target.dist_to_player <= SHORE_APPROACH_CLOSE_FISH_PX:
            return _Approach(target, frame)
        keys = _choose_shore_approach_keys(target, water_mask=water)
        dx = dy = 0.0
        pulses = stalls = 0
        for i in range(SHORE_APPROACH_MAX_PULSES):
            ctx.hold_keys(keys, SHORE_APPROACH_FIRST_PULSE_S if i == 0 else SHORE_APPROACH_PULSE_S)
            ctx.wait(SHORE_APPROACH_SETTLE_S)
            prev, frame = frame, ctx.capture()
            sx, sy = _measure_ground_shift_px(prev, frame)
            dx, dy = dx + sx, dy + sy
            at = (target.cx + dx, target.cy + dy)
            if math.hypot(sx, sy) < SHORE_AIRWALL_STALL_PX:
                # 第一下常常只是在转身，没走动不算；要连着两下不动，或者走过以后确实到了水边
                stalls += 1
                edge = None
                if pulses:
                    edge = _measure_shore_distance_px(at, self._water_of(segment_pond(frame, refine_white_line=False)))
                if stalls >= SHORE_AIRWALL_CONFIRM_STREAK or (edge is not None and edge <= SHORE_ALREADY_AT_EDGE_PX):
                    break
                continue
            stalls = 0
            pulses += 1
            plan = self._plan(frame)
            if not plan.found or plan.dist_to_line_px > SHORE_APPROACH_MAX_LINE_DIST_PX:
                break
            if math.hypot(dx, dy) >= SHORE_APPROACH_MAX_DISPLACEMENT_PX:
                break
        ctx.wait(0.08)
        frame = ctx.capture()
        self._shift_zones(dx, dy)
        _trace(f"往水边靠了 {pulses} 步，画面挪了 {math.hypot(dx, dy):.0f} 像素")
        fishes = self._candidates(frame)
        found = match_fish_shadow(fishes, (target.cx + dx, target.cy + dy), max_distance=185.0, is_gold=target.is_gold)
        if found is None and fishes:
            found = next((f for f in fishes if is_ready_to_cast_inland(f)), fishes[0])
        return _Approach(found, frame, keys, pulses, dx, dy)

    def _return_to_line(self, approach: _Approach) -> None:
        """钓完往回走到白线上。"""
        ctx = self.ctx
        if not approach.keys or (approach.pulses <= 0 and math.hypot(approach.dx, approach.dy) < 15.0):
            return
        frame = ctx.capture()
        plan = self._plan(frame)
        if plan.found and plan.dist_to_line_px <= SHORE_RETURN_DONE_LINE_DIST_PX:
            return
        back = tuple(_OPPOSITE_KEY[k] for k in approach.keys)
        dx = dy = 0.0
        stalls = 0
        for i in range(min(SHORE_APPROACH_MAX_PULSES + 1, max(2, approach.pulses + 2))):
            ctx.hold_keys(back, SHORE_RETURN_FIRST_PULSE_S if i == 0 else SHORE_RETURN_PULSE_S)
            ctx.wait(SHORE_APPROACH_SETTLE_S)
            prev, frame = frame, ctx.capture()
            sx, sy = _measure_ground_shift_px(prev, frame)
            dx, dy = dx + sx, dy + sy
            plan = self._plan(frame)
            if plan.found and plan.dist_to_line_px <= SHORE_RETURN_DONE_LINE_DIST_PX:
                break
            stalls = stalls + 1 if math.hypot(sx, sy) < SHORE_AIRWALL_STALL_PX else 0
            if stalls >= SHORE_AIRWALL_CONFIRM_STREAK:
                break
        self._shift_zones(dx, dy)

    # ------------------------------------------------------------ 钓一条

    def _fish_target(self, target: FishShadow, *, recast_used: bool) -> tuple[str, str]:
        """瞄准 → 抛竿 → 拉线（最多原地补抛一次）。返回（caught / miss / cancelled / retry_route / stop，取消原因）。"""
        ctx = self.ctx
        flick = self.strategy.direct_first_move
        ctx.log(f"看到{'金边' if target.is_gold else ''}鱼影（{target.cx:.0f},{target.cy:.0f}），开始瞄准抛竿")
        while True:
            if flick:
                self.tracker.begin_flick(ctx, "pond")
            ocean_side, cancel_dir = infer_cancel_hint(target)
            started = ctx.clock()
            aim = aim_and_cast_reticle(
                ctx,
                self.reticle,
                initial_target=target,
                fish_detector=self._aim_detect,
                ocean_side=ocean_side,
                cancel_direction=cancel_dir,
                timeout_s=self.aim_window.timeout(target),
                target_quality=self.target_quality,
                tracker=self.tracker,
                verify_fish_before_release=self.strategy.verify_fish_before_release,
                predictive_lead=self.strategy.predictive_lead,
                direct_first_move=flick,
                unhide_upward_on_miss=True,
            )
            self.aim_window.observe(target, aim, ctx.clock() - started)
            if flick:
                self.tracker.finish_flick(ctx, aim)
            if aim.status == "cancelled":
                reason = aim.cancel_reason or "timeout"
                if reason == "out_of_range" and not recast_used:
                    return "retry_route", reason
                ctx.log(f"没瞄准（{reason}），跳过这条接着走")
                self._skip(target, SKIP_ZONE_OUT_OF_RANGE_TTL_S if reason == "out_of_range" else SKIP_ZONE_TTL_S)
                return "cancelled", reason
            gold = aim.target_is_gold
            if aim.status == "stamina":
                outcome, frame = "stamina", aim.frame
            else:
                res = finish_cast_and_reel(
                    ctx,
                    bite_timeout=self.bite_timeout,
                    reel_timeout=self.reel_timeout,
                    cast_idx=self.casts + 1,
                    red_roi=COAST_RED_LINE_ROI,
                    escape_check=make_escape_check(aim.drop_xy, gold_target=gold or self.target_quality == "gold_only"),
                )
                outcome, frame = res.outcome, res.frame
            if outcome == "stamina":
                if not self._recover_stamina():
                    return "stop", ""
                ctx.log("体力恢复了，原地再找刚才那条鱼")
                again = reacquire_nearby_fish(ctx, target, self._candidates)
                if again is None:
                    return "miss", ""
                target = again[0]
                continue
            self.casts += 1
            if outcome == "caught":
                self.catches += 1
                self.gold_catches += int(gold)
                self.limits.note_catch(ctx.clock())
                return "caught", ""
            if not recast_used and frame is not None and not self._limit_reached():
                again = reacquire_nearby_fish(
                    ctx, target, self._candidates, first_frame=frame, search_radius_px=RECAST_SEARCH_RADIUS_PX
                )
                if again is not None:
                    recast_used = True
                    ctx.log("附近还有鱼影，原地补抛一次")
                    target = again[0]
                    continue
            self._skip(target, SKIP_ZONE_TTL_S)
            return "miss", ""

    def _fish_session(self, fish: FishShadow, frame: np.ndarray, water: np.ndarray | None) -> bool:
        """靠岸 → 连着钓附近的鱼 → 回到白线。返回 False = 要停下（停止原因已经写好）。"""
        ctx = self.ctx
        retrying, self.range_retry = self.range_retry is not None, None
        if retrying:
            ctx.log("沿线走近了刚才够不着的那条鱼，再抛一次")
        approach = self._approach_shore(fish, frame, water)
        target = approach.target
        after = self._water_of(segment_pond(approach.frame, refine_white_line=False))
        if target is None or is_fish_separated_by_land_barrier(target, after):
            self._return_to_line(approach)
            self.skip_fish_until = ctx.clock() + 1.2
            return True
        origin = fish  # 越界时记的是在白线上看到它的位置，不是靠岸以后的
        chained = switches = 0
        while True:
            status, reason = self._fish_target(target, recast_used=retrying)
            retrying = False
            if status == "stop":
                return False
            self.patrol.restore_pitch_quick()
            if status == "retry_route":
                self._return_to_line(approach)
                self.range_retry = RouteRecast(origin, self.patrol.walk_seconds, ctx.clock())
                ctx.log("这条鱼够不着，接着沿白线走，走近了再抛")
                return True
            if status == "miss":
                self.skip_fish_until = ctx.clock() + 1.0
                break
            if status == "cancelled":
                found = self._next_ready() if switches < 1 and not self._limit_reached() else None
                if found is None:
                    self.skip_fish_until = ctx.clock() + inland_cancel_cooldown_s(reason)
                    break
                switches += 1
            else:
                chained += 1
                if chained >= MAX_CHAINED_SCHOOL_CATCHES or self._limit_reached():
                    break
                found = self._next_ready()
                if found is None:
                    break
            target = origin = found[0]
        self._return_to_line(approach)
        return True

    # ------------------------------------------------------------ 主循环

    def _check_hud(self, frame: np.ndarray, now: float) -> str:
        """界面上的事先处理。返回 ok 接着走 / again 重新截图 / stop 停下。"""
        ctx, patrol = self.ctx, self.patrol
        if now - self.last_bag_check_at >= 3.0:
            self.last_bag_check_at = now
            hit = ctx.find_any(frame, CENTER_TOAST_ROI, BAG_FULL_TEXTS)
            if hit is not None:
                self._stop(f"看到「{hit}」相关提示（背包满了、钓具出问题了或联机生机值用完了），停下")
                return "stop"
        if ctx.catch_bubble(frame):
            patrol.stop_walk()
            ctx.io.press_key(VK_SPACE)
            ctx.wait(0.45)
            return "again"
        if ctx.stamina_toast(frame):
            patrol.stop_walk()
            if not self._recover_stamina():
                return "stop"
            until = ctx.clock() + 1.8
            while ctx.clock() < until and not ctx.is_idle_hud(ctx.capture()):
                ctx.wait(0.15)
            return "again"
        if ctx.is_idle_hud(frame):
            self.retract_attempts = 0
            return "ok"
        patrol.sync_sprint(frame, now, want=False)
        patrol.stop_walk()
        ctx.wait(0.22)
        frame = ctx.capture()
        if ctx.catch_bubble(frame) or ctx.is_idle_hud(frame):
            return "again"
        if not ctx.is_cast_line_active(frame):
            ctx.log_every("hud-busy", "右下角工具栏暂时认不出来（可能在播动画或被界面挡住），等一下")
            ctx.wait(0.25)
            return "again"
        self.retract_attempts += 1
        ctx.log("鱼线还在水里，先收竿再接着走")
        if ctx.retract_cast_and_wait(timeout_s=2.6, retries=1):
            self.retract_attempts = 0
        elif self.retract_attempts >= 2:
            ctx.wait(1.2)
            self.retract_attempts = 0
        return "again"

    def _run(self) -> None:
        ctx, patrol = self.ctx, self.patrol
        problem = fish_models.models_ready(("fish", "reticle", "route"))
        if problem:
            self._stop(problem)
            return
        if not self.reticle.ready:
            self._stop("缺少准星模板（assets/fishing），没法钓鱼")
            return
        target = "不限条数" if self.options.max_catches <= 0 else f"钓 {self.options.max_catches} 条"
        end = "到头掉头" if self.options.turn_at_end else "到头就停"
        ctx.log(f"开始鱼塘巡逻钓鱼（{target}，{self.strategy.label}，白线{end}）")
        if not ctx.ensure_rod_equipped():
            self.stop_reason = "手上不是鱼竿，切换失败"
            return
        problem = patrol.startup()
        if problem:
            self._stop(problem)
            return
        ctx.log("找到白线了，沿线找鱼")
        self.limits.start(ctx.clock())

        while True:
            reason = self._limit_reached()
            if reason:
                self._stop(reason)
                return
            frame = ctx.capture()
            now = ctx.clock()
            hud = self._check_hud(frame, now)
            if hud == "stop":
                return
            if hud == "again":
                continue

            scene = segment_pond(frame)
            water = self._water_of(scene)
            castable = self._candidates(frame, scene) if scene is not None and now >= self.skip_fish_until else []
            if self.range_retry is not None:
                if self.range_retry.expired(patrol.walk_seconds, now):
                    self._skip(self.range_retry.target, SKIP_ZONE_OUT_OF_RANGE_TTL_S)
                    self.range_retry = None
                    castable = []
                else:
                    closer = self.range_retry.observe(castable, patrol.walk_seconds)
                    castable = [closer] if closer is not None else []
            ready = next((f for f in castable if is_ready_to_cast_inland(f, water_mask=water)), None)
            if ready is not None:
                patrol.stop_walk()
                patrol.sync_sprint(frame, now, want=False)
                confirmed = self._confirm(ready)
                if confirmed is not None:
                    if not self._fish_session(*confirmed, water):
                        return
                    continue

            status, moved_px = patrol.step(
                frame,
                self._plan_scene(scene, frame),
                now=now,
                loop_at_end=self.options.turn_at_end,
                has_fish_candidate=bool(castable) or self.range_retry is not None,
                enable_sprint=self.range_retry is None,
            )
            if status == "moved":
                self._shift_zones(dy=moved_px)
            elif status == "turned_around":
                self.turnarounds += 1
                self.skip_zones.clear()
                self.skip_fish_until = 0.0
                self.range_retry = None
            elif status == "line_lost":
                self._stop("看不到脚下的白线了，停下（白线有没有断、有没有被树冠或家具挡住？）")
                return
            elif status == "route_end":
                self._stop("走到白线尽头了，停下")
                return
