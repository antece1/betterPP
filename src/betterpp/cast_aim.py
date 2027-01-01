# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# - agent/coastal_vision.py：aim_and_cast_reticle 和它用到的落点伺服（_ReticleServo）、鱼影跟踪（_TrackedFish）、
#   松手前复核、取消时拖回陆地，CoastalAdaptiveTracker 里的倍率 / 甩狙部分（这里叫 AimTracker），抛竿方式表，RouteRecast
# - agent/flick_calibration.py：FlickTrial / GainHistory / FlickCalibration
# 改动：MaaFramework 的 runtime / adapter 换成 FishCtx；调试悬浮窗和训练样本没搬；用户停止走 Stopped 异常；
# 左键按不下去（input_busy）、瞄准时游戏切到后台左键松开了（left_lost）就放弃这次瞄准，不再挪鼠标。
"""按住左键瞄准抛竿：把落点（准星）挪到鱼影上，变成实线圈就松手。

两种抛竿方式（CAST_STRATEGY_SPECS）：
- center_recheck 落点复核微调：一步步挪过去，实线圈以后再截一帧确认鱼还在，偏了往鱼中心收一次再确认；
- flick_cast 甩狙：镜头锁住以后第一下直接甩到鱼影上，等落点停稳再纠偏，学到的鼠标倍率按分辨率存到本地。
星空街市不用这两种：准星变实线、往中心收一次就松手。
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median
from typing import Literal

import numpy as np

from betterpp.config import user_dir
from betterpp.fish_aim import (
    MICRO_SWEEP_OFFSETS,
    PLAYER_SCREEN_CENTER,
    AimResult,
    CastReticle,
    FishCtx,
    FishDetectFn,
    FishShadow,
    ReticleVision,
    match_fish_shadow,
    normalize_fish_target_quality,
    select_fish_shadows,
    split_reticle_move,
)

# 瞄准每一步的细节只进 Python 的 debug 日志，不刷屏
_trace = logging.getLogger(__name__).debug

_CAST_TARGET_SNAP_RADIUS = 210.0
_CAST_TARGET_CAMERA_SHIFT_REANCHOR_RADIUS = 460.0
_CAST_TARGET_HIT_RADIUS = 135.0
_COASTAL_CAST_VERIFY_RADIUS = 100.0  # Screen pixels at the normalized 1280x720 resolution.
_COASTAL_CAST_RECHECK_DRIFT = 40.0
_COASTAL_CAST_CENTER_MIN_OFFSET = 28.0
_COASTAL_CAST_CENTER_MAX_STEP = 30.0
_COASTAL_CAST_CENTER_STEP_FRACTION = 0.70
_COASTAL_CAST_CENTER_RECHECK_HEADROOM_S = 0.18
_CAST_AIM_STEP_SETTLE_S = 0.065
_CAST_DIRECT_SETTLE_S = 0.120
_CAST_DIRECT_SAMPLE_GAP_S = 0.030
_CAST_DIRECT_MAX_TRAVEL_ERROR = 0.25
_CAST_DIRECT_MAX_SAMPLES = 8
_CAST_RESPONSE_TIMEOUT_S = 0.45
_CAST_CHUNK_GAP_S = 0.012
_CAST_DIRECT_MIN_DISTANCE = 75.0
_CAST_DIRECT_NEAR_PX = 50.0
_CAST_DIRECT_DRIFT_PX = 8.0
GainPair = tuple[float | None, float | None]


class _LeftLost(Exception):
    """瞄准时游戏切到后台，左键已经被 FishCtx.capture 松开了。"""

    def __init__(self, frame: np.ndarray) -> None:
        super().__init__()
        self.frame = frame


def _grab(ctx: FishCtx) -> np.ndarray:
    """瞄准时截一帧；左键已经不按着了就抛 _LeftLost（再挪鼠标转的就是真的镜头了）。"""
    frame = ctx.capture()
    if not ctx.left_held:
        raise _LeftLost(frame)
    return frame


def _native_size(ctx: FishCtx) -> tuple[int, int] | None:
    if ctx.native is None:
        return None
    h, w = ctx.native.shape[:2]
    return (w, h)


# ====================================================================== 抛竿方式


@dataclass(frozen=True)
class CastStrategy:
    key: str
    label: str
    verify_fish_before_release: bool
    predictive_lead: bool
    direct_first_move: bool = False


DEFAULT_CAST_STRATEGY = "center_recheck"
CAST_STRATEGY_SPECS: dict[str, CastStrategy] = {
    s.key: s
    for s in (
        CastStrategy("center_recheck", "落点复核微调", verify_fish_before_release=True, predictive_lead=False),
        CastStrategy(
            "flick_cast", "甩狙", verify_fish_before_release=True, predictive_lead=False, direct_first_move=True
        ),
    )
}


def resolve_cast_strategy(raw: object) -> CastStrategy:
    """认不出的值当默认的「落点复核微调」。"""
    return CAST_STRATEGY_SPECS.get(str(raw or "").strip().lower(), CAST_STRATEGY_SPECS[DEFAULT_CAST_STRATEGY])


@dataclass
class RouteRecast:
    """Track a cancelled target while normal route steering continues, without issuing input."""

    target: FishShadow
    start_walk: float
    started_at: float
    start_distance: float = field(init=False)
    ready: bool = False

    def __post_init__(self) -> None:
        self.start_distance = self.target.dist_to_player

    def expired(self, walk: float, now: float) -> bool:
        # The wall-clock bound also covers pivots or a blocked patrol with no walking.
        return walk - self.start_walk >= 1.6 or now - self.started_at >= 4.0

    def observe(self, fishes: Iterable[FishShadow], walk: float) -> FishShadow | None:
        # Track across frames including turns. A missed detection does not end the retry.
        fish = match_fish_shadow(
            fishes,
            (self.target.cx, self.target.cy),
            max_distance=145.0,
            is_gold=self.target.is_gold,
        )
        if fish is None:
            return None
        self.target = fish
        # Compare distances in the patrol view, never against coordinates from the cast camera.
        self.ready = walk - self.start_walk >= 0.10 and self.start_distance - fish.dist_to_player >= 15.0
        return fish if self.ready else None


# ====================================================================== 甩狙倍率


# V1 could save gains inherited from failed casts. Never seed the new filter with them.
_CACHE_VERSION = 2


@dataclass
class FlickTrial:
    """One cast's adjusted gains are provisional until the final lock."""

    previous_candidates: dict[int, list[float]]
    values: list[float | None] = field(default_factory=lambda: [None, None])
    corrections: int = 0
    rejected: str = ""

    def motion(self, *, direct: bool, probing: bool, retry: bool) -> None:
        if not direct:
            self.corrections += 1
        if retry:
            self.rejected = "限幅重试"
        elif probing:
            self.rejected = "微扫探测"
        elif self.corrections > 3 and not self.rejected:
            self.rejected = "多次纠偏"


class GainHistory:
    """One sample per accepted cast per axis, never one vote per correction."""

    def __init__(self, seed: GainPair = (None, None)) -> None:
        self.samples: list[list[float]] = [[] if value is None else [value] for value in seed]

    def accept(self, axis: int, value: float, current: float) -> float:
        window = self.samples[axis]
        window.append(value)
        del window[:-5]
        if len(window) == 1:
            return value
        # Give established calibration less weight per new observation, and bound
        # even a large consistent shift to 8% of the previous accepted gain.
        weight = 0.25 if len(window) >= 4 else 0.5
        delta = (median(window) - current) * weight
        limit = current * 0.08
        return round(current + max(-limit, min(limit, delta)), 4)


class FlickCalibration:
    def __init__(self, key: tuple[Literal["coastal", "pond"], int, int], folder: Path | None = None) -> None:
        self.key = key
        mode, width, height = key
        self.path = (folder or user_dir() / "flick_calibration") / f"{mode}-{width}x{height}.json"
        self._saved: GainPair = (None, None)

    def load(self) -> GainPair | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != _CACHE_VERSION:
                return None
            x, y = data["x"], data["y"]
            for value in (x, y):
                if value is not None and (type(value) not in (float, int) or not 0.5 <= value <= 10.0):
                    return None
            if x is None and y is None:
                return None
            self._saved = (None if x is None else float(x), None if y is None else float(y))
            return self._saved
        except (OSError, ValueError, KeyError, RecursionError):
            return None

    def save(self, gain: tuple[float, float], observed: tuple[bool, bool]) -> bool:
        # Never promote a default or a previous cancelled cast on an unobserved axis.
        x = gain[0] if observed[0] else self._saved[0]
        y = gain[1] if observed[1] else self._saved[1]
        if (x, y) == self._saved:
            return True
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent,
                mode="w",
                encoding="utf-8",
                delete=False,
            ) as stream:
                tmp = Path(stream.name)
                json.dump({"version": _CACHE_VERSION, "x": x, "y": y}, stream, allow_nan=False)
            os.replace(tmp, self.path)
            tmp = None
            self._saved = (x, y)
            return True
        except (OSError, ValueError):
            return False
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass


@dataclass(frozen=True)
class _ReticleGain:
    """鼠标移动量 / 落点像素（1280x720），整次巡逻一直沿用。"""

    x: float
    y: float


class AimTracker:
    """一次巡逻里学到的倍率：普通瞄准直接用，甩狙另外按竿确认、存到本地。"""

    def __init__(self, calibration_dir: Path | None = None) -> None:
        self._calibration_dir = calibration_dir
        self._reticle_gain: _ReticleGain | None = None
        self._reticle_samples: tuple[int, int] = (0, 0)
        self._flick_cache: FlickCalibration | None = None
        self._flick_trial: FlickTrial | None = None
        self._gain_history = GainHistory()
        # 每个轴最多留最近两次纠偏算出来的倍率，跨竿也算
        self._correction_gain: dict[int, list[float]] = {}
        self._flick_overshoots = 0

    def begin_flick(self, ctx: FishCtx, mode: Literal["coastal", "pond"]) -> None:
        """Load once per capture geometry, after the first real screenshot."""
        if self._flick_trial is not None:
            # An interrupted cast may not have reached finish_flick.
            self._correction_gain = self._flick_trial.previous_candidates
        size = _native_size(ctx)
        key = (mode, *size) if size is not None else None
        if key != (self._flick_cache.key if self._flick_cache else None):
            self._flick_cache = FlickCalibration(key, self._calibration_dir) if key is not None else None
            self._correction_gain.clear()
            self._flick_overshoots = 0
            self._reticle_gain = None
            self._reticle_samples = (0, 0)
            saved = self._flick_cache.load() if self._flick_cache else None
            self._gain_history = GainHistory(saved or (None, None))
            if saved is not None:
                x, y = saved
                self._reticle_gain = _ReticleGain(x or 3.2, y or 3.2)
                self._reticle_samples = (int(x is not None), int(y is not None))
                _trace(f"甩狙已加载本地校准倍率：{self.reticle_gain}。")
        self._flick_trial = FlickTrial({k: v.copy() for k, v in self._correction_gain.items()})

    def finish_flick(self, ctx: FishCtx, result: AimResult) -> None:
        trial, self._flick_trial = self._flick_trial, None
        if trial is None:
            return
        cache = self._flick_cache
        reason = trial.rejected
        if cache is not None and _native_size(ctx) != cache.key[1:]:
            reason = "分辨率改变"
        if result.status != "hit_cast" or reason:
            self._correction_gain = trial.previous_candidates
            _trace(
                f"甩狙跳过学习（{result.cancel_reason or reason or result.status}），"
                f"保留稳定倍率 {self.reticle_gain or (3.2, 3.2)}。"
            )
            return
        x, y = trial.values
        if x is None and y is None:
            return
        before = self.reticle_gain or (3.2, 3.2)
        observed = (x is not None, y is not None)
        stable = (
            self._gain_history.accept(0, x, before[0]) if x is not None else before[0],
            self._gain_history.accept(1, y, before[1]) if y is not None else before[1],
        )
        self.record_reticle_gain(*stable, observed=observed)
        _trace(f"甩狙稳定倍率：{before} → {stable}，本竿纠偏 {trial.corrections} 次。")
        if cache is not None and not cache.save(stable, observed):
            _trace("甩狙倍率缓存写入失败，本次任务继续使用内存校准。")

    def direct_confidence(self, ex: float, ey: float) -> int:
        """An unobserved minor axis must not throttle an otherwise calibrated cast."""
        sx, sy = self._reticle_samples
        significant = max(6.0, 0.2 * max(abs(ex), abs(ey)))
        return min(sx if abs(ex) >= significant else 2, sy if abs(ey) >= significant else 2)

    def direct_fraction(self, ex: float, ey: float) -> float:
        confidence = self.direct_confidence(ex, ey)
        if confidence == 0:
            return 0.78
        return 0.84 if confidence == 1 else 1.0

    def confirm_correction_gain(self, axis: int, observed: float) -> float | None:
        """Pair similar corrections on the same axis, even across casts."""
        samples = self._correction_gain.setdefault(axis, [])
        for previous in reversed(samples):
            if abs(observed - previous) <= 0.18 * min(observed, previous):
                samples.clear()
                return min(previous, observed)
        samples.append(observed)
        del samples[:-2]
        return None

    def axis_calibrated(self, axis: int) -> bool:
        return self._reticle_samples[axis] > 0

    def clear_correction_gain(self, axis: int) -> None:
        self._correction_gain.pop(axis, None)

    def record_flick_result(self, *, overshot: bool) -> None:
        self._flick_overshoots = self._flick_overshoots + 1 if overshot else 0

    @property
    def flick_overran(self) -> bool:
        return self._flick_overshoots > 0

    def allow_flick(self) -> bool:
        """After two consecutive overshoots, use a segmented approach for one cast."""
        if self._flick_overshoots < 2:
            return True
        self._flick_overshoots = 0
        self._correction_gain.clear()
        if self._flick_trial is not None:
            self._flick_trial.previous_candidates.clear()
            self._flick_trial.rejected = "过冲回退"
        self._reticle_samples = (0, 0)
        return False

    @property
    def flick_trial(self) -> FlickTrial | None:
        return self._flick_trial

    @property
    def reticle_gain(self) -> tuple[float, float] | None:
        gain = self._reticle_gain
        return (gain.x, gain.y) if gain is not None else None

    def record_reticle_gain(
        self,
        gain_x: float,
        gain_y: float,
        *,
        observed: tuple[bool, bool] = (True, True),
    ) -> None:
        """Persist bounded horizontal/vertical reticle gain across casts."""
        gain = _ReticleGain(
            x=round(max(0.5, min(10.0, float(gain_x))), 4),
            y=round(max(0.5, min(10.0, float(gain_y))), 4),
        )
        if self._flick_trial is not None:
            # The servo already owns the live correction. Do not publish it yet.
            if observed[0]:
                self._flick_trial.values[0] = gain.x
            if observed[1]:
                self._flick_trial.values[1] = gain.y
            return
        x, y = self._reticle_samples
        self._reticle_samples = (min(2, x + int(observed[0])), min(2, y + int(observed[1])))
        self._reticle_gain = gain


# ====================================================================== 鱼影跟踪 / 落点伺服


def _fish_tracking_radius(dt: float) -> float:
    return max(75.0, min(145.0, 55.0 + 180.0 * max(0.0, dt)))


@dataclass
class _ReticleHistory:
    prev_ret: CastReticle | None = None
    prev_move: tuple[int, int] | None = None

    def predict_hint(self, gain_x: float, gain_y: float) -> tuple[int, int] | None:
        ret = self.prev_ret
        if ret is None or ret.state not in ("hit", "miss"):
            return None
        move = self.prev_move
        if move is not None:
            return (
                round(ret.cx + move[0] / max(gain_x, 1.0)),
                round(ret.cy + move[1] / max(gain_y, 1.0)),
            )
        return (ret.cx, ret.cy)

    def motion_sample(self, curr_ret: CastReticle) -> tuple[int, int, int, int] | None:
        if self.prev_ret is None or self.prev_move is None:
            return None
        return (
            self.prev_move[0],
            self.prev_move[1],
            curr_ret.cx - self.prev_ret.cx,
            curr_ret.cy - self.prev_ret.cy,
        )

    def record(self, ret: CastReticle, move: tuple[int, int]) -> None:
        self.prev_ret = ret
        self.prev_move = move

    def clear(self) -> None:
        self.prev_ret = None
        self.prev_move = None


def _ai_conf_of(fish: FishShadow) -> float | None:
    if fish.source in ("ai_fish", "ai_gold"):
        return round(float(fish.peak_contrast) / 100.0, 3)
    return None


@dataclass(frozen=True)
class _TrackedFish:
    """Immutable snapshot of the active aiming target, velocity estimate, and sync state."""

    x: float
    y: float
    area: int
    is_gold: bool
    source: str
    box: tuple[int, int, int, int]
    conf: float | None
    last_seen_at: float
    vx: float = 0.0
    vy: float = 0.0
    vel_samples: int = 0
    first_live_snap: bool = True
    first_snap_miss_streak: int = 0
    live_synced: bool = False

    @classmethod
    def from_initial(cls, fish: FishShadow, now: float) -> _TrackedFish:
        return cls(
            x=fish.cx,
            y=fish.cy,
            area=int(fish.area_px),
            is_gold=bool(fish.is_gold),
            source=fish.source,
            box=fish.box,
            conf=_ai_conf_of(fish),
            last_seen_at=now,
            first_live_snap=True,
            live_synced=False,
        )

    @classmethod
    def from_live(cls, fish: FishShadow, now: float) -> _TrackedFish:
        return cls(
            x=fish.cx,
            y=fish.cy,
            area=int(fish.area_px),
            is_gold=bool(fish.is_gold),
            source=fish.source,
            box=fish.box,
            conf=_ai_conf_of(fish),
            last_seen_at=now,
            first_live_snap=False,
            live_synced=True,
        )

    def updated_from_match(
        self,
        fish: FishShadow,
        now: float,
        *,
        preserve_metadata: bool = False,
    ) -> _TrackedFish:
        dt = now - self.last_seen_at
        vx, vy, samples = self.vx, self.vy, self.vel_samples
        if 0.04 <= dt <= 0.60:
            inst_vx = (fish.cx - self.x) / dt
            inst_vy = (fish.cy - self.y) / dt
            if math.hypot(inst_vx, inst_vy) <= 220.0:
                vx = 0.50 * vx + 0.50 * inst_vx
                vy = 0.50 * vy + 0.50 * inst_vy
                samples += 1
        return _TrackedFish(
            x=fish.cx,
            y=fish.cy,
            area=max(self.area, int(fish.area_px)),
            is_gold=self.is_gold if preserve_metadata else (self.is_gold or fish.is_gold),
            source=self.source if preserve_metadata else fish.source,
            box=self.box if preserve_metadata else fish.box,
            conf=self.conf if preserve_metadata else _ai_conf_of(fish),
            last_seen_at=now,
            vx=vx,
            vy=vy,
            vel_samples=samples,
            first_live_snap=self.first_live_snap if preserve_metadata else False,
            first_snap_miss_streak=self.first_snap_miss_streak if preserve_metadata else 0,
            live_synced=self.live_synced if preserve_metadata else True,
        )

    def with_cleared_velocity(self) -> _TrackedFish:
        return replace(self, vx=0.0, vy=0.0, vel_samples=0)

    def decay_velocity(self, now: float) -> _TrackedFish:
        if (now - self.last_seen_at) <= 0.60:
            return self
        vx = self.vx * 0.4
        vy = self.vy * 0.4
        if math.hypot(vx, vy) < 15.0:
            return replace(self, vx=0.0, vy=0.0, vel_samples=0)
        return replace(self, vx=vx, vy=vy)

    def lead_offset(self, *, enabled: bool) -> tuple[float, float]:
        if not enabled or self.vel_samples < 2:
            return (0.0, 0.0)
        speed = math.hypot(self.vx, self.vy)
        if speed < 26.0:
            return (0.0, 0.0)
        lead_dist = min(42.0, speed * 0.45)
        return ((self.vx / speed) * lead_dist, (self.vy / speed) * lead_dist)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass(frozen=True)
class _AwaitingTarget:
    """No initial target was provided; waiting for the first aiming-camera fish scan."""


@dataclass(frozen=True)
class _ApproachTarget:
    """Closed-loop coarse-to-fine servoing toward a tracked fish target."""

    target: _TrackedFish
    clamped_streak: int = 0


@dataclass(frozen=True)
class _MicroProbing:
    """6-direction hex micro-probe around a dashed on-target candidate."""

    target: _TrackedFish
    anchor: tuple[float, float]
    scale: float
    step: int = 0
    stuck_steps: int = 0


_AimPhase = _AwaitingTarget | _ApproachTarget | _MicroProbing


def _phase_target(phase: _AimPhase) -> _TrackedFish | None:
    if isinstance(phase, (_ApproachTarget, _MicroProbing)):
        return phase.target
    return None


def _phase_first_live_snap(phase: _AimPhase) -> bool:
    if isinstance(phase, (_ApproachTarget, _MicroProbing)):
        return phase.target.first_live_snap
    return isinstance(phase, _AwaitingTarget)


@dataclass(frozen=True)
class _NudgeHit:
    ret: CastReticle
    frame: np.ndarray
    rolled_back: bool


@dataclass(frozen=True)
class _NudgeSlipped:
    last_frame: np.ndarray


_NudgeOutcome = _NudgeHit | _NudgeSlipped


def _accept_any_reticle(_ret: CastReticle) -> bool:
    return True


class _ReticleServo:
    """Encapsulates mouse-delta -> screen-pixel gain calibration, clamping, and reticle moves."""

    def __init__(self, tracker: AimTracker, vertical_scale: float, *, flick: bool = False) -> None:
        self.flick = flick
        # A long or short first move alone does not prove that sensitivity changed.
        # Require agreement from the next independent correction in this cast.
        self._gain_candidate: dict[int, tuple[int, float]] = {}
        self._sample_consumed = False
        self._tracker = tracker
        self._vertical_scale = float(vertical_scale)
        self._history = _ReticleHistory()
        # Verified from live SeizeInput telemetry: ~3.5-4.5 mouse counts per 1280x720 reticle px.
        # Start slightly conservative (3.2) on cast #1, self-calibrate on observed displacement,
        # and reuse the learned per-PC ratio across subsequent casts via `tracker`.
        saved_gain = tracker.reticle_gain
        if saved_gain is not None:
            self.gain_x = float(saved_gain[0])
            self.gain_y = float(saved_gain[1]) / self._vertical_scale
            self.calibrated = True
        else:
            self.gain_x = 3.2
            self.gain_y = 3.2 / self._vertical_scale
            self.calibrated = False

    def predict_hint(self) -> tuple[int, int] | None:
        return self._history.predict_hint(self.gain_x, self.gain_y)

    def clear_history(self) -> None:
        self._history.clear()
        self._gain_candidate.clear()

    def calibrate(self, ret: CastReticle, *, direct: bool = False) -> None:
        motion_sample = self._history.motion_sample(ret)
        if motion_sample is None or self._sample_consumed:
            return
        self._sample_consumed = True
        sent_dx, sent_dy, drx, dry = motion_sample

        def learn(axis: int, sent: int, delta: int, gain: float) -> float | None:
            if abs(sent) < 40 or (self.flick and (abs(sent) < 60 or ret.state == "red")):
                return None
            if abs(delta) < (12 if self.flick else 6):
                # A substantial command with no travel may have hit the cast limit.
                # Unlike a tiny adjustment, it invalidates the earlier estimate.
                self._gain_candidate.pop(axis, None)
                return None
            candidate = self._gain_candidate.pop(axis, None)
            observed = sent / delta
            if not 0.35 <= observed <= 12.0:
                return None
            # Reject delayed input and travel clipped at the cast boundary independently
            # per axis. Retain the motion history for clamp detection.
            expected = sent / gain
            tolerance = max(8.0, abs(expected) * _CAST_DIRECT_MAX_TRAVEL_ERROR)
            if (direct or self.flick) and abs(delta - expected) > tolerance:
                if not self.flick or abs(delta) < 20:
                    return None
                if direct:
                    if 0.5 * gain <= observed <= 2 * gain:
                        self._gain_candidate[axis] = (sent, observed)
                    return None
                if candidate is not None:
                    first_sent, first_gain = candidate
                    same_direction = first_sent * sent > 0
                    if same_direction == (first_gain > gain) and abs(first_gain - observed) <= first_gain * 0.10:
                        self._tracker.clear_correction_gain(axis)
                        weight = 0.8 if first_gain > gain else 0.95
                        return gain + weight * (min(first_gain, observed) - gain)
                # The camera can still pan on the first move. Learn from two regular
                # corrections instead of requiring either to agree with that move.
                scale = self._vertical_scale if axis else 1.0
                normalized = observed * scale
                if abs(sent) >= 120 and 0.5 <= normalized <= 10.0:
                    confirmed = self._tracker.confirm_correction_gain(axis, normalized)
                    if confirmed is not None:
                        # High ratios near the cast boundary can be transient. Once
                        # calibrated, don't let two clipped steps replace a good gain.
                        weight = 0.25 if self._tracker.axis_calibrated(axis) else 0.8
                        return gain + weight * (confirmed / scale - gain)
                return None
            if self.flick and direct and abs(sent) < 120:
                return None
            if not direct:
                self._tracker.clear_correction_gain(axis)
            # Restore the original servo's response on the locked camera. Keep
            # first-move observations conservative during the camera transition.
            weight = 0.20 if self.flick and direct else 0.45
            return (1.0 - weight) * gain + weight * observed

        gx = learn(0, sent_dx, drx, self.gain_x)
        gy = learn(1, sent_dy, dry, self.gain_y)
        if gx is not None or gy is not None:
            self.gain_x = gx if gx is not None else self.gain_x
            self.gain_y = gy if gy is not None else self.gain_y
            self.calibrated = True
            self._tracker.record_reticle_gain(
                self.gain_x,
                self.gain_y * self._vertical_scale,
                observed=(gx is not None, gy is not None),
            )

    def response(self, ret: CastReticle) -> tuple[float, float, float] | None:
        """Background animation is not evidence of movement along the commanded axis."""
        sample = self._history.motion_sample(ret)
        if sample is None or self._sample_consumed:
            return None
        dx, dy, rx, ry = sample
        ex, ey = dx / self.gain_x, dy / self.gain_y
        travel = math.hypot(ex, ey)
        if travel < 10.0:
            return None
        progress = (rx * ex + ry * ey) / travel
        return travel, math.hypot(rx, ry), progress

    def awaiting_response(self, ret: CastReticle, *, near: bool = False) -> bool:
        sample = self.response(ret)
        if sample is None:
            return False
        travel, _, progress = sample
        threshold = min(4.0, travel * 0.25) if near else min(8.0, travel * 0.35)
        return progress < threshold

    def response_detail(self, ret: CastReticle, count: int) -> str:
        sample = self.response(ret)
        prev = self._history.prev_ret
        if sample is None or prev is None:
            return ""
        travel, actual, progress = sample
        return (
            f"落点 ({prev.cx},{prev.cy}) → ({ret.cx},{ret.cy})，预计 {travel:.1f}px，"
            f"实际 {actual:.1f}px，沿输入方向 {progress:.1f}px，采样 {count} 次，"
            f"疑似移动受限={'是' if self.is_clamped(ret) else '否'}"
        )

    def crossed_target(self, ret: CastReticle, target: _TrackedFish) -> bool:
        prev = self._history.prev_ret
        if prev is None:
            return False
        return any(
            (before - aim) * (after - aim) < 0 and abs(after - aim) > _CAST_DIRECT_DRIFT_PX
            for before, after, aim in ((prev.cx, ret.cx, target.x), (prev.cy, ret.cy, target.y))
        )

    def is_clamped(self, ret: CastReticle) -> bool:
        motion_sample = self._history.motion_sample(ret)
        if motion_sample is None:
            return False
        sent_dx, sent_dy, drx, dry = motion_sample
        return math.hypot(sent_dx, sent_dy) >= 90.0 and math.hypot(drx, dry) < 6.0

    def has_motion_sample(self, ret: CastReticle) -> bool:
        return self._history.motion_sample(ret) is not None

    def send_single(
        self,
        ctx: FishCtx,
        ret: CastReticle,
        dx: int,
        dy: int,
    ) -> None:
        self._sample_consumed = False
        self._history.record(ret, (dx, dy))
        ctx.camera(dx, dy)

    def send_split(
        self,
        ctx: FishCtx,
        ret: CastReticle,
        dx: int,
        dy: int,
        *,
        between_chunks: Callable[[], None] | None = None,
    ) -> None:
        self._history.clear()
        self._sample_consumed = False
        chunks = split_reticle_move(dx, dy, max_dx_chunk=460 if between_chunks else None)
        for index, (step_dx, step_dy) in enumerate(chunks):
            if index and between_chunks is not None:
                between_chunks()
            if ctx.camera(step_dx, step_dy) is False:
                # The requested total no longer describes the cursor displacement.
                self._gain_candidate.clear()
                return
        self._history.record(ret, (dx, dy))

    def approach_move(
        self,
        ret: CastReticle,
        aim_x: float,
        aim_y: float,
        dist: float,
        *,
        direct: bool = False,
        center: bool = False,
    ) -> tuple[int, int]:
        ex = aim_x - ret.cx
        ey = aim_y - ret.cy
        if direct and dist > _CAST_DIRECT_MIN_DISTANCE:
            # Use one feedback interval, even if the vertical input needs splitting.
            # Budget more chunks only after observing the relevant axes. Keep the
            # single-input limits separate from the total travel budget.
            dx, dy = ex * self.gain_x, ey * self.gain_y
            fraction = self._tracker.direct_fraction(ex, ey)
            # On high-sensitivity devices retain a margin while reversing overshoot.
            if self._tracker.flick_overran:
                fraction = min(fraction, 0.90)
            budget = (4, 7, 10)[self._tracker.direct_confidence(ex, ey)]
            limit = max(abs(dx) / (budget * 460), abs(dy) / (budget * 260))
            if limit > 1.0:
                fraction = min(fraction, 1.0 / limit)
            return round(dx * fraction), round(dy * fraction)

        # Coarse-to-fine approach: take brisk steps while far (>150 px), then smoothly
        # brake into fine micro-steps as the reticle nears the fish so it settles near
        # center instead of overshooting past the fish onto the seaward side.
        if dist > 150.0:
            scale_boost = 0.92 if ret.state == "red" else 0.85
            max_dx = 460 if ret.state == "red" else 320
            max_dy = 250 if ret.state == "red" else 210
        elif dist > 75.0:
            scale_boost = 0.68
            max_dx = 260
            max_dy = 180
        else:
            scale_boost = 0.85 if center else 0.55
            max_dx = 160
            max_dy = 125
        if not self.calibrated:
            scale_boost = min(scale_boost, 0.78)
            max_dx = min(max_dx, 360)
        dx = int(max(-max_dx, min(max_dx, round(ex * self.gain_x * scale_boost))))
        # Note: relative_camera caps |dy| <= 300; stay safely within +-260.
        dy = int(max(-max_dy, min(max_dy, round(ey * self.gain_y * scale_boost))))
        if dx == 0 and abs(ex) >= 5.0:
            dx = 24 if ex > 0 else -24
        if dy == 0 and abs(ey) >= 5.0:
            dy = 24 if ey > 0 else -24
        return (dx, dy)

    def probe_move(self, ret: CastReticle, phase: _MicroProbing) -> tuple[int, int]:
        off_x, off_y = MICRO_SWEEP_OFFSETS[phase.step - 1]
        probe_x = phase.anchor[0] + off_x * phase.scale
        probe_y = phase.anchor[1] + off_y * phase.scale
        dx = int(max(-320, min(320, round((probe_x - ret.cx) * self.gain_x))))
        dy = int(max(-220, min(220, round((probe_y - ret.cy) * self.gain_y))))
        return (dx, dy)

    def try_nudge_with_rollback(
        self,
        ctx: FishCtx,
        ret: CastReticle,
        dx: int,
        dy: int,
        *,
        detect_reticle: Callable[[np.ndarray, tuple[int, int] | None], CastReticle | None],
        accept_post: Callable[[CastReticle], bool] = _accept_any_reticle,
        accept_back: Callable[[CastReticle], bool] = _accept_any_reticle,
    ) -> _NudgeOutcome:
        """Apply a bounded solid-lock nudge and step back immediately if it slips off solid."""
        self.send_single(ctx, ret, dx, dy)
        ctx.wait(0.065)
        post = _grab(ctx)
        post_hint = (
            round(ret.cx + dx / max(self.gain_x, 1.0)),
            round(ret.cy + dy / max(self.gain_y, 1.0)),
        )
        post_ret = detect_reticle(post, post_hint)
        if post_ret is not None and post_ret.state == "hit" and accept_post(post_ret):
            return _NudgeHit(ret=post_ret, frame=post, rolled_back=False)

        ctx.camera(-dx, -dy)
        ctx.wait(0.065)
        back = _grab(ctx)
        back_ret = detect_reticle(back, (ret.cx, ret.cy))
        if back_ret is not None and back_ret.state == "hit" and accept_back(back_ret):
            return _NudgeHit(ret=back_ret, frame=back, rolled_back=True)
        # The inverse input is not represented by the original nudge sample.
        self.clear_history()
        return _NudgeSlipped(last_frame=back)


@dataclass
class _CastResponse:
    """Track one outstanding move, independently of camera animation and prior moves."""

    deadline: float
    near: bool
    samples: int = 0
    first_pixels: np.ndarray | None = None
    frame_updated: bool = False

    def observe(self, frame: np.ndarray) -> None:
        self.samples += 1
        if self.frame_updated:
            return
        pixels = frame[::16, ::16]
        if self.first_pixels is None:
            self.first_pixels = pixels.copy()  # Capture buffers can be reused.
        elif not np.array_equal(self.first_pixels, pixels):
            self.frame_updated = True


@dataclass
class _AimEvidence:
    """一次瞄准里看到的：最近一帧、落点、最好的圈（写日志用）。"""

    last_frame: np.ndarray
    last_ret: CastReticle | None = None
    drop_xy: tuple[int, int] | None = None
    best_ring_diag: tuple[float, int, int] = (0.0, 99, 0)
    rejected_sources: list[str] = field(default_factory=list)

    def observe_reticle(self, ret: CastReticle) -> None:
        if ret.state not in ("hit", "miss"):
            return
        self.drop_xy = (ret.cx, ret.cy)
        if ret.coverage > self.best_ring_diag[0] or (
            abs(ret.coverage - self.best_ring_diag[0]) < 0.02 and ret.transitions < self.best_ring_diag[1]
        ):
            self.best_ring_diag = (ret.coverage, ret.transitions, ret.inner_bright)

    def record_hit(self, frame: np.ndarray, ret: CastReticle) -> None:
        self.last_frame = frame
        self.drop_xy = (ret.cx, ret.cy)

    def build_result(
        self,
        status: str,
        frame: np.ndarray | None,
        *,
        cancel_reason: str | None = None,
        target: _TrackedFish | None = None,
        clear_target_source: bool = False,
    ) -> AimResult:
        return AimResult(
            status,
            frame,
            self.drop_xy,
            cancel_reason=cancel_reason,
            target_source=None if (target is None or clear_target_source) else target.source,
            rejected_sources=tuple(self.rejected_sources),
            target_is_gold=target.is_gold if target is not None else False,
        )


@dataclass(frozen=True)
class _ExitHitLocked:
    ret: CastReticle
    aim_frame: np.ndarray
    target: _TrackedFish | None


@dataclass(frozen=True)
class _ExitNeedCancelPull:
    reason: str
    abort_triggered: bool
    target: _TrackedFish | None


@dataclass(frozen=True)
class _ExitStaminaExhausted:
    frame: np.ndarray


_LoopExit = _ExitHitLocked | _ExitNeedCancelPull | _ExitStaminaExhausted


@dataclass(frozen=True)
class _ReleaseCastNow:
    frame: np.ndarray
    target: _TrackedFish | None
    clear_target_source: bool = False


@dataclass(frozen=True)
class _ReleaseCancelled:
    reason: str
    on_red: bool
    target: _TrackedFish | None


@dataclass(frozen=True)
class _ReleaseStamina:
    frame: np.ndarray


_ReleasePlan = _ReleaseCastNow | _ReleaseCancelled | _ReleaseStamina


def _refresh_phase_from_scan(
    phase: _AwaitingTarget | _ApproachTarget | _MicroProbing,
    ret: CastReticle,
    all_fishes: list[FishShadow],
    now_t: float,
    *,
    track_coastal_target: bool,
    quality_policy: str,
    ctx: FishCtx,
) -> _AimPhase:
    """Update the tracked fish target and velocity estimate from a locked-camera scan."""
    fishes = select_fish_shadows(all_fishes, quality_policy)
    current = _phase_target(phase)
    prev_clamped = phase.clamped_streak if isinstance(phase, _ApproachTarget) else 0
    snap_miss_updated = current

    if track_coastal_target and current is not None:
        xy = (current.x, current.y)
        dt_f = now_t - current.last_seen_at
        radius = _CAST_TARGET_SNAP_RADIUS if current.first_live_snap else _fish_tracking_radius(dt_f)
        matched = match_fish_shadow(fishes, xy, max_distance=radius, is_gold=current.is_gold)
        if matched is None and current.first_live_snap:
            # Entering LMB aiming pans/zooms the camera, which can shift edge/corner
            # pre-aim targets by > _CAST_TARGET_SNAP_RADIUS toward screen center.
            # If the stale pre-aim neighborhood stays empty for 2 consecutive frames
            # while a quality-compatible live fish is visible on the locked aiming
            # camera, re-anchor instead of clamping onto stale corner coordinates.
            next_miss = current.first_snap_miss_streak + 1
            if next_miss >= 2:
                require_gold_reanchor = current.is_gold or quality_policy == "gold_only"
                reanchor = match_fish_shadow(
                    fishes,
                    xy,
                    max_distance=_CAST_TARGET_CAMERA_SHIFT_REANCHOR_RADIUS,
                    is_gold=True if require_gold_reanchor else None,
                )
                if reanchor is not None:
                    matched = reanchor
                    prev_clamped = 0
                    snap_miss_updated = replace(current, first_snap_miss_streak=0)
                    _trace(
                        f"抛竿态镜头偏移较大，已重锚至当前画面鱼影（{int(reanchor.cx)},{int(reanchor.cy)}）继续瞄准。"
                    )
                else:
                    snap_miss_updated = replace(current, first_snap_miss_streak=next_miss)
            else:
                snap_miss_updated = replace(current, first_snap_miss_streak=next_miss)
        elif matched is not None:
            snap_miss_updated = replace(current, first_snap_miss_streak=0)
        if matched is None and current.is_gold and not current.first_live_snap:
            # The gold outline can flicker. Keep a close match without changing its grade.
            matched = match_fish_shadow(all_fishes, xy, max_distance=55.0)
        fishes = [matched] if matched is not None else []
        # Keep steering toward the last known target coordinates when live detection
        # momentarily drops (faint dusk fish, reticle occluding the fish before
        # first_live_snap, or surf shimmer): if the fish is still there, the reticle
        # will lock solid and cast; if it truly swam away, micro-probe/clamping cancels.

    next_phase: _AimPhase = phase
    if fishes:
        if _phase_first_live_snap(phase):
            # The coastal path has already matched the live detection to the
            # pre-aim target.
            picked = min(
                fishes,
                key=lambda f: (0 if f.is_gold else 1, math.hypot(f.cx - ret.cx, f.cy - ret.cy)),
            )
            live_target = _TrackedFish.from_live(picked, now_t)
            if isinstance(phase, _MicroProbing):
                next_phase = replace(phase, target=live_target)
            else:
                next_phase = _ApproachTarget(target=live_target, clamped_streak=prev_clamped)
        elif snap_miss_updated is not None:
            if quality_policy == "gold_priority" and not snap_miss_updated.is_gold and fishes[0].is_gold:
                next_phase = _ApproachTarget(
                    target=_TrackedFish.from_live(fishes[0], now_t),
                    clamped_streak=prev_clamped,
                )
            else:
                tx, ty = snap_miss_updated.x, snap_miss_updated.y
                nearest = min(fishes, key=lambda f: math.hypot(f.cx - tx, f.cy - ty))
                dt_f = now_t - snap_miss_updated.last_seen_at
                max_jump = _fish_tracking_radius(dt_f)
                if math.hypot(nearest.cx - tx, nearest.cy - ty) <= max_jump:
                    updated = snap_miss_updated.updated_from_match(nearest, now_t)
                    if isinstance(phase, _MicroProbing):
                        next_phase = replace(phase, target=updated)
                    else:
                        next_phase = _ApproachTarget(target=updated, clamped_streak=prev_clamped)
                elif ret.state == "red":
                    next_phase = _ApproachTarget(
                        target=_TrackedFish.from_live(fishes[0], now_t),
                        clamped_streak=prev_clamped,
                    )
                elif isinstance(phase, _MicroProbing):
                    next_phase = replace(phase, target=snap_miss_updated)
                else:
                    next_phase = _ApproachTarget(target=snap_miss_updated, clamped_streak=prev_clamped)
        else:
            next_phase = _ApproachTarget(target=_TrackedFish.from_live(fishes[0], now_t))
    elif quality_policy == "gold_only" and snap_miss_updated is not None and all_fishes:
        # Keep tight continuity tracking (<= 75 px) on an already-confirmed gold fish
        # if its golden rim momentarily flickers out for a single frame, without jumping
        # to unrelated ordinary fish elsewhere in the ocean.
        tx, ty = snap_miss_updated.x, snap_miss_updated.y
        nearest_any = min(all_fishes, key=lambda f: math.hypot(f.cx - tx, f.cy - ty))
        updated_gold = (
            snap_miss_updated.updated_from_match(nearest_any, now_t, preserve_metadata=True)
            if math.hypot(nearest_any.cx - tx, nearest_any.cy - ty) <= 75.0
            else snap_miss_updated
        )
        if isinstance(phase, _MicroProbing):
            next_phase = replace(phase, target=updated_gold)
        else:
            next_phase = _ApproachTarget(target=updated_gold, clamped_streak=prev_clamped)
    elif snap_miss_updated is not None:
        if isinstance(phase, _MicroProbing):
            next_phase = replace(phase, target=snap_miss_updated)
        else:
            next_phase = _ApproachTarget(target=snap_miss_updated, clamped_streak=prev_clamped)

    # Decay stale velocity if no fresh fish observation matched recently so the
    # reticle never keeps drifting away into empty water on old momentum.
    if isinstance(next_phase, _ApproachTarget):
        return replace(next_phase, target=next_phase.target.decay_velocity(now_t))
    if isinstance(next_phase, _MicroProbing):
        return replace(next_phase, target=next_phase.target.decay_velocity(now_t))
    return next_phase


def _update_clamp_state(
    phase: _AimPhase,
    ret: CastReticle,
    servo: _ReticleServo,
    *,
    ctx: FishCtx,
) -> _AimPhase | _ExitNeedCancelPull:
    """Detect max cast-radius clamping when a large move barely budges the reticle."""
    if not servo.has_motion_sample(ret):
        return phase
    clamped = servo.is_clamped(ret)
    if isinstance(phase, _MicroProbing):
        stuck_steps = phase.stuck_steps + 1 if clamped else 0
        if stuck_steps >= 3:
            _trace("微扫探测期间抛竿落点连续未移动（达最大抛竿半径），放弃该目标继续巡逻。")
            return _ExitNeedCancelPull(reason="out_of_range", abort_triggered=False, target=phase.target)
        return replace(phase, stuck_steps=stuck_steps)

    if isinstance(phase, _ApproachTarget):
        clamped_streak = phase.clamped_streak + 1 if clamped else 0
        if clamped_streak >= 3:
            _trace("抛竿落点已达最大抛竿半径仍未命中目标鱼影，放弃该目标继续巡逻。")
            return _ExitNeedCancelPull(reason="out_of_range", abort_triggered=False, target=phase.target)
        return replace(phase, clamped_streak=clamped_streak)

    return phase


@dataclass(frozen=True)
class _SteeringMove:
    phase: _AimPhase
    move: tuple[int, int] | None
    direct: bool = False


def _compute_steering_step(
    phase: _AimPhase,
    ret: CastReticle,
    servo: _ReticleServo,
    *,
    predictive_lead: bool,
    evidence: _AimEvidence,
    ctx: FishCtx,
    direct_first_move: bool = False,
) -> _SteeringMove | _LoopExit:
    """Advance `_AimPhase` by one tick and compute the reticle delta (or loop exit)."""
    if isinstance(phase, _AwaitingTarget):
        return _ExitNeedCancelPull(reason="target_lost", abort_triggered=False, target=None)

    active: _ApproachTarget | _MicroProbing = phase
    target = active.target
    # If a live fish swam > 48 px away from the probe anchor while micro-probing,
    # exit micro-probe immediately and resume normal closed-loop servoing.
    if (
        isinstance(active, _MicroProbing)
        and math.hypot(target.x - active.anchor[0], target.y - active.anchor[1]) > 48.0
    ):
        active = _ApproachTarget(target=target, clamped_streak=0)

    dist = math.hypot(target.x - ret.cx, target.y - ret.cy)
    in_micro_probe = isinstance(active, _MicroProbing) and ret.state in ("miss", "red")
    start_micro_probe = isinstance(active, _ApproachTarget) and dist <= 34.0 and ret.state == "miss"

    if in_micro_probe or start_micro_probe:
        # Reticle reached the candidate centroid yet stayed dashed (not solid).
        # Perform a continuous 6-direction 360-deg absolute-coordinate hex micro-probe
        # around `anchor` (1.35x radius for large fish >= 450 px) so off-center
        # fish heads are locked without bouncing back to centroid or tripping clamping.
        if isinstance(active, _MicroProbing):
            probing = replace(active, step=active.step + 1)
        else:
            probing = _MicroProbing(
                target=target,
                anchor=(float(target.x), float(target.y)),
                scale=1.35 if target.area >= 450 else 1.0,
                step=1,
                stuck_steps=0,
            )
            # Step zero makes one inward correction before the six hex probes.
            if servo.flick and dist > 6.0:
                # Prioritize centering over a wide probe, even on slower devices.
                move = servo.approach_move(ret, target.x, target.y, dist, center=True)
                return _SteeringMove(phase=replace(probing, step=0), move=move)
        if probing.step > len(MICRO_SWEEP_OFFSETS):
            best = evidence.best_ring_diag
            _trace(
                "抛竿落点已环绕目标 6 方向微扫但虚线未变实线，判定并非真鱼影，取消抛竿继续巡逻"
                f"（最佳 cov={best[0]:.2f}, tr={best[1]}, ib={best[2]}, 面积={target.area}）。"
            )
            return _ExitNeedCancelPull(reason="on_target_miss", abort_triggered=False, target=target)
        return _SteeringMove(phase=probing, move=servo.probe_move(ret, probing))

    lead_x, lead_y = target.lead_offset(enabled=predictive_lead)
    direct = (
        direct_first_move
        and target.live_synced
        and isinstance(phase, _ApproachTarget)
        and dist > _CAST_DIRECT_MIN_DISTANCE
    )
    move = servo.approach_move(ret, target.x + lead_x, target.y + lead_y, dist, direct=direct)
    return _SteeringMove(phase=active, move=move, direct=direct)


def _execute_cancel_pull(
    exit_state: _ExitNeedCancelPull,
    *,
    ctx: FishCtx,
    servo: _ReticleServo,
    evidence: _AimEvidence,
    detect_reticle: Callable[[np.ndarray, tuple[int, int] | None], CastReticle | None],
    ocean_side: str | None,
    cancel_direction: str | None,
    verify_fish_before_release: bool,
    quality_policy: str,
    track_coastal_target: bool,
) -> _ReleasePlan:
    """Drag reticle onto dry land (`red`) before release, allowing safe opportunistic hits."""
    reason = exit_state.reason
    target = exit_state.target

    def _accept_pull_hit(r_cand: CastReticle | None) -> tuple[bool, bool]:
        if (
            verify_fish_before_release
            or exit_state.abort_triggered
            or reason == "target_lost"
            or r_cand is None
            or r_cand.state != "hit"
            or quality_policy == "gold_only"
        ):
            return (False, False)
        near_target = target is not None and math.hypot(r_cand.cx - target.x, r_cand.cy - target.y) <= 110.0
        if (
            track_coastal_target
            or reason in ("out_of_range", "on_target_miss")
            or (target is not None and target.is_gold)
        ) and not near_target:
            return (False, False)
        clear_source = False
        if reason == "on_target_miss":
            if target is not None:
                evidence.rejected_sources.append(target.source)
            clear_source = True
        return (True, clear_source)

    if exit_state.abort_triggered and evidence.last_ret is not None and evidence.last_ret.state == "red":
        return _ReleaseCancelled(reason=reason, on_red=True, target=target)

    # Drag reticle onto dry land (`red`) before release so unreachable casts cancel cleanly.
    # Pull both shoreward and back toward the player's feet so curved beaches & wading
    # positions reach dry land reliably within max cast radius.
    if cancel_direction == "down":
        for cancel_dx, cancel_dy in [(0, 240)] * 5:
            ctx.camera(cancel_dx, cancel_dy)
            ctx.wait(0.07)
            chk = _grab(ctx)
            evidence.last_frame = chk
            r_chk = detect_reticle(chk, None)
            evidence.last_ret = r_chk
            accepted, clear_source = _accept_pull_hit(r_chk)
            if accepted and r_chk is not None:
                evidence.record_hit(chk, r_chk)
                _trace(
                    f"回拉取消途中抛竿落点实线命中鱼影（cov={r_chk.coverage:.2f}, tr={r_chk.transitions}），立即松手抛竿。"
                )
                return _ReleaseCastNow(
                    frame=chk,
                    target=target,
                    clear_target_source=clear_source,
                )
            if r_chk is not None and r_chk.state == "red":
                return _ReleaseCancelled(reason=reason, on_red=True, target=target)
        return _ReleaseCancelled(reason=reason, on_red=False, target=target)

    land_dir = 1 if ocean_side == "left" else -1
    # Choose mirrored points well onto dry sand while staying clear of the tool and chat HUD.
    land_tx = 640 + land_dir * 340
    r_hint = evidence.last_ret
    for attempt in range(7):
        land_ty = 570 if attempt < 4 else 630
        if r_hint is not None:
            ex_l = land_tx - r_hint.cx
            ey_l = land_ty - r_hint.cy
            drag_dx = int(max(-480, min(480, round(ex_l * servo.gain_x))))
            drag_dy = int(max(-260, min(260, round(ey_l * servo.gain_y))))
            if abs(drag_dx) < 35 and abs(drag_dy) < 35:
                # The near waypoint was still wet. Continue downward in the same lane.
                drag_dx, drag_dy = 0, 150
        else:
            drag_dx, drag_dy = land_dir * 260, 180
        for cdx, cdy in split_reticle_move(drag_dx, drag_dy, max_dy_chunk=260):
            ctx.camera(cdx, cdy)
        ctx.wait(0.065)
        chk = _grab(ctx)
        evidence.last_frame = chk
        r_chk = detect_reticle(chk, None)
        evidence.last_ret = r_chk
        r_hint = r_chk
        accepted, clear_source = _accept_pull_hit(r_chk)
        if accepted and r_chk is not None:
            evidence.record_hit(chk, r_chk)
            _trace(
                f"回拉取消途中抛竿落点实线命中鱼影（cov={r_chk.coverage:.2f}, tr={r_chk.transitions}），立即松手抛竿。"
            )
            return _ReleaseCastNow(
                frame=chk,
                target=target,
                clear_target_source=clear_source,
            )
        if r_chk is not None and r_chk.state == "red":
            return _ReleaseCancelled(reason=reason, on_red=True, target=target)
    return _ReleaseCancelled(reason=reason, on_red=False, target=target)


@dataclass(frozen=True)
class _RecheckContinue:
    """Recheck did not immediately cast; either re-aim after nudge/miss or continue steering."""

    phase: _AimPhase
    ret: CastReticle | None
    now_t: float
    sleep_s: float | None
    center_nudge_used: bool = False


_VerifiedHitOutcome = _ExitHitLocked | _ExitNeedCancelPull | _RecheckContinue


@dataclass(frozen=True)
class _DirectHitConfirmed:
    exit_state: _ExitHitLocked
    center_nudge_used: bool = False


@dataclass(frozen=True)
class _DirectHitSlipped:
    center_nudge_used: bool = False


_DirectHitOutcome = _DirectHitConfirmed | _DirectHitSlipped


def _confirm_verified_hit(
    *,
    ret: CastReticle,
    phase: _AimPhase,
    now_t: float,
    aim_deadline: float,
    center_nudges_done: int,
    quality_policy: str,
    ctx: FishCtx,
    servo: _ReticleServo,
    evidence: _AimEvidence,
    detect_reticle: Callable[[np.ndarray, tuple[int, int] | None], CastReticle | None],
    scan_fish: Callable[[np.ndarray, tuple[float, float] | None, bool], list[FishShadow]],
    abort_check: Callable[[np.ndarray, CastReticle | None], str | None] | None,
) -> _VerifiedHitOutcome:
    """Recheck a coastal solid-ring lock before release, nudging once if off-center."""
    cur_target = _phase_target(phase)
    preview_xy = (ret.cx, ret.cy)
    frame = _grab(ctx)
    evidence.last_frame = frame
    recheck_ret = detect_reticle(frame, preview_xy)
    evidence.last_ret = recheck_ret
    if abort_check is not None:
        abort_reason = abort_check(frame, recheck_ret)
        if abort_reason:
            return _ExitNeedCancelPull(
                reason=str(abort_reason),
                abort_triggered=True,
                target=cur_target,
            )
    # Unlike ordinary tracking, don't mask the center of the landing ring.
    recheck_fish = scan_fish(frame, None, _phase_first_live_snap(phase))
    require_gold = (cur_target is not None and cur_target.is_gold) or quality_policy == "gold_only"
    compatible = [f for f in recheck_fish if not require_gold or f.is_gold]
    anchor = (recheck_ret.cx, recheck_ret.cy) if recheck_ret is not None else preview_xy
    nearby = match_fish_shadow(compatible, anchor, max_distance=_COASTAL_CAST_VERIFY_RADIUS)
    # Look for positive evidence that the fish moved outside the ring. Don't
    # treat a detector miss (the bright ring can cover the fish) as movement.
    relocated = nearby or match_fish_shadow(
        compatible,
        anchor,
        max_distance=_CAST_TARGET_SNAP_RADIUS,
    )
    wrong_quality = (
        require_gold
        and match_fish_shadow(
            recheck_fish,
            anchor,
            max_distance=_COASTAL_CAST_VERIFY_RADIUS,
            is_gold=False,
        )
        is not None
    )
    drift = math.hypot(anchor[0] - preview_xy[0], anchor[1] - preview_xy[1])
    stable_lock = drift <= _COASTAL_CAST_RECHECK_DRIFT
    can_cast_without_detection = stable_lock and relocated is None and not wrong_quality
    if recheck_ret is not None and recheck_ret.state == "hit" and (nearby is not None or can_cast_without_detection):
        confirmed_target = cur_target
        if nearby is not None:
            edge_x, edge_y = nearby.cx - recheck_ret.cx, nearby.cy - recheck_ret.cy
            edge_dist = math.hypot(edge_x, edge_y)
            if (
                center_nudges_done == 0
                and edge_dist >= _COASTAL_CAST_CENTER_MIN_OFFSET
                and ctx.clock() + _COASTAL_CAST_CENTER_RECHECK_HEADROOM_S < aim_deadline
            ):
                step = min(_COASTAL_CAST_CENTER_STEP_FRACTION, _COASTAL_CAST_CENTER_MAX_STEP / edge_dist)
                dx = round(edge_x * step * servo.gain_x)
                dy = round(edge_y * step * servo.gain_y)
                next_phase = _ApproachTarget(target=_TrackedFish.from_live(nearby, ctx.clock()))
                servo.send_single(ctx, recheck_ret, dx, dy)
                _trace(f"抛竿前收心：鱼影偏离落点中心 {edge_dist:.0f}px，微调一次后重新确认。")
                return _RecheckContinue(
                    phase=next_phase,
                    ret=recheck_ret,
                    now_t=now_t,
                    sleep_s=_CAST_AIM_STEP_SETTLE_S,
                    center_nudge_used=True,
                )
            confirmed_target = _TrackedFish.from_live(nearby, now_t)
        evidence.record_hit(frame, recheck_ret)
        _trace(
            "抛竿前复核：白实线附近仍有目标鱼影，松手抛竿。"
            if nearby is not None
            else "抛竿前复核：鱼影未单独检出，但白实线仍锁定，松手抛竿。"
        )
        return _ExitHitLocked(ret=recheck_ret, aim_frame=frame, target=confirmed_target)

    # Discard the old swimming vector, keep LMB held and re-aim within the
    # existing deadline, using the new fish position if one was found.
    next_phase = phase
    next_now = now_t
    if relocated is not None:
        reanchored = _TrackedFish.from_live(relocated, ctx.clock())
        next_phase = _ApproachTarget(target=reanchored)
        next_now = reanchored.last_seen_at
        _trace("抛竿前复核未锁定目标，重新定位鱼影继续瞄准。")
    elif isinstance(phase, (_ApproachTarget, _MicroProbing)):
        next_phase = replace(phase, target=phase.target.with_cleared_velocity())
    # Do not calibrate/clamp against a movement from before the recheck.
    servo.clear_history()
    return _RecheckContinue(
        phase=next_phase,
        ret=recheck_ret,
        now_t=next_now,
        sleep_s=0.065 if recheck_ret is None else None,
    )


def _confirm_direct_hit(
    *,
    frame: np.ndarray,
    ret: CastReticle,
    cur_target: _TrackedFish | None,
    now_t: float,
    track_coastal_target: bool,
    center_nudges_done: int,
    ctx: FishCtx,
    servo: _ReticleServo,
    evidence: _AimEvidence,
    detect_reticle: Callable[[np.ndarray, tuple[int, int] | None], CastReticle | None],
) -> _DirectHitOutcome:
    """Confirm a direct solid-ring lock with optional bounded center/lead nudge & rollback."""
    center_used = False

    # When a live AI fish center has been observed on THIS locked aiming camera AND
    # mouse gain is calibrated for this PC, if the reticle caught off-center on
    # the solid lock (14-110 px away), apply ONE bounded center-nudge with instant
    # rollback if it ever slips off the solid ring. Never nudge toward stale pre-aim
    # coordinates before the aiming camera has re-anchored (`live_synced`).
    if (
        center_nudges_done == 0
        and cur_target is not None
        and cur_target.live_synced
        and servo.calibrated
        and cur_target.source in ("ai_fish", "ai_gold")
        and (now_t - cur_target.last_seen_at) <= 0.45
    ):
        edge_dx = cur_target.x - ret.cx
        edge_dy = cur_target.y - ret.cy
        edge_dist = math.hypot(edge_dx, edge_dy)
        lower_left_target = (
            track_coastal_target and cur_target.x < PLAYER_SCREEN_CENTER[0] and cur_target.y > PLAYER_SCREEN_CENTER[1]
        )
        nudge_limit = 90.0 if lower_left_target else 78.0
        if 14.0 < edge_dist <= nudge_limit:
            center_used = True
            step_frac = min(45.0, edge_dist * 0.80) / edge_dist
            cdx = int(max(-240, min(240, round(edge_dx * step_frac * servo.gain_x))))
            cdy = int(max(-180, min(180, round(edge_dy * step_frac * servo.gain_y))))
            if abs(cdx) >= 10 or abs(cdy) >= 10:
                tx_snap, ty_snap = cur_target.x, cur_target.y
                rx_snap, ry_snap = ret.cx, ret.cy
                nudge_res = servo.try_nudge_with_rollback(
                    ctx,
                    ret,
                    cdx,
                    cdy,
                    detect_reticle=detect_reticle,
                    accept_post=lambda r: (
                        not track_coastal_target or math.hypot(r.cx - tx_snap, r.cy - ty_snap) <= edge_dist
                    ),
                    accept_back=lambda r: (
                        not track_coastal_target or math.hypot(r.cx - rx_snap, r.cy - ry_snap) <= 40.0
                    ),
                )
                if isinstance(nudge_res, _NudgeHit):
                    evidence.record_hit(nudge_res.frame, nudge_res.ret)
                    if nudge_res.rolled_back:
                        _trace(
                            f"抛竿收心回退至原实线锁定点（cov={nudge_res.ret.coverage:.2f}, tr={nudge_res.ret.transitions}），立即松手抛竿。"
                        )
                    else:
                        _trace(f"抛竿落点已收心至鱼影中心附近并实线锁定（偏移 {edge_dist:.0f}px→居中），立即松手抛竿。")
                    return _DirectHitConfirmed(
                        exit_state=_ExitHitLocked(ret=nudge_res.ret, aim_frame=nudge_res.frame, target=cur_target),
                        center_nudge_used=center_used,
                    )
                evidence.last_frame = nudge_res.last_frame
                return _DirectHitSlipped(center_nudge_used=center_used)

    evidence.record_hit(frame, ret)
    _trace(f"抛竿落点实线命中鱼影（cov={ret.coverage:.2f}, tr={ret.transitions}），立即松手抛竿。")
    return _DirectHitConfirmed(
        exit_state=_ExitHitLocked(ret=ret, aim_frame=frame, target=cur_target),
        center_nudge_used=center_used,
    )


def _settle_cancelled_release(plan: _ReleaseCancelled, *, ctx: FishCtx, evidence: _AimEvidence) -> AimResult:
    """取消后松手：在陆地上松的很快就好；在水上松的可能真抛出去了，等浮漂落水再收竿。"""
    settle_deadline = ctx.clock() + (0.55 if plan.on_red else 1.05)
    chk = evidence.last_frame
    while ctx.clock() < settle_deadline:
        ctx.wait(0.15)
        chk = ctx.capture()
        if ctx.is_idle_hud(chk):
            break
    if not plan.on_red:
        live = ctx.retract_if_line_still_active(chk)
        chk = live if live is not None else chk
    return evidence.build_result("cancelled", chk, cancel_reason=plan.reason, target=plan.target)


def aim_and_cast_reticle(
    ctx: FishCtx,
    reticle: ReticleVision,
    *,
    initial_target: FishShadow,
    fish_detector: FishDetectFn,
    exclude_in_detector: bool = False,
    ocean_side: str | None = None,
    timeout_s: float = 4.5,
    target_quality: str = "all",
    cancel_direction: str | None = None,
    tracker: AimTracker | None = None,
    abort_check: Callable[[np.ndarray, CastReticle | None], str | None] | None = None,
    verify_fish_before_release: bool = False,
    predictive_lead: bool = True,
    direct_first_move: bool = False,
    unhide_upward_on_miss: bool = False,
) -> AimResult:
    """按住左键，把准星挪到 initial_target 这条鱼上，变成实线圈就松手抛竿；不行就拖到陆地（红圈）再松手取消。

    fish_detector(画面, 排除点) 返回当前画面上的鱼影（锁住的瞄准镜头下每帧重新找）。
    exclude_in_detector=True（海边、鱼塘）：把准星位置当排除点交给 fish_detector；
    False（星空街市）：fish_detector 拿到 None，这里再去掉准星附近 72x50 以内的框。
    verify_fish_before_release：实线圈以后再截一帧确认，偏了往鱼中心收一次。
    predictive_lead：鱼在游就往前多瞄一点（最多 42 像素）。
    direct_first_move：第一下直接甩过去（甩狙）。
    cancel_direction="down"：取消时一直往下拖（脚下就是陆地）；否则拖到 ocean_side 对面的陆地。
    unhide_upward_on_miss：鱼塘边的草会盖住刚出来的准星，没认出来时往上挪几下。
    abort_check(画面, 准星) 返回非空字符串就马上中止（取消原因就是这个字符串）。
    """
    ctx.release_keys()
    first_frame = ctx.capture()
    if not ctx.left_down():
        # 按着 Ctrl / Alt / Win / Tab，或者鼠标不在游戏上：这时候别瞄准，不然后面挪的是真的镜头
        ctx.log_every("aim-no-lmb", "按不下左键（按着 Ctrl/Alt/Win/Tab，或者鼠标不在游戏上），这次不瞄准")
        ctx.wait(0.3)
        return _plain_cancel(initial_target, first_frame, "input_busy")
    try:
        plan, evidence = _aim_while_held(
            ctx,
            reticle,
            first_frame,
            initial_target=initial_target,
            fish_detector=fish_detector,
            exclude_in_detector=exclude_in_detector,
            ocean_side=ocean_side,
            timeout_s=timeout_s,
            target_quality=target_quality,
            cancel_direction=cancel_direction,
            tracker=tracker if tracker is not None else AimTracker(),
            abort_check=abort_check,
            verify_fish_before_release=verify_fish_before_release,
            predictive_lead=predictive_lead,
            direct_first_move=direct_first_move,
            unhide_upward_on_miss=unhide_upward_on_miss,
        )
    except _LeftLost as lost:
        return _plain_cancel(initial_target, lost.frame, "left_lost")
    finally:
        ctx.left_up()

    if isinstance(plan, _ReleaseStamina):
        return AimResult("stamina", plan.frame, None)
    if isinstance(plan, _ReleaseCancelled):
        return _settle_cancelled_release(plan, ctx=ctx, evidence=evidence)
    ctx.log("实线圈锁住鱼影，松手抛竿")
    return evidence.build_result(
        "hit_cast", plan.frame, target=plan.target, clear_target_source=plan.clear_target_source
    )


def _plain_cancel(target: FishShadow, frame: np.ndarray, reason: str) -> AimResult:
    return AimResult(
        "cancelled", frame, None, cancel_reason=reason, target_source=target.source, target_is_gold=target.is_gold
    )


def _aim_while_held(
    ctx: FishCtx,
    reticle: ReticleVision,
    first_frame: np.ndarray,
    *,
    initial_target: FishShadow,
    fish_detector: FishDetectFn,
    exclude_in_detector: bool,
    ocean_side: str | None,
    timeout_s: float,
    target_quality: str,
    cancel_direction: str | None,
    tracker: AimTracker,
    abort_check: Callable[[np.ndarray, CastReticle | None], str | None] | None,
    verify_fish_before_release: bool,
    predictive_lead: bool,
    direct_first_move: bool,
    unhide_upward_on_miss: bool,
) -> tuple[_ReleasePlan, _AimEvidence]:
    """左键按住期间的闭环：返回怎么松手。"""
    track_coastal_target = ocean_side in ("left", "right") or direct_first_move
    # 甩狙：只有第一下用锁住镜头后的新位置直达，后面都是普通纠偏
    trace_approach = direct_first_move and track_coastal_target
    direct_pending = trace_approach
    settling = False
    response = _CastResponse(deadline=0.0, near=False)
    retry_used = False
    retrying = False
    retry_pixels: np.ndarray | None = None
    settle_count = 0
    previous_sample: CastReticle | None = None
    previous_pixels: np.ndarray | None = None
    quality_policy = normalize_fish_target_quality(target_quality)
    trial = tracker.flick_trial if trace_approach else None
    evidence = _AimEvidence(last_frame=first_frame)
    vertical_scale = ctx.vscale
    servo = _ReticleServo(tracker, vertical_scale, flick=trace_approach)
    if trace_approach and not tracker.allow_flick():
        direct_pending = False
        _trace("连续两次首段过冲，本次改用分段瞄准。")
    phase: _AimPhase = _ApproachTarget(target=_TrackedFish.from_initial(initial_target, ctx.clock()))
    missing_ret_streak = 0
    center_nudges_done = 0

    def _detect_reticle(img: np.ndarray, hint: tuple[int, int] | None = None) -> CastReticle | None:
        return reticle.detect(img, hint_xy=hint, vertical_scale=vertical_scale)

    def _scan_fish(img: np.ndarray, exclude_xy: tuple[float, float] | None, first_live_snap: bool) -> list[FishShadow]:
        if exclude_in_detector:
            return fish_detector(img, None if track_coastal_target and first_live_snap else exclude_xy)
        fishes = fish_detector(img, None)
        if exclude_xy is not None and not first_live_snap:
            return [f for f in fishes if abs(f.cx - exclude_xy[0]) > 72.0 or abs(f.cy - exclude_xy[1]) > 50.0]
        return fishes

    ctx.wait(0.25)
    aim_deadline = ctx.clock() + timeout_s
    loop_exit: _LoopExit | None = None

    while ctx.clock() < aim_deadline:
        frame = _grab(ctx)
        now_t = ctx.clock()
        evidence.last_frame = frame

        ret = _detect_reticle(
            frame, None if missing_ret_streak > 0 or retry_pixels is not None else servo.predict_hint()
        )
        evidence.last_ret = ret
        if abort_check is not None:
            abort_reason = abort_check(frame, ret)
            if abort_reason:
                loop_exit = _ExitNeedCancelPull(
                    reason=str(abort_reason),
                    abort_triggered=True,
                    target=_phase_target(phase),
                )
                break
        if ret is None:
            missing_ret_streak += 1
            max_missing = 7 if unhide_upward_on_miss else 6
            # Only run OCR for zero-stamina toast when reticle failed to appear
            # (keeps the active aiming loop running at ~10-12 FPS instead of ~1.8 FPS).
            if missing_ret_streak == 2 and ctx.stamina_toast(frame, ocr=True):
                loop_exit = _ExitStaminaExhausted(frame=frame)
                break
            # On sunken inland ponds, the initial reticle can spawn tucked beneath the overhanging
            # grass cliff lip at the bottom edge of the pond; nudging the reticle upward reveals it.
            if unhide_upward_on_miss and not settling and missing_ret_streak in (2, 3, 4):
                if missing_ret_streak == 2:
                    _trace("未识别到抛竿落点，疑似被岸边草地遮挡，尝试上移落点显露。")
                ctx.camera(0, -240)
                ctx.wait(0.09)
                continue
            if missing_ret_streak >= max_missing:
                _trace("按住抛竿后未识别到抛竿落点指示器，取消本次瞄准。")
                loop_exit = _ExitNeedCancelPull(
                    reason="no_reticle",
                    abort_triggered=False,
                    target=_phase_target(phase),
                )
                break
            ctx.wait(0.07)
            continue

        missing_ret_streak = 0
        cur_target = _phase_target(phase)
        evidence.observe_reticle(ret)

        # Wait for actual reticle motion, even when the game renders fresh
        # scenery. Never stack compensation on an unacknowledged command.
        retry_now = False
        if trace_approach and ret.state != "hit" and servo.awaiting_response(ret, near=response.near):
            response.observe(frame)
            if now_t < response.deadline:
                ctx.wait(_CAST_DIRECT_SAMPLE_GAP_S)
                continue
            detail = servo.response_detail(ret, response.samples)
            if settling or retry_used or ret.state != "miss":
                reason = "out_of_range" if response.frame_updated and servo.is_clamped(ret) else "timeout"
                _trace(f"落点未响应移动，取消本次瞄准（{reason}）：{detail}。")
                loop_exit = _ExitNeedCancelPull(reason=reason, abort_triggered=False, target=cur_target)
                break
            # One extra observation, without a predicted position hint. Do not
            # replay an old delta: rescan the target and recompute the correction.
            if retry_pixels is None:
                _trace(f"纠偏响应不足，复测落点：{detail}。")
                retry_pixels = frame[::16, ::16].copy()
                ctx.wait(_CAST_AIM_STEP_SETTLE_S)
                continue
            if np.array_equal(retry_pixels, frame[::16, ::16]):
                _trace(f"纠偏复测画面未更新，取消本次瞄准：{detail}。")
                loop_exit = _ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=cur_target)
                break
            retry_used = retry_now = True
            servo.clear_history()
            if isinstance(phase, _MicroProbing):
                phase = _ApproachTarget(target=phase.target)
            _trace(f"纠偏复测仍未响应，重新定位后限幅重试：{detail}。")
        retry_pixels = None

        # Observe the long move before calibrating or issuing a second input.
        # Re-enter the normal loop to preserve the deadline and stop checks.
        if settling and cur_target is not None:
            gap = math.hypot(ret.cx - cur_target.x, ret.cy - cur_target.y)
            settle_count += 1
            previous = previous_sample
            drift = math.hypot(ret.cx - previous.cx, ret.cy - previous.cy) if previous else 0.0
            # Copy a small frame sample; some backends reuse their capture buffer.
            pixels = frame[::16, ::16]
            duplicate = previous_pixels is not None and drift == 0 and np.array_equal(previous_pixels, pixels)
            moving = drift > _CAST_DIRECT_DRIFT_PX
            if trial is not None and previous is not None:
                prior_gap = math.hypot(previous.cx - cur_target.x, previous.cy - cur_target.y)
                if gap - prior_gap >= 24.0:
                    trial.rejected = "首段明显回弹"
            observe = ret.state != "hit" and (previous is None or moving or duplicate)
            status = "重复画面" if duplicate else "继续观察" if observe else "结束观察"
            _trace(
                f"首段复测：落点 {ret.state} ({ret.cx},{ret.cy})，距目标 {gap:.0f}px，"
                f"帧间位移 {drift:.0f}px，{status}。"
            )
            if observe:
                if settle_count >= _CAST_DIRECT_MAX_SAMPLES:
                    _trace("首段落点持续移动或画面未更新，取消本次抛竿。")
                    loop_exit = _ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=cur_target)
                    break
                previous_sample = ret
                previous_pixels = pixels.copy()
                near_or_moving = gap <= _CAST_DIRECT_NEAR_PX or moving
                ctx.wait(_CAST_AIM_STEP_SETTLE_S if near_or_moving else _CAST_DIRECT_SAMPLE_GAP_S)
                continue
            if moving or duplicate:
                servo.clear_history()
            tracker.record_flick_result(
                overshot=ret.state != "hit" and servo.crossed_target(ret, cur_target),
            )

        # Calibrate before processing a solid lock, including single-step hits.
        before_gain = (servo.gain_x, servo.gain_y)
        if retrying:
            # A late response can include both commands; never teach that as gain.
            _trace(f"纠偏重试收到反馈：{servo.response_detail(ret, response.samples + 1)}。")
            servo.clear_history()
            retrying = False
        else:
            servo.calibrate(ret, direct=settling)
        if trace_approach and not settling and before_gain != (servo.gain_x, servo.gain_y):
            _trace(
                f"纠偏校准：倍率 ({before_gain[0]:.2f},{before_gain[1]:.2f}) → "
                f"({servo.gain_x:.2f},{servo.gain_y:.2f})。"
            )
        if settling:
            _trace(f"首段校准：落点 ({ret.cx},{ret.cy})，更新后倍率 ({servo.gain_x:.2f},{servo.gain_y:.2f})。")
        settling = False

        # Gate incidental gold-target hits before the final release check. Ordinary casts
        # must not be gated against pre-aim coordinates: holding LMB shifts the camera
        # by ~70-190 px, and the game's solid ring can lock well off the fish center.
        hit_allowed = True
        if (
            cur_target is not None
            and (quality_policy == "gold_only" or cur_target.is_gold)
            and math.hypot(ret.cx - cur_target.x, ret.cy - cur_target.y)
            > (_CAST_TARGET_SNAP_RADIUS if cur_target.first_live_snap else _CAST_TARGET_HIT_RADIUS)
        ):
            hit_allowed = False

        if ret.state == "hit":
            direct_pending = False
        rechecked = False
        if ret.state == "hit" and hit_allowed and verify_fish_before_release:
            rechecked = True
            recheck_res = _confirm_verified_hit(
                ret=ret,
                phase=phase,
                now_t=now_t,
                aim_deadline=aim_deadline,
                center_nudges_done=center_nudges_done,
                quality_policy=quality_policy,
                ctx=ctx,
                servo=servo,
                evidence=evidence,
                detect_reticle=_detect_reticle,
                scan_fish=_scan_fish,
                abort_check=abort_check,
            )
            if not isinstance(recheck_res, _RecheckContinue):
                loop_exit = recheck_res
                break
            phase = recheck_res.phase
            now_t = recheck_res.now_t
            if recheck_res.center_nudge_used:
                center_nudges_done += 1
                if trial is not None:
                    trial.motion(direct=False, probing=False, retry=False)
                if trace_approach:
                    response = _CastResponse(ctx.clock() + _CAST_RESPONSE_TIMEOUT_S, near=True)
            if recheck_res.sleep_s is not None:
                ctx.wait(recheck_res.sleep_s)
                continue
            if recheck_res.ret is None:
                continue
            ret = recheck_res.ret

        elif ret.state == "hit" and hit_allowed:
            direct_res = _confirm_direct_hit(
                frame=frame,
                ret=ret,
                cur_target=cur_target,
                now_t=now_t,
                track_coastal_target=track_coastal_target,
                center_nudges_done=center_nudges_done,
                ctx=ctx,
                servo=servo,
                evidence=evidence,
                detect_reticle=_detect_reticle,
            )
            if direct_res.center_nudge_used:
                center_nudges_done += 1
            if isinstance(direct_res, _DirectHitConfirmed):
                loop_exit = direct_res.exit_state
                break
            continue

        # Refresh visible open-water fish shadows & estimate 2D swimming velocity on static camera.
        # Cache ocean_mask once on the locked aiming camera (~3x faster loop) and mask out the
        # active cast reticle itself so its glowing ring/halo on dark night water is never
        # self-detected as a moving fish shadow.
        if not rechecked:
            ret_exclude = (float(ret.cx), float(ret.cy)) if ret.state in ("hit", "miss") else None
            all_fishes = _scan_fish(frame, ret_exclude, _phase_first_live_snap(phase))
            phase = _refresh_phase_from_scan(
                phase,
                ret,
                all_fishes,
                now_t,
                track_coastal_target=track_coastal_target,
                quality_policy=quality_policy,
                ctx=ctx,
            )

        clamp_outcome = _update_clamp_state(phase, ret, servo, ctx=ctx)
        if isinstance(clamp_outcome, _ExitNeedCancelPull):
            loop_exit = clamp_outcome
            break
        phase = clamp_outcome

        step_outcome = _compute_steering_step(
            phase,
            ret,
            servo,
            predictive_lead=predictive_lead,
            evidence=evidence,
            ctx=ctx,
            direct_first_move=direct_pending,
        )
        direct_pending = False
        if not isinstance(step_outcome, _SteeringMove):
            loop_exit = step_outcome
            break
        phase = step_outcome.phase
        move_delta = step_outcome.move
        if move_delta is None:
            continue

        near_correction = False
        if trace_approach and isinstance(phase, (_ApproachTarget, _MicroProbing)):
            target = phase.target
            near_correction = (
                not step_outcome.direct
                and math.hypot(
                    target.x - ret.cx,
                    target.y - ret.cy,
                )
                <= _CAST_DIRECT_MIN_DISTANCE
            )
            if retry_now:
                # A stale target inside the micro-probe radius must not cause a new
                # outward sweep. Retry only toward the refreshed target center.
                if isinstance(phase, _MicroProbing):
                    move_delta = servo.approach_move(
                        ret,
                        target.x,
                        target.y,
                        math.hypot(target.x - ret.cx, target.y - ret.cy),
                        center=True,
                    )
                    phase = replace(phase, step=0)
                move_delta = (round(move_delta[0] * 0.5), round(move_delta[1] * 0.5))
                if move_delta == (0, 0):
                    loop_exit = _ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=target)
                    break
                retrying = True
            reason = "首段直达" if step_outcome.direct else "闭环纠偏"
            if isinstance(phase, _MicroProbing):
                reason = "微扫" if phase.step else "收心纠偏"
            _trace(
                f"瞄准[{reason}] 落点 {ret.state} ({ret.cx},{ret.cy})，鱼影 ({target.x:.0f},{target.y:.0f})，"
                f"距离 {math.hypot(target.x - ret.cx, target.y - ret.cy):.0f}px，"
                f"输入 {move_delta}，倍率 ({servo.gain_x:.2f},{servo.gain_y:.2f})。"
            )
        if trial is not None:
            trial.motion(
                direct=step_outcome.direct,
                retry=retry_now,
                probing=isinstance(phase, _MicroProbing) and phase.step > 0,
            )
        servo.send_split(
            ctx,
            ret,
            move_delta[0],
            move_delta[1],
            between_chunks=(lambda: ctx.wait(_CAST_CHUNK_GAP_S)) if step_outcome.direct else None,
        )
        if trace_approach:
            response = _CastResponse(ctx.clock() + _CAST_RESPONSE_TIMEOUT_S, near=near_correction)
        settling = step_outcome.direct
        ctx.wait(_CAST_DIRECT_SETTLE_S if settling else _CAST_AIM_STEP_SETTLE_S)

    if loop_exit is None:
        _trace(f"闭环瞄准超时，没等到实线圈（最好的圈 {evidence.best_ring_diag}）")
        loop_exit = _ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=_phase_target(phase))

    if isinstance(loop_exit, _ExitStaminaExhausted):
        return _ReleaseStamina(frame=loop_exit.frame), evidence
    if isinstance(loop_exit, _ExitHitLocked):
        return _ReleaseCastNow(frame=loop_exit.aim_frame, target=loop_exit.target), evidence
    if trial is not None:
        trial.rejected = "取消抛竿"
    plan = _execute_cancel_pull(
        loop_exit,
        ctx=ctx,
        servo=servo,
        evidence=evidence,
        detect_reticle=_detect_reticle,
        ocean_side=ocean_side,
        cancel_direction=cancel_direction,
        verify_fish_before_release=verify_fish_before_release,
        quality_policy=quality_policy,
        track_coastal_target=track_coastal_target,
    )
    return plan, evidence
