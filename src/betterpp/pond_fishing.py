# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit main 分支 bdb77eca（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，
# AGPL-3.0-only）agent/action/inland_lake_fishing.py、agent/action/inland/{school,cast}.py 的主流程，接到 BetterPP 的
# FishCtx / FishIO 上重写成一个类。沿线走、靠岸、认鱼、判断鱼游走这几个模块是原样搬的，在 betterpp/maapetit/inland。
# 没搬的：predictive_flick / adaptive_flick / independent 三套新瞄准、内岸巡逻、水岸巡逻、断线重连、同意拜访、统计上传。
# 自己加的：走过没铺白线的斜坡（pond_slope.py）、拐角星星处转身找鱼（pond_star.py）、
# 认别的地板上的白线（pond_stripe.py）。
"""鱼塘巡逻钓鱼：沿鱼塘边的白线（耕种土路 + 印花「绿茵场」）走，看到鱼影就停下来钓，钓完回到线上接着走。

- 白线围成一圈就一直绕圈；到头了先看是不是斜坡隔断的，能走过去接上就接着走，过不去才掉头（也可以选到头就停）；
- 走一步、松开 W 看清楚、再走下一步，急弯先走到拐点再原地转；打开「直道自动跑」才按着 W 连续走；
- 走路时不读字（读一次要零点几秒，这段时间看不到鱼），背包满没满只在没抛成、没钓到时站着查；
- 看到鱼影先往水边靠到走不动，再瞄准抛竿；附近还有鱼就接着钓，最多连钓 5 条；
- 拐角内侧贴了粉色星星的，走到那里停下，朝水那边转 180 度再转回来找鱼影；
- 抛不到的鱼记下来，沿白线走近了再补抛一次。
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from betterpp import daily, fish_models
from betterpp.cast_aim import (
    DEFAULT_CAST_STRATEGY,
    AimTracker,
    RouteRecast,
    aim_and_cast_reticle,
    resolve_cast_strategy,
)
from betterpp.coastal_fishing import COAST_RED_LINE_ROI
from betterpp.coastal_watch import CoastalWatch, StaminaExhausted
from betterpp.daily import TextReader
from betterpp.fish_aim import (
    BAG_FULL_TEXTS,
    CENTER_TOAST_ROI,
    VK_SPACE,
    CastOutcome,
    FindText,
    FishCtx,
    FishIO,
    FishShadow,
    KnockGate,
    PatrolLimits,
    ReticleVision,
    Stopped,
    finish_cast_and_reel,
    normalize_fish_target_quality,
    reacquire_nearby_fish,
)
from betterpp.maapetit.inland.aim import (
    _confirm_inland_fish,
    _make_locked_aim_fish_detector,
    _select_ready_inland_fishes,
)
from betterpp.maapetit.inland.calibration import _load_saved_yaw_px_per_deg, _save_yaw_px_per_deg
from betterpp.maapetit.inland.escape import _make_inland_escape_checker
from betterpp.maapetit.inland.host import WATER_EDGE_STANDOFF_PX, detect_water_ahead, detect_water_side
from betterpp.maapetit.inland.patrol import _ContinuousLinePatrol
from betterpp.maapetit.inland.settings import (
    BLIND_WALK_TICKS,
    CAREFUL_PULSE_S,
    DEAD_END_CONFIRM_TICKS,
    ESCAPE_WEAK_RECHECK_CONF_FISH,
    PATROL_TICK_S,
    RECAST_SAME_SPOT_MIN_DIST_PX,
    RECAST_SEARCH_RADIUS_PX,
)
from betterpp.maapetit.inland.shore import _approach_shore_airwall, _hold_keys_pulse, _return_to_white_line
from betterpp.maapetit.inland.state import _PondAimWindow, _ShoreApproachResult
from betterpp.maapetit.inland.vision import (
    INLAND_AI_CONF_FISH,
    INLAND_AI_ESCAPE_CONF_FISH,
    SKIP_ZONE_OUT_OF_RANGE_TTL_S,
    SKIP_ZONE_RADIUS_PX,
    SKIP_ZONE_TTL_S,
    SkipZone,
    detect_inland_fish_shadows,
    filter_castable_inland_fishes,
    infer_cancel_hint,
    inland_cancel_cooldown_s,
    is_fish_separated_by_land_barrier,
    is_ready_to_cast_inland,
    shift_skip_zones,
)
from betterpp.maapetit.nav_input import relative_camera
from betterpp.pond_slope import SlopeCrossing, dash_forward, stood_still
from betterpp.pond_star import star_nearby
from betterpp.pond_vision import PondScene, segment_pond
from betterpp.tree.line_contour import (
    _FORESHORTENING_Y,
    LineContour2DPlan,
    plan_white_line_contour_2d,
    smooth_white_line_turnaround,
)
from betterpp.tree.vision import PLAYER_TILE_CENTER_XY

MAX_CHAINED_SCHOOL_CATCHES: int = 5
_MIN_WATER_PX = 2000  # 水面比这还小就当没认出来
_MIN_LINE_PX = 600
_STUCK_TICKS = 3  # 往前走连着这么多步地面没动 = 顶住了（约 1 秒）
_STEP_SETTLE_S = 0.04  # 松开 W 以后等这么久再截图，脚下停稳了画面才清楚
_UNSTICK_TRIES = 2
_SCAN_STEP_DEG = 45.0  # 转身找鱼时每次转这么多，四次 180 度
_SCAN_STEPS = 4
_SCAN_SETTLE_S = 0.2  # 每转一次停这么久再看
_CORNER_MIN_DEG = 40.0  # 原地转了这么多才算拐角
_SCAN_PX_PER_DEG = 18.0  # 还没量过镜头转一度要多少像素时先按这个（游戏里量到的是 18.2）
_STAR_SEEN_S = 1.5  # 走着这么多秒以内看到过星星就算（走到跟前可能被角色或花挡住）
_LOG = logging.getLogger(__name__)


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
    cross_slopes: bool = True  # 白线被斜坡隔断时走过去接上
    sprint: bool = False  # 直道上按着 W 一直跑；关着 = 走一步看一眼
    star_scan: bool = True  # 拐角贴了粉色星星就转 180 度再转回来找鱼
    knock_sound: bool = False  # 听鱼碰钩的声音：听到就不提前收竿，一直没听到就早点重抛
    knock_silence_s: int = 8
    record_harvest: bool = True
    claim_footprints: bool = False
    footprints_time: str = ""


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
        *,
        reader: TextReader | None = None,
        process_id: int | None = None,
    ) -> None:
        self.options = options
        self.io = io
        self.ctx = FishCtx(io, should_stop, log, find_text, sleep, clock)
        self.watch = CoastalWatch(
            self.ctx,
            reader,
            auto_eat=options.auto_eat,
            record_harvest=options.record_harvest,
            footprints=options.claim_footprints,
            footprints_time=options.footprints_time,
            label="鱼塘巡逻钓鱼",
            mode="inland_lake",
        )
        self.runtime = self.watch.runtime
        self.adapter = self.runtime._foreground_input()
        self.reticle = ReticleVision()
        self.tracker = AimTracker()
        self.strategy = resolve_cast_strategy(options.cast_strategy)
        self.limits = PatrolLimits(options.no_catch_stop_min, options.max_minutes)
        self.patrol = _ContinuousLinePatrol(plan_fn=self._plan)
        self.slope = SlopeCrossing(self.runtime, self.adapter, self.patrol, self._segment, self._plan_scene)
        self.aim_window = _PondAimWindow()
        self.target_quality = normalize_fish_target_quality(options.target_quality)
        self.bite_timeout = max(8.0, min(40.0, float(options.bite_timeout_s)))
        self.reel_timeout = max(15.0, min(60.0, float(options.reel_timeout_s)))
        self.skip_zones: list[SkipZone] = []  # 刚放弃过的位置，过一会儿再钓
        self.skip_fish_until = 0.0
        self.range_retry: RouteRecast | None = None  # 够不着的那条鱼：沿线走近一点再补抛一次
        self.process_id = process_id
        self.knock_monitor: Any = None
        self.knock_gate: KnockGate | None = None
        self.slope_failed = False  # 这个线头试过了过不去：掉头走开以前不再试
        self.line_loss_retried = False
        self.walk_frame: np.ndarray | None = None  # 上一步往前走时的画面
        self.stuck_ticks = 0
        self.dashed = False  # 这次顶住以后冲刺过了没有
        self.unstick_tries = 0
        self.retract_attempts = 0
        self.bubble_streak = 0
        self.hidden_streak = 0
        self.eat_attempts = 0
        self.stop_reason = ""
        self.casts = 0
        self.catches = 0
        self.gold_catches = 0
        self.escaped = 0
        self.misses = 0
        self.eats = 0
        self.turnarounds = 0
        self.slopes = 0
        self.star_scans = 0
        self.star_at: float | None = None  # 上次看到星星时走了多少秒（patrol.walk_seconds）
        self.corner_px = 0  # 这个拐角原地转了多少（镜头像素，右正左负）
        self.looks = 0  # 沿线走时看了几轮
        self.look_at: float | None = None  # 上一轮看的时刻（中间停下来钓鱼就不算）
        self.look_total_s = 0.0
        self.look_max_s = 0.0
        self.passed_fish = 0  # 停下来再看，鱼影却不见了

    # ------------------------------------------------------------ 对外

    def summary(self) -> str:
        gold = f"（金边 {self.gold_catches}）" if self.gold_catches else ""
        extra = ""
        if self.slopes:
            extra += f"，走过斜坡 {self.slopes} 次"
        if self.star_scans:
            extra += f"，在星星拐角转身找鱼 {self.star_scans} 次"
        if self.turnarounds:
            extra += f"，掉头 {self.turnarounds} 次"
        if self.eats:
            extra += f"，吃了 {self.eats} 次东西"
        more = self.watch.summary(self.catches)
        if more:
            extra += f"；{more}"
        return f"钓到 {self.catches} 条{gold}，抛了 {self.casts} 竿{extra}"

    def run(self) -> None:
        stopped = False
        try:
            self._run()
        except (Stopped, daily.Stopped):
            self.stop_reason = ""
            stopped = True
        finally:
            self.patrol.walking = False
            if self.knock_monitor is not None:
                self.knock_monitor.stop()
            if self.patrol.cam_px_per_deg is not None:
                _save_yaw_px_per_deg(self.patrol.cam_px_per_deg)
            if self.looks:
                self.ctx.log(
                    f"沿线看了 {self.looks} 轮，平均 {self.look_total_s / self.looks:.2f} 秒一轮，"
                    f"最久 {self.look_max_s:.2f} 秒；停下来鱼影却不见了 {self.passed_fish} 次"
                )
            self.watch.finish_stats(stopped=stopped, reason=self.stop_reason, **self._counts())
            try:
                self.ctx.release_keys()
                self.io.left_up()
            finally:
                self.io.release_all()

    # ------------------------------------------------------------ 小工具

    def _counts(self) -> dict[str, int]:
        return {
            "casts": self.casts,
            "catches": self.catches,
            "gold_catches": self.gold_catches,
            "eats": self.eats,
            "escaped": self.escaped,
            "timeouts": self.misses,
        }

    def _stop(self, reason: str) -> None:
        self.stop_reason = reason
        self.ctx.log(reason)

    def _limit_reached(self) -> str:
        n = int(self.options.max_catches)
        if n > 0 and self.catches >= n:
            return f"已经钓到 {self.catches} 条，到了设定的条数，停下"
        return self.limits.reached(self.ctx.clock())

    def _note_look(self, now: float) -> None:
        """记下两次看鱼隔了多久：隔得太久就会走过鱼，停下时写进日志。"""
        if self.look_at is not None:
            gap = now - self.look_at
            self.looks += 1
            self.look_total_s += gap
            self.look_max_s = max(self.look_max_s, gap)
        self.look_at = now

    def _bag_full(self, frame: np.ndarray | None) -> bool:
        """没抛成、没钓到时看一眼中间的提示。要读字，只在站着的时候调用。"""
        hit = self.ctx.find_any(frame if frame is not None else self.ctx.capture(), CENTER_TOAST_ROI, BAG_FULL_TEXTS)
        if hit is None:
            return False
        self._stop(f"看到「{hit}」相关提示（背包满了、钓具出问题了或联机生机值用完了），停下")
        return True

    def _release_all(self) -> None:
        self.patrol.stop_walk(self.adapter)
        self.ctx.release_keys()

    def _after_popup(self) -> None:
        """弹窗关掉以后：镜头压回去，找白线重新计数。"""
        self.patrol.restore_pitch_quick(self.runtime, self.adapter)
        self.patrol.reset_line_search()

    # ------------------------------------------------------------ 认白线、水面、鱼

    def _segment(self, frame: np.ndarray) -> PondScene | None:
        return segment_pond(frame)

    def _segment_water(self, frame: np.ndarray) -> PondScene | None:
        return segment_pond(frame, refine_white_line=False)

    def _plan_scene(self, frame: np.ndarray, scene: PondScene | None) -> LineContour2DPlan:
        """白线往哪走；顺带记下水在哪一侧、前面是不是水。"""
        if scene is None:
            scene = self._segment(frame)
        mask = scene.white_line_mask if scene is not None and scene.white_line_px >= _MIN_LINE_PX else None
        plan = plan_white_line_contour_2d(
            frame, seg_white_line_mask=mask, preferred_side_sign=self.patrol.preferred_side_sign
        )
        if plan.found and scene is not None:
            feet = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
            heading = (plan.preview_xy[0] - feet[0], plan.preview_xy[1] - feet[1])
            side = detect_water_side(scene.water_mask, feet, heading, standoff_px=WATER_EDGE_STANDOFF_PX)
            ahead = detect_water_ahead(scene.water_mask, feet)
            if side or ahead:
                plan = replace(plan, water_side=side, water_ahead=ahead)
        return plan

    def _plan(self, frame: np.ndarray) -> LineContour2DPlan:
        return self._plan_scene(frame, None)

    @staticmethod
    def _water_of(scene: PondScene | None) -> np.ndarray | None:
        return scene.water_mask if scene is not None and scene.water_px >= _MIN_WATER_PX else None

    def _detect(self, frame: np.ndarray, water: np.ndarray | None) -> list[FishShadow]:
        """没认出水面就不找鱼：草地、土路上的假鱼影没东西能筛掉。"""
        if water is None:
            return []
        return detect_inland_fish_shadows(frame, conf_fish=INLAND_AI_CONF_FISH, water_mask=water, use_inland_seg=False)

    def _detect_escape(self, frame: np.ndarray, water: np.ndarray | None) -> list[FishShadow]:
        if water is None:
            return []
        return detect_inland_fish_shadows(
            frame, conf_fish=INLAND_AI_ESCAPE_CONF_FISH, mask_route_line=False, water_mask=water, use_inland_seg=False
        )

    def _detect_weak(self, frame: np.ndarray, water: np.ndarray) -> list[FishShadow]:
        return detect_inland_fish_shadows(
            frame,
            conf_fish=ESCAPE_WEAK_RECHECK_CONF_FISH,
            mask_route_line=False,
            water_mask=water,
            use_inland_seg=False,
        )

    def _detect_frame(self, frame: np.ndarray) -> list[FishShadow]:
        return self._detect(frame, self._water_of(self._segment_water(frame)))

    def _castable(self, fishes: list[FishShadow], water: np.ndarray | None) -> list[FishShadow]:
        return filter_castable_inland_fishes(
            fishes,
            target_quality=self.target_quality,
            skip_zones=self.skip_zones,
            now=self.ctx.clock(),
            water_mask=water,
        )

    def _skip(self, fish: FishShadow, ttl_s: float) -> None:
        self.skip_zones.append((fish.cx, fish.cy, self.ctx.clock() + ttl_s))

    # ------------------------------------------------------------ 听碰钩声

    def _start_knock_sound(self) -> None:
        if not self.options.knock_sound:
            return
        from betterpp.maapetit.fishing_audio import KnockGate as SoundGate
        from betterpp.maapetit.fishing_audio import KnockMonitor

        ctx = self.ctx
        seconds = float(max(4, min(20, self.options.knock_silence_s)))
        try:
            monitor = KnockMonitor(self.process_id)
            self.knock_monitor = monitor
            monitor.start(stopped=lambda: bool(ctx.should_stop()))
            if not monitor.running:
                ctx.log(f"听不了碰钩声（{monitor.failure_reason or '录不到声音'}），这次只看画面")
                return
            self.knock_gate = SoundGate(monitor, silence_seconds=seconds)
            where = "只听游戏" if monitor.source == "process" else "听整台电脑的声音，放着音乐可能会听错"
            ctx.log(f"开始听碰钩声（{where}）：落水后连着 {seconds:.0f} 秒没听到就收竿重抛")
        except (OSError, ValueError, RuntimeError) as exc:
            ctx.log(f"听不了碰钩声（{exc}），这次只看画面")

    # ------------------------------------------------------------ 没力气

    def _recover_stamina(self, frame: np.ndarray | None) -> bool:
        """弹了没力气的提示：吃东西。不能吃 / 吃了也没用返回 False（停止原因已经写好）。"""
        res = self.watch.eat_now(
            frame if frame is not None else self.ctx.capture(), self.eat_attempts, self._release_all
        )
        self.eat_attempts += 1
        self.ctx.check()
        if isinstance(res, StaminaExhausted):
            self._stop(f"没有力气了，{res.stop_reason}，停下")
            return False
        self.eats += max(1, res.eats_added)
        return True

    def _wait_idle(self, seconds: float = 1.8) -> None:
        until = self.ctx.clock() + seconds
        while self.ctx.clock() < until and not self.ctx.is_idle_hud(self.ctx.capture()):
            self.ctx.wait(0.15)

    # ------------------------------------------------------------ 钓一条

    def _ready_to_recast(
        self, frame: np.ndarray, *, at_shore: bool, exclude: tuple[float, float] | None = None
    ) -> list[FishShadow]:
        water = self._water_of(self._segment_water(frame))
        ready = [
            f
            for f in self._castable(self._detect(frame, water), water)
            if is_ready_to_cast_inland(f, water_mask=water, at_shore=at_shore)
        ]
        if exclude is not None:
            ready = [f for f in ready if math.dist((f.cx, f.cy), exclude) >= RECAST_SAME_SPOT_MIN_DIST_PX]
        return ready

    def _fish_target(
        self,
        target: FishShadow,
        frame: np.ndarray,
        water: np.ndarray | None,
        *,
        recast_used: bool,
        at_shore: bool,
    ) -> tuple[str, str]:
        """瞄准 → 抛竿 → 拉线（最多原地补抛一次）。返回（caught / miss / cancelled / retry_route / stop，取消原因）。"""
        ctx = self.ctx
        flick = self.strategy.direct_first_move
        ctx.log(f"看到{'金边' if target.is_gold else ''}鱼影（{target.cx:.0f},{target.cy:.0f}），开始瞄准抛竿")
        self.eat_attempts = 0
        while True:
            if flick:
                self.tracker.begin_flick(ctx, "pond")
            ocean_side, cancel_dir = infer_cancel_hint(target)
            started = ctx.clock()
            scan = _make_locked_aim_fish_detector(self._segment_water, seed_frame=frame, seed_water_mask=water)
            aim = aim_and_cast_reticle(
                ctx,
                self.reticle,
                initial_target=target,
                fish_detector=lambda img, _exclude, scan=scan: scan(img),
                exclude_in_detector=False,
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
            if self.knock_gate is not None:
                self.knock_gate.arm()
            self.aim_window.observe(
                target, hit=aim.status == "hit_cast", drop_xy=aim.drop_xy, elapsed=ctx.clock() - started
            )
            if flick:
                self.tracker.finish_flick(ctx, aim)
            if aim.status == "cancelled":
                reason = aim.cancel_reason or "timeout"
                if reason == "out_of_range" and not recast_used:
                    return "retry_route", reason
                if reason != "out_of_range" and self._bag_full(None):
                    return "stop", ""
                ctx.log(f"没瞄准（{reason}），跳过这条接着走")
                self._skip(target, SKIP_ZONE_OUT_OF_RANGE_TTL_S if reason == "out_of_range" else SKIP_ZONE_TTL_S)
                return "cancelled", reason
            gold = aim.target_is_gold or target.is_gold
            if aim.status == "stamina":
                res = CastOutcome("stamina", aim.frame)
            else:
                check, reset = _make_inland_escape_checker(
                    self._detect_frame,
                    aim.drop_xy,
                    segment_frame=self._segment_water,
                    detect_fish_with_water=self._detect_escape,
                    detect_weak_fish=self._detect_weak,
                    runtime=self.runtime,
                    flick=flick,
                    gold_target=gold or self.target_quality == "gold_only",
                )
                res = finish_cast_and_reel(
                    ctx,
                    bite_timeout=self.bite_timeout,
                    reel_timeout=self.reel_timeout,
                    cast_idx=self.casts + 1,
                    red_roi=COAST_RED_LINE_ROI,
                    escape_check=lambda img, elapsed, check=check: check(img, elapsed, 0.0),
                    watch=self.watch,
                    reset_escape=reset,
                    knock_gate=self.knock_gate,
                )
            if res.outcome == "stamina":
                if not self._recover_stamina(res.frame):
                    return "stop", ""
                ctx.log("体力恢复了，原地再找刚才那条鱼")
                again = reacquire_nearby_fish(ctx, target, lambda img: self._ready_to_recast(img, at_shore=at_shore))
                if again is None:
                    return "miss", ""
                target, frame = again
                water = None
                continue
            self.casts += 1
            if res.outcome == "caught":
                self.catches += 1
                self.gold_catches += int(gold)
                self.limits.note_catch(ctx.clock())
                self.watch.note_cast(res, **self._counts())
                if not self._limit_reached():
                    self.watch.claim_footprints(self._release_all)
                return "caught", ""
            self.escaped += int(res.outcome == "escaped")
            self.misses += int(res.outcome != "escaped")
            self.watch.note_cast(res, **self._counts())
            if res.outcome == "miss" and self._bag_full(res.frame):
                return "stop", ""
            if not recast_used and res.frame is not None and not self._limit_reached():
                missed = (target.cx, target.cy)
                again = reacquire_nearby_fish(
                    ctx,
                    target,
                    lambda img, missed=missed: self._ready_to_recast(img, at_shore=at_shore, exclude=missed),
                    first_frame=res.frame,
                    search_radius_px=RECAST_SEARCH_RADIUS_PX,
                )
                if again is not None:
                    recast_used = True
                    ctx.log("附近还有鱼影，原地补抛一次")
                    target, frame = again
                    water = None
                    continue
            self._skip(target, SKIP_ZONE_TTL_S)
            return "miss", ""

    # ------------------------------------------------------------ 靠岸、连着钓、回到白线

    def _return_to_line(self, approach: _ShoreApproachResult, **kw: Any) -> None:
        _return_to_white_line(
            self.runtime, self.adapter, approach, plan_line_fn=self._plan, skip_zones=self.skip_zones, **kw
        )

    def _confirm(self, fish: FishShadow, **kw: Any) -> tuple[FishShadow, np.ndarray] | None:
        return _confirm_inland_fish(
            self.runtime,
            fish,
            self._detect_frame,
            target_quality=self.target_quality,
            skip_zones=self.skip_zones,
            segment_frame=self._segment_water,
            detect_fish_with_water=self._detect,
            **kw,
        )

    def _fish_session(self, fish: FishShadow, frame: np.ndarray, *, standing: bool = False) -> bool:
        """靠岸 → 连着钓附近的鱼 → 回到白线（standing：镜头没朝着白线，只退回原地，不接着走）。返回 False = 要停下（停止原因已经写好）。"""
        ctx, patrol = self.ctx, self.patrol
        retrying, self.range_retry = self.range_retry is not None, None
        if retrying:
            ctx.log("沿线走近了刚才够不着的那条鱼，再抛一次")
        approach = _approach_shore_airwall(
            self.runtime,
            self.adapter,
            fish,
            frame,
            detect_fish=self._detect_frame,
            plan_line_fn=self._plan,
            target_quality=self.target_quality,
            skip_zones=self.skip_zones,
            water_mask=self._water_of(self._segment_water(frame)),
            segment_frame=self._segment_water,
            detect_fish_with_water=self._detect,
            plan_line_with_seg=self._plan_scene,
        )
        target, water = approach.target, approach.water_mask
        blocked = target is not None and is_fish_separated_by_land_barrier(target, water)
        if target is None or blocked:
            at = (fish.cx + approach.cum_dx, fish.cy + approach.cum_dy) if target is None else (target.cx, target.cy)
            self.skip_zones.append((*at, ctx.clock() + (10.0 if blocked else 8.0)))
            self._return_to_line(approach, initial_frame=approach.frame)
            self.skip_fish_until = ctx.clock() + 1.2
            return True

        at_shore = approach.hit_airwall
        cur, cur_frame = target, approach.frame
        origin = fish  # 越界时记的是在白线上看到它的位置，不是靠岸以后的
        chained = switches = 0
        settled: tuple[np.ndarray, PondScene | None] | None = None
        while True:
            settled = None
            status, reason = self._fish_target(cur, cur_frame, water, recast_used=retrying, at_shore=at_shore)
            retrying = False
            if status == "stop":
                return False
            patrol.restore_pitch_quick(self.runtime, self.adapter)
            if status == "retry_route":
                self._return_to_line(approach)
                if not self._limit_reached():
                    self.range_retry = RouteRecast(origin, patrol.walk_seconds, ctx.clock())
                    ctx.log("这条鱼够不着，接着沿白线走，走近了再抛")
                return True
            if status == "miss":
                self.skip_fish_until = ctx.clock() + 1.0
                break
            if status == "caught":
                chained += 1
            if self._limit_reached() or chained >= MAX_CHAINED_SCHOOL_CATCHES:
                break
            found = None
            if status == "caught" or switches < 1:
                seen_at = ctx.clock()
                view = ctx.capture()
                scene = self._segment_water(view)
                water = self._water_of(scene)
                ready = [
                    f
                    for f in self._castable(self._detect(view, water), water)
                    if is_ready_to_cast_inland(f, water_mask=water, at_shore=at_shore)
                ]
                settled = (view, scene if scene is not None and scene.white_line_px >= _MIN_LINE_PX else None)
                if ready:
                    found = self._confirm(ready[0], **({"chain_frame_at": seen_at} if status == "caught" else {}))
            if found is None:
                if status == "cancelled":
                    self.skip_fish_until = ctx.clock() + inland_cancel_cooldown_s(reason)
                break
            switches += int(status == "cancelled")
            cur, cur_frame = found
            origin = cur
        kw: dict[str, Any] = {"plan_line_with_seg": self._plan_scene}
        if settled is not None:
            kw.update(initial_frame=settled[0], initial_seg=settled[1])
        if standing or self._limit_reached():
            self._return_to_line(approach, **kw)
        else:
            patrol.resume_from_shore(self.runtime, self.adapter, approach, self._plan, self.skip_zones, **kw)
        return True

    # ------------------------------------------------------------ 星星拐角：转身找鱼

    def _px_per_deg(self) -> float:
        """镜头转一度要多少像素。没存过的第一次用：刚才拐弯时量到几次就先按几次的算。"""
        patrol = self.patrol
        measured = patrol._cam_px_per_deg_samples
        return patrol.cam_px_per_deg or (float(np.median(measured)) if measured else _SCAN_PX_PER_DEG)

    def _turn_view(self, dx: int) -> None:
        """原地转镜头；刚放弃过的鱼的位置跟着转。"""
        self.ctx.camera(dx, 0)
        a = math.radians(-dx / self._px_per_deg())
        fx, fy = PLAYER_TILE_CENTER_XY
        zones = []
        for x, y, until in self.skip_zones:
            gx, gy = x - fx, (y - fy) / _FORESHORTENING_Y
            zones.append(
                (
                    fx + gx * math.cos(a) - gy * math.sin(a),
                    fy + (gx * math.sin(a) + gy * math.cos(a)) * _FORESHORTENING_Y,
                    until,
                )
            )
        self.skip_zones = zones

    def _at_star_corner(self, frame: np.ndarray, plan: LineContour2DPlan) -> bool:
        """拐角刚转完、已经对着下一段白线了，而且旁边有星星。"""
        walked = self.patrol.walk_seconds
        if self.options.star_scan and star_nearby(frame):
            self.star_at = walked
        if abs(self.corner_px) < _CORNER_MIN_DEG * self._px_per_deg() or not plan.found or abs(plan.bearing_deg) > 20.0:
            return False
        return self.star_at is not None and walked - self.star_at <= _STAR_SEEN_S

    def _scan_corner(self) -> bool:
        """朝拐角外侧（水那边）一步步转 180 度再转回来，每一步都看有没有鱼，有就钓。返回 False = 要停下。"""
        ctx = self.ctx
        self._release_all()
        away = -1 if self.corner_px > 0 else 1
        self.corner_px, self.star_at = 0, None
        self.star_scans += 1
        ctx.log(f"到星星拐角了，朝{'左' if away < 0 else '右'}转 180 度再转回来找鱼影")
        start = ctx.yaw_px
        step = round(away * _SCAN_STEP_DEG * self._px_per_deg())
        before = self.casts
        for at in (*range(_SCAN_STEPS + 1), *range(_SCAN_STEPS - 1, 0, -1)):
            self._turn_view(start + at * step - ctx.yaw_px)
            ctx.wait(_SCAN_SETTLE_S)
            seen_at = ctx.clock()
            frame = ctx.capture()
            if not ctx.is_idle_hud(frame):
                break  # 有弹窗或界面挡着：转回去，交给主循环处理
            water = self._water_of(self._segment_water(frame))
            ready = [
                f
                for f in self._castable(self._detect(frame, water), water)
                if is_ready_to_cast_inland(f, water_mask=water, approach_shore=True)
            ]
            found = self._confirm(ready[0], frame_at=seen_at, was_walking=False) if ready else None
            if found is None:
                continue
            if not self._fish_session(*found, standing=True):
                return False
            if self.range_retry is not None:  # 沿线走近了补抛那套是按走路的朝向算的，这里用不了
                self._skip(self.range_retry.target, SKIP_ZONE_OUT_OF_RANGE_TTL_S)
                self.range_retry = None
            if self._limit_reached():
                break
        self._turn_view(start - ctx.yaw_px)
        ctx.wait(_SCAN_SETTLE_S)
        self.patrol.reset_line_search()
        self.skip_fish_until = 0.0
        self.walk_frame = self.look_at = None
        if self.casts == before:
            ctx.log("这个拐角没有够得着的鱼，接着沿白线走")
        return True

    # ------------------------------------------------------------ 界面上的事

    def _check_hud(self, frame: np.ndarray, now: float) -> str:
        """界面上的事先处理。返回 ok 接着走 / again 重新截图 / stop 停下。"""
        ctx, patrol, watch = self.ctx, self.patrol, self.watch
        if ctx.catch_bubble(frame):
            patrol.stop_walk(self.adapter)
            if watch.dismiss_overeat(frame):
                self.bubble_streak = 0
                return "again"
            self.bubble_streak += 1
            if self.bubble_streak >= 3 and watch.dismiss_popup(frame)[0]:
                self.bubble_streak = 0
                self._after_popup()
                return "again"
            ctx.io.press_key(VK_SPACE)
            ctx.wait(0.45)
            return "again"
        self.bubble_streak = 0
        call_xy = watch.incoming_call(frame)
        if call_xy is not None:
            patrol.stop_walk(self.adapter)
            watch.hang_up(call_xy)
            self._after_popup()
            return "again"
        if ctx.stamina_toast(frame):
            patrol.stop_walk(self.adapter)
            self.eat_attempts = 0
            if not self._recover_stamina(frame):
                return "stop"
            self._wait_idle()
            return "again"

        popup = watch.popup_cue(frame)
        if popup or not ctx.is_idle_hud(frame):
            return self._check_blocked_hud(frame, now, popup)
        self.retract_attempts = self.hidden_streak = 0

        hunger = watch.ensure_stamina(frame, self._release_all)
        ctx.check()
        if isinstance(hunger, StaminaExhausted):
            patrol.stop_walk(self.adapter)
            self._stop(f"饿到 0 了，{hunger.stop_reason}，停下")
            return "stop"
        if hunger.released:
            patrol.walking = False
        if hunger.eats_added > 0:
            self.eats += hunger.eats_added
            self._wait_idle()
            return "again"
        if watch.footprints_due():
            patrol.sync_sprint(self.runtime, self.adapter, frame, now, want=False)
            if watch.claim_footprints(self._release_all):
                self._after_popup()
                return "again"
        return "ok"

    def _check_blocked_hud(self, frame: np.ndarray, now: float, popup: bool) -> str:
        """右下角不是空闲的鱼竿、或者看着像有弹窗：先停下，再分清是地图、弹窗还是线还在水里。"""
        ctx, patrol, watch = self.ctx, self.patrol, self.watch
        patrol.sync_sprint(self.runtime, self.adapter, frame, now, want=False)
        patrol.stop_walk(self.adapter)
        ctx.wait(0.22)
        frame = ctx.capture()
        if watch.close_stuck_map(frame):
            self.hidden_streak = 0
            self._after_popup()
            return "again"
        if ctx.catch_bubble(frame):
            return "again"
        popup = popup or watch.popup_cue(frame)
        if popup or not ctx.is_idle_hud(frame):
            cleared, frame = watch.dismiss_popup(frame, defer_card=True)
            if cleared:
                self.hidden_streak = self.retract_attempts = 0
                self._after_popup()
                return "again"
            if popup:
                watch.popup_missed()
        if ctx.is_idle_hud(frame):
            self.hidden_streak = 0
            return "again"
        if not ctx.is_cast_line_active(frame):
            self.hidden_streak += 1
            if self.hidden_streak == 12 and watch.can_read:
                if not watch.recover_unknown(frame):
                    self._stop("画面一直被不认识的界面挡着，没法接着走，停下")
                    return "stop"
                self.hidden_streak = 0
                ctx.log("界面恢复了，接着走")
                return "again"
            ctx.log_every("hud-busy", "右下角工具栏暂时认不出来（可能在播动画或被界面挡住），等一下")
            ctx.wait(0.25)
            return "again"
        self.hidden_streak = 0
        self.retract_attempts += 1
        ctx.log("鱼线还在水里，先收竿再接着走")
        if ctx.retract_cast_and_wait(timeout_s=2.6, retries=1):
            self.retract_attempts = 0
        elif self.retract_attempts >= 2:
            ctx.wait(1.2)
            self.retract_attempts = 0
        return "again"

    # ------------------------------------------------------------ 主循环

    def _track_range_retry(
        self, castable: list[FishShadow], water: np.ndarray | None, now: float
    ) -> tuple[list[FishShadow], FishShadow | None]:
        """正在走近刚才够不着的那条：返回（这一帧可以钓的鱼，改钓别的鱼时放弃的那条）。"""
        retry = self.range_retry
        if retry is None:
            return castable, None
        if retry.expired(self.patrol.walk_seconds, now):
            self._skip(retry.target, SKIP_ZONE_OUT_OF_RANGE_TTL_S)
            self.range_retry = None
            return [], None
        before = retry.target
        closer = retry.observe(castable, self.patrol.walk_seconds)
        if closer is not None:
            return [closer], None
        after = retry.target
        others = [
            f
            for f in castable
            if f is not after
            and is_ready_to_cast_inland(f, water_mask=water)
            and all(math.dist((f.cx, f.cy), (t.cx, t.cy)) > SKIP_ZONE_RADIUS_PX for t in (before, after))
        ]
        return (others, after) if others else ([], None)

    def _try_slope(self, frame: np.ndarray, plan: LineContour2DPlan) -> bool:
        """走到线头（或者直道上白线突然没了）时，看看是不是斜坡隔断的。走过去了返回 True。"""
        patrol = self.patrol
        if plan.found and not plan.at_dead_end:
            if plan.reach_px >= 120.0 and plan.dist_to_line_px <= 75.0:
                self.slope_failed = False
            return False
        if not self.options.cross_slopes or self.slope_failed:
            return False
        if plan.at_dead_end:
            at_end = patrol.dead_end_ticks + 1 >= max(DEAD_END_CONFIRM_TICKS, patrol._dead_end_creep_ticks + 1)
        else:
            at_end = patrol._last_seen_straight and patrol.missing_ticks == BLIND_WALK_TICKS
        if not at_end:
            return False
        patrol.sync_sprint(self.runtime, self.adapter, frame, self.ctx.clock(), want=False)
        if self.slope.cross(frame) == "crossed":
            self.slopes += 1
            self.skip_zones.clear()
            self.skip_fish_until = 0.0
            self.range_retry = None
            return True
        self.slope_failed = True
        return False

    def _check_stuck(self, frame: np.ndarray) -> str:
        """一直往前走地面却没动（坡边、木栏、家具顶住了）：先冲刺半秒，还不行往旁边挪，再不行就掉头。返回 ok / again / stop。"""
        prev, self.walk_frame = self.walk_frame, None
        if prev is None:
            return "ok"
        if not stood_still(prev, frame):
            self.stuck_ticks = self.unstick_tries = 0
            self.dashed = False
            return "ok"
        self.stuck_ticks += 1
        if self.stuck_ticks < _STUCK_TICKS:
            return "ok"
        self.stuck_ticks = 0
        patrol = self.patrol
        patrol.stop_walk(self.adapter)
        if not self.dashed:
            self.dashed = True
            if not stood_still(frame, dash_forward(self.runtime, self.adapter, patrol, frame)):
                return "again"
        if self.unstick_tries < _UNSTICK_TRIES:
            side = "right" if self.unstick_tries else "left"
            self.ctx.log_every("pond-stuck", "走不动了，往旁边挪一点再走")
            _hold_keys_pulse(self.adapter, (side,), 0.5 if self.unstick_tries else 0.25)
            self.unstick_tries += 1
            return "again"
        self.unstick_tries = 0
        self.dashed = False
        if not self.options.turn_at_end:
            self._stop("前面走不过去，停下（白线上有东西挡着，或者斜坡上不去）")
            return "stop"
        self.ctx.log("前面走不过去，掉头往回走")
        smooth_white_line_turnaround(
            self.runtime,
            self.adapter,
            plan_fn=self._plan,
            camera_move_fn=relative_camera,
            turn_sign=1,
            px_per_deg=patrol.cam_px_per_deg,
        )
        patrol.reset_line_search()
        self._note_turnaround()
        return "again"

    def _note_turnaround(self) -> None:
        self.turnarounds += 1
        self.slope_failed = False
        self.skip_zones.clear()
        self.skip_fish_until = 0.0
        self.range_retry = None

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
        slope = "遇到斜坡走过去接上，" if self.options.cross_slopes else ""
        ctx.log(f"开始鱼塘巡逻钓鱼（{target}，{self.strategy.label}，白线围成圈就一直绕，{slope}{end}）")
        if not ctx.ensure_rod_equipped():
            self.stop_reason = "手上不是鱼竿，切换失败"
            return
        saved = _load_saved_yaw_px_per_deg()
        if saved is not None:
            patrol.seed_cam_calibration(saved)
        ok, _, _, _ = patrol.startup(self.runtime, self.adapter, align_camera=True)
        ctx.check()
        if not ok:
            self._stop("没找到白线，停下（站在白线上、让线朝画面上方，前面一段别被树冠或家具挡住）")
            return
        ctx.log("找到白线了，沿线找鱼")
        self._start_knock_sound()
        if self.watch.claim_footprints(self._release_all):
            self._after_popup()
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
                self.walk_frame = self.look_at = None
                continue
            self._note_look(now)
            stuck = self._check_stuck(frame)
            if stuck == "stop":
                return
            if stuck == "again":
                continue

            scene = self._segment(frame)
            water = self._water_of(scene)
            seen = self._detect(frame, water) if now >= self.skip_fish_until else []
            castable = self._castable(seen, water)
            if seen and not castable:
                ctx.log_every(
                    "fish-far", f"看到鱼影（{seen[0].cx:.0f},{seen[0].cy:.0f}），太远、隔着岸或刚放弃过，先接着走"
                )
            castable, dropped = self._track_range_retry(castable, water, now)
            plan: LineContour2DPlan | None = None
            if castable:
                ready, plan = _select_ready_inland_fishes(
                    castable,
                    frame=frame,
                    seg_res=scene,
                    water_mask=water,
                    approach_shore=True,
                    plan_frame=self._plan_scene,
                )
                if ready:
                    was_walking = patrol.walking
                    patrol.stop_walk(self.adapter)
                    stopped_at = ctx.clock()
                    patrol.sync_sprint(self.runtime, self.adapter, frame, now, want=False)
                    self.look_at = None
                    found = self._confirm(ready[0], frame_at=now, was_walking=was_walking, stopped_at=stopped_at)
                    if found is not None:
                        if dropped is not None:
                            self._skip(dropped, SKIP_ZONE_OUT_OF_RANGE_TTL_S)
                            self.range_retry = None
                        if not self._fish_session(*found):
                            return
                        continue
                    self.passed_fish += 1
                    ctx.log_every("fish-gone", "停下来再看，鱼影不见了，接着走", 3.0)
                else:
                    near = castable[0]
                    ctx.log_every("fish-near", f"看到鱼影（{near.cx:.0f},{near.cy:.0f}），还不够近，接着走近")
            if plan is None:
                plan = self._plan_scene(frame, scene)
            if self._at_star_corner(frame, plan):
                if not self._scan_corner():
                    return
                continue
            if self._try_slope(frame, plan):
                self.look_at = None
                continue

            yaw_before = ctx.yaw_px
            status, moved_px = patrol.step(
                self.runtime,
                self.adapter,
                frame,
                plan,
                now=now,
                align_camera=True,
                loop_at_end=self.options.turn_at_end,
                has_fish_candidate=bool(castable) or self.range_retry is not None,
                enable_sprint=self.options.sprint and self.range_retry is None,
                tick_s=PATROL_TICK_S if self.options.sprint else CAREFUL_PULSE_S,
            )
            if not self.options.sprint and patrol.walking:
                patrol.stop_walk(self.adapter)
                ctx.wait(_STEP_SETTLE_S)
            if status == "pivoted" and plan.found:
                self.corner_px += ctx.yaw_px - yaw_before
            elif status != "pivoted":
                self.corner_px = 0
            if status == "moved":
                self.walk_frame = frame
                if plan.found:
                    self.line_loss_retried = False
                self.skip_zones = shift_skip_zones(self.skip_zones, shift_dy=moved_px, now=ctx.clock())
            elif status == "turned_around":
                self._note_turnaround()
                ctx.log("白线到头了，掉头往回走")
            elif status == "line_lost":
                if not self.line_loss_retried and self.watch.dismiss_popup(ctx.capture())[0]:
                    self.line_loss_retried = True
                    self._after_popup()
                    continue
                self._stop("看不到脚下的白线了，停下（白线有没有断、有没有被树冠或家具挡住？）")
                return
            elif status == "route_end":
                self._stop("走到白线尽头了，停下")
                return
