# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）的 agent/action/tree_chopping.py
# （原作者 architect9331 及贡献者，AGPL-3.0-only）。
"""Top-down road-following auto tree-chopping pipeline for 《星布谷地》(Petit Planet).

Layout: a 1-tile-wide continuous main road laid 1 tile away from tree trunks, with a task-spot (chop) tile
placed right against each trunk between the road and the tree (either side of the road).

1. Auto-equips the axe via the `Tab` radial tool wheel, disables sprint, locks maximum top-down pitch,
   self-calibrates the live CIE Lab tile colors, and rotates the camera so the main road runs UP the
   screen (`W` = forward along the road).
2. Walks `W` along the road; whenever an unchopped chop spur sits beside the current row, aligns the row,
   steps `A` (left) / `D` (right) onto it (the trunk behind it stops any overshoot), swings `chop_hits`
   times, holds `F` to pick up, and steps back onto the road.
3. Every chopped tile is tracked on screen (and re-mapped across corner camera turns) so it is never
   chopped twice.
4. At a 90-deg road corner, rotates the camera ±90 deg so the new leg runs up again; stops at the road's
   dead end or when the game reports multiplayer vitality is used up ("联机生机值已耗尽").
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from betterpp.tree.controls import ensure_stamina as _ensure_stamina
from betterpp.tree.controls import ensure_walk_mode as _ensure_walk_mode  # noqa: F401  blind.py 从这里拿
from betterpp.tree.controls import hold_binding_timed as _hold_binding_timed
from betterpp.tree.host import (
    CENTER_TOAST_ROI,
    MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    DialogueDetector,
    ForegroundInput,
    Frame,
    NavigationError,  # noqa: F401  blind.py、line_walk.py 从这里拿
    Runtime,
)
from betterpp.tree.pickup_prompt import HOLD_SECONDS, PICKUP_LABEL_PICK, PickupDetector, PickupHit
from betterpp.tree.stamina import FoodVision, StaminaService
from betterpp.tree.vision import (
    CARDINAL_DIRS,
    DIR_TO_KEY_NAME,
    PLAYER_TILE_CENTER_XY,
    ForwardChopTile,
    TileGridSnapshot,
    TileLabCalibration,
    TilePreset,
    TreeChoppingVision,
    analyze_tile_grid,
    detect_cardinal_tree_direction,
    ensure_axe_equipped,
    observe_forward_view,
)

DEFAULT_CHOP_HITS: int = 3
# Tap-to-tap swing spacing. One swing (raise, strike, pull the axe back out of the trunk) takes ~1.4 s, and a tap
# during it is dropped: at ~1.3 s spacing the 2nd of 3 taps landed mid-swing and the tree took only two hits.
DEFAULT_CHOP_INTERVAL_S: float = 1.7
# Held swing (the task default): one long press of the attack button chops on by itself, no further presses
# (players asked for it after tapped trees took only two hits). Player's 12-11 17:05 recording: the swings
# started 2.43 / 3.37 / 4.33 / 5.30 s into the press (~0.95 s apart; the axe icon lights up for each one), the
# tree fell after the 4th and no 5th followed. The 4th starts ~2.9 s in and lands ~0.3 s later, a 5th would
# start ~3.8 s in: letting go at 3.5 s gives four swings and no swing at nothing.
DEFAULT_CHOP_HOLD_S: float = 3.5
SWING_S: float = 0.95  # One held swing.
CHOP_HOLD_POLL_S: float = 0.35  # Stamina / empty-tile checks while the button is held.
# A task tile with no tree: the first swing carries the character on. Checked from this far into the press
# until the 2nd swing is through (before the 3rd), so an empty tile costs one swing, two at most.
HOLD_EMPTY_PROBE_FROM_S: float = 0.7
DEFAULT_PICKUP_HOLD_S: float = 1.0
DEFAULT_WALK_STEP_S: float = 0.22
# Safety stop for a run that walks on without chopping (off the route, or round a loop road): this many steps in a
# row with no tree coming down. It counts from the last tree, so a long route is never cut short (a fixed 600 steps
# for the whole run stopped a 12-17 run at its 205th tree). Over 13 logged runs a tree came down every ~3 steps
# (p99 11); the longest gap, 18 steps, was a U-turn at the end of a leg. 100 steps of walking take ~1 min.
DEFAULT_MAX_STEPS_WITHOUT_TREE: int = 100
DEFAULT_MAX_TREES: int = 0  # 0 = unlimited until end of tile route
# Route styles: 耕种土路 + 绿茵场 white line (the task default), low-angle backward white line, or older colored tiles.
ROUTE_STYLE_LINE: str = "line"
ROUTE_STYLE_LOW_ANGLE_BACKWARD: str = "low_angle_backward"
DEFAULT_ROUTE_STYLE: str = ROUTE_STYLE_LINE


STALL_MOTION_MAD_MIN: float = 1.2


@dataclass(frozen=True)
class TreeChoppingResult:
    succeeded: bool
    trees_chopped: int
    grid_steps: int
    food_eaten: int
    stop_reason: str

    @classmethod
    def stamina_stop(cls, food: FoodVision, trees: int, steps: int, eaten: int) -> TreeChoppingResult:
        if food.metrics.blocked:
            return cls(False, trees, steps, eaten, food.metrics.stop_code)
        return cls(True, trees, steps, eaten, "no_stamina")


def _frame_ground_mad(prev_bgr: Frame | None, curr_bgr: Frame | None) -> float:
    """Measure mean absolute pixel difference in the central ground region to detect movement stall."""
    if prev_bgr is None or curr_bgr is None or prev_bgr.shape != curr_bgr.shape or prev_bgr.ndim != 3:
        return 999.0
    h, w = prev_bgr.shape[:2]
    y0, y1 = int(h * 0.28), max(int(h * 0.28) + 1, int(h * 0.78))
    x0, x1 = int(w * 0.18), max(int(w * 0.18) + 1, int(w * 0.82))
    pg = cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(pg, cg))) if pg.size > 0 else 0.0


def _tap_primary_action(runtime: Runtime, adapter: ForegroundInput, seconds: float = 0.06) -> bool:
    """Trigger one tool swing via logical `primary_action` (default `MouseLeft`)."""
    adapter.check()
    binding = adapter.bindings.get("primary_action")
    if binding.kind == "mouse":
        return bool(adapter.click_mouse(binding.code, seconds=seconds))
    return bool(runtime.controller.post_click_key(binding.code).wait().succeeded)


def chop_plan_zh(chop_hits: int, chop_interval_s: float, chop_hold_s: float) -> str:
    """How each tree is swung at, for the start log line."""
    if chop_hold_s > 0.0:
        return f"每棵长按挥斧 {float(chop_hold_s):.1f}s"
    return f"每棵挥斧 {max(1, int(chop_hits))} 次，间隔 {float(chop_interval_s):.1f}s"


def pickup_plan_zh(pickup_hold_s: float | None) -> str:
    return "自动拾取已关闭" if pickup_hold_s is None else f"长按拾取 {pickup_hold_s:.1f}s"


def chop_done_zh(chop_hits: int, chop_hold_s: float, pickup_hold_s: float | None) -> str:
    swing = f"长按挥斧 {chop_hold_s:.1f}s" if chop_hold_s > 0.0 else f"挥斧 {max(1, int(chop_hits))} 次"
    return swing if pickup_hold_s is None else f"{swing} + 长按拾取"


def _has_vitality_exhausted_toast(runtime: Runtime, frame: Frame | None) -> bool:
    """Whether the game's "联机生机值已耗尽" toast is up (tool use on a friend's island has run out).

    Same stop check as the fishing tasks: the game shows no "bag full" style toast for this (upstream #260 / #265).
    """
    if frame is None or not callable(getattr(runtime, "find_text", None)):
        return False
    return (
        runtime.find_text(MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True)
        is not None
    )


def _has_low_stamina_signal(
    runtime: Runtime,
    food_vision: FoodVision,
    frame: Frame | None,
) -> bool:
    if frame is None:
        return False
    return StaminaService(runtime, food_vision).low_signal(frame)


def _execute_chop_and_pickup(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    food_vision: FoodVision,
    pickup_detector: PickupDetector | None,
    dialogue_detector: DialogueDetector | None,
    *,
    ref_frame: Frame | None,
    grid: TileGridSnapshot | None,
    preset: TilePreset | None = None,
    forced_tree_dir: str | None = None,
    already_facing_tree: bool = False,
    face_seconds: float | None = None,
    face_wait_s: float | None = None,
    pickup_wait_s: float = 0.22,
    on_pickup_frame: Callable[[Frame], None] | None = None,
    chop_hits: int,
    chop_interval_s: float,
    pickup_hold_s: float | None,
    auto_eat: bool,
    empty_tile_probe: Callable[[Frame], bool] | None = None,
    chop_hold_s: float = 0.0,
) -> tuple[str, int, str]:
    """Face the adjacent cardinal tree direction (`W` by default on North spurs), chop, and hold `F`.

    `chop_hold_s > 0`: hold the attack button that long (swings repeat while it is held); a stamina drop
    mid-hold lets go, eats, and holds again for the time left plus one swing. Otherwise `chop_hits` taps
    spaced `chop_interval_s`.

    Returns `(outcome, food_eaten_delta, tree_cardinal_dir)` where `outcome` is `"ok"`,
    `"no_stamina"`, `"vitality_exhausted"`, `"stopped"`, `"axe_lost"`, or `"no_tree"` (`empty_tile_probe` saw
    the first swing carry the character on past the tile: no trunk there, so no more swings and no pickup).
    """
    eaten_total = 0

    pre_frame = runtime.capture() if ref_frame is None else ref_frame
    # Fast-path check on the pre-existing frame (zero extra captures when already holding the axe).
    # Defer any actual tool-wheel recovery until after stamina recovery and turning to face the tree,
    # so a settled post-turn frame can confirm the axe state first and any real wheel click happens
    # while facing the trunk rather than an open lane.
    axe_confirmed = not vision.axe_action_ready or (
        pre_frame is not None and vision.is_axe_equipped(pre_frame, runtime=runtime)
    )

    ok_stam, eaten_now, pre_frame = _ensure_stamina(
        runtime,
        adapter,
        vision,
        food_vision,
        pre_frame,
        auto_eat=auto_eat,
        dialogue_detector=dialogue_detector,
    )
    eaten_total += eaten_now
    if not ok_stam:
        return ("no_stamina", eaten_total, "north")
    if eaten_now > 0 and vision.axe_action_ready:
        axe_confirmed = pre_frame is not None and vision.is_axe_equipped(pre_frame, runtime=runtime)

    if forced_tree_dir in CARDINAL_DIRS:
        tree_dir = str(forced_tree_dir)
    else:
        tree_dir = (
            detect_cardinal_tree_direction(pre_frame, grid=grid, preset=preset) if pre_frame is not None else "north"
        )
    face_key = DIR_TO_KEY_NAME[tree_dir]
    if not already_facing_tree:
        default_face_s = 0.06 if forced_tree_dir else 0.075
        _hold_binding_timed(adapter, face_key, face_seconds if face_seconds is not None else default_face_s)
        runtime.sleep(0.12 if face_wait_s is None else face_wait_s)
    else:
        runtime.sleep(0.06)

    if not axe_confirmed and not runtime.stopped:
        axe_frame = runtime.capture()
        if axe_frame is not None:
            if not vision.is_axe_equipped(axe_frame, runtime=runtime):
                if not ensure_axe_equipped(runtime, adapter, vision, frame=axe_frame):
                    return ("axe_lost", eaten_total, tree_dir)
        elif pre_frame is not None:
            if not ensure_axe_equipped(runtime, adapter, vision, frame=pre_frame):
                return ("axe_lost", eaten_total, tree_dir)

    if chop_hold_s > 0.0:
        held_outcome, eaten_held = _hold_chop(
            runtime,
            adapter,
            vision,
            food_vision,
            dialogue_detector,
            hold_s=float(chop_hold_s),
            face_key=face_key,
            auto_eat=auto_eat,
            empty_tile_probe=empty_tile_probe,
            reface_s=face_seconds if face_seconds is not None else 0.075,
            reface_wait_s=0.14 if face_wait_s is None else face_wait_s,
        )
        eaten_total += eaten_held
        if held_outcome is not None:
            return (held_outcome, eaten_total, tree_dir)
        return _pickup_after_chop(
            runtime,
            adapter,
            pickup_detector,
            pickup_hold_s,
            eaten_total,
            tree_dir,
            wait_s=pickup_wait_s,
            on_pickup_frame=on_pickup_frame,
        )

    swings_done = 0
    stamina_retries = 0
    total_hits = max(1, int(chop_hits))
    interval = max(0.20, float(chop_interval_s))
    tap_times: list[float] = []

    def _log_taps(tag: str) -> None:
        # Testers report trees taking only two hits: the real tap-to-tap gaps show whether this build spaced
        # the swings as set.
        gaps = "/".join(f"{b - a:.2f}" for a, b in zip(tap_times, tap_times[1:]))
        runtime.log(f"挥斧 {len(tap_times)} 次{tag}，实际间隔 {gaps or '-'} 秒（设定 {interval:.2f}）。", detail=True)

    while swings_done < total_hits and not runtime.stopped:
        t_tap = time.perf_counter()
        tap_times.append(t_tap)
        _tap_primary_action(runtime, adapter, seconds=0.06)

        first_wait = min(0.45, interval * 0.5)
        runtime.sleep(first_wait)
        mid_frame = runtime.capture()
        if _has_low_stamina_signal(runtime, food_vision, mid_frame):
            stamina_retries += 1
            ok_rec, eaten_rec, after_eat = _ensure_stamina(
                runtime,
                adapter,
                vision,
                food_vision,
                mid_frame,
                attempts=stamina_retries - 1,
                auto_eat=auto_eat,
                force_eat=True,
                dialogue_detector=dialogue_detector,
            )
            eaten_total += eaten_rec
            if not ok_rec:
                return ("no_stamina", eaten_total, tree_dir)
            if (
                after_eat is not None
                and vision.axe_action_ready
                and not vision.is_axe_equipped(after_eat, runtime=runtime)
            ):
                if not ensure_axe_equipped(runtime, adapter, vision, frame=after_eat):
                    return ("axe_lost", eaten_total, tree_dir)
            _hold_binding_timed(adapter, face_key, 0.075)
            runtime.sleep(0.14)
            continue

        # Tap to tap: the capture and stamina check above come out of the interval instead of adding to it.
        if empty_tile_probe is not None and swings_done == 0 and total_hits > 1:
            # Once the first swing has played out, before the next tap would carry the character on further.
            probe_wait = EMPTY_SPUR_PROBE_AFTER_S - (time.perf_counter() - t_tap)
            if probe_wait > 0.0:
                runtime.sleep(probe_wait)
            probe_frame = runtime.capture()
            if probe_frame is not None and empty_tile_probe(probe_frame):
                _log_taps("（没有树，提前结束）")
                return ("no_tree", eaten_total, tree_dir)
        rest_wait = interval - (time.perf_counter() - t_tap)
        if rest_wait > 0.0:
            runtime.sleep(rest_wait)
        swings_done += 1

    _log_taps("")
    if runtime.stopped:
        return ("stopped", eaten_total, tree_dir)
    return _pickup_after_chop(
        runtime,
        adapter,
        pickup_detector,
        pickup_hold_s,
        eaten_total,
        tree_dir,
        wait_s=pickup_wait_s,
        on_pickup_frame=on_pickup_frame,
    )


def _pickup_offered(runtime: Runtime, detector: PickupDetector, frame: Frame) -> bool:
    """The game shows the plain `[F] 拾取` prompt, no other one."""
    hit = detector.probe(frame, runtime, allow_key_fallback=True)
    return isinstance(hit, PickupHit) and hit.label == PICKUP_LABEL_PICK


def pickup_on_walk_frame(
    runtime: Runtime,
    adapter: ForegroundInput,
    detector: PickupDetector | None,
    frame: Frame,
    *,
    log_tag: str = "随手拾取：赶路时",
) -> bool:
    """Use the assist's hold mode once per completed walk step. Never take over movement or retry a step.

    Returns whether the interact key was held.
    """
    if detector is None or not detector.ready or runtime.stopped:
        return False
    generation = adapter.generation
    if not _pickup_offered(runtime, detector, frame):
        return False
    if runtime.stopped or not adapter.foreground() or adapter.generation != generation:
        return False
    _hold_binding_timed(adapter, "interact", HOLD_SECONDS)
    runtime.log(f"{log_tag}识别到「拾取」，已长按交互键。", detail=True)
    return True


def _pickup_after_chop(
    runtime: Runtime,
    adapter: ForegroundInput,
    pickup_detector: PickupDetector | None,
    pickup_hold_s: float | None,
    eaten_total: int,
    tree_dir: str,
    *,
    wait_s: float = 0.22,
    on_pickup_frame: Callable[[Frame], None] | None = None,
) -> tuple[str, int, str]:
    """A disabled pickup still needs the post-swing vitality check and blind route frame."""
    if pickup_hold_s is not None and (pickup_detector is None or not pickup_detector.ready):
        runtime.log("跳过砍后拾取，拾取检测器不可用。", detail=True)
        pickup_hold_s = None

    delay = wait_s if pickup_hold_s is not None else 0.0
    # Allow late drops in faster modes. Keep the configured blind wait plus one retry.
    remaining = max(0.12, 0.72 - delay)
    deadline = time.monotonic() + delay + remaining
    holds = 0
    last_frame = None
    while True:
        if delay > 0:
            runtime.sleep(delay)
        if runtime.stopped:
            return ("stopped", eaten_total, tree_dir)
        post_frame = runtime.capture()
        if post_frame is not None:
            last_frame = post_frame
        if _has_vitality_exhausted_toast(runtime, post_frame):
            return ("vitality_exhausted", eaten_total, tree_dir)
        if pickup_hold_s is None or holds == 2 or pickup_detector is None:
            break

        hit = pickup_detector.probe(post_frame, runtime, allow_key_fallback=True) if post_frame is not None else None
        if runtime.stopped:
            return ("stopped", eaten_total, tree_dir)
        action = "补捡" if holds else "拾取"
        if hit == "other":
            runtime.log(f"跳过砍后{action}，当前交互目标不是拾取。", detail=True)
            break
        if hit is None:
            remaining = min(remaining, deadline - time.monotonic())
            if holds or remaining <= 0.001:
                runtime.log(f"跳过砍后{action}，未识别到有效交互提示。", detail=True)
                break
            delay = min(0.12, remaining)
            remaining -= delay
            continue
        _hold_binding_timed(adapter, "interact", max(0.20, pickup_hold_s) if not holds else 0.50)
        runtime.log(f"砍后{action}已长按交互键。", detail=True)
        delay = 0.14 if not holds else 0.12
        holds += 1

    if on_pickup_frame is not None and last_frame is not None:
        on_pickup_frame(last_frame)
    return ("ok", eaten_total, tree_dir)


def _hold_chop(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    food_vision: FoodVision,
    dialogue_detector: DialogueDetector | None,
    *,
    hold_s: float,
    face_key: str,
    auto_eat: bool,
    empty_tile_probe: Callable[[Frame], bool] | None,
    reface_s: float = 0.075,
    reface_wait_s: float = 0.14,
) -> tuple[str | None, int]:
    """Hold the attack button for `hold_s` in total. Returns `(stop_outcome or None, food eaten)`.

    Time is counted in `adapter.wait` chunks (the hold itself), so checks between chunks never stretch it.
    Out of stamina mid-hold: let go, eat, face the tree again and hold for what was left plus one swing (the
    swing the stamina ran out on may not have landed), never longer than `hold_s`.
    """
    eaten = 0
    remaining = float(hold_s)
    recoveries = 0
    trail: list[str] = []
    while remaining > 1e-6 and not runtime.stopped:
        adapter.check()
        held = 0.0
        low = False
        no_tree = False
        with adapter.pressed("primary_action"):
            while held < remaining - 1e-6 and not runtime.stopped:
                chunk = min(CHOP_HOLD_POLL_S, remaining - held)
                adapter.wait(chunk, restore=False)
                held += chunk
                frame = runtime.capture()
                if (
                    empty_tile_probe is not None
                    and recoveries == 0
                    and HOLD_EMPTY_PROBE_FROM_S <= held <= 2.0 * SWING_S
                    and frame is not None
                    and empty_tile_probe(frame)
                ):
                    no_tree = True
                    break
                if _has_low_stamina_signal(runtime, food_vision, frame):
                    low = True
                    break
        trail.append(f"{held:.2f}")
        if no_tree:
            runtime.log(f"长按挥斧 {' + '.join(trail)} 秒（没有树，提前结束）。", detail=True)
            return ("no_tree", eaten)
        if not low:
            break
        recoveries += 1
        runtime.log(f"长按挥斧到 {held:.1f} 秒时体力不足，先补充体力再继续。", detail=True)
        ok_rec, eaten_rec, after_eat = _ensure_stamina(
            runtime,
            adapter,
            vision,
            food_vision,
            frame,
            attempts=recoveries - 1,
            auto_eat=auto_eat,
            force_eat=True,
            dialogue_detector=dialogue_detector,
        )
        eaten += eaten_rec
        if not ok_rec:
            return ("no_stamina", eaten)
        if after_eat is not None and vision.axe_action_ready and not vision.is_axe_equipped(after_eat, runtime=runtime):
            # Eating can momentarily fade the bottom-right tool icon; wait briefly and re-verify before opening Tab.
            runtime.sleep(0.25)
            if runtime.stopped:
                return ("stopped", eaten)
            recheck_eat = runtime.capture()
            check_frame = recheck_eat if recheck_eat is not None else after_eat
            if not vision.is_axe_equipped(check_frame, runtime=runtime):
                if not ensure_axe_equipped(runtime, adapter, vision, frame=check_frame):
                    return ("axe_lost", eaten)
        _hold_binding_timed(adapter, face_key, reface_s)
        runtime.sleep(reface_wait_s)
        remaining = min(float(hold_s), remaining - held + SWING_S)
    if runtime.stopped:
        return ("stopped", eaten)
    runtime.log(f"长按挥斧 {' + '.join(trail)} 秒（设定 {float(hold_s):.1f}）。", detail=True)
    return (None, eaten)


# Forward walk model: a `W` hold of `t` s moves the ground `v * (t - dead)` px on screen. Live 23:48 run:
# `v` ~300 px/s, ~0.08 s dead time while already walking, ~0.2 s from a sideways stance (turn in place);
# 0.45 s cruise steps moved 107-124 px, not the 72 px that `FORWARD_PX_PER_S` assumed. `v` is
# re-measured on the fly from chop tiles tracked across consecutive cruise steps (zoom / buffs vary).
WALK_SPEED_INIT_PX_S: float = 260.0
WALK_SPEED_MIN_PX_S: float = 110.0
WALK_DEAD_S: float = 0.08
# Row alignment before a side chop. Standing taps are coarse: any `W` tap moves ~35 px (live 00:35 run:
# 0.11 s -> 37 px, 0.12 s -> 38 px) and `S` from a north-facing stance first turns around (0.15 s -> 4 px,
# 0.16 s -> 7 px). The sideways step onto the task tile still meets the trunk ~0.4 tile off its row, so
# only clearly-off rows are corrected.
ROW_ALIGN_AHEAD_TOL_PX: float = 20.0
ROW_ALIGN_BEHIND_TOL_PX: float = 30.0
STAND_W_TAP_MIN_PX: float = 33.0
BACKWARD_TURN_S: float = 0.135
# "进站挥斧": the task tile sits between the road and the trunk, and the axe only reaches the trunk from the
# tile (live 00:35 run, from the road: no wood from the first 9 big trees, and each whiff's ~1.1 s stumble
# swallowed the next swing). Step sideways onto it: walking that way also turns the character to the tree,
# and the trunk often stops the walk early (live 01:05 run: blocked ~50 px off the road, a second tap did
# not move), so a step that ends >= `SPUR_ON_TILE_MIN_PX` out is taken as arrived.
SPUR_TILE_OFFSET_PX: float = 88.0
SPUR_ON_TILE_MIN_PX: float = 46.0
SPUR_STEP_MARGIN_S: float = 0.04
SPUR_STEP_MIN_S: float = 0.12
SPUR_STEP_MAX_S: float = 0.70
SPUR_STEP_SETTLE_S: float = 0.12
# A task tile with no tree beside it: nothing stops the axe swing, which carries the character on past the tile
# (12-11 tester run: 78 px off the road column after the step, 106-125 px after the first swing, out of the road
# window after the second; the loop then took the tile it had just "chopped" for a new one on the far side).
# Beside a tree the same 74-88 px step settled back to ~40 px through every swing. Other runs stood 100-150 px
# out beside a tree, so it takes both: far out, and farther than right after the step.
EMPTY_SPUR_OFF_PX: float = 85.0
EMPTY_SPUR_GAIN_PX: float = 20.0
EMPTY_SPUR_PROBE_AFTER_S: float = 1.0
# A standing tap against the current facing first turns in place (~0.10 s for 180 deg).
REVERSE_TURN_S: float = 0.10
# Let the character finish moving (pickup auto-walk, key-release glide) before measuring its offset:
# a capture 50 ms after release still showed it ~20 px short of where it stopped.
SETTLE_POLL_S: float = 0.07
SETTLE_STILL_PX: float = 4.0
# Standing `A`/`D` taps are coarse (live 00:19 run): any tap moves ~50 px (0.09 s -> 54 px), longer ones
# ~25 px + 300 px/s, while a reversal right after another tap mostly turns in place (0.11-0.14 s ->
# ~10 px). A closed loop on that oscillated D -> A -> A -> D after every chop. So: no standing pulse
# below `RECENTER_MIN_OFFSET_PX` (the walking trim fixes those for free) and never a reversal tap.
RECENTER_MIN_OFFSET_PX: float = 45.0
STAND_LATERAL_GLIDE_PX: float = 25.0
STAND_LATERAL_PX_PER_S: float = 300.0
SIDE_READY_DY_PX: float = 24.0
SIDE_READY_BEHIND_DY_PX: float = 85.0
RAIL_OFF_ROAD_PX: float = 34.0  # Standing on the road reads |rail_dx| <= ~26 px; on a spur ~40-100 px.
SIDE_APPROACH_DY_PX: float = 170.0
GROUND_FORESHORTEN: float = 0.75
CHOP_MEMORY_MATCH_PX: float = 55.0
CHOP_MEMORY_ANCHOR_PX: float = 80.0
CHOP_MEMORY_FORGET_AHEAD_DY: float = -320.0
CHOP_MEMORY_FORGET_DY: float = 600.0
MEMORY_RAIL_SHIFT_MIN_PX: float = 12.0
MEMORY_RAIL_SHIFT_MAX_PX: float = 150.0


@dataclass
class _ChopMemory:
    """A chopped tile tracked by its on-screen offset from the feet (`pred_dx`, `pred_dy`).

    Tracking the full 2D position (not just road side) keeps a chopped spur remembered even if the
    character drifts sideways onto it, so it is never chopped twice as a "tile under the feet".
    """

    pred_dx: float
    pred_dy: float


def _track_chop_memories(
    memories: list[_ChopMemory],
    tiles: list[ForwardChopTile],
    progress_px: float,
) -> list[ForwardChopTile]:
    """Re-anchor every chopped-tile memory onto its live tile and return only never-chopped tiles.

    Each memory predicts its tile's new position from estimated forward progress and absorbs the nearest
    tile within `CHOP_MEMORY_MATCH_PX`; distinct chop tiles are always >= ~100 px apart.
    """
    absorbed: set[int] = set()
    kept: list[_ChopMemory] = []
    for mem in memories:
        expect_dx = mem.pred_dx
        expect_dy = mem.pred_dy + float(progress_px)
        best_idx: int | None = None
        best_err = CHOP_MEMORY_MATCH_PX
        for idx, tile in enumerate(tiles):
            if idx in absorbed:
                continue
            err = math.hypot(tile.dx - expect_dx, tile.dy - expect_dy)
            if err <= best_err:
                best_idx, best_err = idx, err
        if best_idx is not None:
            mem.pred_dx = tiles[best_idx].dx
            mem.pred_dy = tiles[best_idx].dy
            absorbed.add(best_idx)
        else:
            mem.pred_dy = expect_dy
        if CHOP_MEMORY_FORGET_AHEAD_DY <= mem.pred_dy <= CHOP_MEMORY_FORGET_DY:
            kept.append(mem)
    memories[:] = kept
    return [tile for idx, tile in enumerate(tiles) if idx not in absorbed]


def _rotate_chop_memories(memories: list[_ChopMemory], quarter_turns: int) -> None:
    """Re-map chopped-tile memories into the new screen frame after a `k * 90 deg` camera turn at a corner.

    `+1` rotates the ground counter-clockwise on screen (`East -> North`), `-1` clockwise (`West -> North`).
    This keeps the inside-corner tile (adjacent to both legs) from being chopped again on the new leg.
    """
    k = int(quarter_turns)
    out: list[_ChopMemory] = []
    for mem in memories:
        gx = mem.pred_dx
        gy = mem.pred_dy / GROUND_FORESHORTEN
        for _ in range(abs(k)):
            gx, gy = (gy, -gx) if k > 0 else (-gy, gx)
        pred_dy = gy * GROUND_FORESHORTEN
        if abs(gx) <= 260.0 and CHOP_MEMORY_FORGET_AHEAD_DY <= pred_dy <= CHOP_MEMORY_FORGET_DY:
            out.append(_ChopMemory(pred_dx=gx, pred_dy=pred_dy))
    memories[:] = out


# Reads one frame into a view with `rail_x`, `tiles` and `side_tiles()`: `ForwardView` on tile-color routes,
# `LineRouteView` on white-line routes.
class RouteView(Protocol):
    """What the shared stepping helpers read from a view, whichever route style produced it."""

    @property
    def rail_x(self) -> float | None: ...

    @property
    def tiles(self) -> tuple[ForwardChopTile, ...]: ...

    def side_tiles(self) -> list[ForwardChopTile]: ...


RouteObserver = Callable[[Frame], RouteView]


def _route_observer(
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    observe: RouteObserver | None,
) -> RouteObserver:
    if observe is not None:
        return observe
    return lambda frame: observe_forward_view(frame, preset=preset, calibration=calibration)


def _capture_settled_view(
    runtime: Runtime,
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    *,
    max_polls: int = 3,
    observe: RouteObserver | None = None,
) -> tuple[Frame, RouteView] | None:
    """Capture until the road column stops moving on screen; returns `(frame, view)`.

    Right after a pickup the game may still be auto-walking the character toward the dropped log, and a
    key release keeps it gliding for ~0.1 s: an offset measured mid-motion is stale by ~20-50 px.
    `observe` reads a frame instead of the tile colors (white-line routes).
    """
    obs = _route_observer(preset, calibration, observe)
    frame = runtime.capture()
    if frame is None:
        return None
    view = obs(frame)
    for _ in range(max(0, int(max_polls) - 1)):
        if view.rail_x is None or runtime.stopped:
            break
        runtime.sleep(SETTLE_POLL_S)
        nxt = runtime.capture()
        if nxt is None:
            break
        nview = obs(nxt)
        if nview.rail_x is None:
            break
        still = abs(nview.rail_x - view.rail_x) <= SETTLE_STILL_PX
        frame, view = nxt, nview
        if still:
            break
    return (frame, view)


def _recenter_on_rail(
    runtime: Runtime,
    adapter: ForegroundInput,
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    *,
    min_offset_px: float = RECENTER_MIN_OFFSET_PX,
    max_pulses: int = 2,
    first_turn_s: float = 0.0,
    log_tag: str | None = None,
    observe: RouteObserver | None = None,
) -> tuple[float | None, str | None]:
    """Bring the feet back next to the road column only when clearly off it, with coarse standing taps.

    A tap of `t` s moves ~`25 + 300 t` px (see `STAND_LATERAL_GLIDE_PX`); `first_turn_s` is added to the
    first tap when the character is known to face away from the road (e.g. right after a side chop). At
    most `max_pulses` taps, all in the same direction: once past the column it stops (a reversal tap mostly
    turns in place, which made the old closed loop oscillate). Offsets up to `min_offset_px` are left to
    the walking trim.

    Returns the last measured `rail_x` (`None` if the road column was never seen), so callers can measure
    how far the ground moved on screen and keep chopped-tile memories aligned, and the side the taps
    walked toward (`'west'` / `'east'`, `None` without a tap), i.e. the facing afterwards.
    """
    ox, _ = PLAYER_TILE_CENTER_XY
    settled = _capture_settled_view(runtime, preset, calibration, max_polls=2, observe=observe)
    if settled is None or settled[1].rail_x is None:
        return (None, None)
    rail = float(settled[1].rail_x)
    trail = [f"{rail - float(ox):+.0f}"]
    first_right: bool | None = None
    for _ in range(max(1, int(max_pulses))):
        if runtime.stopped:
            break
        rdx = rail - float(ox)
        if abs(rdx) <= float(min_offset_px):
            break
        if first_right is not None and (rdx > 0.0) != first_right:
            break  # Overshot past the column: never chase it with a reversal tap.
        turn = float(first_turn_s) if first_right is None else 0.0
        first_right = rdx > 0.0
        key = "right" if first_right else "left"
        dur = turn + max(0.05, min(0.25, (abs(rdx) - STAND_LATERAL_GLIDE_PX) / STAND_LATERAL_PX_PER_S))
        _hold_binding_timed(adapter, key, dur)
        trail.append(f"{'D' if first_right else 'A'}{dur:.2f}")
        runtime.sleep(0.10)
        settled = _capture_settled_view(runtime, preset, calibration, max_polls=2, observe=observe)
        if settled is None or settled[1].rail_x is None:
            break
        rail = float(settled[1].rail_x)
        trail.append(f"{rail - float(ox):+.0f}")
    if log_tag and len(trail) > 1:
        runtime.log(f"{log_tag}回正 rail: {' → '.join(trail)}", detail=True)
    moved = None if first_right is None else ("east" if first_right else "west")
    return (rail, moved)


class _OnScreenTile(Protocol):
    pred_dx: float
    pred_dy: float


def _shift_chop_memories(memories: Iterable[_OnScreenTile], shift_dx: float, shift_dy: float = 0.0) -> None:
    """Move every chopped-tile memory by a measured on-screen ground shift (`px`)."""
    for mem in memories:
        mem.pred_dx += float(shift_dx)
        mem.pred_dy += float(shift_dy)


def _memory_match_score(
    memories: list[_ChopMemory],
    tiles: list[ForwardChopTile],
    progress_px: float,
    shift_dx: float,
) -> tuple[int, float]:
    """`(matched memories, -total error)` if every memory moved by `shift_dx` (higher is better)."""
    matched, total_err = 0, 0.0
    for mem in memories:
        ex, ey = mem.pred_dx + shift_dx, mem.pred_dy + float(progress_px)
        errs = [math.hypot(t.dx - ex, t.dy - ey) for t in tiles]
        best = min(errs) if errs else math.inf
        if best <= CHOP_MEMORY_MATCH_PX:
            matched += 1
            total_err += best
    return matched, -total_err


def _follow_road_shift(
    memories: list[_ChopMemory],
    tiles: list[ForwardChopTile],
    progress_px: float,
    rail_shift_dx: float,
) -> bool:
    """Move memories with the road column when the character slid sideways between two loop frames.

    Live 21:00 run: at the road tip `W` pushed into a trunk and the game slid the character ~80 px
    sideways; the chopped spur no longer matched its memory and was chopped a second time. The road
    column (`rail_x`) moves on screen exactly as far as the ground does, so the memories follow it,
    unless the visible chop tiles fit the unshifted memories better (a misread rail).
    """
    if not memories or abs(rail_shift_dx) < MEMORY_RAIL_SHIFT_MIN_PX or abs(rail_shift_dx) > MEMORY_RAIL_SHIFT_MAX_PX:
        return False
    if tiles and _memory_match_score(memories, tiles, progress_px, rail_shift_dx) <= _memory_match_score(
        memories, tiles, progress_px, 0.0
    ):
        return False
    _shift_chop_memories(memories, rail_shift_dx)
    return True


def _locate_chopped_tile(
    runtime: Runtime,
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    expect_dx: float,
    expect_dy: float,
    observe: RouteObserver | None = None,
) -> ForwardChopTile | None:
    """Find the just-chopped tile live on screen, after the character is back on the road.

    Swinging and the `F` pickup can auto-walk the character toward the tree / dropped log, so the offset
    measured before chopping may be stale by most of a tile. The nearest chop tile within
    `CHOP_MEMORY_ANCHOR_PX` of the expected offset is the one just chopped (distinct tiles are >= ~100 px
    apart). Returns `None` when it is not visible (canopy / sprite).
    """
    frame = runtime.capture()
    if frame is None:
        return None
    view = _route_observer(preset, calibration, observe)(frame)
    best: ForwardChopTile | None = None
    best_err = CHOP_MEMORY_ANCHOR_PX
    for tile in view.tiles:
        err = math.hypot(tile.dx - expect_dx, tile.dy - expect_dy)
        if err <= best_err:
            best, best_err = tile, err
    return best


def _select_ready_side_tile(
    tiles: list[ForwardChopTile],
) -> tuple[ForwardChopTile | None, float | None]:
    """Return `(ready_side_tile, nearest_approaching_dy)` among never-chopped side spurs (`A` / `D`).

    A tile is ready on the current row (`-24 <= dy <= +70`; slightly-passed tiles get a short `S` fix-up).
    """
    ready: ForwardChopTile | None = None
    approach_dy: float | None = None
    for tile in tiles:
        if tile.side not in ("west", "east"):
            continue
        if -SIDE_READY_DY_PX <= tile.dy <= SIDE_READY_BEHIND_DY_PX:
            if ready is None or abs(tile.dy) < abs(ready.dy):
                ready = tile
        elif -SIDE_APPROACH_DY_PX <= tile.dy < -SIDE_READY_DY_PX:
            if approach_dy is None or tile.dy > approach_dy:
                approach_dy = tile.dy
    return (ready, approach_dy)


def _execute_side_spur_chop_transaction(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    food_vision: FoodVision,
    pickup_detector: PickupDetector | None,
    dialogue_detector: DialogueDetector | None,
    *,
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    initial_tile: ForwardChopTile,
    initial_frame: Frame,
    chop_hits: int,
    chop_interval_s: float,
    pickup_hold_s: float | None,
    auto_eat: bool,
    walk_speed_px_s: float = WALK_SPEED_INIT_PX_S,
    chop_hold_s: float = 0.0,
    refresh_first: bool = False,
    facing_side: str | None = None,
    observe: RouteObserver | None = None,
    line_observe: RouteObserver | None = None,
) -> tuple[str, int, float, float]:
    """Side-spur transaction ("进站挥斧"): align the row (`y`) -> step onto the task tile toward the trunk
    (`A`/`D`) -> chop + hold `F`. The caller walks back onto the road afterwards.

    `refresh_first`: the loop frame came right after a walk step (mid-glide), so re-locate the spur once
    the feet have stopped before deciding on any row correction. `facing_side`: the side the last standing
    `A`/`D` walked toward (`None` after walking `W`): a step the other way first turns in place.

    Returns `(outcome, food_eaten_delta, chopped_tile_dx, chopped_tile_dy)` measured before chopping.
    """
    ox, oy = PLAYER_TILE_CENTER_XY
    obs = _route_observer(preset, calibration, observe)
    line_obs = obs if line_observe is None else line_observe
    side = initial_tile.side
    tile = initial_tile
    curr = initial_frame
    view = obs(curr)
    if refresh_first:
        runtime.sleep(0.08)
        settled = _capture_settled_view(runtime, preset, calibration, max_polls=2, observe=observe)
        if settled is not None:
            cands = [t for t in settled[1].side_tiles() if t.side == side and abs(t.dy - tile.dy) <= 60.0]
            if cands:
                curr, view = settled
                tile = min(cands, key=lambda t: abs(t.dy - initial_tile.dy))

    # 1. Align the row (`y`) with the side spur: a short `W` if it is still ahead, a longer `S` (it starts
    #    with a turn in place) only if the spur is clearly behind the feet. Measure after the glide stops.
    walk_v = max(WALK_SPEED_MIN_PX_S, float(walk_speed_px_s))
    align_trail: list[str] = []
    for _ in range(3):
        if runtime.stopped:
            return ("stopped", 0, tile.dx, tile.dy)
        align_trail.append(f"{tile.dy:+.0f}")
        if -ROW_ALIGN_AHEAD_TOL_PX <= tile.dy <= ROW_ALIGN_BEHIND_TOL_PX:
            break
        if tile.dy < 0.0:
            dur = max(0.08, min(0.22, WALK_DEAD_S + max(0.0, abs(tile.dy) - STAND_W_TAP_MIN_PX) / walk_v))
            _hold_binding_timed(adapter, "forward", dur)
            expect_dy = tile.dy + STAND_W_TAP_MIN_PX + walk_v * max(0.0, dur - WALK_DEAD_S)
            align_trail.append(f"W{dur:.2f}")
            facing_side = None
        else:
            dur = max(0.14, min(0.45, BACKWARD_TURN_S + (tile.dy - 6.0) / walk_v))
            _hold_binding_timed(adapter, "backward", dur)
            expect_dy = tile.dy - walk_v * max(0.0, dur - BACKWARD_TURN_S)
            align_trail.append(f"S{dur:.2f}")
            facing_side = None
        runtime.sleep(0.05)
        settled = _capture_settled_view(runtime, preset, calibration, observe=observe)
        if settled is None:
            break
        curr, view = settled
        cands = [t for t in view.side_tiles() if t.side == side and abs(t.dy - expect_dy) <= 60.0]
        if not cands:
            break
        tile = min(cands, key=lambda t: abs(t.dy - expect_dy))
    if len(align_trail) > 1:
        runtime.log(f"砍树前对行 dy: {' → '.join(align_trail)}", detail=True)

    chopped_dx, chopped_dy = tile.dx, tile.dy

    # 2. "进站": walk sideways onto the task tile, toward the trunk (which stops the walk and is faced
    #    afterwards). The tile center is `|tile.dx|` px away; a tap moves ~25 px + 300 px/s.
    key = DIR_TO_KEY_NAME[side]
    key_zh = "A" if side == "west" else "D"
    turn = REVERSE_TURN_S if facing_side in ("west", "east") and facing_side != side else 0.0
    dur = turn + max(0.0, abs(tile.dx) - STAND_LATERAL_GLIDE_PX) / STAND_LATERAL_PX_PER_S + SPUR_STEP_MARGIN_S
    dur = max(SPUR_STEP_MIN_S, min(SPUR_STEP_MAX_S, dur))
    step_trail = [f"{key_zh}{dur:.2f}"]
    _hold_binding_timed(adapter, key, dur)
    stepped_off: float | None = None
    for attempt in range(2):
        if runtime.stopped:
            return ("stopped", 0, tile.dx, tile.dy)
        runtime.sleep(SPUR_STEP_SETTLE_S)
        stepped = runtime.capture()
        if stepped is None:
            break
        curr = stepped
        sv = line_obs(stepped)
        stepped_off = None
        if sv.rail_x is None:
            break
        # Feet offset from the road column toward the tree; ~`SPUR_TILE_OFFSET_PX` on the tile.
        off = (sv.rail_x - float(ox)) if side == "west" else (float(ox) - sv.rail_x)
        stepped_off = off
        step_trail.append(f"离路{off:.0f}px")
        if off >= SPUR_ON_TILE_MIN_PX or attempt == 1:
            break
        extra = (SPUR_TILE_OFFSET_PX - off - STAND_LATERAL_GLIDE_PX) / STAND_LATERAL_PX_PER_S + 0.06
        extra = max(0.06, min(0.25, extra))
        _hold_binding_timed(adapter, key, extra)
        step_trail.append(f"{key_zh}{extra:.2f}")
    runtime.log(f"进站 {key_zh}: 砖 dx {tile.dx:+.0f} dy {tile.dy:+.0f} → {' → '.join(step_trail)}", detail=True)
    # The chop faces `side` (`forced_tree_dir`): the tile grid is only read on tile-color routes.
    on_grid = analyze_tile_grid(curr, preset=preset, calibration=calibration) if observe is None else None

    def _carried_past_tile(frame: Frame) -> bool:
        # Without a trusted on-tile reading (road lost, or found on the wrong side) there is nothing to compare.
        if stepped_off is None or stepped_off < SPUR_ON_TILE_MIN_PX:
            return False
        sv = line_obs(frame)
        if sv.rail_x is None:
            return False  # Road not found: no evidence either way, keep chopping.
        off = (sv.rail_x - float(ox)) if side == "west" else (float(ox) - sv.rail_x)
        if off < EMPTY_SPUR_OFF_PX or off - stepped_off < EMPTY_SPUR_GAIN_PX:
            return False
        runtime.log(f"挥斧后离路 {stepped_off:.0f} → {off:.0f}px，没有树干挡住。", detail=True)
        return True

    outcome, eaten_delta, _ = _execute_chop_and_pickup(
        runtime,
        adapter,
        vision,
        food_vision,
        pickup_detector,
        dialogue_detector,
        ref_frame=curr,
        grid=on_grid,
        preset=preset,
        forced_tree_dir=side,
        already_facing_tree=True,
        chop_hits=chop_hits,
        chop_interval_s=chop_interval_s,
        pickup_hold_s=pickup_hold_s,
        auto_eat=auto_eat,
        empty_tile_probe=_carried_past_tile,
        chop_hold_s=chop_hold_s,
    )
    return (outcome, eaten_delta, chopped_dx, chopped_dy)


def _log_stopped_summary(runtime: Runtime, trees_chopped: int) -> None:
    runtime.log(f"自动砍树已停止（共完成 {trees_chopped} 处砍树点）。", after_stop=True)


def _steps_without_tree_stop(
    runtime: Runtime, budget: int, trees_chopped: int, grid_steps: int, food_eaten: int
) -> TreeChoppingResult:
    """End a run that walked `budget` steps in a row without a tree coming down (`DEFAULT_MAX_STEPS_WITHOUT_TREE`)."""
    runtime.log(
        f"连续 {budget} 步没有砍到树，自动砍树停止（共完成 {trees_chopped} 处砍树点）。"
        "请检查角色是否走偏了路线，或路线是否首尾相连成环。"
    )
    return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "steps_without_tree")
