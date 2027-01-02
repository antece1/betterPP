"""鱼塘巡逻走过没铺白线的斜坡（草坡、木坡道）：白线到坡脚就断了，坡的另一头又接上，可能偏左或偏右一点。

MaaPetit 没有这一段（认成到头就直接掉头），这里是自己写的。做法：看得见前面那截白线就转过去对准它的近端走；
（断口不长、两截差不多在一条直线上时，沿线走的规划自己就能跨过去，用不到这里。）被坡或树丛挡着看不见，就顺着原来的方向再走一小段；走不动、或者走够了还没踩上白线，就退回原来的线头，让原来的逻辑掉头。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import cv2
import numpy as np

from betterpp.maapetit.inland.host import detect_water_ahead
from betterpp.maapetit.inland.shore import _hold_keys_pulse, _measure_ground_shift
from betterpp.pond_vision import PondScene
from betterpp.tree.line_contour import LineContour2DPlan, _ground_bearing_deg
from betterpp.tree.vision import PLAYER_TILE_CENTER_XY

FEET = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
FEET_LINE_PX = 70.0  # 白线离脚这么近 = 还站在这条线上
MIN_LINE_PX = 250  # 比这还碎的不算白线
CONE_DEG = 45.0  # 接上的白线只在前方左右各 45 度里找
MIN_AHEAD_PX = 40.0

PULSE_S = 0.25
SETTLE_S = 0.04
SEEN_MAX_S = 6.0  # 看得见前面的白线时最多走这么久（约 6~7 格）
BLIND_MAX_S = 1.5  # 一直看不见时最多再走这么久
LEAVE_MIN_S = 0.5
TURN_MIN_DEG = 5.0
TURN_MAX_DEG = 30.0
DEFAULT_PX_PER_DEG = 5.0
STALL_PX = 7.0
STALL_PULSES = 3


def _line_parts(mask: np.ndarray) -> list[np.ndarray]:
    """每一截白线的像素坐标（N, 2），按 1280x720 算。"""
    small = cv2.resize(mask, (320, 180), interpolation=cv2.INTER_AREA)
    small = cv2.morphologyEx((small > 40).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(small, connectivity=8)
    parts = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] * 16 >= MIN_LINE_PX:
            ys, xs = np.nonzero(labels == i)
            parts.append(np.stack([xs * 4.0 + 2.0, ys * 4.0 + 2.0], axis=1))
    return parts


def line_at_feet(mask: np.ndarray) -> bool:
    return any(float(np.hypot(p[:, 0] - FEET[0], p[:, 1] - FEET[1]).min()) <= FEET_LINE_PX for p in _line_parts(mask))


def find_line_beyond(mask: np.ndarray) -> tuple[float, float] | None:
    """前方另一截白线离脚最近的那一头；脚下这条不算。正前方的优先，偏得越多越靠后。"""
    best: tuple[float, float, float] | None = None
    for part in _line_parts(mask):
        dx, dy = part[:, 0] - FEET[0], FEET[1] - part[:, 1]
        dist = np.hypot(dx, dy)
        if float(dist.min()) <= FEET_LINE_PX:
            continue
        ahead = (dy >= MIN_AHEAD_PX) & (np.degrees(np.abs(np.arctan2(dx, np.maximum(dy, 1e-6)))) <= CONE_DEG)
        if int(np.count_nonzero(ahead)) * 16 < MIN_LINE_PX:
            continue
        cost = np.where(ahead, dist + np.abs(dx), np.inf)
        i = int(np.argmin(cost))
        if best is None or float(cost[i]) < best[0]:
            best = (float(cost[i]), float(part[i, 0]), float(part[i, 1]))
    return None if best is None else (best[1], best[2])


def stood_still(prev: np.ndarray, frame: np.ndarray) -> bool:
    """两帧之间地面没动。夜里、雪地里认不准时不算没动。"""
    shift = _measure_ground_shift(prev, frame)
    return shift is not None and math.hypot(*shift) < STALL_PX


class SlopeCrossing:
    def __init__(
        self,
        runtime: Any,
        adapter: Any,
        patrol: Any,
        segment: Callable[[np.ndarray], PondScene | None],
        plan: Callable[[np.ndarray, PondScene | None], LineContour2DPlan],
    ) -> None:
        self.runtime = runtime
        self.adapter = adapter
        self.patrol = patrol
        self.segment = segment
        self.plan = plan

    def _turn(self, deg: float) -> int:
        ppd = self.patrol.cam_px_per_deg or DEFAULT_PX_PER_DEG
        dx = round(max(-TURN_MAX_DEG, min(TURN_MAX_DEG, deg)) * ppd)
        self.runtime.controller.ctx.camera(dx, 0)
        self.runtime.sleep(0.08)
        return dx

    def cross(self, frame: np.ndarray) -> Literal["crossed", "no_way"]:
        """站在线头上调用。crossed = 已经踩上对面的白线；no_way = 过不去，已经退回来了。"""
        runtime, patrol = self.runtime, self.patrol
        patrol.stop_walk(self.adapter)
        scene = self.segment(frame)
        target = find_line_beyond(scene.white_line_mask) if scene is not None else None
        runtime.log(
            "白线断了，前面还有一截，走过斜坡接上"
            if target is not None
            else "白线断了，顺着原方向往前探一小段，看斜坡那头有没有接上"
        )
        walked = since_seen = 0.0
        turned = stalls = 0
        sidestepped = False
        why = "走了一段还是没接上白线"
        while walked < SEEN_MAX_S and since_seen < BLIND_MAX_S:
            if target is not None:
                since_seen = 0.0
                bearing = _ground_bearing_deg(*target, FEET)
                if abs(bearing) >= TURN_MIN_DEG:
                    turned += self._turn(bearing)
                    frame = runtime.capture()
            elif scene is not None and detect_water_ahead(scene.water_mask, FEET):
                why = "前面是水，也看不到接着的白线"
                break
            _hold_keys_pulse(self.adapter, ("forward",), PULSE_S)
            patrol.walk_seconds += PULSE_S
            walked += PULSE_S
            since_seen += PULSE_S
            runtime.sleep(SETTLE_S)
            prev, frame = frame, runtime.capture()
            if stood_still(prev, frame):
                stalls += 1
                if stalls >= STALL_PULSES:
                    if sidestepped or target is None or abs(target[0] - FEET[0]) < 12.0:
                        why = "前面走不过去"
                        break
                    # 坡比较窄，可能正顶着坡边：往对面白线那一侧挪一点再走
                    sidestepped, stalls = True, 0
                    _hold_keys_pulse(self.adapter, ("left" if target[0] < FEET[0] else "right",), PULSE_S)
                    frame = runtime.capture()
            else:
                stalls = 0
            scene = self.segment(frame)
            target = find_line_beyond(scene.white_line_mask) if scene is not None else None
            if scene is None or walked < LEAVE_MIN_S or not line_at_feet(scene.white_line_mask):
                continue
            plan = self.plan(frame, scene)
            if plan.found and not plan.at_dead_end and abs(plan.bearing_deg) <= 100.0:
                runtime.log("过了斜坡，接上白线了")
                self._settle()
                return "crossed"
        runtime.log(f"{why}，退回原来的线头")
        self._go_back(walked, turned)
        return "no_way"

    def _settle(self) -> None:
        patrol = self.patrol
        patrol.reset_line_search()
        patrol.dead_end_ticks = 0
        patrol.straight_ticks = 0
        patrol.last_bearing_deg = 0.0

    def _go_back(self, walked: float, turned: int) -> None:
        back = 0.0
        while back < walked + PULSE_S:
            scene = self.segment(self.runtime.capture())
            if scene is not None and line_at_feet(scene.white_line_mask):
                break
            _hold_keys_pulse(self.adapter, ("backward",), PULSE_S)
            self.runtime.sleep(SETTLE_S)
            back += PULSE_S
        if turned:
            self.runtime.controller.ctx.camera(-turned, 0)
            self.runtime.sleep(0.08)


__all__ = ["SlopeCrossing", "find_line_beyond", "line_at_feet"]
