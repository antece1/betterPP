# SPDX-License-Identifier: AGPL-3.0-only
# detect_water_side / detect_water_ahead / bank_offset / tap_jump_key / JumpThrottler / poll_passive_frame 移植自 MaaPetit
# main 分支 bdb77eca（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）的
# agent/navigation/water_edge.py、agent/adaptive_flick.py、agent/navigation/motion.py、agent/passive_poll.py，函数没改。
"""鱼塘这几个照搬的模块要的外部东西，都从这里拿：BetterPP 已经有的直接转出去，没搬的功能（画面标注、内岸巡逻）留空壳。"""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import Enum
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from betterpp.coastal_vision import fish_hud_mask as _fish_hud_mask
from betterpp.coastal_vision import has_nearby_bullseye_beacon as _has_nearby_bullseye_beacon
from betterpp.fish_aim import FishShadow, match_fish_shadow, select_fish_shadows
from betterpp.fish_models import DEFAULT_PLAYER_XY as PLAYER_SCREEN_CENTER
from betterpp.fish_models import get_fish_detector
from betterpp.maapetit.nav_input import wall_time
from betterpp.maapetit.shims import Frame
from betterpp.pond_vision import PondScene as InlandSegResult
from betterpp.tree.inland_ai import InlandSegmenterAI, get_inland_segmenter
from betterpp.tree.line_route import light_zh
from betterpp.tree.vision import PLAYER_TILE_CENTER_XY

WATER_EDGE_STANDOFF_PX: float = 50.0
_FULL_REF_W: float = 1280.0
_FULL_REF_H: float = 720.0
DEFAULT_JUMP_COOLDOWN_S = 0.55

# 没搬的功能，只拿来写类型标注
BankSightings = InnerBankRoute = FishingStopController = BiteProbe = Any


class _Focus(Enum):
    FISH = "fish"
    FLOAT = "float"
    SHORE = "shore"


video_annotations = SimpleNamespace(
    Focus=_Focus,
    listening=lambda: False,
    publish=lambda *_a, **_kw: None,
    publish_fish=lambda *_a, **_kw: None,
    publish_focus=lambda *_a, **_kw: None,
    show_fish=lambda fn: fn,
)


def capture_view_scale(runtime: object) -> tuple[float, float]:
    """截图归一到 1280x720 以后横竖各压扁了多少。"""
    sx = getattr(runtime, "capture_horizontal_scale", 1.0)
    sy = getattr(runtime, "capture_vertical_scale", 1.0)
    return (float(sx) if sx > 0 else 1.0, float(sy) if sy > 0 else 1.0)


def poll_passive_frame(runtime: object, frame: Frame) -> bool:
    poll = getattr(runtime, "passive_frame_poll", None)
    return bool(poll(frame)) if callable(poll) else False


def _water_fraction_at(water_mask: Frame, x: float, y: float, win: int = 2) -> float | None:
    """Mean water coverage in a small window at normalized 1280x720 coordinate `(x, y)`."""
    h, w = water_mask.shape[:2]
    ix = int(round(x * w / _FULL_REF_W))
    iy = int(round(y * h / _FULL_REF_H))
    if ix < win or iy < win or ix >= w - win or iy >= h - win:
        return None
    patch = water_mask[iy - win : iy + win + 1, ix - win : ix + win + 1]
    return float(np.count_nonzero(patch)) / float(patch.size)


def detect_water_side(
    water_mask: Frame | None,
    player_xy: tuple[float, float] = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1])),
    heading_xy: tuple[float, float] | None = None,
    *,
    standoff_px: float = WATER_EDGE_STANDOFF_PX,
) -> int:
    """Return `-1` when water lies to the left of `heading_xy`, `+1` right, `0` ambiguous.

    Samples several points beyond the expected shoreline stand-off on both sides of the heading
    so the result is driven by the actual pond surface, not nearby HUD/soil patches.
    """
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return 0
    px, py = float(player_xy[0]), float(player_xy[1])
    if heading_xy is None:
        hx, hy = 0.0, -1.0
    else:
        hx, hy = float(heading_xy[0]), float(heading_xy[1])
    norm = math.hypot(hx, hy)
    if norm < 10.0:
        hx, hy, norm = 0.0, -1.0, 1.0
    ux, uy = hx / norm, hy / norm
    # Right perpendicular of screen heading (forward = screen up (0,-1) -> right = (+1,0));
    # side sign -1 multiplies it into the left direction, +1 stays on the right.
    rx, ry = -uy, ux
    alongs = (0.0, 45.0, 90.0)
    lats = (standoff_px + 55.0, standoff_px + 100.0, standoff_px + 150.0)

    def _side_score(sign: float) -> float:
        total = 0.0
        count = 0
        for d in alongs:
            for lat in lats:
                x = px + ux * d + sign * rx * lat
                y = py + uy * d + sign * ry * lat
                val = _water_fraction_at(water_mask, x, y)
                if val is not None:
                    total += val
                    count += 1
        return total / count if count else 0.0

    left = _side_score(-1.0)
    right = _side_score(1.0)
    if left >= 0.25 and left >= right + 0.18:
        return -1
    if right >= 0.25 and right >= left + 0.18:
        return 1
    return 0


def detect_water_ahead(
    water_mask: Frame | None,
    player_xy: tuple[float, float] = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1])),
) -> bool:
    """Return True when pond water blocks the forward walking corridor straight ahead of the player.

    Holding `W` moves straight up on screen `(0, -1)`. Checking a narrow corridor
    (`d in 45..150 px`, `lat in -22..+22 px` in 1280x720 coordinates) detects an
    upcoming bank corner or shoreline before the player walks into the air wall,
    while staying False when walking parallel to a straight shore.
    """
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return False
    h, w = water_mask.shape[:2]
    px, py = float(player_xy[0]), float(player_xy[1])
    for d in (45.0, 80.0, 115.0, 150.0):
        hits = 0
        for lat in (-22.0, 0.0, 22.0):
            ix = max(0, min(w - 1, int(round((px + lat) * w / _FULL_REF_W))))
            iy = max(0, min(h - 1, int(round((py - d) * h / _FULL_REF_H))))
            if water_mask[iy, ix] > 0:
                hits += 1
        if hits >= 2:
            return True
    return False


def bank_offset(water: Frame | None, x: float, y: float) -> tuple[int, int] | None:
    """Find a point with room for the ring on the water side of a nearby bank.

    Coordinates are normalized to 1280x720. A coherent shoreline must cross
    the local window. Do not treat an isolated segmentation hole as a bank.
    """
    if water is None or water.ndim != 2 or not water.size:
        return None
    h, w = water.shape
    cx, cy = round(x * w / 1280), round(y * h / 720)
    rx, ry = max(1, round(48 * w / 1280)), max(1, round(48 * h / 720))
    if not (rx <= cx < w - rx and ry <= cy < h - ry):
        return None
    patch = water[cy-ry:cy+ry+1, cx-rx:cx+rx+1]
    if patch.shape != (97, 97):
        patch = cv2.resize(patch, (97, 97), interpolation=cv2.INTER_NEAREST)
    wet = (patch > 0).astype(np.uint8)
    if not 0.34 <= wet.mean() <= 0.85:
        return None
    # Require water at the fish or within a small segmentation tolerance.
    if not wet[44:53, 44:53].any():
        return None
    moment = cv2.moments(wet, binaryImage=True)
    nx, ny = moment['m10'] / moment['m00'] - 48, moment['m01'] / moment['m00'] - 48
    length = math.hypot(nx, ny)
    if length < 6:
        return None
    depth = cv2.distanceTransform(wet, cv2.DIST_L2, 3)
    if depth[48, 48] >= 26:
        return None
    # A short continuous ray, never a jump across an island or to another pond.
    start = False
    for distance in range(1, 27):
        dx, dy = round(distance * nx / length), round(distance * ny / length)
        if not wet[48+dy, 48+dx]:
            if start or distance > 5:
                return None
            continue
        start = True
        if depth[48+dy, 48+dx] >= 24 and distance >= 5:
            return dx, dy
    return None


def tap_jump_key(
    adapter: Any,
    jump_binding: Any,
    *,
    hold_s: float = 0.05,
    sleep_fn: Callable[[float], None] | None = None,
) -> None:
    """轻点跳跃键并在 `finally` 中确保释放，防止按键粘滞。"""
    if jump_binding is None:
        return
    sleeper = wall_time.sleep if sleep_fn is None else sleep_fn
    adapter._down(jump_binding)
    try:
        sleeper(hold_s)
    finally:
        adapter._up(jump_binding)


class JumpThrottler:
    """跳跃按键节流器，避免连续帧重复触发跳跃。"""

    def __init__(
        self,
        cooldown_s: float = DEFAULT_JUMP_COOLDOWN_S,
        *,
        hold_s: float = 0.05,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.cooldown_s = float(cooldown_s)
        self.hold_s = float(hold_s)
        self.last_jump_at = -999.0
        self._sleep_fn = sleep_fn

    def can_jump(self, now: float) -> bool:
        """判断当前时刻是否已过跳跃冷却期。"""
        return (float(now) - self.last_jump_at) >= self.cooldown_s

    def try_jump(
        self,
        adapter: Any,
        jump_binding: Any,
        *,
        now: float,
        prompt_visible: bool | None = None,
    ) -> bool:
        """满足冷却、按键绑定且画面跳跃键可见（若显式传入）时执行一次跳跃。"""
        if prompt_visible is False:
            return False
        if jump_binding is None or not self.can_jump(now):
            return False
        tap_jump_key(adapter, jump_binding, hold_s=self.hold_s, sleep_fn=self._sleep_fn)
        self.last_jump_at = float(now)
        return True

    def reset(self) -> None:
        """重置冷却计时。"""
        self.last_jump_at = -999.0


__all__ = [
    "PLAYER_SCREEN_CENTER",
    "WATER_EDGE_STANDOFF_PX",
    "BankSightings",
    "BiteProbe",
    "FishShadow",
    "FishingStopController",
    "InlandSegResult",
    "InlandSegmenterAI",
    "InnerBankRoute",
    "JumpThrottler",
    "_fish_hud_mask",
    "_has_nearby_bullseye_beacon",
    "bank_offset",
    "capture_view_scale",
    "detect_water_ahead",
    "detect_water_side",
    "get_fish_detector",
    "get_inland_segmenter",
    "light_zh",
    "match_fish_shadow",
    "poll_passive_frame",
    "select_fish_shadows",
    "video_annotations",
]
