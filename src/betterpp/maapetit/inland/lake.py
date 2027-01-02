# SPDX-License-Identifier: AGPL-3.0-only
# 名字照 MaaPetit（https://github.com/architect9331/MaaPetit）的 agent/action/inland_lake_fishing.py
# （原作者 architect9331 及贡献者，AGPL-3.0-only）。
"""照搬的几个模块互相调用时都走「action.xxx」，这里就是那个 action：只把名字集中到一处。"""

from __future__ import annotations

from betterpp.maapetit.inland.aim import _confirm_inland_fish
from betterpp.maapetit.inland.patrol import _safe_is_sprinting
from betterpp.maapetit.inland.shore import (
    _effective_shore_distance_px,
    _hold_keys_pulse,
    _measure_bank_motion,
    _measure_ground_shift_px,
    _return_to_white_line,
)
from betterpp.maapetit.inland.vision import (
    detect_inland_bobber,
    detect_inland_bobber_ripple,
    detect_inland_fish_shadows,
    is_fish_separated_by_land_barrier,
    is_ready_to_cast_inland,
)
from betterpp.maapetit.nav_input import relative_camera
from betterpp.maapetit.shims import task_time
from betterpp.tree.line_route import ensure_walk_mode, pitch_to_top_down, release_binding

__all__ = [
    "_confirm_inland_fish",
    "_effective_shore_distance_px",
    "_hold_keys_pulse",
    "_measure_bank_motion",
    "_measure_ground_shift_px",
    "_return_to_white_line",
    "_safe_is_sprinting",
    "detect_inland_bobber",
    "detect_inland_bobber_ripple",
    "detect_inland_fish_shadows",
    "ensure_walk_mode",
    "is_fish_separated_by_land_barrier",
    "is_ready_to_cast_inland",
    "pitch_to_top_down",
    "relative_camera",
    "release_binding",
    "task_time",
]
