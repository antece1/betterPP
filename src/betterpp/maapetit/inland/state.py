# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit main 分支 bdb77eca（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/action/inland/state.py。只取了靠岸结果和瞄准时限两个类；时限那个用落点代替原来的目标框判断鱼有没有挪动。
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from betterpp.maapetit.inland.host import FishShadow
from betterpp.maapetit.inland.vision import INLAND_LOWER_READY_MIN_Y, INLAND_READY_MAX_DIST_PX
from betterpp.maapetit.shims import Frame

_AIM_WINDOW_DEFAULT_S = 4.5
_AIM_WINDOW_FLOOR_S = 3.2
_AIM_WINDOW_MARGIN_S = 1.5
_AIM_WINDOW_MIN_SAMPLES = 6
_AIM_WINDOW_MOVED_PX = 36.0


@dataclass
class _PondAimWindow:
    """Only shorten ordinary pond aim attempts after a run of quick hits on this device."""

    recent: deque[float] = field(default_factory=lambda: deque(maxlen=_AIM_WINDOW_MIN_SAMPLES))

    @staticmethod
    def eligible(target: FishShadow) -> bool:
        return (
            not target.is_gold and target.dist_to_player <= INLAND_READY_MAX_DIST_PX
            and target.cy < INLAND_LOWER_READY_MIN_Y
        )

    def timeout(self, target: FishShadow) -> float:
        if not self.eligible(target) or len(self.recent) < _AIM_WINDOW_MIN_SAMPLES:
            return _AIM_WINDOW_DEFAULT_S
        # Keep a clear margin above the slowest recent hit for a late correction.
        return min(
            _AIM_WINDOW_DEFAULT_S,
            max(_AIM_WINDOW_FLOOR_S, max(self.recent) + _AIM_WINDOW_MARGIN_S),
        )

    def observe(self, target: FishShadow, *, hit: bool, drop_xy: tuple[int, int] | None, elapsed: float) -> None:
        if not hit:
            self.recent.clear()
        elif not self.eligible(target) or elapsed <= 0 or drop_xy is None:
            return
        elif math.hypot(drop_xy[0] - target.cx, drop_xy[1] - target.cy) > _AIM_WINDOW_MOVED_PX:
            self.recent.clear()
        else:
            self.recent.append(elapsed)


@dataclass(frozen=True)
class _ShoreApproachResult:
    target: FishShadow | None
    frame: Frame
    keys: tuple[str, ...]
    moved_pulses: int
    cum_dx: float
    cum_dy: float
    hit_airwall: bool
    water_mask: Frame | None = None
