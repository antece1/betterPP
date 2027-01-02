# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/game_view.py 里用到的部分。代码没改，只把 import 换成了 BetterPP 的。
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import cv2

from betterpp.maapetit.shims import Frame

REFERENCE_SIZE = (1280, 720)
REFERENCE_ASPECT = REFERENCE_SIZE[0] / REFERENCE_SIZE[1]
# Aspect tolerance for the "plain 16:9" and "16:10" families. Wide enough to absorb
# odd window chrome (e.g. 1920x1200), narrow enough to stay unambiguous.
RATIO_TOLERANCE = 0.04


class DisplayProfile(StrEnum):
    WINDOWED = "Windowed16x9"
    FULLSCREEN = "Fullscreen16x10"
    ULTRAWIDE = "Ultrawide"


@dataclass(frozen=True)
class GameViewport:
    frame_size: tuple[int, int]
    top: int
    height: int
    left: int = 0
    width: int | None = None

    def __post_init__(self) -> None:
        if self.width is None:
            object.__setattr__(self, "width", max(1, self.frame_size[0] - self.left))

    @property
    def content_size(self) -> tuple[int, int]:
        return (int(self.width or 0), int(self.height))

    @property
    def aspect_dev(self) -> float:
        """Content aspect divided by 16:9. >1 is wider than 16:9, <1 is taller."""
        width, height = self.content_size
        if height <= 0 or width <= 0:
            return 1.0
        return (width / height) / REFERENCE_ASPECT

    @property
    def vertical_scale(self) -> float:
        """Residual vertical UI scale after `normalize()`; 1.0 on ultrawide frames."""
        dev = self.aspect_dev
        return min(1.0, dev)

    @property
    def horizontal_scale(self) -> float:
        """Residual horizontal UI scale after `normalize()`; 1.0 on 16:9 and 16:10."""
        dev = self.aspect_dev
        return 1.0 / dev if dev > 1.0 else 1.0

    @property
    def is_ultrawide(self) -> bool:
        return self.horizontal_scale < 1.0

    @property
    def detected_profile(self) -> DisplayProfile:
        """The display profile this capture actually belongs to.

        `parse_game_frame` derives the geometry from the frame itself, so this is the
        authoritative answer even when the configured option disagrees.
        """
        if self.is_ultrawide:
            return DisplayProfile.ULTRAWIDE
        if self.aspect_dev < 1.0 - RATIO_TOLERANCE / 2:
            return DisplayProfile.FULLSCREEN
        return DisplayProfile.WINDOWED

    @property
    def ui_scale(self) -> float:
        """Pixel scale the game renders its UI at on this capture.

        Ultrawide support in this game keeps the UI height and pins HUD elements to the
        screen edges, so UI pixels scale with height only.
        """
        return self.height / REFERENCE_SIZE[1]

    @property
    def band_left(self) -> int:
        """Left edge, in capture space, of the centred 16:9 UI band.

        Panels, dialogs and menus are laid out inside this band; HUD elements are pinned
        to the screen edges outside it.
        """
        width, _ = self.content_size
        band = round(REFERENCE_SIZE[0] * self.ui_scale)
        return self.left + (width - band) // 2

    def panel_x(self, x: int) -> int:
        """Where a centred-panel reference x lands inside the normalized frame."""
        return panel_x(x, self.horizontal_scale)

    def hud_x(self, x: int) -> int:
        """Where an edge-anchored HUD reference x lands inside the normalized frame."""
        return hud_x(x, self.horizontal_scale)

    def panel_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Map a 1280x720 centred-panel ROI onto the normalized frame."""
        return panel_roi(roi, self.horizontal_scale)

    def hud_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Map a 1280x720 edge-anchored HUD ROI onto the normalized frame."""
        return hud_roi(roi, self.horizontal_scale)

    def anchor_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Widen a 1280x720 ROI to cover the panel, HUD and world interpretations."""
        return anchor_roi(roi, self.horizontal_scale)

    def to_capture_panel(self, x: int, y: int) -> tuple[int, int]:
        """Map a centred-panel 1280x720 point to a raw capture coordinate."""
        if not self.is_ultrawide:
            return self.to_capture(x, y)
        width, height = self.content_size
        cx = self.band_left + round(max(0, min(REFERENCE_SIZE[0] - 1, int(x))) * self.ui_scale)
        cy = self.top + round(max(0, min(REFERENCE_SIZE[1] - 1, int(y))) * self.ui_scale)
        return (max(self.left, min(self.left + width - 1, cx)), max(self.top, min(self.top + height - 1, cy)))

    def to_capture_hud(self, x: int, y: int) -> tuple[int, int]:
        """Map an edge-anchored 1280x720 HUD point to a raw capture coordinate.

        HUD elements keep their distance to the nearest screen edge, scaled by
        `ui_scale`, instead of stretching with the full frame width.
        """
        if not self.is_ultrawide:
            return self.to_capture(x, y)
        width, height = self.content_size
        x = max(0, min(REFERENCE_SIZE[0] - 1, int(x)))
        y = max(0, min(REFERENCE_SIZE[1] - 1, int(y)))
        if x < REFERENCE_SIZE[0] / 2:
            cx = x * self.ui_scale
        else:
            cx = width - (REFERENCE_SIZE[0] - x) * self.ui_scale
        cy = y * self.ui_scale
        return (self.left + max(0, min(width - 1, round(cx))), self.top + max(0, min(height - 1, round(cy))))

    def normalize(self, frame: Frame) -> Frame:
        if self == REFERENCE_VIEWPORT:
            return frame
        top, height = self.top, self.height
        left, width = int(self.left), int(self.width or 0)
        content = frame[top : top + height, left : left + width]
        shrink = width >= REFERENCE_SIZE[0] and height >= REFERENCE_SIZE[1]
        return cv2.resize(content, REFERENCE_SIZE, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)

    def to_capture(self, x: int, y: int) -> tuple[int, int]:
        """Map a 1280x720 point in the normalized frame to a raw capture coordinate.

        This is the exact inverse of `normalize`, so boxes returned by recognition map
        back to the pixel they were found at regardless of how the UI is anchored.
        """
        ref_width, ref_height = REFERENCE_SIZE
        width, height = self.content_size
        x = min(ref_width - 1, max(0, int(x)))
        y = min(ref_height - 1, max(0, int(y)))
        return (
            self.left + min(width - 1, round(x * width / ref_width)),
            self.top + min(height - 1, round(y * height / ref_height)),
        )

    def to_reference(self, x: int, y: int) -> tuple[int, int]:
        """Inverse of `to_capture`, for mapping raw detections back to 1280x720."""
        ref_width, ref_height = REFERENCE_SIZE
        width, height = self.content_size
        cx = min(max(0, int(x) - self.left), width - 1)
        cy = min(max(0, int(y) - self.top), height - 1)
        return (round(cx * ref_width / width), round(cy * ref_height / height))


REFERENCE_VIEWPORT = GameViewport(REFERENCE_SIZE, 0, REFERENCE_SIZE[1])


def _clamp_scale(horizontal_scale: float) -> float:
    return min(1.0, max(0.4, float(horizontal_scale)))


def panel_x(x: int, horizontal_scale: float = 1.0) -> int:
    """Map a centred-panel reference x into a horizontally squeezed frame.

    Centred modals/cards are laid out inside the 16:9 band, so ultrawide pulls them
    *towards* the centre (ref 830 -> 781). Edge-anchored controls must use `hud_x`.
    """
    scale = _clamp_scale(horizontal_scale)
    if scale >= 0.999:
        return int(x)
    centre = REFERENCE_SIZE[0] / 2
    return round(centre + (x - centre) * scale)


def hud_x(x: int, horizontal_scale: float = 1.0) -> int:
    """Map an edge-anchored HUD reference x into a horizontally squeezed frame.

    HUD elements keep their distance to the nearest screen edge, so ultrawide pushes
    them *outwards* (ref 1202 -> 1222, ref 1222 -> 1237).
    """
    scale = _clamp_scale(horizontal_scale)
    if scale >= 0.999:
        return int(x)
    if x < REFERENCE_SIZE[0] / 2:
        return round(x * scale)
    return round(REFERENCE_SIZE[0] - (REFERENCE_SIZE[0] - x) * scale)


def panel_roi(
    roi: tuple[int, int, int, int],
    horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Map a 1280x720 centred-panel ROI into a horizontally squeezed frame."""
    x, y, w, h = roi
    left = panel_x(x, horizontal_scale)
    right = panel_x(x + w, horizontal_scale)
    return (left, y, max(1, right - left), h)


def hud_roi(
    roi: tuple[int, int, int, int],
    horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Map a 1280x720 edge-anchored HUD ROI into a horizontally squeezed frame."""
    x, y, w, h = roi
    left = hud_x(x, horizontal_scale)
    right = hud_x(x + w, horizontal_scale)
    return (left, y, max(1, right - left), h)


def anchor_roi(
    roi: tuple[int, int, int, int],
    horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Widen a 1280x720 ROI to cover the panel, HUD and world interpretations.

    Call sites cannot always tell which layout an ROI belongs to, and guessing wrong
    would silently drop the target. The union is a superset of every interpretation, so
    a wrong guess only costs a little extra search area.
    """
    if _clamp_scale(horizontal_scale) >= 0.999:
        return roi
    x, _y, _w, _h = roi
    candidates = (roi, panel_roi(roi, horizontal_scale), hud_roi(roi, horizontal_scale))
    left = min(0 if x <= 0 else c[0] for c in candidates)
    right = max(c[0] + c[2] for c in candidates)
    left = max(0, min(REFERENCE_SIZE[0] - 1, left))
    right = max(left + 1, min(REFERENCE_SIZE[0], right))
    return (left, roi[1], right - left, roi[3])


def scale_bottom_anchored_roi(
    roi: tuple[int, int, int, int],
    vertical_scale: float,
    *,
    pad_y: int = 0,
) -> tuple[int, int, int, int]:
    """Map a bottom-anchored 1280x720 UI ROI under a non-unit normalized vertical scale."""
    return scale_vertical_roi(roi, vertical_scale, anchor_y=REFERENCE_SIZE[1], pad_y=pad_y)


def scale_vertical_roi(
    roi: tuple[int, int, int, int],
    vertical_scale: float,
    *,
    anchor_y: int,
    pad_y: int = 0,
) -> tuple[int, int, int, int]:
    """Map a 1280x720 UI ROI relative to its vertical anchor in the normalized frame."""
    scale = float(vertical_scale)
    if abs(scale - 1.0) < 1e-6:
        return roi
    scale = max(0.5, min(1.5, scale))
    ref_h = REFERENCE_SIZE[1]
    x, y, w, h = roi
    pad = max(0, int(pad_y))
    y0 = max(0, min(ref_h - 1, round(anchor_y + (y - anchor_y) * scale) - pad))
    y1 = max(y0 + 1, min(ref_h, round(anchor_y + (y + h - anchor_y) * scale) + pad))
    return (x, y0, w, y1 - y0)


def _runtime_viewport(runtime: Any) -> GameViewport:
    """Best-effort geometry for a runtime-like object, defaulting to the 16:9 reference."""
    viewport = getattr(runtime, "frame_viewport", None)
    return viewport if isinstance(viewport, GameViewport) else REFERENCE_VIEWPORT


def search_roi(runtime: Any, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Resolve a 1280x720 search ROI against the runtime's current capture geometry."""
    helper = getattr(runtime, "anchor_roi", None)
    if callable(helper):
        x, y, w, h = (int(v) for v in helper(roi))
        return (x, y, w, h)
    return _runtime_viewport(runtime).anchor_roi(roi)


def hud_point(runtime: Any, x: int, y: int) -> tuple[int, int]:
    """Map an edge-anchored HUD reference point onto the runtime's normalized frame."""
    return (_runtime_viewport(runtime).hud_x(x), y)


def horizontal_scale_of(runtime: Any) -> float:
    """Horizontal squeeze of the runtime's current capture (1.0 when untouched)."""
    return _runtime_viewport(runtime).horizontal_scale


def squash_x(x: float, horizontal_scale: float = 1.0) -> float:
    """Map a natural-frame x coordinate back into the squeezed normalized frame."""
    return float(x) * _clamp_scale(horizontal_scale)


def click_natural(runtime: Any, x: float, y: float, *, post_delay: float = 0.45) -> bool:
    """Click a point expressed in a natural (de-squeezed) frame's pixel coordinates."""
    sx = int(round(squash_x(x, horizontal_scale_of(runtime))))
    return bool(runtime.click(sx, int(round(y)), post_delay=post_delay))


def click_hud(runtime: Any, x: int, y: int, *, post_delay: float = 0.45) -> bool:
    """Click a hard-coded reference point anchored to the nearest screen edge."""
    handler = getattr(runtime, "click_hud", None)
    if callable(handler) and hasattr(runtime, "_click_capture"):
        return bool(handler(x, y, post_delay=post_delay))
    px, py = hud_point(runtime, x, y)
    return bool(runtime.click(px, py, post_delay=post_delay))


def clamp_hs(horizontal_scale: Any) -> float:
    """Normalize a 21:9 horizontal squeeze factor to [0.4, 1.0] (1.0 when invalid)."""
    try:
        value = float(horizontal_scale)
    except (TypeError, ValueError):
        return 1.0
    return min(1.0, max(0.4, value))


def left_scaled_roi(
    roi: tuple[int, int, int, int],
    horizontal_scale: float,
) -> tuple[int, int, int, int]:
    """Map a left-anchored reference ROI into the squeezed normalized frame."""
    hs = clamp_hs(horizontal_scale)
    x, y, w, h = (int(v) for v in roi)
    left = int(round(x * hs))
    right = max(left + 1, int(round((x + w) * hs)))
    return (left, y, right - left, h)
