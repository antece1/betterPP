# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）的 tests/test_tree_chopping.py
# （原作者 architect9331 及贡献者，AGPL-3.0-only）。
from __future__ import annotations

import contextlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from betterpp.tree import chopping as tc
from betterpp.tree.chopping import _ChopMemory, _follow_road_shift
from betterpp.tree.host import ASSETS, Binding, ForegroundInput, GameKeys, NavigationError, TaskStopped
from betterpp.tree.vision import (
    GRID_STEP_X,
    GRID_STEP_Y,
    PLAYER_TILE_CENTER_XY,
    ROD_ACTION_ROI,
    ForwardChopTile,
    TreeChoppingVision,
    ensure_axe_equipped,
    observe_forward_view,
    segment_tiles_and_canopy,
)

ROOT = Path(__file__).resolve().parents[1]


def _stamp_interact(frame: np.ndarray, *, pickup: bool) -> None:
    for x, name in ((830, "interact_f"), (875, "pickup_text")):
        if not pickup and name == "pickup_text":
            continue
        path = ASSETS / f"{name}.png"
        tpl = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        y = 445 - tpl.shape[0] // 2
        frame[y : y + tpl.shape[0], x : x + tpl.shape[1]] = tpl


def test_tree_pickup_requires_current_prompt_before_each_interaction() -> None:
    neighbour = np.zeros((720, 1280, 3), dtype=np.uint8)
    _stamp_interact(neighbour, pickup=False)
    wood = neighbour.copy()
    _stamp_interact(wood, pickup=True)
    for frames, expected in (
        ([neighbour], []),
        ([None] * 6, []),
        ([None] * 4 + [wood, neighbour], [1.0]),
        ([wood, neighbour], [1.0]),
        ([None, wood, neighbour], [1.0]),
        ([wood, wood, neighbour], [1.0, 0.5]),
    ):
        runtime = Mock(stopped=False)
        runtime.capture.side_effect = frames
        runtime.find_text.return_value = None
        runtime.ocr.return_value = [SimpleNamespace(text="对话", box=(875, 430, 60, 30))]
        observed = []
        with patch.object(tc, "_hold_binding_timed") as hold:
            result = tc._pickup_after_chop(
                runtime, Mock(), tc.PickupDetector(), 1.0, 2, "east", on_pickup_frame=observed.append
            )
        assert result == ("ok", 2, "east")
        assert [call.args[1:] for call in hold.call_args_list] == [("interact", d) for d in expected]
        assert observed == ([] if frames[-1] is None else [neighbour])


def test_remapped_pickup_only_reads_selected_row() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for cy in (445, 501):
        frame[cy - 24 : cy + 24, 875:1075] = (43, 46, 54)
    runtime = Mock(stopped=False)
    runtime.find_text.return_value = None
    runtime.game_keys.get.return_value = Binding("key", ord("E"))
    detector = tc.PickupDetector()
    assert detector.probe(frame, runtime, allow_key_fallback=True) is None
    runtime.ocr.assert_not_called()
    frame[435:455, 845:868] = (57, 72, 81)
    cv2.putText(frame, "E", (850, 451), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 232, 240), 2)
    for label, presses in (("缇卡", 0), ("拾取雪球", 0), ("拾取", 1)):
        runtime.capture.side_effect = [frame, None]
        runtime.ocr.return_value = [
            SimpleNamespace(text=label, box=(900, 430, 60, 30)),
            SimpleNamespace(text="拾取", box=(900, 486, 60, 30)),
        ]
        with patch.object(tc, "_hold_binding_timed") as hold:
            tc._pickup_after_chop(runtime, Mock(), detector, 1.0, 0, "east")
        assert hold.call_count == presses
        if presses:
            assert hold.call_args.args[1] == "interact"
        else:
            assert "当前交互目标" in runtime.log.call_args.args[0]
        assert runtime.log.call_args.kwargs["detail"]


def test_pickup_timeout_preserves_frame_for_distance_only() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for wait in (0.22, 0.25, 1.0):
        runtime = Mock(stopped=False)
        runtime.find_text.return_value = None
        runtime.capture.side_effect = [frame] + [None] * 6
        observed = []
        with patch.object(tc, "_hold_binding_timed") as hold, patch.object(tc.time, "monotonic", return_value=0):
            tc._pickup_after_chop(
                runtime, Mock(), tc.PickupDetector(), 1.0, 0, "east", wait_s=wait, on_pickup_frame=observed.append
            )
        hold.assert_not_called()
        assert observed == [frame]
        assert round(sum(c.args[0] for c in runtime.sleep.call_args_list), 3) == max(0.72, wait + 0.12)
        assert "未识别" in runtime.log.call_args.args[0]


def test_missing_pickup_detector_skips_wait_but_checks_vitality() -> None:
    for detector in (None, Mock(ready=False)):
        runtime = Mock(stopped=False)
        runtime.find_text.return_value = None
        with patch.object(tc, "_hold_binding_timed") as hold:
            tc._pickup_after_chop(runtime, Mock(), detector, 1.0, 0, "east")
        runtime.sleep.assert_not_called()
        runtime.find_text.assert_called_once()
        hold.assert_not_called()
        assert "检测器不可用" in runtime.log.call_args.args[0]


def test_pickup_templates_follow_vertical_scale_changes() -> None:
    detector = tc.PickupDetector()
    for scale in (1.0, 0.9, 1.0):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for x, name in ((830, "interact_f"), (875, "pickup_text")):
            path = ASSETS / f"{name}.png"
            tpl = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            tpl = cv2.resize(tpl, None, fx=1, fy=scale, interpolation=cv2.INTER_AREA)
            y = round(720 - 275 * scale) - tpl.shape[0] // 2
            frame[y : y + tpl.shape[0], x : x + tpl.shape[1]] = tpl
        hit = detector.detect(frame, Mock(capture_vertical_scale=scale))
        assert hit is not None and hit.kind == "template"


def _stamp_axe_hud(frame: np.ndarray) -> None:
    """Stamp the real binary `axe_action_icon.png` + `tool_tab.png` onto a synthetic 1280x720 frame."""
    axe_tpl = cv2.imread(
        str(ASSETS / "axe_action_icon.png"),
        cv2.IMREAD_GRAYSCALE,
    )
    tab_tpl = cv2.imread(
        str(ASSETS.parent / "fishing" / "tool_tab.png"),
        cv2.IMREAD_COLOR,
    )
    if axe_tpl is not None:
        rx, ry, _, _ = ROD_ACTION_ROI
        ox, oy = rx + 27, ry + 50
        th, tw = axe_tpl.shape[:2]
        mask = axe_tpl > 127
        patch = frame[oy : oy + th, ox : ox + tw]
        patch[mask] = (245, 245, 245)
    if tab_tpl is not None:
        th, tw = tab_tpl.shape[:2]
        frame[565 : 565 + th, 1190 : 1190 + tw] = tab_tpl


def _make_wheel_frame(*, axe_xy: tuple[int, int] = (784, 444), highlighted: bool = False) -> np.ndarray:
    """Render a synthetic 1280x720 open `Tab` radial tool wheel with the axe glyph at `axe_xy`."""
    frame = np.full((720, 1280, 3), (36, 150, 120), dtype=np.uint8)
    cx, cy = axe_xy
    fill_bgr = (70, 210, 248) if highlighted else (212, 232, 236)
    cv2.circle(frame, (cx, cy), 46, fill_bgr, -1)
    wheel_tpl = cv2.imread(
        str(ASSETS / "wheel_axe_icon.png"),
        cv2.IMREAD_GRAYSCALE,
    )
    assert wheel_tpl is not None
    th, tw = wheel_tpl.shape[:2]
    x0, y0 = cx - tw // 2, cy - th // 2
    glyph = wheel_tpl > 127
    sub = frame[y0 : y0 + th, x0 : x0 + tw]
    sub[glyph] = (52, 68, 82)
    return frame


class _OkJob:
    succeeded = True

    def wait(self):
        return self


_MOVE_CODES = (ord("W"), ord("A"), ord("S"), ord("D"))
SIM_SWING_S = 0.95  # Live game (12-11 17:05 recording): one held axe swing.
_OPPOSITE_KEY = {ord("W"): ord("S"), ord("S"): ord("W"), ord("A"): ord("D"), ord("D"): ord("A")}
_LUNGE_DIR = {ord("W"): (0.0, -1.0), ord("S"): (0.0, 1.0), ord("A"): (-1.0, 0.0), ord("D"): (1.0, 0.0)}


class _VirtualTileWorld:
    """2D continuous top-down world simulator for closed-loop `run_tree_chopping_loop` tests."""

    pressed = ForegroundInput.pressed
    generation = 0

    def __init__(
        self,
        cells: dict[tuple[int, int], str],
        *,
        start_xy: tuple[float, float] = (0.0, 0.0),
        axe_equipped: bool = True,
        occluded_canopy_cells: set[tuple[int, int]] | None = None,
        start_view_canopy_cells: set[tuple[int, int]] | None = None,
        pickup_labels: set[tuple[float, float]] | None = None,
        tree_cells: set[tuple[int, int]] | None = None,
        camera_yaw_deg: float = 0.0,
        enable_camera_yaw: bool = False,
        pickup_walks_onto_spur: bool = False,
        slide_after_pickups: tuple[int, float] | None = None,
        yaw_kick_after_pickups: tuple[int, float] | None = None,
        speed_cells_s: float = 2.15,
        key_dead_s: float = 0.0,
        lateral_gain: float = 1.0,
        axe_blob_flicker: bool = False,
        turn_dead_s: float = 0.0,
        pickup_drift_y: float = 0.0,
        lateral_glide_cells: float = 0.0,
        forward_glide_cells: float = 0.0,
        pickup_walk_fraction: float = 1.0,
        swing_lunge_cells: float = 0.0,
        trunk_radius_cells: float = 0.86,
        route_style: str = "tiles",
        lighting: str = "day",
    ):
        self.cells = dict(cells)
        # Live 12-11 run: an axe swing with no trunk in front carries the character on in its facing direction
        # (~0.4-0.5 cells per swing); a trunk stops it.
        self.swing_lunge_cells = float(swing_lunge_cells)
        # Big trunks stop the character well short of their center: in the 12-11 run it stood ~0.4 cells off
        # the road column through every swing on a task tile one cell out (trunk two cells out).
        self.trunk_radius_cells = float(trunk_radius_cells)
        # "line": the road is 耕种土路 with a white line along its middle (pale blue at night), task tiles are
        # 原始沙土路 (tan by day, pale grey at night). "tiles": the original colored stone road.
        self.route_style = str(route_style)
        self.lighting = str(lighting)
        # Live 23:48 run: ~300 px/s (4 cells/s), the first ~0.08 s of every key press moves nothing, and
        # standing `A`/`D` pulses traveled far more than the nominal model (overshooting the road column).
        self.speed_cells_s = float(speed_cells_s)
        self.key_dead_s = float(key_dead_s)
        self.lateral_gain = float(lateral_gain)
        self._key_elapsed: dict[int, float] = {}
        # A movement key pointing away from the current facing first turns the character in place
        # (`turn_dead_s` per 90 deg). After a pickup the facing is neutral.
        self.turn_dead_s = float(turn_dead_s)
        self._facing: int | None = ord("W")
        self._key_dead: dict[int, float] = {}
        # Live 00:19 run: a standing `A`/`D` tap keeps sliding ~25 px after release (0.09 s -> 54 px).
        self.lateral_glide_cells = float(lateral_glide_cells)
        # Live 12-12 00:13 run: a `W` step from standing slid on ~10-25 px past its time-based travel.
        self.forward_glide_cells = float(forward_glide_cells)
        self._key_glide: dict[int, float] = {}
        # Holding the attack button swings once at once and again every `SIM_SWING_S` while it stays down.
        self._attack_held_s: float | None = None
        self.attack_presses = 0  # Times the attack button went down for a held swing.
        self.stand_lateral: list[int] = []  # Standing `A`/`D` presses, with `F` holds as separators.
        # The pickup auto-walk heads toward the dropped log: `fraction` of the way onto the spur, stopping
        # a little off the spur's row (world `y`, cells).
        self.pickup_drift_y = float(pickup_drift_y)
        self.pickup_walk_fraction = float(pickup_walk_fraction)
        # Live 23:48 run: the blue-grey axe blade beside the sprite segments as road on every other frame.
        self.axe_blob_flicker = bool(axe_blob_flicker)
        self._captures = 0
        # Live game: `W` into a trunk slides the character sideways once (screen-lateral grid units).
        self.slide_after_pickups = slide_after_pickups
        # Live 01:07 run: the game camera turned ~20 deg by itself right after a tree fell.
        self.yaw_kick_after_pickups = yaw_kick_after_pickups
        self.forward_yaws: list[float] = []  # Camera yaw at every `W` press.
        self._slide_armed: float | None = None
        self._slide_done = False
        # Live game: holding `F` auto-walks the character to the dropped log, i.e. onto the chopped spur.
        self.pickup_walks_onto_spur = bool(pickup_walks_onto_spur)
        self.occluded_canopy_cells = set(occluded_canopy_cells or ())
        # Crowns that hide these cells only from the starting camera angle (seen from the side they don't).
        self.start_view_canopy_cells = set(start_view_canopy_cells or ())
        # Floating item name labels ("金针菇" bubbles): road-colored, drawn upright above the item.
        self.pickup_labels = set(pickup_labels or ())
        self.tree_cells = set(tree_cells or ())
        self.camera_yaw_deg = float(camera_yaw_deg)
        self.enable_camera_yaw = bool(enable_camera_yaw)
        self.wx, self.wy = float(start_xy[0]), float(start_xy[1])
        self.axe_equipped = axe_equipped
        self.wheel_open = False
        self.wheel_highlighted = False
        self.stopped = False
        self.capture_vertical_scale = 1.0
        self.game_keys = GameKeys()
        self.bindings = self.game_keys
        self.held: set[int] = set()
        self.logs: list[str] = []
        self.swings = 0
        self.wood_available = False
        self.interact_holds: list[float] = []
        self.key_holds: list[tuple[int, float]] = []
        self.camera_moves: list[tuple[int, int]] = []
        self.toasts_queue: list[str] = []
        self._active_key_codes: set[int] = set()
        self.buttons = self._active_key_codes
        self.controller = self

    # --- Runtime & Controller methods ---
    def log(self, msg: str, detail: bool = False, **kwargs) -> None:
        del detail, kwargs
        self.logs.append(msg)

    def sleep(self, seconds: float) -> None:
        del seconds

    def move(self, x: int, y: int) -> None:
        if self.wheel_open and abs(x - 784) <= 40 and abs(y - 444) <= 40:
            self.wheel_highlighted = True

    def click(self, x: int, y: int, post_delay: float = 0.0) -> None:
        del x, y, post_delay

    def ocr(self, roi=None, frame=None, anchor="auto"):
        del roi, frame, anchor
        return []

    def find_text(self, keywords, roi=None, frame=None, ignore_case=False):
        del roi, frame, ignore_case
        if self.wheel_open and any("工具" in kw for kw in keywords):
            return SimpleNamespace(text="工具焕新", box=(1060, 60, 120, 36))
        if self.toasts_queue:
            active = self.toasts_queue[0]
            for kw in keywords:
                if kw in active:
                    return SimpleNamespace(text=active, box=(540, 180, 200, 40))
        return None

    def post_key_down(self, vk: int):
        if vk == 0x09:  # Tab
            self.wheel_open = True
        self._active_key_codes.add(vk)
        return _OkJob()

    def post_key_up(self, vk: int):
        self._active_key_codes.discard(vk)
        return _OkJob()

    def post_click_key(self, vk: int):
        if vk == ord("Z") and self.toasts_queue and "没有力气" in self.toasts_queue[0]:
            self.toasts_queue.pop(0)
        return _OkJob()

    # --- ForegroundInput adapter methods ---
    def check(self) -> None:
        return None

    def foreground(self) -> bool:
        return True

    def release(self) -> None:
        self._active_key_codes.clear()
        self.held.clear()

    def release_key(self, vk: int) -> None:
        if vk == 0x09 and self.wheel_open:
            self.wheel_open = False
            if self.wheel_highlighted:
                self.axe_equipped = True
        if vk in self._active_key_codes:
            # The game sees the same key-up as `_up`, so letting go still ends with the sideways glide.
            self._up(Binding("key", vk))
        self._active_key_codes.discard(vk)
        self.held.discard(vk)

    def release_mouse(self, button: int) -> None:
        self._active_key_codes.discard(button)
        if button == 0:
            self._attack_held_s = None

    def _down(self, binding: Binding) -> None:
        code = binding.code
        if binding.kind == "mouse":
            self._active_key_codes.add(code)
            if code == 0 and self._attack_held_s is None:
                self._attack_held_s = 0.0
                self.attack_presses += 1
                self.click_mouse(0)
            return
        moving = [c for c in self._active_key_codes if c in _MOVE_CODES]
        self._active_key_codes.add(code)
        self._key_elapsed[code] = 0.0
        self._key_glide[code] = 0.0
        if code == ord("F"):
            self.stand_lateral.append(code)
        if code == ord("W"):
            self.forward_yaws.append(self.camera_yaw_deg)
        if code not in _MOVE_CODES:
            return
        if moving:  # Steering while already walking never turns in place and does not glide.
            self._key_dead[code] = 0.0
            return
        turn = 0.0
        if self._facing is not None and self._facing != code:
            turn = 2.0 * self.turn_dead_s if _OPPOSITE_KEY[code] == self._facing else self.turn_dead_s
        self._key_dead[code] = turn + (self.key_dead_s if code in (ord("W"), ord("S")) else 0.0)
        self._facing = code
        if code in (ord("A"), ord("D")):
            self.stand_lateral.append(code)
            self._key_glide[code] = self.lateral_glide_cells
        elif code == ord("W"):
            self._key_glide[code] = self.forward_glide_cells

    def _up(self, binding: Binding) -> None:
        code = binding.code
        self._active_key_codes.discard(code)
        glide = self._key_glide.pop(code, 0.0)
        if glide > 0.0 and self._key_elapsed.get(code, 0.0) > self._key_dead.get(code, 0.0):
            if code == ord("W"):
                self._move(0.0, -glide)
            else:
                self._move(-glide if code == ord("A") else glide, 0.0)

    def wait(self, seconds: float, restore: bool = False) -> None:
        del restore
        dur = float(seconds)
        # Speed: ~2.1 grid tiles per second in calm walking mode -> 0.22s moves ~0.46 tiles.
        speed = self.speed_cells_s
        if self._attack_held_s is not None and 0 in self._active_key_codes:
            prev, self._attack_held_s = self._attack_held_s, self._attack_held_s + dur
            # Swings at `k * SIM_SWING_S` (k >= 1) falling in `[prev, held)`; the one at 0 came with the press.
            k = max(1, math.ceil((prev - 1e-6) / SIM_SWING_S))
            while k * SIM_SWING_S < self._attack_held_s - 1e-6:
                self.click_mouse(0)
                k += 1
        for code in list(self._active_key_codes):
            if code == 0 and self._attack_held_s is not None:
                continue  # The held attack button (counted above).
            self.key_holds.append((code, dur))
            start = self._key_elapsed.get(code, 0.0)
            self._key_elapsed[code] = start + dur
            dead = self._key_dead.get(code, self.key_dead_s)
            eff = max(0.0, start + dur - max(start, dead)) if dead > 0.0 else dur
            dxs, dys = 0.0, 0.0
            if code == ord("W"):
                if self._slide_armed is not None:
                    dxs, self._slide_armed = self._slide_armed, None
                elif dead > 0.0 or dur >= 0.075:
                    dys = -eff * speed
            elif code == ord("S"):
                dys = eff * speed
            elif code == ord("A"):
                dxs = -eff * speed * self.lateral_gain
            elif code == ord("D"):
                dxs = eff * speed * self.lateral_gain
            elif code == ord("F"):
                self.wood_available = False
                self.interact_holds.append(dur)
                if (
                    self.yaw_kick_after_pickups is not None
                    and len(self.interact_holds) == self.yaw_kick_after_pickups[0]
                ):
                    self.camera_yaw_deg += float(self.yaw_kick_after_pickups[1])
                if (
                    self.slide_after_pickups is not None
                    and not self._slide_done
                    and len(self.interact_holds) >= self.slide_after_pickups[0]
                ):
                    self._slide_done = True
                    self._slide_armed = float(self.slide_after_pickups[1])
                if self.pickup_walks_onto_spur:
                    self._walk_onto_adjacent_spur()
                self._facing = None
                continue
            self._move(dxs, dys)

    def _move(self, dxs: float, dys: float) -> None:
        """Move by screen-aligned grid units (camera yaw applied), unless a tree trunk blocks it."""
        if dxs == 0.0 and dys == 0.0:
            return
        rad = math.radians(self.camera_yaw_deg) if self.enable_camera_yaw else 0.0
        cos_g, sin_g = math.cos(rad), math.sin(rad)
        nx = self.wx + (dxs * cos_g - dys * sin_g)
        ny = self.wy + (dxs * sin_g + dys * cos_g)
        # Solid tree-trunk collision backstop (`r <= 0.85` grid units from trunk center).
        blocked = any(math.hypot(nx - tx, ny - ty) < self.trunk_radius_cells for tx, ty in self.tree_cells)
        if not blocked:
            self.wx, self.wy = nx, ny

    def _draw_line_route(self, frame: np.ndarray, project, night: bool) -> None:
        soil = (44, 40, 38) if night else (32, 81, 133)
        line = (214, 159, 105) if night else (238, 240, 240)
        task = (120, 125, 121) if night else (88, 169, 204)
        paths = {c for c, k in self.cells.items() if k == "path"}
        for gx, gy in paths:
            cv2.fillConvexPoly(frame, project(float(gx), float(gy), 0.5, 0.5), soil)
        for (gx, gy), kind in self.cells.items():
            if kind == "chop":
                cv2.fillConvexPoly(frame, project(float(gx), float(gy), 0.42, 0.41), task)
        half = 0.1
        for gx, gy in paths:
            cv2.fillConvexPoly(frame, project(float(gx), float(gy), half, half), line)
            for nx, ny in ((gx + 1, gy), (gx, gy + 1)):
                if (nx, ny) in paths:
                    mx, my = 0.5 * (gx + nx), 0.5 * (gy + ny)
                    hx = 0.5 if nx != gx else half
                    hy = 0.5 if ny != gy else half
                    cv2.fillConvexPoly(frame, project(mx, my, hx, hy), line)

    def _walk_onto_adjacent_spur(self) -> None:
        here = (round(self.wx), round(self.wy))
        if self.cells.get(here) == "chop" and math.hypot(here[0] - self.wx, here[1] - self.wy) <= 0.3:
            return
        spurs = [
            cell
            for cell, kind in self.cells.items()
            if kind == "chop" and math.hypot(cell[0] - self.wx, cell[1] - self.wy) <= 1.25
        ]
        if spurs:
            tx, ty = min(spurs, key=lambda c: math.hypot(c[0] - self.wx, c[1] - self.wy))
            f = self.pickup_walk_fraction
            self.wx = self.wx + f * (float(tx) - self.wx)
            self.wy = self.wy + f * (float(ty) - self.wy) + self.pickup_drift_y

    def click_mouse(self, button: int, seconds: float = 0.05) -> bool:
        del seconds
        if button == 0:
            self.swings += 1
            self.wood_available = True
            lunge = _LUNGE_DIR.get(self._facing) if self._facing is not None else None
            if self.swing_lunge_cells > 0.0 and lunge is not None:
                self._move(lunge[0] * self.swing_lunge_cells, lunge[1] * self.swing_lunge_cells)
        return True

    def capture(self) -> np.ndarray:
        if self.wheel_open:
            return _make_wheel_frame(highlighted=self.wheel_highlighted)

        night = self.route_style == "line" and self.lighting == "night"
        # Lawn grass background: HSV ~(37, 200, 146) -> BGR ~(32, 146, 120); teal in the dark.
        frame = np.empty((720, 1280, 3), dtype=np.uint8)
        cv2.rectangle(frame, (0, 0, 1280, 720), (73, 68, 13) if night else (32, 146, 120), cv2.FILLED)
        # Bare dirt strip on far right to continuously test zero dirt false-positives: BGR ~(95, 148, 210)
        if not self.enable_camera_yaw and self.route_style != "line":
            cv2.rectangle(frame, (960, 0, 320, 720), (95, 148, 210), cv2.FILLED)

        ox, oy = PLAYER_TILE_CENTER_XY
        rad = math.radians(self.camera_yaw_deg) if self.enable_camera_yaw else 0.0
        cos_g, sin_g = math.cos(rad), math.sin(rad)
        foreshorten = float(GRID_STEP_Y) / float(GRID_STEP_X)

        def _project_tile_poly(gx: float, gy: float, half_gx: float, half_gy: float) -> np.ndarray:
            corners = np.array(
                [
                    [gx - half_gx, gy - half_gy],
                    [gx + half_gx, gy - half_gy],
                    [gx + half_gx, gy + half_gy],
                    [gx - half_gx, gy + half_gy],
                ],
                dtype=np.float32,
            )
            rel_x = corners[:, 0] - float(self.wx)
            rel_y = corners[:, 1] - float(self.wy)
            xs = float(ox) + (rel_x * cos_g + rel_y * sin_g) * float(GRID_STEP_X)
            ys = float(oy) + (-rel_x * sin_g + rel_y * cos_g) * float(GRID_STEP_X) * foreshorten
            return np.round(np.stack([xs, ys], axis=1)).astype(np.int32)

        if self.route_style == "line":
            self._draw_line_route(frame, _project_tile_poly, night)
        for (gx, gy), kind in self.cells.items():
            if self.route_style == "line":
                continue
            if not self.enable_camera_yaw:
                cx = int(round(ox + (gx - self.wx) * GRID_STEP_X))
                cy = int(round(oy + (gy - self.wy) * GRID_STEP_Y))
                if cx < -80 or cx > 1360 or cy < -80 or cy > 800:
                    continue
                if kind == "path":
                    x0, x1 = max(0, cx - 49), min(1280, cx + 49)
                    y0, y1 = max(0, cy - 34), min(720, cy + 34)
                    frame[y0:y1, x0:x1] = (176, 192, 173)
                elif kind == "chop":
                    x0, x1 = max(0, cx - 41), min(1280, cx + 41)
                    y0, y1 = max(0, cy - 31), min(720, cy + 31)
                    frame[y0:y1, x0:x1] = (88, 169, 204)
            else:
                if kind == "path":
                    poly = _project_tile_poly(float(gx), float(gy), 0.49, 0.45)
                    cv2.fillConvexPoly(frame, poly, (176, 192, 173))
                elif kind == "chop":
                    poly = _project_tile_poly(float(gx), float(gy), 0.42, 0.41)
                    cv2.fillConvexPoly(frame, poly, (88, 169, 204))

        # Render orchard trees (trunk + emerald crown shifted slightly upward on screen so North spurs stay open!).
        for tx, ty in self.tree_cells:
            rel_x = float(tx) - float(self.wx)
            rel_y = float(ty) - float(self.wy)
            cx = int(round(ox + (rel_x * cos_g + rel_y * sin_g) * GRID_STEP_X))
            cy = int(round(oy + (-rel_x * sin_g + rel_y * cos_g) * GRID_STEP_Y))
            if -140 <= cx <= 1420 and -140 <= cy <= 840:
                cv2.circle(frame, (cx, cy), 26, (34, 52, 86), -1)  # Trunk
                cv2.circle(frame, (cx, cy - 38), 64, (62, 122, 75), -1)  # Emerald canopy

        # Render opaque emerald tree canopy over any occluded cells unless the player has stepped right onto it.
        start_view = abs(((self.camera_yaw_deg + 180.0) % 360.0) - 180.0) < 45.0
        for gx, gy in self.occluded_canopy_cells | (self.start_view_canopy_cells if start_view else set()):
            if math.hypot(gx - self.wx, gy - self.wy) <= 0.38:
                continue
            rel_x, rel_y = float(gx) - float(self.wx), float(gy) - float(self.wy)
            cx = int(round(ox + (rel_x * cos_g + rel_y * sin_g) * GRID_STEP_X))
            cy = int(round(oy + (-rel_x * sin_g + rel_y * cos_g) * GRID_STEP_Y))
            x0, x1 = max(0, cx - 48), min(1280, cx + 48)
            y0, y1 = max(0, cy - 36), min(720, cy + 36)
            if x1 <= x0 or y1 <= y0:
                continue  # Off screen (a negative bound would slice from the far edge instead).
            # Emerald canopy foliage: BGR (62, 122, 75) -> HSV ~(53, 126, 122)
            frame[y0:y1, x0:x1] = (62, 122, 75)

        for lx, ly in self.pickup_labels:
            rel_x, rel_y = float(lx) - float(self.wx), float(ly) - float(self.wy)
            cx = int(round(ox + (rel_x * cos_g + rel_y * sin_g) * GRID_STEP_X))
            cy = int(round(oy + (-rel_x * sin_g + rel_y * cos_g) * GRID_STEP_Y)) - 123
            x0, x1 = max(0, cx - 36), min(1280, cx + 36)
            y0, y1 = max(0, cy - 19), min(720, cy + 19)
            if x1 > x0 and y1 > y0:
                frame[y0:y1, x0:x1] = (176, 192, 173)

        self._captures += 1
        if self.axe_blob_flicker and self._captures % 2 == 0:
            frame[321:371, 680:696] = (176, 192, 173)  # Axe blade held in the right hand.

        if self.axe_equipped:
            _stamp_axe_hud(frame)
        if self.wood_available:
            _stamp_interact(frame, pickup=True)
        return frame


import math


def _install_swing_recorder(world: _VirtualTileWorld) -> list[tuple[float, float, float, int | None]]:
    """Record `(wx, wy, camera_yaw_deg, last_move_key_code)` at every axe swing."""
    records: list[tuple[float, float, float, int | None]] = []
    orig_click = world.click_mouse
    move_codes = (ord("W"), ord("A"), ord("S"), ord("D"))

    def _record(button: int, seconds: float = 0.05) -> bool:
        if button == 0:
            moves = [code for code, _ in world.key_holds if code in move_codes]
            records.append((world.wx, world.wy, world.camera_yaw_deg, moves[-1] if moves else None))
        return orig_click(button, seconds=seconds)

    world.click_mouse = _record  # type: ignore[method-assign]
    return records


def _assert_each_spur_chopped_once_facing_it(
    test: unittest.TestCase,
    records: list[tuple[float, float, float, int | None]],
    spur_to_tree: dict[tuple[int, int], tuple[int, int]],
    chop_hits: int = 3,
) -> None:
    """Each tree chopped once "进站": standing on its task tile, on the trunk's row, last move toward the trunk.

    Live 00:35 run: swung from the road next to the task tile, the axe fell short of the big trunks.
    """
    spurs = list(spur_to_tree)
    hit: list[tuple[int, int]] = []
    for idx in range(0, len(records), chop_hits):
        wx, wy, yaw, code = records[idx]
        rad = math.radians(yaw)
        right = (math.cos(rad), math.sin(rad))
        down = (-math.sin(rad), math.cos(rad))
        best = min(spurs, key=lambda c: math.hypot(c[0] - wx, c[1] - wy))
        tree = spur_to_tree[best]
        on_tile = math.hypot(best[0] - wx, best[1] - wy)
        rel_tree = (tree[0] - wx, tree[1] - wy)
        tree_side = rel_tree[0] * right[0] + rel_tree[1] * right[1]
        tree_along = rel_tree[0] * down[0] + rel_tree[1] * down[1]
        where = f"swing group #{idx // chop_hits + 1} at ({wx:.2f},{wy:.2f}) spur={best} tree={tree}"
        test.assertLessEqual(on_tile, 0.5, f"not standing on the task tile: {where}")
        test.assertLessEqual(abs(tree_along), 0.5, where)
        test.assertEqual(code, ord("D") if tree_side > 0 else ord("A"), f"not facing the trunk: {where}")
        hit.append(best)
    test.assertEqual(len(set(hit)), len(hit), f"duplicate chop: {hit}")


def _road_with_a_task_tile_every_third_row(
    length: int,
) -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], tuple[int, int]]]:
    """Straight road `(0, 0)..(0, -length)`, a task tile on every third row (sides taking turns) and its tree."""
    cells: dict[tuple[int, int], str] = {(0, -y): "path" for y in range(length + 1)}
    spur_to_tree: dict[tuple[int, int], tuple[int, int]] = {}
    for i, y in enumerate(range(2, length, 3)):
        side = -1 if i % 2 == 0 else 1
        spur_to_tree[(side, -y)] = (2 * side, -y)
    cells.update({spur: "chop" for spur in spur_to_tree})
    return cells, spur_to_tree


@contextlib.contextmanager
def _patched_camera(world: _VirtualTileWorld):
    """Route `relative_camera` yaw drags into the virtual world (`17.2` counts per degree)."""

    def _rot_cam(ctrl, dx: int, dy: int) -> bool:
        del ctrl, dy
        if dx != 0:
            world.camera_yaw_deg += float(dx) / 17.2
        return True

    with (
        patch("betterpp.tree.host.relative_camera", side_effect=_rot_cam),
    ):
        yield


class TreeChoppingVisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vision = TreeChoppingVision()

    def test_axe_blade_beside_sprite_at_road_end_is_not_road_ahead(self) -> None:
        # Live 23:48 run: on the last road tile the axe blade in the right hand (x 680-695, y 321-371) read
        # ~250 "road ahead" px every other frame, and the character walked four tiles past the road end.
        ox, oy = PLAYER_TILE_CENTER_XY
        frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        frame[oy - 34 : 720, ox - 40 : ox + 40] = (225, 150, 76)  # Road column ending at the feet tile.
        frame[321:371, 680:696] = (225, 150, 76)
        view = observe_forward_view(frame, preset="fan_stone_tan")
        self.assertIsNotNone(view.rail_x)
        self.assertEqual(view.ahead_path_px, 0)
        self.assertEqual(view.far_ahead_path_px, 0)
        # The same blade over a road that does continue up is part of the road and changes nothing.
        frame[0:720, ox - 40 : ox + 40] = (225, 150, 76)
        view = observe_forward_view(frame, preset="fan_stone_tan")
        self.assertGreaterEqual(view.ahead_path_px, 200)
        self.assertGreaterEqual(view.far_ahead_path_px, 400)

    def test_chop_memories_follow_road_column_unless_tiles_disagree(self) -> None:
        def _tile(dx: float, dy: float) -> ForwardChopTile:
            ox, oy = PLAYER_TILE_CENTER_XY
            return ForwardChopTile((ox + dx, oy + dy), dx, dy, "east", 2000, int(ox + dx) - 40, int(ox + dx) + 40)

        # Slid ~65 px right: the chopped spur now reads 35 px right of the feet -> memory follows the road.
        mem = [_ChopMemory(pred_dx=100.0, pred_dy=0.0)]
        self.assertTrue(_follow_road_shift(mem, [_tile(36.0, 8.0)], 35.0, -65.0))
        self.assertAlmostEqual(mem[0].pred_dx, 35.0)
        # A misread rail while the chopped tile still sits where remembered -> memory stays.
        mem = [_ChopMemory(pred_dx=100.0, pred_dy=0.0)]
        self.assertFalse(_follow_road_shift(mem, [_tile(98.0, 30.0)], 35.0, -65.0))
        self.assertAlmostEqual(mem[0].pred_dx, 100.0)
        # No tile in view -> trust the road column; tiny jitter -> ignore.
        mem = [_ChopMemory(pred_dx=100.0, pred_dy=0.0)]
        self.assertTrue(_follow_road_shift(mem, [], 35.0, -65.0))
        self.assertAlmostEqual(mem[0].pred_dx, 35.0)
        self.assertFalse(_follow_road_shift(mem, [], 35.0, 6.0))

    def test_road_column_ignores_wide_area_cut_by_search_window(self) -> None:
        # Live 20:35 run: the road starts at the feet (nothing behind), and road-colored ground far left was
        # cut by the `ox +/- 170` search window into a narrow run, read as the road column 136 px to the left.
        road_bgr = (225, 150, 76)
        frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        frame[:, :520] = road_bgr  # Wide road-colored area; its right edge sits inside the search window.
        frame[:462, 600:680] = road_bgr  # The real road: runs UP from the feet.
        view = observe_forward_view(frame, preset="fan_stone_tan")
        self.assertIsNotNone(view.rail_x)
        assert view.rail_x is not None
        self.assertLessEqual(abs(view.rail_x - 640.0), 6.0)

    def test_templates_loaded_and_distinguish_axe_from_fishing_rod(self) -> None:
        self.assertTrue(self.vision.axe_action_ready)
        self.assertTrue(self.vision.wheel_axe_ready)
        self.assertTrue(self.vision.tool_tab_ready)

        axe_frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        _stamp_axe_hud(axe_frame)
        self.assertTrue(self.vision.is_axe_equipped(axe_frame))

        # Stamp fishing rod icon instead -> must NOT match as axe!
        rod_frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        rod_tpl = cv2.imread(
            str(ASSETS.parent / "fishing" / "rod_action_icon.png"),
            cv2.IMREAD_GRAYSCALE,
        )
        assert rod_tpl is not None
        rx, ry, _, _ = ROD_ACTION_ROI
        th, tw = rod_tpl.shape[:2]
        rod_frame[ry + 50 : ry + 50 + th, rx + 28 : rx + 28 + tw][rod_tpl > 127] = (245, 245, 245)
        self.assertFalse(self.vision.is_axe_equipped(rod_frame))

        wheel_frame = _make_wheel_frame(axe_xy=(784, 444))
        slot = self.vision.find_wheel_axe_slot(wheel_frame)
        self.assertIsNotNone(slot)
        assert slot is not None
        self.assertLessEqual(abs(slot[0] - 784), 6)
        self.assertLessEqual(abs(slot[1] - 444), 6)


class TreeChoppingLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vision = TreeChoppingVision()

    def test_ensure_axe_equipped_returns_immediately_when_already_holding_axe(self) -> None:
        world = _VirtualTileWorld({(0, 0): "path"}, axe_equipped=True)
        self.assertTrue(ensure_axe_equipped(world, world, self.vision))


class _FakeBindings:
    def __init__(self, **overrides: Binding) -> None:
        self._map = {
            "forward": Binding("key", ord("W")),
            "backward": Binding("key", ord("S")),
            "left": Binding("key", ord("A")),
            "interact": Binding("key", ord("F")),
            **overrides,
        }

    def get(self, name: str) -> Binding:
        return self._map[name]


class _StopDuringHoldAdapter:
    """Mimics `ForegroundInput`: once stopped, `check()` (and so `_down`/`_up`) raises."""

    pressed = ForegroundInput.pressed
    generation = 0

    def foreground(self) -> bool:
        return not self.stopped

    def __init__(self, bindings: _FakeBindings, *, stop_during_wait: bool) -> None:
        self.bindings = bindings
        self.stopped = False
        self.stop_during_wait = stop_during_wait
        self.waits: list[float] = []
        self.held: list[tuple[str, int]] = []
        self.buttons: set[int] = set()
        self.released: list[tuple[str, int]] = []

    def check(self) -> None:
        if self.stopped:
            raise NavigationError("已停止导航。")

    def _down(self, binding: Binding) -> None:
        self.check()
        self.held.append((binding.kind, binding.code))

    def _up(self, binding: Binding) -> None:
        self.check()
        self.released.append((binding.kind, binding.code))

    def wait(self, seconds: float, *, restore: bool = True) -> None:
        del restore
        self.waits.append(seconds)
        if self.stop_during_wait:
            self.stopped = True
            raise TaskStopped("任务已停止。")

    def release_key(self, key: int) -> None:
        self.released.append(("key", key))

    def release_mouse(self, button: int) -> None:
        self.released.append(("mouse", button))

    def click_mouse(self, button: int, seconds: float = 0.05) -> bool:
        if not 0.01 <= seconds <= 1:
            raise NavigationError("鼠标点击参数无效。")
        del button
        return True


class TreeChoppingSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vision = TreeChoppingVision()

    def test_travel_pickup_only_holds_for_plain_pickup_and_respects_the_binding(self) -> None:
        runtime = Mock(stopped=False)
        adapter = _StopDuringHoldAdapter(_FakeBindings(interact=Binding("mouse", 3)), stop_during_wait=False)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        _stamp_interact(frame, pickup=False)
        detector = tc.PickupDetector()
        for label in ("拾取雪球", "采摘", "打开", "拾取铃铛", "对话", "拾取"):
            runtime.ocr.return_value = [SimpleNamespace(text=label, box=(875, 430, 60, 30))]
            tc.pickup_on_walk_frame(runtime, adapter, detector, frame)
            self.assertEqual(adapter.waits, [tc.HOLD_SECONDS] if label == "拾取" else [])
        self.assertEqual(adapter.released, [("mouse", 3)])
        runtime.capture.assert_not_called()
        runtime.sleep.assert_not_called()

    def test_travel_pickup_rejects_stale_prompt_and_releases_on_stop(self) -> None:
        runtime = Mock(stopped=False)
        adapter = _StopDuringHoldAdapter(_FakeBindings(), stop_during_wait=True)
        detector = Mock(ready=True)

        def pause(*args, **kwargs):
            adapter.generation += 1
            return tc.PickupHit("template", "拾取")

        detector.probe.side_effect = pause
        tc.pickup_on_walk_frame(runtime, adapter, detector, Mock())
        self.assertEqual(adapter.waits, [])
        detector.probe.side_effect = None
        detector.probe.return_value = tc.PickupHit("template", "拾取")
        with self.assertRaises(TaskStopped):
            tc.pickup_on_walk_frame(runtime, adapter, detector, Mock())
        self.assertEqual(adapter.released, [("key", ord("F"))])

    def test_stop_during_a_timed_hold_still_releases_the_key_and_keeps_the_stop_error(self) -> None:
        adapter = _StopDuringHoldAdapter(_FakeBindings(), stop_during_wait=True)
        with self.assertRaises(TaskStopped):
            tc._hold_binding_timed(adapter, "interact", 1.0)
        self.assertEqual(adapter.released, [("key", ord("F"))])

    def test_mouse_bound_actions_can_be_held_longer_than_a_click(self) -> None:
        # Players may rebind interact / backward to a mouse button; a 1.5 s hold is not a click.
        adapter = _StopDuringHoldAdapter(
            _FakeBindings(interact=Binding("mouse", 3)),
            stop_during_wait=False,
        )
        tc._hold_binding_timed(adapter, "interact", 1.5)
        self.assertEqual(adapter.held, [("mouse", 3)])
        self.assertEqual(adapter.waits, [1.5])
        self.assertEqual(adapter.released, [("mouse", 3)])

    def test_segment_cache_sees_a_change_inside_the_old_sampling_gaps_of_a_reused_buffer(self) -> None:
        buf = np.full((720, 1280, 3), (40, 160, 60), dtype=np.uint8)  # Plain grass.
        before = segment_tiles_and_canopy(buf, preset="fan_stone_tan")[1]
        # A capture buffer reused in place: a tan tile lands between the old 53 x 67 px sample points.
        tan = cv2.cvtColor(np.uint8([[[20, 160, 210]]]), cv2.COLOR_HSV2BGR)[0, 0]
        buf[425:477, 805:871] = tan
        after = segment_tiles_and_canopy(buf, preset="fan_stone_tan")[1]
        self.assertEqual(int(np.count_nonzero(before[425:477, 805:871])), 0)
        self.assertGreater(int(np.count_nonzero(after[425:477, 805:871])), 2000)

    def _grey_road_frame(self) -> np.ndarray:
        lawn = cv2.cvtColor(np.uint8([[[54, 158, 162]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame = np.full((720, 1280, 3), lawn, dtype=np.uint8)
        ox, _oy = PLAYER_TILE_CENTER_XY
        frame[100:720, ox - 50 : ox + 50] = (123, 120, 111)
        return frame


if __name__ == "__main__":
    unittest.main()
