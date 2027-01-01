# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）的 tests/test_tree_chopping_blind.py
# （原作者 architect9331 及贡献者，AGPL-3.0-only）。
from unittest.mock import Mock, patch

import pytest

from betterpp.tree import chopping as tc
from betterpp.tree.blind import BlindLayout, Step, run_blind_tree_route
from betterpp.tree.host import tree_counter


@pytest.mark.parametrize("side,sign", [("right", 1), ("left", -1)])
def test_diagram_and_mirror(side, sign):
    x = y = 0
    trees = []
    facing = None
    for kind, direction, ms in BlindLayout(side=side, across=5).route():
        if kind == "turn":
            assert ms == 20
            facing = direction
        elif kind == "walk":
            assert ms > 0 and ms % 240 == 0 and direction == facing
            cells = ms // 240
            x += cells * ((direction == "right") - (direction == "left"))
            y += cells * ((direction == "forward") - (direction == "backward"))
            if direction in ("right", "left"):
                assert y in (0, 9)
        else:
            assert ms == 20
            facing = None
            trees.append((x + (1 if direction == "east" else -1), y))
    assert trees == [(a * sign, b) for a in (1, 3, 6, 8) for b in ((1, 3, 5, 7) if a in (1, 6) else (7, 5, 3, 1))]
    assert (x, y) == (9 * sign, 1)


def test_single_tree_and_validation():
    layout = BlindLayout.parse({"rows": "1", "columns": 1, "turn_ms": 25})
    assert list(layout.route()) == [Step("turn", "forward", 25), Step("walk", "forward", 240), Step("chop", "east", 25)]
    for params in [{"side": "north"}, {"spacing": -1}, {"spacing": 20}, {"rows": -1}, {"pickup_ms": 199}]:
        with pytest.raises(ValueError):
            BlindLayout.parse(params)
    assert BlindLayout.parse({"pickup_on_move": True}).pickup_on_move
    assert not BlindLayout.parse({"pickup_on_move": True, "auto_pickup": False}).pickup_on_move
    with pytest.raises(ValueError):
        BlindLayout.parse({"pickup_on_move": "false"})


def test_blind_travel_pickup_keeps_every_timed_walk_and_turn():
    layout = BlindLayout(rows=1, columns=2, pickup_on_move=True, pickup_ms=1250, side_ms=300)
    rt = Mock(stopped=False)
    detector = Mock(ready=True)
    detector.probe.side_effect = [None, None, tc.PickupHit("template", "拾取"), None]
    with (
        patch.object(tc, "ensure_axe_equipped", return_value=True),
        patch.object(tc, "_ensure_walk_mode"),
        patch.object(tc, "PickupDetector", return_value=detector),
        patch.object(tc, "_hold_binding_timed") as pulse,
        patch.object(tc, "_has_vitality_exhausted_toast", return_value=False),
        patch.object(tc, "_execute_chop_and_pickup", return_value=("ok", 0, "east")) as chop,
    ):
        assert run_blind_tree_route(rt, layout)
    steps = list(layout.route())
    assert [c.args for c in rt.hold_key.call_args_list] == [
        (s.direction, s.ms / 1000) for s in steps if s.kind == "walk"
    ]
    turns = [(s.direction, s.ms / 1000) for s in steps if s.kind == "turn"]
    turns.insert(3, ("interact", tc.HOLD_SECONDS))
    assert [c.args[1:] for c in pulse.call_args_list] == turns
    assert [c.kwargs["forced_tree_dir"] for c in chop.call_args_list] == ["east", "west"]
    assert detector.probe.call_count == 4


@pytest.mark.parametrize("auto_pickup", [True, False])
def test_blind_chop_and_stop(auto_pickup):
    rt = Mock(stopped=False)
    with (
        patch.object(tc, "ensure_axe_equipped", return_value=True),
        patch.object(tc, "_ensure_walk_mode"),
        patch.object(tc, "_hold_binding_timed") as pulse,
        patch.object(tc, "_has_vitality_exhausted_toast", return_value=False),
        patch.object(
            tc, "_execute_chop_and_pickup", side_effect=[("ok", 0, "east"), ("no_stamina", 0, "west")]
        ) as chop,
    ):
        counts: list[int] = []
        with patch.object(tree_counter, "on_count", counts.append):
            assert run_blind_tree_route(rt, BlindLayout(rows=1, columns=3, chop_hold_s=3.2, auto_pickup=auto_pickup))
        assert counts == [1]
        assert [c.kwargs["forced_tree_dir"] for c in chop.call_args_list] == ["east", "west"]
        assert chop.call_args.kwargs["face_seconds"] == 0.02
        assert chop.call_args.kwargs["face_wait_s"] == 0.5
        assert chop.call_args.kwargs["pickup_hold_s"] == (1.0 if auto_pickup else None)
        assert chop.call_args.kwargs["chop_hold_s"] == 3.2
        assert pulse.call_args.args[1:] == ("backward", 0.02)
        assert rt.hold_key.call_args.args == ("backward", 0.48)
        rt._foreground_input.return_value.release.assert_called_once()


@pytest.mark.parametrize("gap", [0, 1, 2, 3, 19])
def test_spacing_counts_empty_tiles_only(gap):
    layout = BlindLayout.parse({"rows": 2, "columns": 1, "spacing": str(gap)})
    route = list(layout.route())
    first, last = [i for i, step in enumerate(route) if step.kind == "chop"]
    assert sum(step.kind == "walk" for step in route[:first]) == 1
    assert [step for step in route[first + 1 : last] if step.kind == "walk"] == [
        Step("walk", "forward", 240 * (gap + 1))
    ]


@pytest.mark.parametrize("side", ["left", "right"])
def test_crossings_turn_then_hold_once(side):
    layout = BlindLayout(
        rows=1, columns=3, side=side, across=5, bridge=4, turn_ms=20, side_ms=280, up_ms=270, down_ms=290
    )
    steps = list(layout.route())
    chops = [i for i, step in enumerate(steps) if step.kind == "chop"]
    assert len(chops) == 3
    for i, (lane, cell, crossing, next_lane, next_cell) in enumerate(
        [
            ("forward", 540, 1120, "backward", 580),
            ("backward", 290, 840, "forward", 270),
        ]
    ):
        assert steps[chops[i] + 1 : chops[i + 1]] == [
            Step("turn", lane, 20),
            Step("walk", lane, cell),
            Step("turn", side, 20),
            Step("walk", side, crossing),
            Step("turn", next_lane, 20),
            Step("walk", next_lane, next_cell),
        ]
    assert chops[-1] == len(steps) - 1


def test_stop_between_turn_and_walk():
    rt = Mock(stopped=False)
    with (
        patch.object(tc, "ensure_axe_equipped", return_value=True),
        patch.object(tc, "_ensure_walk_mode"),
        patch.object(tc, "_hold_binding_timed", side_effect=lambda *_: setattr(rt, "stopped", True)),
    ):
        assert not run_blind_tree_route(rt, BlindLayout())
    rt.hold_key.assert_not_called()
    rt._foreground_input.return_value.release.assert_called_once()


def test_top_clearance_uses_directional_speed_and_ignores_legacy_settings():
    layout = BlindLayout.parse(
        {"up_ms": 240, "down_ms": 230, "side_ms": 240, "across": 5, "top_entry_extra_ms": 200, "third_up_extra_ms": 20}
    )
    steps = list(layout.route())

    def walks(direction):
        return [s.ms for s in steps if s.kind == "walk" and s.direction == direction]

    assert walks("right") == [960, 240, 960]
    assert walks("forward") == [240, 480, 480, 480, 480] * 2
    assert walks("backward") == [460, 460, 460, 460, 230, 460, 460, 460, 460]
    assert steps[-1].kind == "chop"


def test_retired_entry_options_cannot_change_the_route():
    expected = list(BlindLayout().route())
    for mode in ("hold", "top_taps", "both_taps"):
        saved = {"entry_mode": mode, "entry_tap_ms": 50, "entry_gap_ms": 45}
        assert list(BlindLayout.parse(saved).route()) == expected


def test_blind_wait_limits():
    for bad in [{"face_wait_ms": -1}, {"pickup_wait_ms": 5001}]:
        with pytest.raises(ValueError):
            BlindLayout.parse(bad)


def test_blind_waits_after_facing_before_swing():
    rt = Mock(stopped=False)
    vision = Mock(axe_action_ready=False)
    layout = BlindLayout.parse({})
    events = []
    rt.sleep.side_effect = lambda seconds: events.append(("wait", seconds))

    def swing(*args, **kwargs):
        events.append(("swing", kwargs["reface_wait_s"]))
        return "stopped", 0

    with (
        patch.object(tc, "_ensure_stamina", return_value=(True, 0, None)),
        patch.object(tc, "_hold_binding_timed", side_effect=lambda _, key, secs: events.append((key, secs))),
        patch.object(tc, "_hold_chop", side_effect=swing),
    ):
        tc._execute_chop_and_pickup(
            rt,
            Mock(),
            vision,
            Mock(),
            None,
            None,
            ref_frame=Mock(),
            grid=None,
            forced_tree_dir="east",
            face_seconds=layout.turn_ms / 1000,
            face_wait_s=layout.face_wait_ms / 1000,
            chop_hits=3,
            chop_interval_s=1.7,
            pickup_hold_s=1.0,
            auto_eat=True,
            chop_hold_s=3.5,
        )
    assert events == [("right", 0.02), ("wait", 0.5), ("swing", 0.5)]


@pytest.mark.parametrize("dy", [-118, 0, 142])
def test_measure_translation_excludes_player(dy):
    import numpy as np

    from betterpp.tree.blind import _background_shift

    frame = np.random.default_rng(42).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    moved = np.roll(frame, dy, axis=0)
    moved[:, 550:730] = 0
    assert f"Δy={dy:+.1f}px" in _background_shift(frame, moved)
    assert "px" not in _background_shift(np.zeros_like(frame), moved)


@pytest.mark.parametrize("exhausted", [True, False])
def test_disabled_pickup_skips_wait_and_both_holds_but_checks_vitality(exhausted):
    runtime = Mock(stopped=False)
    detector = Mock(ready=True)
    frames = []
    with (
        patch.object(tc, "_hold_binding_timed") as hold,
        patch.object(tc, "_has_vitality_exhausted_toast", return_value=exhausted),
    ):
        result = tc._pickup_after_chop(
            runtime, Mock(), detector, None, 2, "east", wait_s=5, on_pickup_frame=frames.append
        )
    assert result == ("vitality_exhausted" if exhausted else "ok", 2, "east")
    hold.assert_not_called()
    detector.detect.assert_not_called()
    runtime.sleep.assert_not_called()
    assert frames == ([] if exhausted else [runtime.capture.return_value])


def test_pickup_probe_uses_last_existing_capture():
    runtime = Mock(stopped=False)
    runtime.capture.side_effect = ["prompt", "first", "second"]
    frames = []
    with patch.object(tc, "_hold_binding_timed"), patch.object(tc, "_has_vitality_exhausted_toast", return_value=False):
        result = tc._pickup_after_chop(runtime, Mock(), Mock(ready=True), 1.0, 0, "east", on_pickup_frame=frames.append)
    assert result[0] == "ok"
    assert frames == ["second"]
    assert runtime.capture.call_count == 3


@pytest.mark.parametrize("wait_ms", [0, 350, 500, 2000])
@pytest.mark.parametrize("auto_pickup", [True, False])
def test_every_lane_turn_waits_before_walking(wait_ms, auto_pickup):
    rt = Mock(stopped=False)
    events = []
    rt.sleep.side_effect = lambda seconds: events.append(("wait", seconds))
    rt.hold_key.side_effect = lambda key, duration: events.append(("walk", key, duration)) or True
    layout = BlindLayout.parse({"rows": 2, "columns": 3, "turn_wait_ms": str(wait_ms), "auto_pickup": auto_pickup})
    with (
        patch.object(tc, "ensure_axe_equipped", return_value=True),
        patch.object(tc, "_ensure_walk_mode"),
        patch.object(tc, "_hold_binding_timed", side_effect=lambda _, k, s: events.append(("turn", k, s))),
        patch.object(tc, "_has_vitality_exhausted_toast", return_value=False),
        patch.object(tc, "_execute_chop_and_pickup", return_value=("ok", 0, "east")) as chop,
    ):
        assert run_blind_tree_route(rt, layout)
    assert chop.call_count == 6
    assert chop.call_args.kwargs["face_wait_s"] == 0.5
    assert chop.call_args.kwargs["pickup_hold_s"] == (1.0 if auto_pickup else None)
    turns = [i for i, event in enumerate(events) if event[0] == "turn"]
    assert len(turns) == 10
    for i in turns:
        assert events[i][2] == 0.02
        assert events[i + 1] == ("wait", wait_ms / 1000)
        assert events[i + 2][:2] == ("walk", events[i][1])


def test_turn_wait_default_and_bounds():
    assert BlindLayout.parse({}).turn_wait_ms == 500
    for value in (-1, 2001, "0.5"):
        with pytest.raises(ValueError):
            BlindLayout.parse({"turn_wait_ms": value})


@pytest.mark.parametrize("span", [2, 5, 21])
@pytest.mark.parametrize("side", ["left", "right"])
def test_top_span_counts_both_endpoints(span, side):
    layout = BlindLayout.parse({"across": str(span), "side": side, "side_ms": 240, "rows": 1, "columns": 4})
    assert [s.ms for s in layout.route() if s.kind == "walk" and s.direction == side] == [
        (span - 1) * 240,
        240,
        (span - 1) * 240,
    ]


def test_top_span_validation_and_default():
    assert BlindLayout.parse({}).across == 5
    for bad in (0, 1, 22, "3.5"):
        with pytest.raises(ValueError):
            BlindLayout.parse({"across": bad})


@pytest.mark.parametrize("span", [2, 3, 5, 21])
@pytest.mark.parametrize("side", ["left", "right"])
def test_bottom_span_counts_both_endpoints(span, side):
    layout = BlindLayout.parse({"bridge": str(span), "side": side, "side_ms": 240, "rows": 1, "columns": 4})
    assert [s.ms for s in layout.route() if s.kind == "walk" and s.direction == side] == [
        960,
        (span - 1) * 240,
        960,
    ]


def test_bottom_span_validation_and_default():
    assert BlindLayout.parse({}).bridge == 2
    for bad in (0, 1, 22, "2.5"):
        with pytest.raises(ValueError):
            BlindLayout.parse({"bridge": bad})


def test_blind_logs_stopped_summary_on_navigation_error():
    rt = Mock(stopped=False)

    def stop_on_hold(*_):
        rt.stopped = True
        raise tc.NavigationError("stopped")

    rt.hold_key.side_effect = stop_on_hold
    with (
        patch.object(tc, "ensure_axe_equipped", return_value=True),
        patch.object(tc, "_ensure_walk_mode"),
        patch.object(tc, "_hold_binding_timed"),
        patch.object(tc, "_log_stopped_summary") as summary,
        pytest.raises(tc.NavigationError),
    ):
        run_blind_tree_route(rt, BlindLayout(rows=1, columns=1))
    summary.assert_called_once_with(rt, 0)
    rt._foreground_input.return_value.release.assert_called_once()


def test_face_wait_applies_to_reface_without_face_seconds():
    rt = Mock(stopped=False)
    vision = Mock(axe_action_ready=False)
    with (
        patch.object(tc, "_ensure_stamina", return_value=(True, 0, None)),
        patch.object(tc, "_hold_binding_timed"),
        patch.object(tc, "_hold_chop", return_value=("stopped", 0)) as hold,
    ):
        tc._execute_chop_and_pickup(
            rt,
            Mock(),
            vision,
            Mock(),
            None,
            None,
            ref_frame=Mock(),
            grid=None,
            forced_tree_dir="east",
            face_wait_s=0.33,
            chop_hits=3,
            chop_interval_s=1.7,
            pickup_hold_s=1.0,
            auto_eat=True,
            chop_hold_s=3.5,
        )
    assert hold.call_args.kwargs["reface_wait_s"] == 0.33


def test_windowed_profile_recognizes_borderless_16x9_scaled_and_dim_axe_icon():
    import cv2
    import numpy as np

    from betterpp.tree.host import TOOL_TAB_ROI
    from betterpp.tree.vision import TreeChoppingVision

    vision = TreeChoppingVision()
    assert vision.axe_action_ready and vision.wheel_axe_ready and vision.tool_tab_ready

    axe_tpl = vision._load_gray_path(vision._image_root / "axe_action_icon.png")
    rod_tpl = vision._load_gray_path(vision._fishing_image_root / "rod_action_icon.png")
    wheel_tpl = vision._load_gray_path(vision._image_root / "wheel_axe_icon.png")
    tab_tpl = vision._load_bgr_path(vision._fishing_image_root / "tool_tab.png")
    assert axe_tpl is not None and rod_tpl is not None and wheel_tpl is not None and tab_tpl is not None

    def _stamp_tab(frame: np.ndarray) -> None:
        tx, ty, _, _ = TOOL_TAB_ROI
        th, tw = tab_tpl.shape[:2]
        frame[ty + 18 : ty + 18 + th, tx + 22 : tx + 22 + tw] = tab_tpl

    # 16:9 borderless (e.g. 2560x1440) keeps DisplayProfile.WINDOWED while shrinking and shifting the HUD icon.
    for scale in (0.95, 0.90, 0.85):
        scaled = cv2.resize(axe_tpl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sh, sw = scaled.shape[:2]

        bright = np.zeros((720, 1280, 3), dtype=np.uint8)
        bright[649 : 649 + sh, 1158 : 1158 + sw][scaled > 127] = (248, 248, 248)
        assert vision.is_axe_equipped(bright), f"bright axe scale={scale} not recognized"

        dim = np.zeros((720, 1280, 3), dtype=np.uint8)
        _stamp_tab(dim)
        dim[649 : 649 + sh, 1158 : 1158 + sw][scaled > 127] = (180, 180, 180)
        assert vision.is_axe_equipped(dim), f"dim axe scale={scale} not recognized"

    # Multi-scale axe templates must still reject fishing-rod icons across all scales.
    for scale in (1.0, 0.95, 0.90, 0.85):
        scaled_rod = (
            rod_tpl if scale == 1.0 else cv2.resize(rod_tpl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        )
        rh, rw = scaled_rod.shape[:2]
        rod_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        _stamp_tab(rod_frame)
        rod_frame[649 : 649 + rh, 1158 : 1158 + rw][scaled_rod > 127] = (248, 248, 248)
        assert not vision.is_axe_equipped(rod_frame), f"fishing rod scale={scale} falsely matched as axe"

    # Scaled wheel icons (borderless/fullscreen or highlighted hover zoom) must also match.
    for scale, center in ((0.90, (784, 444)), (1.05, (790, 446))):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        scaled_wheel = cv2.resize(wheel_tpl, None, fx=scale, fy=scale, interpolation=interp)
        wh, ww = scaled_wheel.shape[:2]
        wheel_frame = np.full((720, 1280, 3), (60, 80, 90), dtype=np.uint8)
        cx, cy = center
        cv2.circle(wheel_frame, (cx, cy), 38, (220, 232, 240), -1)
        x0, y0 = cx - ww // 2, cy - wh // 2
        wheel_frame[y0 : y0 + wh, x0 : x0 + ww][scaled_wheel > 127] = (30, 40, 50)
        hit = vision.find_wheel_axe_slot(wheel_frame)
        assert hit is not None
        assert abs(hit[0] - cx) <= 3 and abs(hit[1] - cy) <= 3


def test_ensure_axe_equipped_rechecks_fresh_frames_before_opening_wheel():
    from betterpp.tree.vision import ensure_axe_equipped

    stale_frame = object()
    miss_frame = object()
    ok_frame = object()
    rt = Mock(stopped=False, capture=Mock(side_effect=[miss_frame, ok_frame]))
    adapter = Mock(held=set())
    vision = Mock(
        axe_action_ready=True,
        tool_tab_ready=True,
        is_tool_visible=Mock(return_value=True),
        is_axe_equipped=Mock(side_effect=lambda frame, runtime=None: frame is ok_frame),
    )

    assert ensure_axe_equipped(rt, adapter, vision, frame=stale_frame) is True  # type: ignore[arg-type]
    assert rt.capture.call_count == 2
    assert rt.sleep.call_count == 2
    adapter.controller.post_key_down.assert_not_called()
    rt.click.assert_not_called()
    rt.log.assert_not_called()


def test_ensure_axe_equipped_still_switches_when_axe_truly_missing():
    from betterpp.tree.vision import VK_TAB, ensure_axe_equipped

    missing = object()
    wheel_open = object()
    wheel_sel = object()
    equipped = object()

    rt = Mock(
        stopped=False,
        capture_vertical_scale=1.0,
        capture=Mock(side_effect=[missing, missing, wheel_open, wheel_sel, equipped]),
        find_text=Mock(return_value=None),
    )
    adapter = Mock(held=set(), foreground=Mock(return_value=True))
    adapter.controller.post_key_down.return_value.wait.return_value.succeeded = True
    vision = Mock(
        axe_action_ready=True,
        tool_tab_ready=True,
        is_tool_visible=Mock(return_value=True),
        is_axe_equipped=Mock(side_effect=lambda frame, runtime=None: frame is equipped),
        find_wheel_axe_slot=Mock(side_effect=lambda frame: (790, 446) if frame is wheel_open else None),
        is_wheel_slot_highlighted=Mock(side_effect=lambda frame, _xy: frame is wheel_sel),
    )

    with patch("betterpp.tree.host.relative_camera"):
        assert ensure_axe_equipped(rt, adapter, vision, frame=missing, confirm_rechecks=2, confirm_delay_s=0.0) is True  # type: ignore[arg-type]

    adapter.controller.post_key_down.assert_called_once_with(VK_TAB)
    adapter.release_key.assert_called_once_with(VK_TAB)
    rt.log.assert_called_once_with("检测到当前未手持斧头，已自动通过工具轮盘切换为斧头。")


def test_execute_chop_rechecks_after_facing_tree_before_switching_axe():
    pre_frame = object()
    post_turn_frame = object()
    rt = Mock(stopped=False, capture=Mock(return_value=post_turn_frame))
    vision = Mock(
        axe_action_ready=True,
        is_axe_equipped=Mock(side_effect=lambda frame, runtime=None: frame is post_turn_frame),
    )
    events: list[tuple] = []
    rt.sleep.side_effect = lambda seconds: events.append(("wait", seconds))

    with (
        patch.object(tc, "_ensure_stamina", return_value=(True, 0, pre_frame)),
        patch.object(tc, "ensure_axe_equipped") as equip,
        patch.object(tc, "_hold_binding_timed", side_effect=lambda _, key, secs: events.append(("turn", key, secs))),
        patch.object(tc, "_hold_chop", side_effect=lambda *a, **kw: (events.append(("swing",)), ("stopped", 0))[1]),
    ):
        outcome, _, _ = tc._execute_chop_and_pickup(
            rt,
            Mock(),
            vision,
            Mock(),
            None,
            None,
            ref_frame=pre_frame,
            grid=None,
            forced_tree_dir="east",  # type: ignore[arg-type]
            face_seconds=0.02,
            face_wait_s=0.5,
            chop_hits=3,
            chop_interval_s=1.7,
            pickup_hold_s=1.0,
            auto_eat=True,
            chop_hold_s=1.65,
        )

    assert outcome == "stopped"
    equip.assert_not_called()
    assert events == [("turn", "right", 0.02), ("wait", 0.5), ("swing",)]


def test_execute_chop_defers_genuine_axe_switch_until_after_facing_tree():
    pre_frame = object()
    post_turn_frame = object()
    rt = Mock(stopped=False, capture=Mock(return_value=post_turn_frame))
    vision = Mock(axe_action_ready=True, is_axe_equipped=Mock(return_value=False))
    events: list[tuple] = []
    rt.sleep.side_effect = lambda seconds: events.append(("wait", seconds))

    def fake_equip(*_args, **kwargs):
        events.append(("equip", kwargs.get("frame")))
        return True

    with (
        patch.object(tc, "_ensure_stamina", return_value=(True, 0, pre_frame)),
        patch.object(tc, "ensure_axe_equipped", side_effect=fake_equip) as equip,
        patch.object(tc, "_hold_binding_timed", side_effect=lambda _, key, secs: events.append(("turn", key, secs))),
        patch.object(tc, "_hold_chop", side_effect=lambda *a, **kw: (events.append(("swing",)), ("stopped", 0))[1]),
    ):
        outcome, _, _ = tc._execute_chop_and_pickup(
            rt,
            Mock(),
            vision,
            Mock(),
            None,
            None,
            ref_frame=pre_frame,
            grid=None,
            forced_tree_dir="east",  # type: ignore[arg-type]
            face_seconds=0.02,
            face_wait_s=0.5,
            chop_hits=3,
            chop_interval_s=1.7,
            pickup_hold_s=1.0,
            auto_eat=True,
            chop_hold_s=1.65,
        )

    assert outcome == "stopped"
    equip.assert_called_once()
    assert events == [("turn", "right", 0.02), ("wait", 0.5), ("equip", post_turn_frame), ("swing",)]


def test_execute_chop_rechecks_axe_after_eating_food():
    pre_frame = object()
    after_eat_frame = object()
    post_turn_frame = object()
    rt = Mock(stopped=False, capture=Mock(return_value=post_turn_frame))
    vision = Mock(
        axe_action_ready=True,
        is_axe_equipped=Mock(side_effect=lambda frame, runtime=None: frame is pre_frame),
    )

    with (
        patch.object(tc, "_ensure_stamina", return_value=(True, 1, after_eat_frame)),
        patch.object(tc, "ensure_axe_equipped", return_value=False) as equip,
        patch.object(tc, "_hold_binding_timed"),
    ):
        outcome, eaten, tree_dir = tc._execute_chop_and_pickup(
            rt,
            Mock(),
            vision,
            Mock(),
            None,
            None,
            ref_frame=pre_frame,
            grid=None,
            forced_tree_dir="west",  # type: ignore[arg-type]
            face_seconds=0.02,
            face_wait_s=0.5,
            chop_hits=3,
            chop_interval_s=1.7,
            pickup_hold_s=1.0,
            auto_eat=True,
            chop_hold_s=1.65,
        )

    assert (outcome, eaten, tree_dir) == ("axe_lost", 1, "west")
    equip.assert_called_once()
    assert equip.call_args.kwargs["frame"] is post_turn_frame
