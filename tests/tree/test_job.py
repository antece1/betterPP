"""自动砍树的总入口：设置怎么变成路线参数、选哪条路线、为什么停的怎么说、停下以后键都松开。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from betterpp.config import TreeConfig
from betterpp.tree import blind, drop_pickup, job, line_walk, low_angle_walk, side_walk
from betterpp.tree import chopping as tc
from betterpp.tree.host import NavigationError, TaskStopped, report_tree_count
from betterpp.tree.job import CHOP, PICKUP, TreeJob, route_params
from tests.tree.test_host import FakeIO


def make(config: TreeConfig, mode: str = CHOP, stop=lambda: False) -> tuple[TreeJob, FakeIO, list[str]]:
    io, logs = FakeIO(), []
    tree = TreeJob(config, io, stop, logs.append, mode=mode)
    tree.runtime._sleep = tree.runtime._input._sleep = io.sleep
    tree.runtime._clock = tree.runtime._input._clock = lambda: io.now
    return tree, io, logs


@pytest.fixture
def routes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict]]:
    """每条路线都换成假的：记下用什么参数跑的，报一棵，正常走到头。"""
    calls: list[tuple[str, dict]] = []

    def fake(name: str):
        def run(_runtime, _adapter, _vision, **kwargs):
            calls.append((name, kwargs))
            report_tree_count(1)
            return tc.TreeChoppingResult(True, 3, 20, 0, "route_end")

        return run

    monkeypatch.setattr(line_walk, "run_line_route", fake("forward"))
    monkeypatch.setattr(side_walk, "run_side_route", fake("side"))
    monkeypatch.setattr(low_angle_walk, "run_low_angle_backward_route", fake("low_angle"))

    def pickup(_runtime, _adapter, _vision, _detector, params, *, back):
        calls.append(("pickup", {**params, "back": back}))
        return drop_pickup.PickupResult(True, "route_end", holds=4)

    monkeypatch.setattr(drop_pickup, "run_pickup", pickup)
    return calls


def test_defaults_match_upstream() -> None:
    config = TreeConfig()
    assert blind.BlindLayout.parse(route_params(TreeConfig(route="blind"))) == blind.BlindLayout()
    assert config.chop_hold_s == tc.DEFAULT_CHOP_HOLD_S
    assert config.pitch_u == low_angle_walk.DEFAULT_LOWANGLE_PITCH_U


@pytest.mark.parametrize(
    ("route", "walk"),
    [
        ("forward", "forward"),
        ("side_left", "side"),
        ("side_right", "side"),
        ("low_angle", "low_angle"),
        ("blind", None),
    ],
)
def test_pickup_understands_every_route(route: str, walk: str | None) -> None:
    assert drop_pickup.walk_of(route_params(TreeConfig(route=route))) == walk


@pytest.mark.parametrize("route", ["forward", "side_left", "side_right", "low_angle"])
def test_picks_the_route_and_passes_settings(routes, route: str) -> None:
    config = TreeConfig(route=route, chop_hold_s=5.0, max_trees=9, auto_eat=False, pickup_on_move=True, pitch_u=0.4)
    tree, _, _ = make(config)
    assert tree.run() and tree.trees == 3
    (name, kwargs), *rest = routes
    assert name == route.split("_")[0].replace("low", "low_angle") and not rest
    assert (kwargs["chop_hold_s"], kwargs["max_trees"], kwargs["auto_eat"]) == (5.0, 9, False)
    assert kwargs["pickup_hold_s"] == tc.DEFAULT_PICKUP_HOLD_S and kwargs["pickup_on_move"]
    if name == "side":
        assert kwargs["tree_side"] == route.removeprefix("side_")
    if name == "low_angle":
        assert kwargs["pitch_u"] == 0.4
    assert tree.stop_reason == "走到路线终点了" and tree.summary() == "砍了 3 棵"


def test_pickup_off_turns_off_both(routes) -> None:
    make(TreeConfig(auto_pickup=False, pickup_on_move=True))[0].run()
    assert routes[0][1]["pickup_hold_s"] is None and not routes[0][1]["pickup_on_move"]


def test_bad_sun_hours_fall_back(routes) -> None:
    tree, _, logs = make(TreeConfig(sunrise="18:00", sunset="06:00"))
    tree.run()
    assert (routes[0][1]["sunrise_h"], routes[0][1]["sunset_h"]) == (7.0, 16.0) and "日出日落" in logs[0]
    routes.clear()
    make(TreeConfig(sunrise="06:30", sunset="18:00"))[0].run()
    assert (routes[0][1]["sunrise_h"], routes[0][1]["sunset_h"]) == (6.5, 18.0)


def test_collect_after_walks_back(routes) -> None:
    tree, _, _ = make(TreeConfig(collect_after=True))
    assert tree.run()
    assert [name for name, _ in routes] == ["forward", "pickup"] and routes[1][1]["back"]
    assert tree.summary() == "砍了 3 棵，往回捡了 4 次" and tree.stop_reason == "走到路线终点了"


def test_no_walking_back_when_lost(routes, monkeypatch: pytest.MonkeyPatch) -> None:
    lost = tc.TreeChoppingResult(False, 2, 9, 0, "line_lost")
    monkeypatch.setattr(line_walk, "run_line_route", lambda *_a, **_k: lost)
    tree, _, _ = make(TreeConfig(collect_after=True))
    assert not tree.run() and not routes and tree.stop_reason == "看不到脚下的白线了"


def test_pickup_only(routes) -> None:
    tree, _, _ = make(TreeConfig(route="side_left"), PICKUP)
    assert tree.run() and not routes[0][1]["back"] and tree.summary() == "捡了 4 次"


@pytest.mark.parametrize(
    ("error", "reason"), [(TaskStopped("停"), ""), (NavigationError("左键按不下去"), "左键按不下去")]
)
def test_errors_release_keys(monkeypatch: pytest.MonkeyPatch, error: Exception, reason: str) -> None:
    def broken(_runtime, adapter, _vision, **_kwargs):
        adapter._down(adapter.bindings.get("forward"))
        raise error

    monkeypatch.setattr(line_walk, "run_line_route", broken)
    tree, io, _ = make(TreeConfig())
    assert not tree.run() and tree.stop_reason == reason and not io.down
    assert job.tree_counter.on_count is None


def test_blind_reports_end(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[blind.BlindLayout] = []
    monkeypatch.setattr(blind, "run_blind_tree_route", lambda _r, layout: bool(seen.append(layout)) or True)
    tree, _, logs = make(TreeConfig(route="blind", blind_rows=2, blind_side="left", collect_after=True))
    assert tree.run() and (seen[0].rows, seen[0].side) == (2, "left")
    assert "盲砍不认路" in logs[-1]


def test_every_stop_reason_has_words() -> None:
    """路线代码里写着的停止原因都有中文，不会把代号露给玩家。"""
    import re
    from pathlib import Path

    codes: set[str] = set()
    for name in ("line_walk", "side_walk", "low_angle_walk", "chopping", "drop_pickup"):
        text = (Path(job.__file__).parent / f"{name}.py").read_text(encoding="utf-8")
        codes |= set(re.findall(r"(?:Result|_Stop)\([^()\"]*\"([a-z_]+)\"", text))
    assert {"route_end", "nothing_ahead", "steps_without_tree"} <= codes
    assert codes - set(job.STOP_ZH) - set(drop_pickup.ENDS) - {"stopped"} == set()


@pytest.mark.parametrize("route", ["forward", "side_left", "low_angle", "blind"])
def test_real_route_gives_up_without_an_axe(route: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """真的路线代码对着一片灰的画面：换不上斧头就停，按着的键都松开。"""
    tree, io, logs = make(TreeConfig(route=route, blind_rows=1, blind_columns=1))
    io.frame = np.full((1080, 1920, 3), 90, np.uint8)
    for module in (tc, line_walk, side_walk, low_angle_walk, blind):
        if hasattr(module, "time"):
            clock = SimpleNamespace(monotonic=lambda: io.now, perf_counter=lambda: io.now, sleep=io.sleep)
            monkeypatch.setattr(module, "time", clock)
    assert not tree.run() and not io.down and not io.left
    assert any("斧" in line for line in logs)
