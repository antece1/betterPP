"""上游测试用的入口：上游按 route_style / line_walk 分派，BetterPP 里这件事在 job.py 做。"""

from __future__ import annotations

import unittest

from betterpp.tree import line_walk, side_walk
from betterpp.tree.chopping import TreeChoppingResult, _log_stopped_summary


def run_tree_chopping_loop(runtime, adapter, vision, *, route_style="tiles", **kwargs) -> TreeChoppingResult:
    if route_style != "line":
        raise unittest.SkipTest("OLDTILES")
    kwargs.pop("reconnect_guard", None)
    side = str(kwargs.pop("line_walk", None) or "forward") == "side"
    tree_side = kwargs.pop("tree_side", "left")
    if side:
        result = side_walk.run_side_route(runtime, adapter, vision, tree_side=tree_side, **kwargs)
    else:
        result = line_walk.run_line_route(runtime, adapter, vision, **kwargs)
    if runtime.stopped:
        _log_stopped_summary(runtime, result.trees_chopped)
        return TreeChoppingResult(False, result.trees_chopped, result.grid_steps, result.food_eaten, "stopped")
    return result
