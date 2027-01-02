# SPDX-License-Identifier: AGPL-3.0-only
# 快速评分的规则照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# client/src/catalog/flowerLayout/flowerEmpiricalEval.ts；怎么搜是 BetterPP 自己的，比上游的排布器简单。
"""自动排布：给一块地和手头的花，找开出目标花色最多的摆法。

一次同时改很多份摆法（numpy 一起评分），每步随机对调两个位置，变差的也有机会留下，慢慢收紧（模拟退火）。
最后挑分数最高的几份，用 garden.estimate 仔细算一遍，留最好的。同样的输入每次结果一样。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from betterpp.petit.hybrid.flowers import Flower, Recipe
from betterpp.petit.hybrid.garden import (
    AROUND,
    M3,
    NEW_COLOR_SHARE,
    SEED,
    STRAIGHT,
    Garden,
    Yield,
    estimate,
    recipe_of,
)

MAX_SIDE = 15  # 自动摆花一边最多几格
CHAINS = 48
STEPS = 2500
FINALISTS = 4
CROWDING = 0.12  # 上游拟合出来的：两株周围都挤的时候，互相选中的机会再低一点
PLANT_COST = 2e-4  # 分数一样时少用几株
WALL = -1


@dataclass(frozen=True)
class Layout:
    garden: Garden
    result: Yield


class _Scorer:
    """一批摆法一起评分。格子里 0 是空的，-1 是障碍，1 起是第几种亲本。"""

    def __init__(self, parents: Sequence[Flower], targets: set[Flower], open_grass: bool, rate: float) -> None:
        size = len(parents) + 1
        self.target, self.other = np.zeros((size, size)), np.zeros((size, size))
        for i, a in enumerate(parents, start=1):
            for j, b in enumerate(parents, start=1):
                recipe = recipe_of(a, b)
                if recipe is not None:
                    (self.target if recipe.flower in targets else self.other)[i, j] = 1.0
        self.edge = 0 if open_grass else WALL
        self.rate = rate

    def __call__(self, grids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(平均开出几朵目标花色的估计, 会串色的配对数)。"""
        chains, rows, cols = grids.shape
        padded = np.full((chains, rows + 4, cols + 4), self.edge, grids.dtype)
        padded[:, 2:-2, 2:-2] = grids

        def shifted(array: np.ndarray, dr: int, dc: int) -> np.ndarray:
            """每个格子（连外面一圈）往这个方向看到的值。"""
            return array[:, 1 + dr : rows + 3 + dr, 1 + dc : cols + 3 + dc]

        here = shifted(padded, 0, 0)
        plant = here > 0
        around = np.stack([shifted(padded, dr, dc) for dr, dc in AROUND])
        mates = around > 0
        degree = np.where(plant, mates.sum(axis=0), 0)
        straight = (around[: len(STRAIGHT)] == 0).sum(axis=0)
        diagonal = (around[len(STRAIGHT) :] == 0).sum(axis=0)
        slots = np.where(plant, np.where(straight > 0, straight, diagonal), 0)
        active = slots > 0
        wide = np.zeros_like(padded, dtype=np.int64)
        wide[:, 1:-1, 1:-1] = degree
        open_wide = np.zeros(padded.shape, dtype=bool)
        open_wide[:, 1:-1, 1:-1] = active
        codes, others = np.maximum(here, 0), np.maximum(around, 0)
        wanted = np.zeros(here.shape)
        spawned = np.zeros(here.shape)
        crossed = np.zeros(chains)
        for k, (dr, dc) in enumerate(AROUND):
            theirs = shifted(wide, dr, dc)
            # 对方也能主动：先轮到它的话，这株可能已经被锁定；对方堵死了就不会抢
            both = degree + 1 + CROWDING * np.minimum(degree - 1, theirs - 1)
            weight = np.where(
                active & mates[k], 1 / np.maximum(np.where(shifted(open_wide, dr, dc), both, degree), 1), 0
            )
            hit, miss = self.target[codes, others[k]], self.other[codes, others[k]]
            wanted += weight * hit
            spawned += weight * (hit + miss)
            crossed += (miss * (active & mates[k])).sum(axis=(1, 2))
        # 几株花往同一个空格出苗，只有一株能成
        share = np.where(active, spawned * self.rate / np.maximum(slots, 1), 0)
        load = np.zeros(padded.shape)
        for k, (dr, dc) in enumerate(AROUND):
            uses = np.where((around[k] == 0) & ((k < len(STRAIGHT)) == (straight > 0)), share, 0)
            load[:, 1 + dr : rows + 3 + dr, 1 + dc : cols + 3 + dc] += uses
        room = np.where(load > 1e-9, -np.expm1(-load) / np.maximum(load, 1e-9), 1.0)
        reach = np.zeros(here.shape)
        for k, (dr, dc) in enumerate(AROUND):
            uses = (around[k] == 0) & ((k < len(STRAIGHT)) == (straight > 0))
            reach += np.where(uses, shifted(room, dr, dc), 0)
        reach = np.where(active, reach / np.maximum(slots, 1), 0)
        return (wanted * reach).sum(axis=(1, 2)) * self.rate * NEW_COLOR_SHARE, crossed


def solve(
    recipes: Sequence[Recipe],
    rows: int,
    cols: int,
    stock: Mapping[Flower, int] | None,
    rate: float,
    *,
    obstacles: Sequence[bool] = (),
    open_grass: bool = True,
    avoid_byproducts: bool = False,
    model: str = M3,
    should_stop: Callable[[], bool] = lambda: False,
    steps: int = STEPS,
    seed: int = SEED,
) -> Layout | None:
    """按手头的花排一块地。stock=None：不管有几株。配不成一对返回 None；should_stop 为真就用已经找到的最好的。"""
    if not recipes or not (1 <= rows <= MAX_SIDE and 1 <= cols <= MAX_SIDE) or len({r.family for r in recipes}) != 1:
        return None
    parents = list(dict.fromkeys(flower for recipe in recipes for flower in recipe.parents))
    targets = {recipe.flower for recipe in recipes}
    blocked = np.array(obstacles or [False] * (rows * cols), dtype=bool)
    if blocked.size != rows * cols:
        return None
    free = np.flatnonzero(~blocked)
    have = [free.size if stock is None else min(free.size, max(0, stock.get(parent, 0))) for parent in parents]
    counts = dict(zip(parents, have, strict=True))
    if not any(min(counts[a], counts[b]) >= (2 if a == b else 1) for a, b in (r.parents for r in recipes)):
        return None
    rng = np.random.default_rng(seed)
    score = _Scorer(parents, targets, open_grass, rate)
    penalty = 10.0 if avoid_byproducts else 1e-3

    # 每份摆法 = 地里的格子 + 没用上的花；对调两个位置，每种花用的株数就不会超
    bench = np.concatenate([np.full(n, i, np.int16) for i, n in enumerate(have, start=1)] + [np.zeros(1, np.int16)])
    size = free.size + bench.size
    states = np.zeros((CHAINS, size), np.int16)
    states[:, free.size :] = bench
    for chain in range(CHAINS):
        _plant_start(states[chain], free, rows, cols, len(parents), chain, rng)

    def evaluate(batch: np.ndarray) -> np.ndarray:
        grids = np.full((len(batch), rows * cols), WALL, np.int16)
        grids[:, free] = batch[:, : free.size]
        found, crossed = score(grids.reshape(len(batch), rows, cols))
        return found - penalty * crossed - PLANT_COST * (batch[:, : free.size] > 0).sum(axis=1)

    values = evaluate(states)
    best, best_values = states.copy(), values.copy()
    lines = np.arange(CHAINS)
    scale = max(0.004, rate * NEW_COLOR_SHARE)
    for step in range(steps):
        if should_stop():
            break
        heat = scale * 0.25 * (0.01 ** (step / steps))
        one, other = rng.integers(free.size, size=CHAINS), rng.integers(size, size=CHAINS)
        tried = states.copy()
        tried[lines, one], tried[lines, other] = states[lines, other], states[lines, one]
        new = evaluate(tried)
        keep = np.log(np.maximum(rng.random(CHAINS), 1e-300)) * heat < new - values
        states[keep], values[keep] = tried[keep], new[keep]
        better = values > best_values + 1e-9
        best[better], best_values[better] = states[better], values[better]

    gardens: dict[bytes, Garden] = {}
    for chain in np.argsort(-best_values, kind="stable"):
        field = best[chain, : free.size]
        cells: list[Flower | None] = [None] * (rows * cols)
        for place, code in zip(free, field, strict=True):
            cells[place] = parents[code - 1] if code > 0 else None
        gardens.setdefault(
            field.tobytes(), Garden(rows, cols, tuple(cells), tuple(bool(b) for b in blocked), open_grass)
        )
        if len(gardens) >= FINALISTS:
            break
    layouts = [Layout(garden, estimate(garden, targets, rate, model=model)) for garden in gardens.values()]
    found = [layout for layout in layouts if layout.result.target > 0]
    if not found:
        return None
    return max(
        found,
        key=lambda x: (x.result.target - (x.result.byproduct if avoid_byproducts else 0), -len(x.garden.plants())),
    )


def _plant_start(
    state: np.ndarray, free: np.ndarray, rows: int, cols: int, colors: int, chain: int, rng: np.random.Generator
) -> None:
    """一份开头的摆法：空地、一对一对隔开、一行花一行空、稀疏地随便撒。"""
    kind = chain % 4
    if kind == 0:
        return
    row, col = np.divmod(free, cols)
    shift_r, shift_c = int(rng.integers(rows)), int(rng.integers(cols))
    if kind == 1:
        chosen = ((row + shift_r) % 2 == 0) & ((col + shift_c) % 3 < 2)
        color = (col + shift_c) % 3 + row // 2
    elif kind == 2:
        chosen = (row + shift_r) % 3 < 2
        color = row + col
    else:
        chosen = rng.random(free.size) < rng.uniform(0.15, 0.6)
        color = rng.integers(colors, size=free.size)
    for place in np.flatnonzero(chosen):
        unused = np.flatnonzero(state[free.size :] == color[place] % colors + 1)
        if unused.size:
            at = free.size + unused[0]
            state[place], state[at] = state[at], 0
