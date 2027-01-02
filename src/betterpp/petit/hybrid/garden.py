# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# client/src/catalog/flowerGarden.ts 和 flowerYield.ts，从 TypeScript 改写成 Python。
"""一块花田：谁和谁能配、往哪儿出苗，第二天大概能开出几朵。

判定规则是社区实测出来的（kazari-qwp/petit-planet-flower-breeding，171 块田、890 株子代），不是游戏公布的：
所有花按随机顺序轮流，每株最多主动一次，在周围 8 格里随便挑一株还没锁定的同花系的花。配方不对或者没成功，只锁定自己
（M3，默认）或者两株都锁定（M1）；成功了就锁定两株，在主动的那株旁边出苗。出苗先用上下左右的空格，四面都堵了才用斜角。
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from betterpp.petit.hybrid.flowers import RECIPES, Flower, Recipe, quality

STRAIGHT = ((-1, 0), (0, -1), (0, 1), (1, 0))
DIAGONAL = ((-1, -1), (-1, 1), (1, -1), (1, 1))
AROUND = STRAIGHT + DIAGONAL
M3, M1 = "m3", "m1"
BASE_RATE = {M3: 0.28, M1: 0.417}  # 没人浇水时，一次尝试出苗的机会
NEW_COLOR_SHARE = 0.280876  # 出的苗里有多少是新花色，其余是两个亲本之一的复制
GUEST_WATER = (0, 10, 25, 35, 45)  # 好友来浇水 0~4 次，机会多百分之几
NPC_WATER = (0, 15, 25, 35, 50)  # 友邻来浇水
DAILY_CAPS = (10, 10, 8, 6)  # 每天每种品质（白、蓝、紫、金）最多出几株，社区实测
SAMPLES = 2048
SEED = 20261227


@dataclass(frozen=True)
class Garden:
    """rows x cols 的一块地，从左上角一行行排。open_grass：四周是空草地，苗可以出到外面去。"""

    rows: int
    cols: int
    cells: tuple[Flower | None, ...]
    obstacles: tuple[bool, ...] = ()
    open_grass: bool = True

    def blocked_cell(self, index: int) -> bool:
        return bool(self.obstacles) and self.obstacles[index]

    def plants(self) -> list[int]:
        return [i for i, cell in enumerate(self.cells) if cell is not None and not self.blocked_cell(i)]

    def needs(self) -> Counter[str]:
        """每种花（游戏里的名字）要几株。"""
        return Counter(cell.name for i in self.plants() if (cell := self.cells[i]) is not None)

    def empty(self, row: int, col: int) -> bool:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            return self.open_grass
        index = row * self.cols + col
        return self.cells[index] is None and not self.blocked_cell(index)

    def spawn_slots(self, index: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """一株花旁边的空格：上下左右的、斜角的。"""
        row, col = divmod(index, self.cols)
        straight, diagonal = (
            [(row + dr, col + dc) for dr, dc in directions if self.empty(row + dr, col + dc)]
            for directions in (STRAIGHT, DIAGONAL)
        )
        return straight, diagonal

    def neighbours(self, index: int) -> list[int]:
        """周围 8 格里同一花系的花。"""
        row, col = divmod(index, self.cols)
        plant, found = self.cells[index], []
        for dr, dc in AROUND:
            r, c = row + dr, col + dc
            if plant is None or not (0 <= r < self.rows and 0 <= c < self.cols):
                continue
            other = self.cells[r * self.cols + c]
            if other is not None and other.family == plant.family and not self.blocked_cell(r * self.cols + c):
                found.append(r * self.cols + c)
        return found

    def placement(self) -> dict[str, object]:
        """摆花任务要的格式。"""
        names = [None if cell is None or self.blocked_cell(i) else cell.name for i, cell in enumerate(self.cells)]
        obstacles = list(self.obstacles) or [False] * len(self.cells)
        return {"rows": self.rows, "cols": self.cols, "cells": names, "obstacles": obstacles}


@dataclass
class CellCheck:
    checks: int = 0  # 周围有几株配得上
    target: int = 0
    byproduct: int = 0
    useless: int = 0  # 同花系但没配方的：会白白占掉这株的一次机会
    openings: int = 0
    diagonal: bool = False  # 上下左右全堵了，用斜角出苗
    blocked: bool = False  # 8 格全堵了


@dataclass
class Check:
    """整块花田看一遍：能配几对、有没有串色、几株堵死了。"""

    cells: list[CellCheck] = field(default_factory=list)
    slots: set[tuple[int, int]] = field(default_factory=set)
    outcomes: Counter[Flower] = field(default_factory=Counter)

    @property
    def target(self) -> int:
        return sum(cell.target for cell in self.cells)

    @property
    def byproduct(self) -> int:
        return sum(cell.byproduct for cell in self.cells)

    @property
    def blocked(self) -> int:
        return sum(cell.blocked for cell in self.cells)


def recipe_of(a: Flower, b: Flower, trial: Recipe | None = None) -> Recipe | None:
    """这两株能配出什么。trial：这一对改按这条没证实的配方算。"""
    if a.family != b.family:
        return None
    if trial is not None and trial.family == a.family and trial.pairs(a.color, b.color):
        return trial
    return next((r for r in RECIPES if r.family == a.family and r.pairs(a.color, b.color)), None)


def check_garden(garden: Garden, targets: Collection[Flower], trial: Recipe | None = None) -> Check:
    found = Check([CellCheck() for _ in garden.cells])
    for index in garden.plants():
        cell, plant = found.cells[index], garden.cells[index]
        straight, diagonal = garden.spawn_slots(index)
        slots = straight or diagonal
        cell.openings, cell.diagonal, cell.blocked = len(slots), bool(diagonal and not straight), not slots
        if plant is None or not slots:
            continue
        for other in garden.neighbours(index):
            mate = garden.cells[other]
            recipe = None if mate is None else recipe_of(plant, mate, trial)
            if recipe is None:
                cell.useless += 1
                continue
            cell.checks += 1
            found.outcomes[recipe.flower] += 1
            if recipe.flower in targets:
                cell.target += 1
            else:
                cell.byproduct += 1
        if cell.checks:
            found.slots.update(slots)
    return found


def spawn_rate(model: str = M3, guest: int = 0, npc: int = 0, base: float | None = None) -> float:
    """一次尝试出苗的机会，算上浇水加成。"""
    start = min(0.95, max(0.005, BASE_RATE[model] if base is None else base))
    bonus = GUEST_WATER[min(4, max(0, guest))] + NPC_WATER[min(4, max(0, npc))]
    return min(0.95, start * (1 + bonus / 100))


@dataclass(frozen=True)
class Yield:
    target: float  # 平均开出几朵想要的花色
    byproduct: float
    clone: float  # 亲本的复制
    at_least_one: float
    most: int
    by_flower: dict[Flower, float]
    pmf: tuple[float, ...]  # 正好 0、1、2…… 朵的机会
    exact: bool  # 算出来的；否则是抽样估的


def estimate(
    garden: Garden,
    targets: Collection[Flower],
    rate: float,
    *,
    model: str = M3,
    share: float = NEW_COLOR_SHARE,
    trial: Recipe | None = None,
    samples: int = SAMPLES,
    seed: int = SEED,
    caps: Sequence[int] | None = None,
) -> Yield:
    """第二天能开出多少。互不相干的一对对花直接算，挤在一起的按规则一株株模拟很多遍取平均。

    caps：每种品质当天还能出几株（新花色和复制一起算），超出的不算；给了就一定用模拟。
    """
    plants = garden.plants()
    number = {index: n for n, index in enumerate(plants)}
    slot_ids: dict[tuple[int, int], int] = {}
    slots: list[tuple[list[int], list[int]]] = []
    edges: list[list[tuple[int, Flower | None, bool]]] = []
    for index in plants:
        straight, diagonal = garden.spawn_slots(index)
        slots.append(tuple([slot_ids.setdefault(s, len(slot_ids)) for s in part] for part in (straight, diagonal)))  # type: ignore[arg-type]
        row: list[tuple[int, Flower | None, bool]] = []
        for other in garden.neighbours(index):
            one, mate = garden.cells[index], garden.cells[other]
            recipe = recipe_of(one, mate, trial) if one is not None and mate is not None else None
            made = None if recipe is None else recipe.flower
            row.append((number[other], made, made in targets))
        edges.append(row)
    isolated = None if caps is not None else _isolated_pairs(slots, edges)
    if isolated is not None:
        return _exact(isolated, rate * share, rate * (1 - share))
    return _simulate(garden, plants, slots, edges, len(slot_ids), rate, share, model, samples, seed, caps)


def _isolated_pairs(
    slots: list[tuple[list[int], list[int]]], edges: list[list[tuple[int, Flower | None, bool]]]
) -> list[tuple[Flower, bool]] | None:
    """全是一对一对、出苗的空格也不抢：每对开出什么。不是这样返回 None。"""
    if any(len(row) > 1 for row in edges):
        return None
    used: set[int] = set()
    pairs: list[tuple[Flower, bool]] = []
    for one, row in enumerate(edges):
        if not row or row[0][0] < one or row[0][1] is None:
            continue
        mine = {slot for plant in (one, row[0][0]) for slot in (slots[plant][0] or slots[plant][1])}
        if not mine:
            continue
        if mine & used:
            return None
        used |= mine
        pairs.append((row[0][1], row[0][2]))
    return pairs


def _exact(pairs: list[tuple[Flower, bool]], new: float, clone: float) -> Yield:
    pmf = [1.0]
    by_flower: dict[Flower, float] = {}
    for made, wanted in pairs:
        if wanted:
            by_flower[made] = by_flower.get(made, 0.0) + new
            pmf = [
                (pmf[k] if k < len(pmf) else 0) * (1 - new) + (pmf[k - 1] if k else 0) * new
                for k in range(len(pmf) + 1)
            ]
    wanted_pairs = sum(wanted for _, wanted in pairs)
    return Yield(
        wanted_pairs * new, (len(pairs) - wanted_pairs) * new, len(pairs) * clone, 1 - pmf[0], len(pmf) - 1,
        by_flower, tuple(pmf), True,
    )  # fmt: skip


def _simulate(
    garden: Garden, plants: list[int], slots: list[tuple[list[int], list[int]]],
    edges: list[list[tuple[int, Flower | None, bool]]], slot_count: int, rate: float, share: float, model: str,
    samples: int, seed: int, caps: Sequence[int] | None,
) -> Yield:  # fmt: skip
    rng = random.Random(seed)
    grades = [quality(cell) for index in plants if (cell := garden.cells[index]) is not None]
    order = list(range(len(plants)))
    hits = Counter[int]()
    by_flower = Counter[Flower]()
    byproduct = clone = 0
    for _ in range(samples):
        rng.shuffle(order)
        locked, taken, wanted = [False] * len(plants), [False] * slot_count, 0
        left = list(caps) if caps is not None else None
        for one in order:
            if locked[one]:
                continue
            free = [s for s in slots[one][0] if not taken[s]] or [s for s in slots[one][1] if not taken[s]]
            mates = [edge for edge in edges[one] if not locked[edge[0]]]
            if not free or not mates:
                continue
            mate, made, is_target = mates[int(rng.random() * len(mates))]
            locked[one] = True
            if made is None or rng.random() >= rate:
                locked[mate] = locked[mate] or model == M1
                continue
            locked[mate] = True
            new = rng.random() < share
            grade = quality(made) if new else grades[one if rng.random() < 0.5 else mate]
            if left is not None:
                if left[grade] <= 0:
                    continue
                left[grade] -= 1
            taken[free[int(rng.random() * len(free))]] = True
            if not new:
                clone += 1
            elif is_target:
                wanted += 1
                by_flower[made] += 1
            else:
                byproduct += 1
        hits[wanted] += 1
    most = max(hits, default=0)
    pmf = tuple(hits[k] / samples for k in range(most + 1)) or (1.0,)
    total = sum(k * p for k, p in enumerate(pmf))
    return Yield(
        total, byproduct / samples, clone / samples, 1 - pmf[0], most,
        {flower: n / samples for flower, n in by_flower.items()}, pmf, False,
    )  # fmt: skip
