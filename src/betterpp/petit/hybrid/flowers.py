# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# client/src/catalog/flowerHybrid.ts，从 TypeScript 改写成 Python。
"""花：有哪些花系、花色和配方，一种花色怎么一代代杂交出来，手头这些花下一步能配出什么。"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from functools import cache

from betterpp.petit.hybrid import data

QUALITY_NAMES = ("白", "蓝", "紫", "金")
# 配方都查得到的花系按配方算代数；矮牵牛的亲本有一部分也是杂交出来的，直接写明
_PETUNIA = {"white": 0, "red": 0, "purple": 0, "light_purple": 1, "morning_glory": 1, "light_blue": 2}


@dataclass(frozen=True)
class Flower:
    family: str
    color: str

    @property
    def key(self) -> str:
        return f"{self.family}:{self.color}"

    @property
    def name(self) -> str:
        """游戏里的名字（奶黄冰凌花）。"""
        family = family_name(self.family)
        return (
            family
            if (self.family, self.color) == ("violet", "purple")
            else color_name(self.family, self.color) + family
        )


@dataclass(frozen=True)
class Recipe:
    family: str
    a: str
    b: str
    result: str
    trial: bool = False  # 还没证实

    @property
    def selfing(self) -> bool:
        return self.a == self.b

    @property
    def parents(self) -> tuple[Flower, Flower]:
        return Flower(self.family, self.a), Flower(self.family, self.b)

    @property
    def flower(self) -> Flower:
        return Flower(self.family, self.result)

    def pairs(self, one: str, other: str) -> bool:
        return (one, other) in ((self.a, self.b), (self.b, self.a))

    @property
    def text(self) -> str:
        a, b = self.parents
        return f"{a.name} + {b.name} → {self.flower.name}" + ("（未证实）" if self.trial else "")


RECIPES = tuple(Recipe(*row) for row in data.RECIPES)
TRIALS = tuple(Recipe(*row, trial=True) for row in data.TRIALS)
FAMILY_IDS = tuple(family for family, _, _ in data.FAMILIES)


@dataclass(frozen=True)
class Node:
    """育种路线上的一种花：parents 是怎么配出它的，商店或野外就有的花没有。"""

    flower: Flower
    recipe: Recipe | None = None
    parents: tuple[Node, ...] = ()

    @property
    def base(self) -> bool:
        return self.recipe is None


def family_name(family: str) -> str:
    return next(name for key, name, _ in data.FAMILIES if key == family)


def color_name(family: str, color: str) -> str:
    return data.FAMILY_COLOR_NAMES.get(family, {}).get(color) or data.COLOR_NAMES[color]


def family_recipes(family: str) -> list[Recipe]:
    return [recipe for recipe in RECIPES if recipe.family == family]


@cache
def generations(family: str) -> dict[str, int]:
    """这个花系的每种花色和它的代数（0 = 商店、野外就有的基础色），从小到大。"""
    if family == "petunia":
        return dict(_PETUNIA)
    recipes = family_recipes(family)
    results = {recipe.result for recipe in recipes}
    colors = list(dict.fromkeys(color for recipe in recipes for color in (recipe.a, recipe.b, recipe.result)))
    found = {color: 0 for color in colors if color not in results}
    for _ in recipes:
        for recipe in recipes:
            if recipe.a in found and recipe.b in found:
                made = max(found[recipe.a], found[recipe.b]) + 1
                found[recipe.result] = min(found.get(recipe.result, made), made)
    return dict(sorted(((color, found[color]) for color in colors), key=lambda item: item[1]))


def quality(flower: Flower) -> int:
    """品质：0 白、1 蓝、2 紫、3 金，和图鉴一致。"""
    return min(3, generations(flower.family)[flower.color])


def all_flowers() -> list[Flower]:
    return [Flower(family, color) for family in FAMILY_IDS for color in generations(family)]


@cache
def flower_names() -> dict[str, Flower]:
    """游戏里的名字 → 花。"""
    return {flower.name: flower for flower in all_flowers()}


def breeding_tree(flower: Flower) -> Node:
    """从基础色到这种花，一代代怎么配。"""
    recipe = next((r for r in family_recipes(flower.family) if r.result == flower.color), None)
    return Node(flower) if recipe is None else Node(flower, recipe, tuple(breeding_tree(p) for p in recipe.parents))


def breeding_steps(flower: Flower, owned: Collection[str] = ()) -> list[Recipe]:
    """要配几次、先配哪个。owned（Flower.key）里已经有的花不用再配。"""
    steps: list[Recipe] = []

    def visit(node: Node) -> None:
        if node.recipe is None or node.recipe in steps or (node.flower.key in owned and node.flower != flower):
            return
        for parent in node.parents:
            visit(parent)
        steps.append(node.recipe)

    visit(breeding_tree(flower))
    return steps


def tree_text(flower: Flower) -> str:
    """育种路线写成缩进的几行。"""
    lines: list[str] = []

    def write(node: Node, depth: int) -> None:
        kind = "基础色" if node.base else f"第 {generations(node.flower.family)[node.flower.color]} 代"
        lines.append("　" * depth + ("└ " if depth else "") + f"{node.flower.name}（{kind}）")
        for parent in node.parents:
            write(parent, depth + 1)

    write(breeding_tree(flower), 0)
    return "\n".join(lines)


def next_recipes(owned: Collection[str], counts: dict[str, int] | None = None) -> list[Recipe]:
    """有了这些花（Flower.key），一步就能配出来、手头还没有的。给了 counts 就要求株数也够：自交要同色两株。"""
    found: dict[str, Recipe] = {}
    for recipe in (*RECIPES, *TRIALS):
        a, b = recipe.parents
        if recipe.flower.key in found or recipe.flower.key in owned or a.key not in owned or b.key not in owned:
            continue
        if counts is not None and min(counts.get(a.key, 0), counts.get(b.key, 0)) < (2 if recipe.selfing else 1):
            continue
        found[recipe.flower.key] = recipe
    return list(found.values())


def byproducts(recipes: Iterable[Recipe]) -> list[Flower]:
    """这几条配方的亲本种在一起，会串出哪些不想要的花色。"""
    recipes = list(recipes)
    targets = {recipe.result for recipe in recipes}
    parents = list(dict.fromkeys(color for recipe in recipes for color in (recipe.a, recipe.b)))
    pairs = [(a, b) for i, a in enumerate(parents) for b in parents[i:]]
    found = [
        r.flower
        for a, b in pairs
        for r in family_recipes(recipes[0].family)
        if r.pairs(a, b) and r.result not in targets
    ]
    return list(dict.fromkeys(found))
