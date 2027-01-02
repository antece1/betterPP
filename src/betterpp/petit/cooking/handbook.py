# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# client/src/catalog/recipeValue.ts 和 cookingSale.ts，从 TypeScript 改写成 Python。
"""菜谱速查：每道菜要什么食材、恢复多少力气、最少花多少、做好卖掉赚不赚。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any

from betterpp.petit.cooking.catalog import Recipe, Slot, load_catalog
from betterpp.petit.shared.materials import Material

APPLIANCES = {"pot": "煮锅", "oven": "烤箱", "juicer": "榨汁机", "any": "都行"}
CATEGORIES = {
    "simple": "简单",
    "signature": "招牌",
    "banquet": "宴客",
    "secret": "秘制",
    "free": "自由烹饪",
    "mysterious": "神秘料理",
    "miracle": "奇迹盛宴",
}
PROFICIENCY_NAMES = ("待掌握", "入门", "掌握", "熟练", "完美")
SORTS = {
    "default": "游戏里的顺序",
    "stamina": "力气多的在前",
    "efficiency": "每碎钱力气多的在前",
    "profit": "卖掉赚得多的在前",
}


@dataclass(frozen=True)
class Value:
    cost: int  # 每格都用最便宜的食材（1 星）一共值多少碎钱
    sale: int  # 完美熟练度时卖多少
    cheapest: tuple[tuple[str, ...], ...]  # 每格最便宜的是哪些食材


def perfect_sale(total: int) -> int:
    """完美熟练度：食材回收价合计加两成，再四舍五入。"""
    return (total * 12 + 5) // 10


def cooking_cost(material: Material) -> int:
    """肉、蛋、奶只能买，按买价算；别的按回收价算。"""
    return material.buy_price if material.buy_price is not None else material.sell_prices[0]


def slot_materials(slot: Slot) -> list[Material]:
    """这一格能放的食材，不算「瘦小」的作物（价钱减半，平时不会专门拿来做菜）。"""
    materials = load_catalog().materials
    found = [materials[number] for number in slot.candidates or ()]
    return [m for m in found if not (m.category == "crop" and m.quality == 0)]


@cache
def recipe_value(name: str) -> Value | None:
    """没有固定食材的菜（神秘料理、奇迹盛宴）是 None。"""
    cost = resale = 0
    cheapest: list[tuple[str, ...]] = []
    for slot in load_catalog().recipes[name].slots:
        materials = slot_materials(slot)
        if not materials:
            return None
        price = min(cooking_cost(m) for m in materials)
        best = [m for m in materials if cooking_cost(m) == price]
        cost += price
        resale += max(m.sell_prices[0] for m in best)
        cheapest.append(tuple(m.name for m in best))
    return Value(cost, perfect_sale(resale), tuple(cheapest)) if cheapest else None


def _efficiency(recipe: Recipe) -> float | None:
    value = recipe_value(recipe.name)
    return recipe.stamina / value.cost if value else None


def _profit(recipe: Recipe) -> float | None:
    value = recipe_value(recipe.name)
    return value.sale - value.cost if value else None


_SORT_VALUES: dict[str, Callable[[Recipe], float | None]] = {
    "stamina": lambda recipe: recipe.stamina,
    "efficiency": _efficiency,
    "profit": _profit,
}


def sort_recipes(recipes: Iterable[Recipe], by: str) -> list[Recipe]:
    """从高到低，算不出的放最后；一样时力气多的在前，再一样时食材少的在前。"""
    recipes = list(recipes)
    if by not in _SORT_VALUES:
        return recipes
    value = _SORT_VALUES[by]

    def key(recipe: Recipe) -> tuple[float, int, int]:
        amount = value(recipe)
        return (float("inf") if amount is None else -amount, -recipe.stamina, len(recipe.slots))

    return sorted(recipes, key=key)


def search(text: str) -> list[Recipe]:
    """菜名、分类、能放的食材里有这几个字的菜。空的 = 全部。"""
    recipes = list(load_catalog().recipes.values())
    text = text.strip()
    if not text:
        return recipes
    named = [r for r in recipes if text in r.name or text == CATEGORIES.get(r.category)]
    return named or [r for r in recipes if any(text in name for slot in r.slots for name in slot.names or ())]


def state_text(record: Mapping[str, Any], name: str) -> str:
    """扫描记下的状态：未解锁 / 待掌握 / …… / 完美；没扫过是空的。"""
    entry = (record.get("recipes") or {}).get(name)
    if not isinstance(entry, dict):
        return ""
    if entry.get("state") != "unlocked":
        return "未解锁"
    level = entry.get("proficiency")
    return PROFICIENCY_NAMES[level] if isinstance(level, int) and 0 <= level < 5 else "已解锁"


def describe(recipe: Recipe) -> str:
    """一道菜的详细说明，几行字。"""
    lines = [
        f"{recipe.name}：{CATEGORIES.get(recipe.category, recipe.category)}，{APPLIANCES.get(recipe.appliance, recipe.appliance)}，"
        f"恢复 {recipe.stamina} 力气"
    ]
    if recipe.unlock is not None:
        lines.append(f"怎么解锁：{recipe.unlock.text}")
    value = recipe_value(recipe.name)
    for index, slot in enumerate(recipe.slots):
        names = list(slot.names or ())
        shown = "、".join(names[:12]) + (f" 等 {len(names)} 种" if len(names) > 12 else "") if names else "资料里没有"
        cheap = f"（最便宜：{'、'.join(value.cheapest[index][:4])}）" if value and len(names) > 1 else ""
        lines.append(f"第 {index + 1} 格 {slot.label}：{shown}{cheap}")
    if value:
        lines.append(f"最便宜的食材一共 {value.cost} 碎钱，完美熟练度卖 {value.sale}，差 {value.sale - value.cost:+d}")
    return "\n".join(lines)
