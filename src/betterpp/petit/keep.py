# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# maapetit-account/src/cooking.rs 和 backpack/ingredients.rs，从 Rust 改写成 Python。
"""把「扫描菜谱」「扫描库存」读到的东西记下来，做菜时和界面上都用它。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from betterpp.petit.cooking.record import (
    MAX_RECIPES,
    CookingRecordError,
    _inventory,
    _store_lock,
    _write_record,
    read_record,
)
from betterpp.petit.shared.inventory import Inventory, Look, Number, clean_items, clean_unresolved
from betterpp.petit.shared.materials import STOVE, load_places

Counts = Sequence[int | None]


def keep_recipes(
    key: str,
    level: int | None,
    unlocked: Mapping[str, int | None],
    locked: Sequence[str],
    at: str,
    root: Path | None = None,
) -> bool:
    """记下料理等级、解锁了哪些菜和熟练度。熟练度没认出来的，留着以前记的。什么都没读到就不写，返回 False。"""
    if level is None and not unlocked and not locked:
        return False
    with _store_lock(root) as files:
        record = read_record(key, root)
        recipes = record.get("recipes")
        if not isinstance(recipes, dict):
            raise CookingRecordError("料理记录格式无效。")
        for name in locked:
            recipes[name] = {"state": "locked", "proficiency": None, "source": "scan", "updated_at": at}
        for name, proficiency in unlocked.items():
            old = recipes.get(name)
            if proficiency is None and isinstance(old, dict) and old.get("state") == "unlocked":
                proficiency = old.get("proficiency")
            recipes[name] = {"state": "unlocked", "proficiency": proficiency, "source": "scan", "updated_at": at}
        if len(recipes) > MAX_RECIPES:
            raise CookingRecordError("料理记录条目过多。")
        if level is not None:
            record["cooking_level"] = level
        record["updated_at"] = at
        _write_record(files, key, record)
    return True


def keep_inventory(
    key: str, whole: bool, items: Mapping[str, Sequence[int]], unresolved: Sequence[Mapping[str, Any]], at: str,
    root: Path | None = None,
) -> None:  # fmt: skip
    """记下灶台食材列表里看到的库存。whole：整个列表都看到了，没看到的就是没有。"""
    with _store_lock(root) as files:
        record = read_record(key, root)
        inventory = _inventory(record)
        look_at_stove(inventory, whole, items, unresolved, at)
        record["inventory"], record["updated_at"] = inventory.section(), at
        _write_record(files, key, record, inventory=True)


def look_at_stove(
    inventory: Inventory,
    whole: bool,
    items: Mapping[str, Sequence[int]],
    unresolved: Sequence[Mapping[str, Any]],
    at: str,
) -> None:
    counts = clean_items(items)
    stacks = clean_unresolved(unresolved)
    named = [stack for stack in stacks if "material" in stack]
    for material in {*inventory.numbers, *counts, *(stack["material"] for stack in named)}:
        numbers = _after_look(inventory.numbers.pop(material, []), counts.get(material), whole, at)
        if any(number is not None for number in numbers):
            inventory.numbers[material] = numbers
    # 灶台列出所有食材，以前没认出来的格子都看过一遍了，只留这次的
    inventory.stacks = []
    inventory._drop_uncounted()
    inventory.stacks = named + [stack for stack in stacks if "material" not in stack]
    inventory.looks = [look for look in inventory.looks if look.place != STOVE] + [Look(STOVE, at, whole)]
    places = load_places()
    last = {id(inventory._last_look(category)) for category in places[STOVE]}
    inventory.looks = [look for look in inventory.looks if id(look) in last]
    inventory.source, inventory.updated_at = "scan", at


def _after_look(before: list[Number | None], counts: Counts | None, whole: bool, at: str) -> list[Number | None]:
    size = len(counts) if counts is not None else len(before)
    if len(before) != size:
        before = [None] * size
    after: list[Number | None] = []
    for index, old in enumerate(before):
        count = counts[index] if counts is not None else None
        if count:
            after.append(Number(count, at))
        elif old is not None and not whole and old.count:
            after.append(Number(old.count, old.at, old.typed, True, old.given))
        else:
            after.append(Number(0, at) if count is not None else None)
    return after
