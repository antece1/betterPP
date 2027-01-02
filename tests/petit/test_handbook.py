"""菜谱速查：价钱、排序、搜索。期望的数字来自上游的测试。"""

from __future__ import annotations

from betterpp.petit.cooking import handbook
from betterpp.petit.cooking.catalog import load_catalog

RECIPES = load_catalog().recipes


def test_what_a_dish_costs_and_sells_for() -> None:
    value = handbook.recipe_value("和煦花果茶")
    assert (value.cost, value.sale) == (4, 5)
    assert handbook.recipe_value("暖暖阳汤面").cost == 24 and handbook.recipe_value("番茄烤薯饼").cost == 48
    assert [handbook.perfect_sale(n) for n in (1, 2, 3, 4, 5)] == [1, 2, 4, 5, 6]


def test_sorting_puts_dishes_nobody_can_price_last() -> None:
    everything = list(RECIPES.values())
    assert handbook.sort_recipes(everything, "default") == everything
    stamina = [r.stamina for r in handbook.sort_recipes(everything, "stamina")]
    assert stamina == sorted(stamina, reverse=True)
    profit = [handbook.recipe_value(r.name) for r in handbook.sort_recipes(everything, "profit")]
    known = [v.sale - v.cost for v in profit if v]
    assert len(known) > 140 and known == sorted(known, reverse=True) and None not in profit[: len(known)]


def test_search_by_name_category_and_ingredient() -> None:
    assert [r.name for r in handbook.search("时鱼汤")] == ["时鱼汤"]
    assert {r.category for r in handbook.search("宴客")} == {"banquet"}
    assert handbook.search("鲑鱼") and len(handbook.search(" ")) == len(RECIPES)


def test_every_dish_can_be_described() -> None:
    for recipe in RECIPES.values():
        assert recipe.name in handbook.describe(recipe) and recipe.category in handbook.CATEGORIES


def test_state_says_what_the_scan_found() -> None:
    record = {"recipes": {"甲": {"state": "locked"}, "乙": {"state": "unlocked", "proficiency": 4},
                          "丙": {"state": "unlocked", "proficiency": None}}}  # fmt: skip
    assert [handbook.state_text(record, name) for name in "甲乙丙丁"] == ["未解锁", "完美", "已解锁", ""]
