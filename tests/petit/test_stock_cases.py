# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的测试，改动见 tests/petit/conftest.py。
"""How much of an ingredient 自动做菜 may use: the cases the agent and the client both have to get right."""

import json
from pathlib import Path

import pytest

from betterpp.petit.cooking.recipe_facts import Recipes
from betterpp.petit.cooking.stock.units import QUALITIES
from betterpp.petit.cooking.plans.l4.limits import Limits
from betterpp.petit.cooking.plans.l4.reserve import parse_reserve
from petit.cooking_stock_parts import stacks

CASES = json.loads((Path(__file__).parent / "fixtures" / "stock_cases.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def recipes():
    return Recipes.load()


@pytest.mark.parametrize("case", CASES, ids=[case["says"] for case in CASES])
def test_the_agent_uses_as_much(case, recipes):
    name, rank = case["material"], recipes.quality[case["material"]]
    ids = {known: material for material, known in recipes.materials.items()}
    # A row for a whole kind of ingredients stands under the kind's own name.
    asked = {ids[name]: case.get("reserve"), **{kind: case.get(kind) for kind in recipes.kinds}}
    keep, notes = parse_reserve({key: value for key, value in asked.items() if value is not None}, recipes)
    stock = Limits(keep, QUALITIES.index(case["quality"])).of(name).of(
        stacks(name, *((stars, rank, count) for stars, count in zip(recipes.levels(name), case["have"], strict=True))))
    assert notes == []
    assert {str(stars): count for stars, count in stock.levels().items() if count} == case["usable"]


def test_every_kind_of_ingredients_has_a_case(recipes):
    assert [kind for kind in recipes.kinds if not any(kind in case for case in CASES)] == []
