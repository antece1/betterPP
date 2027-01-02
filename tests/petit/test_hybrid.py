"""杂交：配方和育种路线、花田判定、产量估算、自动排布。期望的数字来自上游的测试。"""

from __future__ import annotations

import pytest

from betterpp.petit.flower_vision import vision_for
from betterpp.petit.hybrid import data, flowers, layout
from betterpp.petit.hybrid.flowers import RECIPES, TRIALS, Flower
from betterpp.petit.hybrid.garden import (
    M1,
    M3,
    NEW_COLOR_SHARE,
    Garden,
    check_garden,
    estimate,
    spawn_rate,
)

MAUVE = Flower("moon_rose", "mauve")
DARK = next(r.flower for r in RECIPES if r.family == "moon_rose" and r.a == r.b == "mauve")


def garden(picture: str, *, open_grass: bool = False, **plants: Flower) -> Garden:
    """「.P./PPP/.P.」→ 花田：点是空的，字母是 plants 里的花。"""
    rows = picture.split("/")
    cells = tuple(plants.get(c) for row in rows for c in row)
    return Garden(len(rows), len(rows[0]), cells, open_grass=open_grass)


# ------------------------------------------------ 花和配方


def test_every_flower_has_a_name_a_colour_and_a_place_in_its_family() -> None:
    everything = flowers.all_flowers()
    assert len(everything) == 93 and len(flowers.flower_names()) == 93
    assert all(f.color in data.SWATCHES and 0 <= flowers.quality(f) <= 3 for f in everything)
    for recipe in RECIPES:
        tiers = flowers.generations(recipe.family)
        assert tiers[recipe.result] == max(tiers[recipe.a], tiers[recipe.b]) + 1, recipe.text


def test_names_are_the_ones_the_game_shows() -> None:
    """摆花、扫描按名字认花，认图那边有的花，配方这边都要有同一个名字。"""
    assert set(vision_for(1, 1).names) == set(flowers.flower_names())
    assert Flower("winter_adonis", "cream").name == "奶黄冰凌花" and Flower("violet", "purple").name == "紫罗兰"


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda r: r.flower.key)
def test_a_breeding_route_starts_with_base_colours_and_only_uses_what_was_bred(recipe: flowers.Recipe) -> None:
    have = {f.key for f in flowers.all_flowers() if flowers.generations(f.family)[f.color] == 0}
    for step in flowers.breeding_steps(recipe.flower):
        assert all(parent.key in have for parent in step.parents), step.text
        have.add(step.flower.key)
    assert recipe.flower.key in have
    assert recipe.flower.name in flowers.tree_text(recipe.flower).splitlines()[0]


def test_what_the_flowers_at_hand_can_make_next() -> None:
    pink, blue = RECIPES[[r.result for r in RECIPES].index("mauve")].parents
    assert MAUVE in {r.flower for r in flowers.next_recipes({pink.key, blue.key})}
    assert MAUVE not in {r.flower for r in flowers.next_recipes({pink.key, blue.key, MAUVE.key})}
    assert DARK not in {r.flower for r in flowers.next_recipes({MAUVE.key}, {MAUVE.key: 1})}  # 自交要两株
    assert DARK in {r.flower for r in flowers.next_recipes({MAUVE.key}, {MAUVE.key: 2})}
    assert flowers.breeding_steps(DARK, {MAUVE.key}) == [r for r in RECIPES if r.flower == DARK]


# ------------------------------------------------ 判定


@pytest.mark.parametrize(
    ("picture", "openings", "diagonal", "total", "slots"),
    [(".P./PPP/.P.", 4, True, 16, 4), ("P.P/.P./P.P", 4, False, 8, 4), ("PPP/PPP/PP.", 1, True, 15, 1)],
)
def test_where_the_centre_can_send_seedlings(
    picture: str, openings: int, diagonal: bool, total: int, slots: int
) -> None:
    check = check_garden(garden(picture, P=MAUVE), {DARK})
    centre = check.cells[4]
    assert (centre.openings, centre.diagonal, check.target, len(check.slots)) == (openings, diagonal, total, slots)


def test_a_full_bed_is_blocked_unless_there_is_grass_around() -> None:
    full = garden("PPP/PPP/PPP", P=MAUVE)
    assert check_garden(full, {DARK}).blocked == 9
    assert estimate(full, {DARK}, 0.28).target == 0
    assert check_garden(garden("PPP/PPP/PPP", open_grass=True, P=MAUVE), {DARK}).blocked == 1


def test_straight_openings_come_before_diagonal_ones() -> None:
    check = check_garden(garden("..P/PPP/PP.", P=MAUVE), {DARK})
    assert (check.cells[4].openings, check.cells[4].diagonal, check.cells[4].target) == (1, False, 5)


# ------------------------------------------------ 产量


def test_water_adds_to_the_rate() -> None:
    assert spawn_rate(M3, guest=4) == pytest.approx(0.406)
    assert spawn_rate(M1, guest=4) == pytest.approx(0.60465)
    assert spawn_rate(base=0.1, guest=4, npc=4) == pytest.approx(0.195)
    assert spawn_rate(base=5) == 0.95


@pytest.mark.parametrize("model", [M3, M1])
def test_a_pair_alone_is_computed_exactly(model: str) -> None:
    guess = estimate(garden("..../.PP./....", P=MAUVE), {DARK}, 0.3, model=model)
    assert guess.exact and guess.target == pytest.approx(0.3 * NEW_COLOR_SHARE)
    assert guess.clone == pytest.approx(0.3 * (1 - NEW_COLOR_SHARE)) and guess.most == 1


def test_sampling_agrees_with_the_exact_answer() -> None:
    bed = garden("....../.PP.../....../....../.PP.../......", P=MAUVE)
    exact = estimate(bed, {DARK}, 0.9)
    sampled = estimate(bed, {DARK}, 0.9, caps=(99, 99, 99, 99), samples=8000)
    assert exact.exact and not sampled.exact
    assert sampled.target == pytest.approx(exact.target, abs=0.03)
    assert sum(exact.pmf) == pytest.approx(1) and sampled.by_flower[DARK] == pytest.approx(sampled.target)


def test_a_ring_has_one_slot_so_at_most_one_seedling() -> None:
    guess = estimate(garden("PPP/P.P/PPP", P=MAUVE), {DARK}, 0.95)
    assert guess.most == 1 and check_garden(garden("PPP/P.P/PPP", P=MAUVE), {DARK}).target == 24


def test_daily_caps_cut_the_yield() -> None:
    bed = garden("..../.PP./....", P=MAUVE)
    assert estimate(bed, {DARK}, 0.95, caps=(0, 0, 0, 0)).target == 0


@pytest.mark.parametrize("trial", TRIALS, ids=lambda r: r.flower.key + r.a + r.b)
def test_unproven_recipes_count_only_when_asked(trial: flowers.Recipe) -> None:
    a, b = trial.parents
    bed = garden("..../.AB./....", A=a, B=b)
    assert check_garden(bed, {trial.flower}).target == 0
    assert estimate(bed, {trial.flower}, 0.25, trial=trial).target == pytest.approx(0.25 * NEW_COLOR_SHARE)


def test_cells_for_placing_keep_their_place() -> None:
    cream = Flower("winter_adonis", "cream")
    bed = Garden(2, 2, (None, cream, cream, None), (False, True, False, False))
    assert bed.placement()["cells"] == [None, None, "奶黄冰凌花", None]


# ------------------------------------------------ 排布

QUICK = 600  # 测试里少搜几步，够稳定地找到下面这些


def solve(recipe: flowers.Recipe, rows: int, cols: int, stock: dict[Flower, int] | None, **options):
    options.setdefault("steps", QUICK)
    return layout.solve([recipe], rows, cols, stock, 0.28, **options)


def test_one_plant_of_a_colour_gets_its_partners_around_it() -> None:
    recipe = next(r for r in RECIPES if r.flower == MAUVE)
    pink, blue = recipe.parents
    found = solve(recipe, 5, 5, {pink: 1, blue: 8})
    check = check_garden(found.garden, {MAUVE})
    assert (check.target, check.blocked) == (8, 0) and found.garden.needs() == {pink.name: 1, blue.name: 4}


def test_a_layout_stays_within_stock_and_obstacles_and_is_repeatable() -> None:
    recipe = next(r for r in RECIPES if r.flower == MAUVE)
    pink, blue = recipe.parents
    walls = [i % 7 == 3 for i in range(49)]
    one, other = (solve(recipe, 7, 7, {pink: 5, blue: 6}, obstacles=walls, open_grass=False) for _ in range(2))
    assert one == other and one.result.target > 0
    assert one.garden.needs()[pink.name] <= 5 and one.garden.needs()[blue.name] <= 6
    assert not any(wall and cell for wall, cell in zip(walls, one.garden.cells, strict=True))


def test_no_other_colours_when_they_are_not_wanted() -> None:
    recipe = next(r for r in RECIPES if r.family == "violet" and {r.a, r.b} == {"primrose", "twilight"})
    a, b = recipe.parents
    check = check_garden(solve(recipe, 9, 9, {a: 5, b: 5}, avoid_byproducts=True, steps=layout.STEPS).garden, {recipe.flower})
    assert check.byproduct == 0 and check.blocked == 0 and check.target >= 20


def test_nothing_to_lay_out() -> None:
    recipe = next(r for r in RECIPES if r.flower == DARK)
    assert solve(recipe, 5, 5, {MAUVE: 1}) is None  # 自交要两株
    assert solve(recipe, 16, 5, None) is None
    assert solve(recipe, 2, 1, {MAUVE: 2}, open_grass=False) is None  # 没有地方出苗
    assert solve(recipe, 5, 5, {MAUVE: 9}, should_stop=lambda: True) is not None  # 马上叫停也给现有最好的
