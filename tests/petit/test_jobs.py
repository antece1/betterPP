"""几个任务的总入口：设置怎么变成参数、结果怎么记、为什么停的怎么说、停下以后键都松开。画面和任务都是假的。"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from betterpp import engine
from betterpp.config import HybridConfig, RecipeConfig
from betterpp.petit import jobs
from betterpp.petit.action import flower_placement
from betterpp.petit.cooking.ingredients.l4 import inventory_scan
from betterpp.petit.cooking.plans.l4 import auto_cook
from betterpp.petit.cooking.record import read_inventory, read_record
from betterpp.petit.cooking.recipes.l4 import recipe_scan
from betterpp.petit.cooking.value.l4 import value_cook
from betterpp.petit.file_io import write_json
from betterpp.petit.jobs import PetitJob, cook_params, counted, place_params, value_params
from betterpp.petit.runtime_paths import data_directory
from betterpp.petit.task_control import TaskStopped

AT = "2026-12-25T00:00:00Z"


class FakeIO:
    def __init__(self) -> None:
        self.held: set[str] = set()
        self.sent: list[tuple] = []

    def grab(self) -> np.ndarray:
        return np.zeros((720, 1280, 3), np.uint8)

    def ready(self) -> bool:
        return True

    def press_key(self, vk: int) -> bool:
        self.sent.append(("key", vk))
        return True

    press_cancel = press_key

    def key_down(self, vk: int) -> bool:
        self.held.add(f"key{vk}")
        return True

    def key_up(self, vk: int) -> None:
        self.held.discard(f"key{vk}")

    def move_to(self, x: int, y: int) -> bool:
        self.sent.append(("move", x, y))
        return True

    def left_down(self) -> bool:
        self.held.add("left")
        return True

    def left_up(self) -> None:
        self.held.discard("left")

    def right_down(self) -> bool:
        self.held.add("right")
        return True

    def right_up(self) -> None:
        self.held.discard("right")

    def wheel(self, _delta: int) -> bool:
        return True

    def cursor(self) -> tuple[int, int]:
        return 0, 0


class NoText:
    def scored_lines(self, _frame: np.ndarray) -> list:
        return []


def make(mode: str, recipes=None, hybrid=None, stop=lambda: False, reader=NoText()):
    io, logs = FakeIO(), []
    job = PetitJob(mode, recipes or RecipeConfig(), hybrid or HybridConfig(), io, stop, logs.append, reader)
    return job, io, logs


def test_labels_are_the_same_everywhere() -> None:
    assert jobs.LABELS == engine.PETIT_LABELS


# ------------------------------------------------ 设置 → 参数


def test_counts_written_as_text() -> None:
    assert counted("鲑鱼*6；香菇 x3、粉月季：2株\n竹笋=1") == ({"鲑鱼": 6, "香菇": 3, "粉月季": 2, "竹笋": 1}, [])
    assert counted("鲑鱼；;  *3") == ({}, ["鲑鱼", "*3"])


def test_defaults_are_what_upstream_cooks_with() -> None:
    params = cook_params(RecipeConfig(), "recipe_one", print)
    assert params == {"max_quality": "blue", "max_stars": 3, "max_portions": 0, "auto_max_batch": True,
                      "stop_when_daily_full": False, "reserve": {}}  # fmt: skip
    wishes = value_cook.asked_for(value_params(RecipeConfig()))
    assert wishes == value_cook.asked_for({"max_quality": "white", "max_stars": 2})


def test_every_choice_on_the_page_is_one_the_task_knows() -> None:
    from betterpp.config import _CHOICES

    for name in ("value_least", "value_fruit", "value_vegetable", "value_fish", "value_flower", "value_quality"):
        for choice in _CHOICES[name]:
            value_cook.asked_for(value_params(RecipeConfig(**{name: choice})))


def test_an_unclear_reserve_cooks_nothing() -> None:
    job, io, _ = make("recipe_one", RecipeConfig(reserve="鲑鱼六个；没有这种鱼*2"))
    assert not job.run() and "鲑鱼六个、没有这种鱼" in job.stop_reason and not io.sent


@pytest.mark.parametrize("mode", ["recipe_plan", "recipe_explore", "flower_place"])
def test_an_empty_list_does_not_start(mode: str) -> None:
    job, io, _ = make(mode)
    assert not job.run() and job.stop_reason and not io.sent


def test_plan_and_explore_lists_are_understood(monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp.petit.cooking.plans.l4.options import Findings
    from betterpp.petit.cooking.recipe_facts import Recipes

    recipes, said = Recipes.load(), []
    config = RecipeConfig(plan="时鱼汤*3（鲑鱼，自动）\n天然沙拉*5", explore="菌菇汤、海鲜大铺面", reserve="鲑鱼*6")
    _, plan, notes = auto_cook.asked_for(cook_params(config, "recipe_plan", said.append), recipes, dict, Findings())
    assert [(e.recipe, e.portions, len(e.choices)) for e in plan] == [("时鱼汤", 3, 1), ("天然沙拉", 5, 0)]
    assert said == ["留着不用：鲑鱼 6 个"] and not [n for n in notes if "忽略" in n]
    _, plan, _ = auto_cook.asked_for(cook_params(config, "recipe_explore", said.append), recipes, dict, Findings())
    assert [(e.recipe, e.portions, e.unlock) for e in plan] == [("菌菇汤", 0, True), ("海鲜大铺面", 0, True)]


def test_a_layout_becomes_a_placement() -> None:
    config = HybridConfig(layout=["粉月季", "", "#", "蓝月季"], layout_rows=2, layout_cols=2, place_mode="resume")
    params = place_params(config)
    assert params["cells"] == ["粉月季", None, None, "蓝月季"] and params["obstacles"] == [False, False, True, False]
    assert params["reserve"] == {"粉月季": 1, "蓝月季": 1} and (params["resume"], params["restart"]) == (True, False)
    targets = flower_placement.parse_targets(params, ["粉月季", "蓝月季"])
    assert [(t.name, t.row, t.col) for t in targets] == [("粉月季", 0, 0), ("蓝月季", 1, 1)]


# ------------------------------------------------ 跑


def test_scans_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    def report(scan, found: dict):
        def task(_macros, params):
            write_json(scan.report_path(), {"session": params["session"], "status": "succeeded", "account": None,
                                            "started_at": AT, **found})  # fmt: skip
            return True

        return task

    found = {"cooking_level": 7, "unlocked": {"时鱼汤": 4}, "locked": []}
    monkeypatch.setattr(recipe_scan, "recipe_scan_task", report(recipe_scan, found))
    found = {"whole": True, "items": {"41002": [5, 0, 2]}, "unresolved": []}
    monkeypatch.setattr(inventory_scan, "inventory_scan_task", report(inventory_scan, found))
    for mode in ("recipe_scan", "bag_scan"):
        job, _, _ = make(mode)
        assert job.run() and job.stop_reason == "做完了"
    assert read_record("default")["recipes"]["时鱼汤"]["proficiency"] == 4
    assert [n.count for n in read_inventory("default").numbers["41002"]] == [5, 0, 2]


def test_an_old_report_is_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    write_json(recipe_scan.report_path(), {"session": "f" * 32, "status": "succeeded"})
    monkeypatch.setattr(recipe_scan, "recipe_scan_task", lambda *_: True)
    job, _, _ = make("recipe_scan")
    assert not job.run() and read_record("default")["recipes"] == {}


def test_stopping_says_nothing_and_releases_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    job, io, _ = make("recipe_one")

    def task(*_args):
        job.runtime._input.mouse_down(0)
        job.runtime._input.mouse_down(1)
        assert io.held == {"left", "right"}
        raise TaskStopped("停")

    monkeypatch.setattr(auto_cook, "auto_cook_task", task)
    assert not job.run() and job.stop_reason == "" and not io.held


def test_flower_scan_and_its_result(monkeypatch: pytest.MonkeyPatch) -> None:
    assert jobs.scanned_flowers() == {}
    write_json(data_directory() / "config" / "flower_scan.json", {"id": "x", "counts": {"粉月季": 5, "坏": "?"}})
    assert jobs.scanned_flowers() == {"粉月季": 5}

    def fail(self, _params):
        raise flower_placement.PlacementError("没看到花卉栏")

    monkeypatch.setattr(flower_placement.FlowerPlacement, "run", fail)
    job, _, _ = make("flower_scan")
    assert not job.run() and "没看到花卉栏" in job.stop_reason


def test_without_text_reading_it_says_so() -> None:
    job, io, _ = make("recipe_scan", reader=None)
    assert not job.run() and "文字识别" in job.stop_reason and not io.sent


@pytest.mark.parametrize("mode", list(jobs.LABELS))
def test_a_black_screen_ends_by_itself_or_stops_at_once(mode: str) -> None:
    """真的任务、全黑的画面：认不出就自己停；叫停以后马上退，什么都不按着。"""
    stop = threading.Event()
    recipes = RecipeConfig(plan="天然沙拉*1", explore="菌菇汤")
    hybrid = HybridConfig(layout=["粉月季", "蓝月季"], layout_rows=1, layout_cols=2)
    job, io, _ = make(mode, recipes, hybrid, stop.is_set)
    thread = threading.Thread(target=job.run, daemon=True)
    thread.start()
    thread.join(1.5)
    stop.set()
    began = time.monotonic()
    thread.join(5)
    assert not thread.is_alive() and time.monotonic() - began < 2 and not io.held
    assert not [e for e in io.sent if e == ("key", 13)]
