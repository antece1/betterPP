"""扫描结果怎么记：菜谱、库存。库存的例子是上游桌面端和 Python 共用的那一份。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from betterpp.petit.cooking.record import read_inventory, read_record
from betterpp.petit.keep import keep_inventory, keep_recipes, look_at_stove
from betterpp.petit.shared.inventory import Inventory

FIXTURES = Path(__file__).with_name("fixtures")
EVENTS = json.loads((FIXTURES / "cooking" / "inventory_events.json").read_text("utf-8"))
AT = "2026-12-25T00:00:00Z"
LOOKS = [
    (case["says"], before, step)
    for case in EVENTS
    for before, step in zip([None, *case["steps"]], case["steps"], strict=False)
    if step.get("look") == "stove"
    and "stored" in step
    and (before is None or "stored" in before)
    # since：扫描途中别人又改了记录。BetterPP 同时只跑一个任务，界面上也不能改库存，没有这种情况
    and "since" not in step
]


def sections(section: dict) -> dict:
    """没认出来的格子不分先后。"""
    return section | {"unresolved": sorted(section.get("unresolved", []), key=str)}


@pytest.mark.parametrize(("says", "before", "step"), LOOKS, ids=[f"{i}" for i in range(len(LOOKS))])
def test_a_look_at_the_stove_is_kept_like_upstream(says: str, before: dict | None, step: dict) -> None:
    inventory = Inventory() if before is None else Inventory.parse(before["stored"])
    look_at_stove(inventory, step["whole"], step["found"], step.get("unread", []), step["at"])
    assert sections(inventory.section()) == sections(step["stored"]), says


def test_the_cases_are_really_there() -> None:
    assert len(LOOKS) > 5


def test_scan_reports_end_up_in_the_record(tmp_path: Path) -> None:
    for run in json.loads((FIXTURES / "tasks" / "inventory_scan.json").read_text("utf-8"))["runs"]:
        if run["report"]["status"] != "succeeded" or "stored" not in run["host"][0]:
            continue
        root = tmp_path / str(run["report"]["whole"])
        keep_inventory("default", run["report"]["whole"], run["report"]["items"], run["report"]["unresolved"], AT, root)
        wanted = run["host"][0]["stored"][1]["sections"]["ingredients"]
        assert sections(read_inventory("default", root).section()) == sections(wanted)


def test_recipes_are_kept_and_an_unread_proficiency_keeps_the_old_one(tmp_path: Path) -> None:
    assert not keep_recipes("default", None, {}, [], AT, tmp_path)
    assert keep_recipes("default", 12, {"时鱼汤": 3}, ["烤米布丁"], AT, tmp_path)
    assert keep_recipes("default", None, {"时鱼汤": None, "烤米布丁": None}, [], AT, tmp_path)
    record = read_record("default", tmp_path)
    assert record["cooking_level"] == 12
    assert {name: (r["state"], r["proficiency"]) for name, r in record["recipes"].items()} == {
        "时鱼汤": ("unlocked", 3),
        "烤米布丁": ("unlocked", None),
    }
