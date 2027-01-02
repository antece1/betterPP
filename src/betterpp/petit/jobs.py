"""做菜、扫描、摆花几个任务的总入口：把设置变成搬来的任务要的参数，跑完说清楚结果，松开所有按键。

任务本身（认画面、点哪里、什么时候停）在同一个目录的其他文件里，都是从 MaaPetit 移植的。
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from typing import Any

from betterpp.config import HybridConfig, RecipeConfig
from betterpp.petit.daily.runtime import PetitIO, Runtime, TextLines
from betterpp.petit.task_control import Session, TaskStopped, task_session

LABELS = {
    "recipe_plan": "按菜谱清单做菜",
    "recipe_one": "做选中的菜",
    "recipe_explore": "自动探索菜谱",
    "value_cook": "凑整做菜",
    "recipe_scan": "扫描菜谱",
    "bag_scan": "扫描食材库存",
    "flower_scan": "扫描花卉库存",
    "flower_place": "自动摆花",
}
OBSTACLE = "#"  # HybridConfig.layout 里障碍物的写法
SEPARATORS = r"[,，、;；\n]+"


def counted(text: str) -> tuple[dict[str, int], list[str]]:
    """「鲑鱼*6；香菇*3」→ 名字和数量；看不懂的几项原样返回。"""
    found: dict[str, int] = {}
    bad: list[str] = []
    for item in filter(None, (part.strip() for part in re.split(SEPARATORS, text))):
        match = re.fullmatch(r"(.+?)\s*[*×xX:：=]\s*(\d{1,4})\s*[个株份]?", item)
        if match is None:
            bad.append(item)
        else:
            found[match[1]] = int(match[2])
    return found, bad


def reserve_ids(text: str, log: Callable[[str], None]) -> dict[str, int]:
    """要留着不用的食材：名字换成游戏里的编号。认不出来就不开始做，免得把想留的用掉。"""
    from betterpp.petit.cooking.catalog import load_catalog

    found, bad = counted(text)
    ids: dict[str, int] = {}
    for name, count in found.items():
        numbers = load_catalog().material_ids(name)
        if not numbers:
            bad.append(name)
        ids.update({str(number): count for number in numbers})
    if bad:
        raise ValueError(f"「留着不用的食材」里看不懂：{'、'.join(bad)}。要写成「鲑鱼*6；香菇*3」")
    if ids:
        log(f"留着不用：{'、'.join(f'{name} {count} 个' for name, count in found.items())}")
    return ids


def cook_params(config: RecipeConfig, mode: str, log: Callable[[str], None]) -> dict[str, Any]:
    params: dict[str, Any] = {
        "max_quality": config.max_quality,
        "max_stars": config.max_stars,
        "max_portions": config.max_portions,
        "auto_max_batch": config.auto_max_batch,
        "stop_when_daily_full": config.stop_when_daily_full,
        "reserve": reserve_ids(config.reserve, log),
    }
    if mode == "recipe_plan":
        if not config.plan.strip():
            raise ValueError("菜谱清单是空的，先在「食谱」页填上要做的菜")
        params["plan"] = config.plan
    elif mode == "recipe_explore":
        names = [name for name in (part.strip() for part in re.split(SEPARATORS, config.explore)) if name]
        if not names:
            raise ValueError("要探索的菜是空的，先在「食谱」页填上菜名")
        plan = [{"recipe": name, "portions": 0, "target": "unlock"} for name in names]
        params |= {"plan": json.dumps(plan, ensure_ascii=False), "explore": True}
    return params


def value_params(config: RecipeConfig) -> dict[str, Any]:
    return {
        "least": config.value_least,
        "max_portions": config.value_portions,
        "fruit": config.value_fruit,
        "vegetable": config.value_vegetable,
        "fish": config.value_fish,
        "flower": config.value_flower,
        "max_quality": config.value_quality,
        "max_stars": config.value_stars,
        "keep": config.value_keep,
        "preview": config.value_preview,
    }


def place_params(config: HybridConfig) -> dict[str, Any]:
    """排好的花阵 → 摆花任务的参数。"""
    rows, cols, cells = config.layout_rows, config.layout_cols, config.layout
    names = [None if cell in ("", OBSTACLE) else cell for cell in cells]
    if not any(names) or len(cells) != rows * cols:
        raise ValueError("还没有花阵，先在「杂交」页排好再摆")
    return {
        "mode": "place",
        "rows": rows,
        "cols": cols,
        "cells": names,
        "obstacles": [cell == OBSTACLE for cell in cells],
        "reserve": {name: config.keep_parents for name in dict.fromkeys(names) if name},
        "track": True,
        "resume": config.place_mode == "resume",
        "restart": config.place_mode == "restart",
    }


class PetitJob:
    """跑一个任务（mode 是 LABELS 的键）。run() 在自己的线程里跑，跑完所有键都松开。"""

    def __init__(
        self,
        mode: str,
        recipes: RecipeConfig,
        hybrid: HybridConfig,
        io: PetitIO,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        reader: TextLines | None,
    ) -> None:
        self.mode = mode
        self.recipes = recipes
        self.hybrid = hybrid
        self.should_stop = should_stop
        self.log = log
        self.reader = reader
        self.shown = ""
        self.stop_reason = ""  # 为什么停的；手动停下的是空的（和巡逻钓鱼一样）
        self.runtime = Runtime(io, should_stop, log, reader, session=Session(), on_progress=self._show)

    def _show(self, text: str) -> None:
        self.shown = text

    def progress(self) -> str:
        """状态栏上显示的进度：任务最后说的那句话的第一行。"""
        lines = [line for line in (self.shown or self.runtime.last_message).splitlines() if line.strip()]
        return lines[0].strip()[:60] if lines else "还没开始"

    def summary(self) -> str:
        return self.progress()

    def run(self) -> bool:
        """做完返回 True；中途停止、认不出画面、设置不对返回 False，原因在 stop_reason。"""
        try:
            if self.reader is None:
                raise ValueError("要文字识别（装了 OCR 的版本才有）")
            with task_session(self.runtime.session):
                done = self._run()
            stopped = self.should_stop()
            self.stop_reason = "" if stopped else "做完了" if done else "没做完，原因看上面的日志"
            return done and not stopped
        except TaskStopped:
            return False
        except (RuntimeError, ValueError, OSError) as e:
            self.stop_reason = "" if self.should_stop() else str(e) or type(e).__name__
            return False
        finally:
            self.runtime.release()

    def _run(self) -> bool:
        if self.mode in ("flower_scan", "flower_place"):
            return self._flowers()
        from betterpp.petit.cooking.wiring import kitchen as wiring
        from betterpp.petit.layers.l1.runtime_adapter import RuntimeOps

        ops = RuntimeOps(self.runtime)
        if self.mode in ("recipe_scan", "bag_scan"):
            return self._scan(wiring, ops)
        if self.mode == "value_cook":
            from betterpp.petit.cooking.value.l4.value_cook import value_cook_task

            return value_cook_task(wiring.kitchen(ops), value_params(self.recipes))
        from betterpp.petit.cooking.groups import read_ingredient_groups
        from betterpp.petit.cooking.plans.l4.auto_cook import auto_cook_task

        params = cook_params(self.recipes, self.mode, self.log)
        return auto_cook_task(wiring.kitchen(ops), params, read_ingredient_groups)

    def _scan(self, wiring: Any, ops: Any) -> bool:
        from betterpp.petit.file_io import read_json
        from betterpp.petit.keep import keep_inventory, keep_recipes
        from betterpp.petit.shared.current_account import default_account_key

        session = uuid.uuid4().hex
        if self.mode == "recipe_scan":
            from betterpp.petit.cooking.recipes.l4 import recipe_scan as scan

            done = scan.recipe_scan_task(wiring.recipe_list_macros(ops), {"session": session})
        else:
            from betterpp.petit.cooking.ingredients.l4 import inventory_scan as scan

            done = scan.inventory_scan_task(wiring.ingredient_list_macros(ops), {"session": session})
        if not done or self.should_stop():
            return False
        report = read_json(scan.report_path())
        if not isinstance(report, dict) or report.get("session") != session or report.get("status") != "succeeded":
            self.log("扫描结果没有存好，记录没有更新")
            return False
        key = report.get("account") or default_account_key()
        if self.mode == "recipe_scan":
            keep_recipes(key, report["cooking_level"], report["unlocked"], report["locked"], report["started_at"])
        else:
            keep_inventory(key, report["whole"], report["items"], report["unresolved"], report["started_at"])
        return True

    def _flowers(self) -> bool:
        from betterpp.petit.action.flower_placement import FlowerPlacement, PlacementError
        from betterpp.petit.navigation.models import NavigationError

        params = (
            {"mode": "scan", "scan_id": uuid.uuid4().hex} if self.mode == "flower_scan" else place_params(self.hybrid)
        )
        placement = FlowerPlacement(self.runtime)
        try:
            placement.run(params)
        except (PlacementError, NavigationError) as e:
            where = f"{placement.stage}：" if placement.stage else ""
            placed = f"（{placement.progress()}）" if self.mode == "flower_place" else ""
            raise RuntimeError(f"{where}{e}{placed}") from e
        return True


def scanned_flowers() -> dict[str, int]:
    """上一次「扫描花卉库存」读到的：花的名字 → 花苞和花株一共几株。没扫过是空的。"""
    from betterpp.petit.file_io import read_json
    from betterpp.petit.runtime_paths import data_directory

    path = data_directory() / "config" / "flower_scan.json"
    try:
        raw = read_json(path) if path.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return {}
    counts = raw.get("counts") if isinstance(raw, dict) else None
    return {k: v for k, v in counts.items() if isinstance(v, int)} if isinstance(counts, dict) else {}
