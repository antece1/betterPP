# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only），改动见 petit/__init__.py。
"""A run started to explore, by the workbench's 自动探索 tab. How a dish is explored is in ``free.l4.explorer``."""

from __future__ import annotations

from collections.abc import Sequence

from betterpp.petit.cooking.plans.l4.plan import Plan
from betterpp.petit.cooking.plans.l4.result import PlanResult, plan_ending


class ExplorePlan(Plan):
    """A dish that was learned is something made, also without a round of cooking."""

    name = "自动探索"

    def completed(self, result: PlanResult) -> tuple[bool, str]:
        return plan_ending(result.endings, result.stop_reason, nothing_made=False)

    def counts(self, result: PlanResult) -> Sequence[tuple[str, int]]:
        return (("探索成功 {n} 道", result.unlocked),)
