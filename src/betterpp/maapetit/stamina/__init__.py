# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/stamina/__init__.py 整个。代码没改，只把 import 换成了 BetterPP 的。
"""Public stamina recovery API."""

from betterpp.maapetit.stamina.engine import dismiss_overeat_confirm, perform_safe_eat
from betterpp.maapetit.stamina.models import (
    EatDiagnostics,
    EatFailure,
    EatMetrics,
    FoodBagBackoff,
    FoodBagGuard,
    StaminaBlocked,
    StaminaDepleted,
    StaminaExhausted,
    StaminaOutcome,
    StaminaReady,
    StaminaStopped,
    StaminaTrigger,
    ToolIdlePolicy,
)
from betterpp.maapetit.stamina.service import StaminaService
from betterpp.maapetit.stamina.vision import (
    FoodStatus,
    FoodVision,
    is_food_bag,
    is_miracle_food_confirm_texts,
    is_overeat_confirm_texts,
)
