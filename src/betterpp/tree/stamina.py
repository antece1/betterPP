"""砍树时没力气了怎么办：看到「没有力气时无法使用工具」就按 Z 吃快捷栏里的食物，吃不动了就停。

上游看的是右下角的饱腹值数字，快没力气时提前吃；BetterPP 没有那个识别，等提示出来再吃，这一棵会少砍一下。
ensure / fallback_eat 这些名字照上游，砍树代码直接调用。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from betterpp import vision as game_vision
from betterpp.tree.host import Frame, Runtime

MAX_EAT_ATTEMPTS = 2
EAT_WAIT_S = 2.0


@dataclass
class EatMetrics:
    """blocked：不是没吃的，是没法吃（开着对话框、弹窗）。stop_code 是因为这个停下时的原因。"""

    blocked: bool = False
    stop_code: str = "eat_blocked"


class FoodVision:
    """认「没有力气」提示，记这一趟吃东西的情况。"""

    def __init__(self, **_scales: Any) -> None:
        self.metrics = EatMetrics()

    def hungry(self, frame: Frame) -> bool:
        return game_vision.find_hungry_toast(frame) is not None


@dataclass(frozen=True)
class StaminaReady:
    frame: Frame | None
    eats_added: int = 0


@dataclass(frozen=True)
class StaminaStopped:
    frame: Frame | None


@dataclass(frozen=True)
class ToolIdlePolicy:
    """什么时候能按 Z：手上没在忙、没开着对话框。"""

    is_idle: Callable[[Frame], bool]
    release_controls: Callable[[], None]
    dialogue: Callable[[Frame], bool] | None = None
    label: str = field(default="自动砍树")


class StaminaService:
    def __init__(self, runtime: Runtime, food: FoodVision, *, auto_eat: bool = True) -> None:
        self.runtime = runtime
        self.food = food
        self.auto_eat = auto_eat

    def low_signal(self, frame: Frame) -> bool:
        return self.food.hungry(frame)

    def ensure(self, frame: Frame, *, policy: ToolIdlePolicy) -> StaminaReady | StaminaStopped:
        """没力气的提示不在就直接继续；在就吃。"""
        if not self.food.hungry(frame):
            return StaminaReady(frame)
        return self.fallback_eat(frame, policy=policy)

    def fallback_eat(self, frame: Frame, *, policy: ToolIdlePolicy, attempts: int = 0) -> StaminaReady | StaminaStopped:
        """吃到提示不见为止，最多 MAX_EAT_ATTEMPTS 次；attempts 是这一棵之前已经吃过几次。"""
        runtime = self.runtime
        policy.release_controls()
        if not self.auto_eat:
            runtime.log(f"没有力气了，「自动吃东西」没开，{policy.label}停止。")
            return StaminaStopped(frame)
        current: Frame | None = frame
        for eaten in range(1, MAX_EAT_ATTEMPTS - attempts + 1):
            if runtime.stopped or current is None:
                return StaminaStopped(current)
            if policy.dialogue is not None and policy.dialogue(current):
                self.food.metrics.blocked = True
                runtime.log(f"没有力气了，但是开着对话框，没法吃东西，{policy.label}停止。")
                return StaminaStopped(current)
            runtime.log("没有力气了：按 Z 吃快捷栏里的食物")
            runtime.press_key("food", post_delay=EAT_WAIT_S)
            current = runtime.capture()
            if current is not None and not self.food.hungry(current):
                return StaminaReady(current, eaten)
        runtime.log(f"吃了东西还是没有力气（快捷栏里可能没食物了），{policy.label}停止。")
        return StaminaStopped(current)
