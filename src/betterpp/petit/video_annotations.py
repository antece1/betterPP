# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""上游给任务录像画框用的。BetterPP 不录像，调用都是空的。"""

from __future__ import annotations

from enum import Enum
from typing import Any, TypeVar

F = TypeVar("F")


class Label(Enum):
    BUTTON = "button"
    INGREDIENT = "ingredient"
    WARNING = "warning"
    HUD = "hud"
    MARKED = "marked"
    FLOWER = "flower"
    SKIP = "skip"
    REWARD = "reward"


def publish_frame_boxes(*args: Any, **kwargs: Any) -> None:
    del args, kwargs


def show_button(detect: F) -> F:
    return detect


def show_plus(detect: F) -> F:
    return detect


def show_slider(detect: F) -> F:
    return detect
