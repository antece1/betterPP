# SPDX-License-Identifier: AGPL-3.0-only
# 接口的名字和参数照 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）的 agent/navigation/controller.py、
# agent/game_keys.py（Binding）（原作者 architect9331 及贡献者，AGPL-3.0-only）。
"""寻路（beacon_nav）要的按键、镜头和计时，都走 FishCtx：切出游戏会松键等着，按停止会立刻抛 Stopped。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from betterpp.fish_aim import FishCtx


@dataclass(frozen=True)
class Binding:
    kind: str
    code: int


class _WallTime:
    """beacon_nav 里的 time.monotonic / time.sleep；寻路开始前换成钓鱼用的钟。"""

    clock: Callable[[], float] = staticmethod(time.monotonic)
    wait: Callable[[float], None] = staticmethod(time.sleep)

    def monotonic(self) -> float:
        return self.clock()

    def sleep(self, seconds: float) -> None:
        self.wait(seconds)


wall_time = _WallTime()


class _Done:
    succeeded = True

    def wait(self) -> _Done:
        return self


class Controller:
    def __init__(self, ctx: FishCtx) -> None:
        self.ctx = ctx

    def post_key_down(self, vk: int) -> _Done:
        self.ctx.key_down(vk)
        return _Done()

    def post_key_up(self, vk: int) -> _Done:
        self.ctx.key_up(vk)
        return _Done()


class ForegroundInput:
    def __init__(self, ctx: FishCtx) -> None:
        self.ctx = ctx

    def foreground(self) -> bool:
        return True  # 不在前台时 FishCtx.capture 会先松键等它回来

    def _down(self, binding: Binding) -> None:
        self.ctx.key_down(binding.code)

    def _up(self, binding: Binding) -> None:
        self.ctx.key_up(binding.code)

    def release(self) -> None:
        self.ctx.release_keys()


def relative_camera(controller: Controller, dx: int, dy: int, *, humanize: bool | str | None = None) -> bool:
    del humanize
    return controller.ctx.camera(dx, dy)
