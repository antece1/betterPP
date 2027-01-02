# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""进度：上游在游戏旁边开一个小窗，这里交给 BetterPP 的状态栏和日志。"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import Any

from betterpp.petit.img_types import Frame

Show = Callable[..., None]


@contextmanager
def picture_overlay(runtime: Any) -> Generator[Show, None, None]:
    report = getattr(runtime, "show_progress", None)

    def show(text: str, images: Sequence[Frame] = ()) -> None:
        del images
        if callable(report):
            report(text)

    yield show
