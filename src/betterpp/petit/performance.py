# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""上游的耗时统计，这里不统计。"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager


def count(name: str, amount: int = 1) -> None:
    del name, amount


@contextmanager
def measure(name: str) -> Generator[None, None, None]:
    del name
    yield
