# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""第一种点法没反应时的第二种：先把鼠标停稳，按得久一点。"""

from __future__ import annotations

from typing import Any


def native_input(rt: Any, x: int, y: int, wheel: int = 0) -> bool:
    slow = getattr(rt, "slow_input", None)
    return bool(slow(x, y, wheel=wheel)) if callable(slow) else False
