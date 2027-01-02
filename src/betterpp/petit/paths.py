# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# paths.py，里面的实现是 BetterPP 自己的。
"""自带的图片和数据在哪。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "assets" / "petit"


def app_root() -> Path:
    return ROOT
