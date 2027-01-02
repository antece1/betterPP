# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""账号。"""

from __future__ import annotations

from typing import Any

from betterpp.petit.img_types import Frame


def detect_account_key(runtime: Any, frame: Frame | None = None, root: Any = None) -> str | None:
    """上游认右下角的 UID，给每个账号单独一份记录。BetterPP 不读 UID，只有一份默认记录。"""
    del runtime, frame, root
    return None
