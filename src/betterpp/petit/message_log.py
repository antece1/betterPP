# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""任务细节的日志。"""

from __future__ import annotations

import logging

_LOG = logging.getLogger("betterpp.petit")


def write_message(text: str, display: object) -> bool:
    del display
    _LOG.debug(text)
    return True
