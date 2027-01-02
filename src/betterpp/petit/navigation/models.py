# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""任务做不下去时抛的错。和砍树用的是同一套，引擎那边一起认。"""

from __future__ import annotations

from betterpp.tree.host import NavigationError

__all__ = ["GameWindowClosed", "NavigationError"]


class GameWindowClosed(NavigationError):
    """游戏窗口没了。"""
