# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""记录改了以后告诉界面。"""

from __future__ import annotations


def emit_records_written() -> None:
    """界面自己定时看文件有没有变，不用另外通知。"""
