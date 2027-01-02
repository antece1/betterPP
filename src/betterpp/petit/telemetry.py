# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""上游在这里收集匿名的使用数据。BetterPP 不收集，只留一个空壳给搬来的代码调用。"""

from __future__ import annotations


def record_task_metrics(**kwargs: object) -> None:
    del kwargs
