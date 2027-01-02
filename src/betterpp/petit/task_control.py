# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""任务的停止、暂停和计时。"""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from betterpp.tree.host import TaskStopped

__all__ = ["Session", "TaskStopped", "active_session", "task_session", "task_time"]


@dataclass
class Session:
    """一次运行。generation：游戏每次从后台回来加一，之前的截图就都作废。paused：在后台等了多少秒。"""

    generation: int = 0
    paused: float = 0.0
    capture_size: tuple[int, int] | None = None


_SESSION: ContextVar[Session | None] = ContextVar("betterpp_petit_session", default=None)


def active_session() -> Session | None:
    return _SESSION.get()


@contextmanager
def task_session(session: Session) -> Generator[None, None, None]:
    token = _SESSION.set(session)
    try:
        yield
    finally:
        _SESSION.reset(token)


class TaskTime:
    """任务自己的钟：游戏在后台时不走，限时不会因为切出去一会儿就到。"""

    def monotonic(self) -> float:
        session = _SESSION.get()
        return time.monotonic() - (session.paused if session is not None else 0.0)


task_time = TaskTime()
