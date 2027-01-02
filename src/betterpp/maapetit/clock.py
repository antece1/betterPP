# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/daily/clock.py 里用到的部分。代码没改，只把 import 换成了 BetterPP 的。
from __future__ import annotations

from datetime import datetime, timedelta, timezone

# Verified from ed.obb BRefreshPolicyCfg (slot 583):
# id=1 / 1000 REFRESH_POLICY_TYPE_DAILY = 21600s -> 06:00 local server time.
SERVER_TIMEZONE = timezone(timedelta(hours=8))
DAILY_RESET_HOUR = 6
MAX_RETAINED_DAYS = 14


def server_now(now: datetime | None = None) -> datetime:
    """Normalize an instant to the server clock. Naive input is server wall time."""
    if now is None:
        return datetime.now(SERVER_TIMEZONE)
    if now.tzinfo is None:
        return now.replace(tzinfo=SERVER_TIMEZONE)
    return now.astimezone(SERVER_TIMEZONE)


def server_day_start(now: datetime | None = None) -> datetime:
    current = server_now(now)
    anchor = current.replace(hour=DAILY_RESET_HOUR, minute=0, second=0, microsecond=0)
    if current < anchor:
        anchor -= timedelta(days=1)
    return anchor


def server_day_key(now: datetime | None = None) -> str:
    """Return YYYY-MM-DD anchored to the 06:00 daily reset."""
    return server_day_start(now).strftime("%Y-%m-%d")


def next_daily_reset(now: datetime | None = None) -> datetime:
    return server_day_start(now) + timedelta(days=1)
