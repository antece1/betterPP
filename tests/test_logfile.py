"""日志文件：带毫秒的时间、每天一个文件、关了不写、旧文件删掉。"""

import time
from pathlib import Path

from betterpp.logfile import LogFile, stamp


def test_stamp_has_milliseconds() -> None:
    t = time.mktime((2026, 12, 6, 14, 3, 27, 0, 0, -1)) + 0.512
    assert stamp(t) == "14:03:27.512"


def test_writes_to_todays_file(tmp_path: Path) -> None:
    on = {"v": True}
    t = time.mktime((2026, 12, 6, 9, 0, 0, 0, 0, -1))
    log = LogFile(lambda: on["v"], folder=tmp_path / "logs", clock=lambda: t)
    log.write("09:00:00.000 第一行")
    on["v"] = False
    log.write("09:00:00.100 关了不写")
    on["v"] = True
    log.write("09:00:00.200 第二行")
    path = tmp_path / "logs" / "betterpp-2026-12-06.log"
    assert log.path() == path
    assert path.read_text(encoding="utf-8") == "09:00:00.000 第一行\n09:00:00.200 第二行\n"


def test_cleanup_keeps_recent_days(tmp_path: Path) -> None:
    t = time.mktime((2026, 12, 6, 12, 0, 0, 0, 0, -1))
    for day in ("2026-11-29", "2026-11-30", "2026-12-01", "2026-12-06"):
        (tmp_path / f"betterpp-{day}.log").write_text("x", encoding="utf-8")
    (tmp_path / "别的文件.log").write_text("x", encoding="utf-8")
    log = LogFile(lambda: True, keep_days=7, folder=tmp_path, clock=lambda: t)
    removed = log.cleanup()
    assert [p.name for p in removed] == ["betterpp-2026-11-29.log"]
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ["betterpp-2026-11-30.log", "betterpp-2026-12-01.log", "betterpp-2026-12-06.log", "别的文件.log"]


def test_cleanup_without_folder(tmp_path: Path) -> None:
    assert LogFile(lambda: True, folder=tmp_path / "没有").cleanup() == []


def test_write_failure_is_ignored(tmp_path: Path) -> None:
    blocker = tmp_path / "logs"
    blocker.write_text("这是个文件，不是文件夹", encoding="utf-8")
    LogFile(lambda: True, folder=blocker).write("12:00:00.000 写不进去")  # 不报错
