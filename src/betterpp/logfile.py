"""日志：带毫秒的时间戳，每天一个日志文件（user/logs/betterpp-日期.log），旧的过几天自动删。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from betterpp.config import CONFIG_PATH

LOG_DIR = CONFIG_PATH.parent / "logs"
PREFIX = "betterpp-"


def stamp(now: float | None = None) -> str:
    """时:分:秒.毫秒，比如 14:03:27.512。"""
    now = time.time() if now is None else now
    return f"{time.strftime('%H:%M:%S', time.localtime(now))}.{int(now * 1000) % 1000:03d}"


class LogFile:
    """往当天的日志文件里追加。可能从好几个线程同时写，所以加锁。写失败（磁盘满、被占用）就算了，不影响运行。"""

    def __init__(
        self,
        enabled: Callable[[], bool],
        keep_days: int = 7,
        folder: Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.enabled = enabled
        self.keep_days = keep_days
        # 默认放 user/logs；用的时候才取 LOG_DIR，测试里改掉它就不会写进真的日志文件夹
        self.folder = folder if folder is not None else LOG_DIR
        self.clock = clock
        self._lock = threading.Lock()
        self._failed = False

    def path(self, now: float | None = None) -> Path:
        now = self.clock() if now is None else now
        return self.folder / f"{PREFIX}{time.strftime('%Y-%m-%d', time.localtime(now))}.log"

    def write(self, line: str) -> None:
        if not self.enabled():
            return
        with self._lock:
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                with open(self.path(), "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                self._failed = False
            except OSError:
                self._failed = True  # 下一行再试

    def cleanup(self) -> list[Path]:
        """只留最近 keep_days 天（含今天）的日志文件，更早的删掉，返回删了哪些。"""
        cutoff = time.strftime("%Y-%m-%d", time.localtime(self.clock() - (self.keep_days - 1) * 86400))
        removed: list[Path] = []
        if not self.folder.is_dir():
            return removed
        for path in self.folder.glob(f"{PREFIX}*.log"):
            day = path.stem[len(PREFIX) :]
            if len(day) == 10 and day < cutoff:
                try:
                    path.unlink()
                    removed.append(path)
                except OSError:
                    pass
        return removed
