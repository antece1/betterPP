"""每日一条龙：按顺序跑飞件箱、活动中心、络米足迹、万象收藏、星空街市每日交游、兑换码，最后可以关游戏。

各项领奖的具体做法在 daily.py（移植自 MaaPetit）；络米足迹用本程序自己的 footprint.FootprintClaim。
这里只管顺序、开关、出错跳过、停下，以及把截图 / 点击 / 剪贴板接到游戏窗口上。
在自己的线程里一步步阻塞着跑（每一步都要等界面动画），引擎线程只看它跑完没有。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from betterpp import win32
from betterpp.footprint import FootprintClaim

if TYPE_CHECKING:
    from betterpp.config import DailyConfig, FootprintConfig
    from betterpp.daily import DailyRoutine, TextReader

# 领络米足迹时多久喂一帧（FootprintClaim 自己按时间等动画，喂快了也只是多看几眼）
FOOTPRINT_FRAME_S = 0.15
# 游戏不在前台时多久再看一次
NO_FRAME_WAIT_S = 0.5


class GameIO:
    """把 daily.DailyIO 接到游戏窗口：截图、前台 SendInput、剪贴板。

    剪贴板第一次被改之前先记下原来的内容，restore_clipboard() 放回去（兑换码用游戏里的「粘贴」）。
    """

    def __init__(
        self,
        sink: win32.SendInputSink,
        grab: Callable[[], np.ndarray | None],
    ) -> None:
        self.sink = sink
        self._grab = grab
        self._saved_clipboard: str | None = None
        self._clipboard_touched = False

    def grab(self) -> np.ndarray | None:
        return self._grab()

    def click(self, x: int, y: int) -> bool:
        return self.sink.click(x, y)

    def press_key(self, vk: int) -> bool:
        return self.sink.press_key(vk)

    def scroll(self, x: int, y: int, notches: int) -> bool:
        return self.sink.scroll(x, y, notches)

    def drag(self, x0: int, y0: int, x1: int, y1: int, seconds: float) -> bool:
        return self.sink.drag(x0, y0, x1, y1, seconds)

    def set_clipboard(self, text: str) -> bool:
        if not self._clipboard_touched:
            saved = win32.get_clipboard()
            if win32.clipboard_has_data() and not win32.clipboard_is_plain_text():
                # 剪贴板里有图片、文件、带格式的文字这些存不下来的东西：不动它，返回 False 让兑换码改成直接打字
                return False
            self._saved_clipboard = saved
            self._clipboard_touched = True
        return win32.set_clipboard(text)

    def type_text(self, text: str) -> bool:
        return self.sink.type_text(text)

    def restore_clipboard(self) -> None:
        if self._clipboard_touched:
            if self._saved_clipboard is not None:
                win32.set_clipboard(self._saved_clipboard)
            else:
                win32.clear_clipboard()  # 原来是空的：别把最后一个兑换码留在剪贴板里
        self._clipboard_touched = False


class DailyOneDragon:
    """跑一遍每日一条龙。run() 阻塞到做完或被停下，结果在 results 里（项目名 → 「完成」/「跳过：…」/「失败：…」）。"""

    def __init__(
        self,
        config: DailyConfig,
        footprint_config: FootprintConfig,
        io: GameIO,
        reader: TextReader | None,
        footprint_sink: win32.SendInputSink,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        on_redeemed: Callable[[str], None],
        close_game: Callable[[], bool],
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.footprint_config = footprint_config
        self.io = io
        self.reader = reader
        self.footprint_sink = footprint_sink
        self.should_stop = should_stop
        self.log = log
        self.on_redeemed = on_redeemed
        self.close_game = close_game
        self.sleep = sleep
        self.results: dict[str, str] = {}
        self.stopped = False

    def _wait(self, seconds: float) -> None:
        from betterpp.daily import Stopped

        end = time.monotonic() + seconds
        while True:
            if self.should_stop():
                raise Stopped
            left = end - time.monotonic()
            if left <= 0:
                return
            self.sleep(min(0.1, left))

    def _footprint(self) -> bool:
        from betterpp.daily import Stopped

        fp = self.footprint_config
        claim = FootprintClaim(
            self.footprint_sink,
            log=self.log,
            open_wait=fp.open_wait_s,
            card_wait=fp.card_wait_s,
            daily_wait=fp.daily_wait_s,
        )
        while not claim.done:
            if self.should_stop():
                raise Stopped
            frame = self.io.grab()
            if frame is None:
                self._wait(NO_FRAME_WAIT_S)
                continue
            claim.on_frame(frame)
            self._wait(FOOTPRINT_FRAME_S)
        return claim.ok

    def steps(self, routine: DailyRoutine) -> list[tuple[str, bool, Callable[[], bool]]]:
        """(名字, 开没开, 做法)，按这个顺序跑。"""
        cfg = self.config
        return [
            ("飞件箱", cfg.mail, routine.claim_mail),
            ("活动中心", cfg.events, routine.claim_events),
            ("络米足迹", cfg.footprint, self._footprint),
            ("万象收藏", cfg.encyclopedia, routine.claim_encyclopedia),
            ("星空街市每日交游", cfg.bazaar, routine.claim_bazaar_daily),
            ("兑换码", cfg.redeem, routine.redeem_codes),
        ]

    def run(self) -> dict[str, str]:
        # 用到时才导入：领奖的具体做法在 daily.py
        from betterpp.daily import DailyOptions, DailyRoutine, Screen, Stopped

        cfg = self.config
        options = DailyOptions(
            mail=cfg.mail,
            events=cfg.events,
            encyclopedia=cfg.encyclopedia,
            bazaar=cfg.bazaar,
            redeem=cfg.redeem,
            delete_read_mail=cfg.delete_read_mail,
            builtin_codes=cfg.builtin_codes,
            custom_codes=cfg.custom_codes,
        )
        screen = Screen(self.io, self.reader, self.should_stop)
        routine = DailyRoutine(options, screen, self.log, set(cfg.redeemed_codes), self.on_redeemed)
        try:
            for name, on, do in self.steps(routine):
                if not on:
                    continue
                if self.should_stop():
                    raise Stopped
                self.log(f"每日一条龙：开始「{name}」")
                try:
                    ok = do()
                except Stopped:
                    raise
                except Exception as e:  # noqa: BLE001 - 一项出错不耽误后面几项
                    self.results[name] = f"失败：{e!r}"
                    self.log(f"每日一条龙：「{name}」出错了，跳过：{e!r}")
                    continue
                self.results[name] = "完成" if ok else "失败：没走完，看上面的日志"
            if cfg.close_game:
                self.log("每日一条龙：都做完了，关掉游戏")
                self.results["关游戏"] = "完成" if self.close_game() else "失败：关不掉"
        except Stopped:
            self.stopped = True
        finally:
            self.io.restore_clipboard()
            self.footprint_sink.left_up()
        return self.results

    def summary(self) -> str:
        if not self.results:
            return "什么都没做"
        return "，".join(f"{k} {v}" for k, v in self.results.items())


class JobThread(threading.Thread):
    """在后台线程里跑一个阻塞的 run()（每日一条龙、海岸巡逻、绕桥钓鱼），出了意外也记下来给引擎线程报。"""

    def __init__(self, run: Callable[[], object], name: str) -> None:
        super().__init__(daemon=True, name=name)
        self._job_run = run
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self._job_run()
        except Exception as e:  # noqa: BLE001 - 记下来给引擎线程报
            self.error = e
