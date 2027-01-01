"""每日一条龙：把流程里勾上的任务（领奖、钓鱼、烹饪、买星锚……，见 flow.py）从上到下跑一遍，最后可以关游戏。

各项领奖的具体做法在 daily.py（移植自 MaaPetit）；络米足迹用本程序自己的 footprint.FootprintClaim；
钓鱼、烹饪、买星锚、递茶就是单独用的那几个，由引擎做好了传进来（jobs）。
这里只管顺序、开关、出错跳过、停下，以及把截图 / 点击 / 剪贴板接到游戏窗口上。
在自己的线程里一步步阻塞着跑（每一步都要等界面动画），引擎线程只看它跑完没有。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from betterpp import win32
from betterpp.flow import TASKS
from betterpp.footprint import FootprintClaim

if TYPE_CHECKING:
    from betterpp.config import DailyConfig, FootprintConfig
    from betterpp.daily import DailyRoutine, TextReader

# 领络米足迹时多久喂一帧（FootprintClaim 自己按时间等动画，喂快了也只是多看几眼）
FOOTPRINT_FRAME_S = 0.15
# 游戏不在前台时多久再看一次
NO_FRAME_WAIT_S = 0.5


@runtime_checkable
class FrameJob(Protocol):
    """一帧帧喂画面的活：烹饪、定点钓鱼、买星锚、递茶。"""

    done: bool

    def on_frame(self, frame: np.ndarray) -> str | None: ...


class LoopJob(Protocol):
    """自己截图、跑到停下为止的活：三种巡逻钓鱼。"""

    stop_reason: str

    def run(self) -> None: ...

    def summary(self) -> str: ...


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
        sink: win32.SendInputSink,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        on_redeemed: Callable[[str], None],
        close_game: Callable[[], bool],
        keys: list[str],
        jobs: Mapping[str, Callable[[], FrameJob | LoopJob]],
        frame_s: float = 0.05,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.footprint_config = footprint_config
        self.io = io
        self.reader = reader
        self.sink = sink
        self.should_stop = should_stop
        self.log = log
        self.on_redeemed = on_redeemed
        self.close_game = close_game
        self.keys = keys
        self.jobs = jobs
        self.frame_s = frame_s
        self.current = ""  # 正在做哪一项（flow.TASKS 的键），给界面看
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
            self.sink,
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

    def _run_job(self, key: str, routine: DailyRoutine, first: bool) -> bool | str:
        """跑钓鱼、烹饪这类原来就能单独用的活。返回字符串 = 直接写进结果的话（钓鱼没有成不成功的说法）。"""
        from betterpp.daily import Stopped

        # 前面做过别的：先把留着的页面关掉。烹饪要的就是开着的菜谱界面，不关
        if not first and key != "cook" and not routine.back_to_world():
            return False
        job = self.jobs[key]()
        if isinstance(job, FrameJob):
            while not job.done:
                if self.should_stop():
                    raise Stopped
                frame = self.io.grab()
                if frame is None:
                    self._wait(NO_FRAME_WAIT_S)
                    continue
                job.on_frame(frame)
                self._wait(self.frame_s)
            ok = getattr(job, "ok", None)
            return ok if isinstance(ok, bool) else f"结束：{job.summary()}"  # type: ignore[attr-defined]
        job.run()
        if self.should_stop():
            raise Stopped
        return f"结束：{job.stop_reason}；{job.summary()}" if job.stop_reason else f"结束：{job.summary()}"

    def _do(self, key: str, routine: DailyRoutine, first: bool) -> bool | str:
        claims: dict[str, Callable[[], bool]] = {
            "mail": routine.claim_mail,
            "events": routine.claim_events,
            "encyclopedia": routine.claim_encyclopedia,
            "bazaar": routine.claim_bazaar_daily,
            "redeem": routine.redeem_codes,
        }
        if key in claims:
            claims[key]()
            return routine.last_result  # 「完成」/「跳过：…」/「失败：…」
        if key == "footprint":
            return (first or routine.back_to_world()) and self._footprint()
        return self._run_job(key, routine, first)

    def run(self) -> dict[str, str]:
        # 用到时才导入：领奖的具体做法在 daily.py
        from betterpp.daily import DailyOptions, DailyRoutine, Screen, Stopped

        cfg = self.config
        options = DailyOptions(
            delete_read_mail=cfg.delete_read_mail,
            builtin_codes=cfg.builtin_codes,
            custom_codes=cfg.custom_codes,
        )
        screen = Screen(self.io, self.reader, self.should_stop)
        routine = DailyRoutine(options, screen, self.log, set(cfg.redeemed_codes), self.on_redeemed)
        try:
            first = True
            for key in self.keys:
                if key == "close_game":
                    continue  # 最后才关
                if self.should_stop():
                    raise Stopped
                name = TASKS[key].label
                self.current = key
                self.log(f"每日一条龙：开始「{name}」")
                try:
                    ok = self._do(key, routine, first)
                except Stopped:
                    raise
                except Exception as e:  # noqa: BLE001 - 一项出错不耽误后面几项
                    self.results[name] = f"失败：{e!r}"
                    self.log(f"每日一条龙：「{name}」出错了，跳过：{e!r}")
                    continue
                finally:
                    first = False
                    self.sink.release_all()  # 走路的键、左键不能按着进下一项
                if isinstance(ok, str):
                    self.results[name] = ok
                else:
                    self.results[name] = "完成" if ok else "失败：没走完，看上面的日志"
            if "close_game" in self.keys:
                self.current = "close_game"
                self.log("每日一条龙：都做完了，关掉游戏")
                self.results[TASKS["close_game"].label] = "完成" if self.close_game() else "失败：关不掉"
        except Stopped:
            self.stopped = True
        finally:
            self.current = ""
            self.io.restore_clipboard()
            self.sink.release_all()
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
