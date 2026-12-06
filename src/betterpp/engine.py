"""截图循环：找游戏窗口 → 截图 → 交给自动对话。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from betterpp import win32
from betterpp.auto_dialogue import AutoDialogue
from betterpp.config import AppConfig
from betterpp.ocr import RapidOcrReader, ocr_available

# 游戏窗口没找到时，多久重新找一次
FIND_WINDOW_INTERVAL = 2.0


@dataclass
class EngineStatus:
    """给界面显示的状态。"""

    admin: bool
    game_found: bool = False
    size: tuple[int, int] = (0, 0)
    foreground: bool = False
    enabled: bool = False
    last_action: str = ""


class Engine(threading.Thread):
    def __init__(self, config: AppConfig, log: Callable[[str], None]) -> None:
        super().__init__(daemon=True, name="engine")
        self.config = config
        self.log = log
        self.status = EngineStatus(admin=win32.is_admin(), enabled=config.auto_dialogue.enabled)
        self._stop = threading.Event()
        # 暂停：以管理员重启时，新旧两个进程别同时操作游戏
        self.paused = threading.Event()
        self._hwnd: int | None = None
        self._next_find = 0.0
        self._warned_ratio = False
        self._capture = win32.ScreenCapture()
        reader = RapidOcrReader() if ocr_available() else None
        sink = win32.SendInputSink(self._geometry, self._can_send)
        self.dialogue = AutoDialogue(config.auto_dialogue, sink, reader=reader, log=log)
        # 开关可能在热键线程里按下，状态清空交给截图线程自己做，避免和正在跑的 on_frame 抢
        self._reset_pending = threading.Event()

    # ------------------------------------------------------------ 开关

    def toggle(self) -> bool:
        cfg = self.config.auto_dialogue
        cfg.enabled = not cfg.enabled
        self._reset_pending.set()
        self.status.enabled = cfg.enabled
        self.log(f"自动对话：{'开' if cfg.enabled else '关'}")
        return cfg.enabled

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------ 循环

    def _can_send(self) -> bool:
        """真正发按键 / 点击前的最后检查：自动对话还开着、游戏还在前台没最小化、程序没在退出。"""
        hwnd = self._hwnd
        return (
            self.config.auto_dialogue.enabled
            and not self._stop.is_set()
            and not self.paused.is_set()
            and hwnd is not None
            and win32.is_foreground(hwnd)
            and not win32.is_minimized(hwnd)
        )

    def _geometry(self) -> win32.GameWindow | None:
        return win32.window_geometry(self._hwnd) if self._hwnd else None

    def _refresh_window(self) -> None:
        if self._hwnd and not win32.user32.IsWindow(self._hwnd):
            self._hwnd = None
            self.log("游戏窗口已关闭")
        if self._hwnd is None and time.monotonic() >= self._next_find:
            self._next_find = time.monotonic() + FIND_WINDOW_INTERVAL
            self._hwnd = win32.find_game_window(self.config.window_titles)
            if self._hwnd:
                self.log("找到游戏窗口")

    def run(self) -> None:
        interval = max(10, self.config.capture_interval_ms) / 1000
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001 - 一帧出错不退出循环
                self.log(f"出错：{e!r}")
                time.sleep(1)
            self._stop.wait(max(0.0, interval - (time.monotonic() - started)))

    def _tick(self) -> None:
        if self._reset_pending.is_set():
            self._reset_pending.clear()
            self.dialogue.reset()
        self._refresh_window()
        st = self.status
        hwnd = self._hwnd
        st.game_found = hwnd is not None
        st.enabled = self.config.auto_dialogue.enabled
        if hwnd is None:
            st.foreground = False
            return
        win = self._geometry()
        # 输入用的是前台 SendInput：游戏不在前台就不截图也不操作。
        # 先算前台状态再判断窗口大小：最小化时客户区是 0x0，不然界面会一直显示「在前台」。
        st.foreground = win is not None and win32.is_foreground(hwnd) and not win32.is_minimized(hwnd)
        if win is None or win.width < 320 or win.height < 180:
            return
        st.size = (win.width, win.height)
        if not self._warned_ratio and abs(win.width / win.height - 16 / 9) > 0.02:
            self._warned_ratio = True
            self.log(f"游戏窗口是 {win.width}x{win.height}，不是 16:9，识别可能不准")
        if not st.enabled or not st.foreground or self.paused.is_set():
            return
        frame = self._capture.grab(win)
        action = self.dialogue.on_frame(frame)
        if action:
            st.last_action = action
