"""Windows 相关：找游戏窗口、截图、模拟键鼠、管理员权限、全局热键。

只用 ctypes + mss，不依赖 pywin32。
输入走 SendInput（前台），所以游戏必须在最前面；游戏以管理员身份运行时，本程序也必须以管理员身份运行，
否则 Windows 会拦掉发给游戏的按键。
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass

import mss
import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
shell32 = ctypes.WinDLL("shell32", use_last_error=True)

GAME_PROCESS = "PetitPlanet.exe"
GAME_CLASS = "UnityWndClass"


def set_dpi_aware() -> None:
    """让坐标都是物理像素（缩放 125%/150% 的屏幕上不然会点歪）。"""
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
    except (OSError, AttributeError):
        user32.SetProcessDPIAware()


def is_admin() -> bool:
    try:
        return bool(shell32.IsUserAnAdmin())
    except OSError:
        return False


def relaunch_as_admin() -> bool:
    """以管理员身份重新启动自己。成功发起返回 True（调用方应随后退出）。"""
    params = " ".join(f'"{a}"' for a in sys.argv)
    rc = shell32.ShellExecuteW(None, "runas", sys.executable, params, None, 1)
    return rc > 32


# ---------------------------------------------------------------- 窗口


@dataclass(frozen=True)
class GameWindow:
    hwnd: int
    left: int  # 客户区左上角的屏幕坐标
    top: int
    width: int
    height: int


def _process_name(pid: int) -> str:
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1]
        return ""
    finally:
        kernel32.CloseHandle(handle)


def find_game_window(titles: list[str]) -> int | None:
    """找星布谷地窗口：Unity 窗口类 + 进程名是 PetitPlanet.exe，或标题在 titles 里。"""
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd: int, _: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        if cls.value != GAME_CLASS:
            return True
        title = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, title, 256)
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if title.value in titles or _process_name(pid.value).lower() == GAME_PROCESS.lower():
            found.append(hwnd)
            return False
        return True

    user32.EnumWindows(callback, 0)
    return found[0] if found else None


def window_geometry(hwnd: int) -> GameWindow | None:
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    origin = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    return GameWindow(hwnd, origin.x, origin.y, rect.right, rect.bottom)


def is_foreground(hwnd: int) -> bool:
    return user32.GetForegroundWindow() == hwnd


def is_minimized(hwnd: int) -> bool:
    return bool(user32.IsIconic(hwnd))


# ---------------------------------------------------------------- 截图


class ScreenCapture:
    """用 mss 截游戏客户区。游戏要在前台、没被别的窗口挡住。"""

    def __init__(self) -> None:
        self._local = threading.local()

    def grab(self, win: GameWindow) -> np.ndarray:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        shot = sct.grab({"left": win.left, "top": win.top, "width": win.width, "height": win.height})
        return np.ascontiguousarray(np.asarray(shot)[:, :, :3])  # BGRA → BGR


# ---------------------------------------------------------------- 键鼠（SendInput）

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004

VK_SPACE = 0x20
VK_F = 0x46
VK_ESCAPE = 0x1B


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


def _send(*inputs: INPUT) -> None:
    arr = (INPUT * len(inputs))(*inputs)
    user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))


def _key(vk: int, up: bool) -> INPUT:
    scan = user32.MapVirtualKeyW(vk, 0)
    return INPUT(INPUT_KEYBOARD, _INPUTUNION(ki=KEYBDINPUT(vk, scan, KEYEVENTF_KEYUP if up else 0, 0, 0)))


def _mouse(flags: int) -> INPUT:
    return INPUT(INPUT_MOUSE, _INPUTUNION(mi=MOUSEINPUT(0, 0, 0, flags, 0, 0)))


class SendInputSink:
    """把自动对话的「按键 / 点击」发给游戏。坐标是游戏画面（客户区）坐标。"""

    def __init__(self, get_window: Callable[[], GameWindow | None]) -> None:
        self._get_window = get_window

    def press_key(self, vk: int) -> None:
        _send(_key(vk, False))
        time.sleep(0.03)
        _send(_key(vk, True))

    def click(self, x: int, y: int) -> None:
        win = self._get_window()
        if win is None:
            return
        old = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(old))
        user32.SetCursorPos(win.left + x, win.top + y)
        time.sleep(0.03)
        _send(_mouse(MOUSEEVENTF_LEFTDOWN))
        time.sleep(0.05)
        _send(_mouse(MOUSEEVENTF_LEFTUP))
        time.sleep(0.03)
        # 点完把鼠标放回原处，少打扰玩家
        user32.SetCursorPos(old.x, old.y)


# ---------------------------------------------------------------- 全局热键

MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_FKEYS = {f"F{i}": 0x6F + i for i in range(1, 13)}


def parse_hotkey(text: str) -> tuple[int, int]:
    """'F10' / 'Ctrl+Alt+K' → (modifiers, vk)。"""
    mods = 0
    vk = 0
    for part in (p.strip().upper() for p in text.split("+")):
        if part in ("CTRL", "CONTROL"):
            mods |= 0x2
        elif part == "ALT":
            mods |= 0x1
        elif part == "SHIFT":
            mods |= 0x4
        elif part in _FKEYS:
            vk = _FKEYS[part]
        elif len(part) == 1 and part.isalnum():
            vk = ord(part)
        else:
            raise ValueError(f"不认识的热键：{text}")
    if not vk:
        raise ValueError(f"热键里没有按键：{text}")
    return mods, vk


class HotkeyThread(threading.Thread):
    """在自己的线程里 RegisterHotKey + 消息循环，按下热键就调 callback。"""

    def __init__(self, hotkey: str, callback: Callable[[], None]) -> None:
        super().__init__(daemon=True, name="hotkey")
        self.mods, self.vk = parse_hotkey(hotkey)
        self.callback = callback
        self.thread_id = 0
        self.ok = threading.Event()
        self.failed = False

    def run(self) -> None:
        self.thread_id = kernel32.GetCurrentThreadId()
        if not user32.RegisterHotKey(None, 1, self.mods | MOD_NOREPEAT, self.vk):
            self.failed = True
            self.ok.set()
            return
        self.ok.set()
        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY:
                    self.callback()
        finally:
            user32.UnregisterHotKey(None, 1)

    def stop(self) -> None:
        if self.thread_id:
            user32.PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0)
