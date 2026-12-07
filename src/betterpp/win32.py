"""Windows 相关：找游戏窗口、截图、模拟键鼠、管理员权限、全局热键。

只用 ctypes + mss，不依赖 pywin32。
输入走 SendInput（前台），所以游戏必须在最前面；游戏以管理员身份运行时，本程序也必须以管理员身份运行，
否则 Windows 会拦掉发给游戏的按键。
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass

import mss
import numpy as np

from betterpp import hotkey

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


def relaunch_params(argv: list[str]) -> str:
    """以管理员重启时传给 python.exe 的参数。

    一律用 -m betterpp 启动：用 uv run betterpp 启动时 sys.argv[0] 是一个不带 .exe 的不存在路径，
    直接拿它当脚本会立刻报错退出。
    """
    return subprocess.list2cmdline(["-m", "betterpp", *argv[1:]])


class SHELLEXECUTEINFOW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("fMask", wintypes.ULONG),
        ("hwnd", wintypes.HWND),
        ("lpVerb", wintypes.LPCWSTR),
        ("lpFile", wintypes.LPCWSTR),
        ("lpParameters", wintypes.LPCWSTR),
        ("lpDirectory", wintypes.LPCWSTR),
        ("nShow", ctypes.c_int),
        ("hInstApp", wintypes.HINSTANCE),
        ("lpIDList", ctypes.c_void_p),
        ("lpClass", wintypes.LPCWSTR),
        ("hkeyClass", wintypes.HKEY),
        ("dwHotKey", wintypes.DWORD),
        ("hIconOrMonitor", wintypes.HANDLE),
        ("hProcess", wintypes.HANDLE),
    ]


SEE_MASK_NOCLOSEPROCESS = 0x40
STILL_ACTIVE = 259


def relaunch_as_admin() -> bool:
    """以管理员身份重新启动自己。新进程 1.5 秒后还在运行才返回 True（调用方这时再退出）。"""
    info = SHELLEXECUTEINFOW()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = SEE_MASK_NOCLOSEPROCESS
    info.lpVerb = "runas"
    info.lpFile = sys.executable
    info.lpParameters = relaunch_params(sys.argv)
    info.lpDirectory = os.getcwd()
    info.nShow = 1
    if not shell32.ShellExecuteExW(ctypes.byref(info)) or not info.hProcess:
        return False  # 用户在 UAC 弹窗点了「否」等
    try:
        kernel32.WaitForSingleObject(info.hProcess, 1500)
        code = wintypes.DWORD()
        kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(info.hProcess)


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


def bring_to_front(hwnd: int) -> bool:
    """把窗口放到前台（最小化了先还原）。Windows 不一定答应，返回是否成功。"""
    if user32.IsIconic(hwnd):
        # 用异步版：游戏刚启动时窗口可能好几秒不响应，同步版会一直等着，截图循环就卡住了
        user32.ShowWindowAsync(hwnd, 9)  # SW_RESTORE
    return bool(user32.SetForegroundWindow(hwnd))


def process_running(name: str) -> bool:
    """有没有叫 name（如 PetitPlanet.exe）的进程在运行。窗口还没出来的那几秒也算。"""
    psapi = ctypes.WinDLL("psapi")
    pids = (wintypes.DWORD * 4096)()
    needed = wintypes.DWORD()
    if not psapi.EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(needed)):
        return False
    count = needed.value // ctypes.sizeof(wintypes.DWORD)
    return any(_process_name(pid).lower() == name.lower() for pid in pids[:count] if pid)


def start_program(path: str, directory: str) -> bool:
    """启动程序（工作目录设成 directory）。游戏要管理员权限而本程序不是管理员时，会弹 UAC，点「否」返回 False。"""
    shell32.ShellExecuteW.restype = ctypes.c_void_p
    result = shell32.ShellExecuteW(None, "open", path, None, directory, 1)  # SW_SHOWNORMAL
    return (result or 0) > 32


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
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120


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


def _mouse(flags: int, data: int = 0) -> INPUT:
    # mouseData 是 DWORD：往下滚的负数按补码放进去
    return INPUT(INPUT_MOUSE, _INPUTUNION(mi=MOUSEINPUT(0, 0, data & 0xFFFFFFFF, flags, 0, 0)))


class SendInputSink:
    """把自动对话的「按键 / 点击」发给游戏。坐标是游戏画面（客户区）坐标。

    SendInput 发给的是当前前台窗口，所以每次真正按下前都用 can_send 再查一次
    （游戏还在前台、自动对话还开着）：识别 / OCR 期间玩家切走了窗口，按键也不会落到别的程序里。
    """

    def __init__(self, get_window: Callable[[], GameWindow | None], can_send: Callable[[], bool]) -> None:
        self._get_window = get_window
        self._can_send = can_send

    def press_key(self, vk: int) -> bool:
        if not self._can_send():
            return False
        _send(_key(vk, False))
        time.sleep(0.03)
        _send(_key(vk, True))  # 按下了就一定松开，不管中途状态
        return True

    def click(self, x: int, y: int) -> bool:
        win = self._get_window()
        if win is None or not self._can_send():
            return False
        old = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(old))
        user32.SetCursorPos(win.left + x, win.top + y)
        time.sleep(0.03)
        if not self._can_send():
            user32.SetCursorPos(old.x, old.y)
            return False
        _send(_mouse(MOUSEEVENTF_LEFTDOWN))
        time.sleep(0.05)
        _send(_mouse(MOUSEEVENTF_LEFTUP))
        # 游戏每帧才读一次输入，松开后马上把鼠标挪回去，游戏可能在挪回去的位置读到松开，点击就丢了。
        # 多等几帧再放回原处。
        time.sleep(0.15)
        user32.SetCursorPos(old.x, old.y)
        return True

    def scroll(self, x: int, y: int, notches: int) -> bool:
        """鼠标移到 (x, y) 滚动滚轮，notches 为负 = 往下滚。"""
        win = self._get_window()
        if win is None or not self._can_send():
            return False
        old = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(old))
        user32.SetCursorPos(win.left + x, win.top + y)
        time.sleep(0.05)
        if self._can_send():
            _send(_mouse(MOUSEEVENTF_WHEEL, notches * WHEEL_DELTA))
            time.sleep(0.15)
            sent = True
        else:
            sent = False
        user32.SetCursorPos(old.x, old.y)
        return sent


# ---------------------------------------------------------------- 全局热键

MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_NOREMOVE = 0x0000

VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_LWIN = 0x5B
VK_RWIN = 0x5C


def modifier_state() -> int:
    """现在按着哪些修饰键（hotkey.MOD_* 的组合）。"""

    def down(vk: int) -> bool:
        return bool(user32.GetKeyState(vk) & 0x8000)

    mods = 0
    if down(VK_CONTROL):
        mods |= hotkey.MOD_CONTROL
    if down(VK_MENU):
        mods |= hotkey.MOD_ALT
    if down(VK_SHIFT):
        mods |= hotkey.MOD_SHIFT
    if down(VK_LWIN) or down(VK_RWIN):
        mods |= hotkey.MOD_WIN
    return mods


class HotkeyThread(threading.Thread):
    """在自己的线程里注册几个全局热键 + 消息循环，按下哪个就调哪个的回调。

    bindings：{名字: (热键文字, 回调)}，热键文字为空的跳过。labels：名字 → 给人看的叫法（报错时用）。
    start() 之后等 ok 事件，再看 failures（{名字: 原因}）知道哪些没注册上。
    RegisterHotKey 绑在调用它的线程上，所以注册、消息循环、注销都在这个线程里做；
    要换热键就 stop() 掉整个线程再起一个新的。
    """

    def __init__(
        self,
        bindings: dict[str, tuple[str, Callable[[], None]]],
        on_error: Callable[[str], None] | None = None,
        retry_seconds: float = 3.0,
        labels: dict[str, str] | None = None,
    ) -> None:
        super().__init__(daemon=True, name="hotkey")
        self.on_error = on_error
        self.retry_seconds = retry_seconds
        self.thread_id = 0
        self.ok = threading.Event()
        self._started = threading.Event()
        self._quit = threading.Event()
        labels = labels or {}
        self.failures: dict[str, str] = {}
        # (名字, 修饰键, 键码, 回调)
        self._keys: list[tuple[str, int, int, Callable[[], None]]] = []
        seen: dict[tuple[int, int], str] = {}
        for name, (text, callback) in bindings.items():
            if not text.strip():
                continue
            problem = hotkey.check_hotkey(text)
            if problem:
                self.failures[name] = problem
                continue
            mods, vk = hotkey.parse_hotkey(text)
            if (mods, vk) in seen:
                other = seen[(mods, vk)]
                self.failures[name] = f"和「{labels.get(other, other)}」的热键重复"
                continue
            seen[(mods, vk)] = name
            self._keys.append((name, mods, vk, callback))

    def run(self) -> None:
        msg = wintypes.MSG()
        # 先让系统给这个线程建好消息队列，stop() 发来的退出消息才不会丢（没有队列时 PostThreadMessage 会失败）
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)
        self.thread_id = kernel32.GetCurrentThreadId()
        self._started.set()
        registered: list[int] = []
        # 以管理员重启时，旧进程可能还没放掉这些热键：没注册上的多试几秒（stop() 了就不试了）
        pending = list(enumerate(self._keys, start=1))
        deadline = time.monotonic() + self.retry_seconds
        while pending and not self._quit.is_set():
            still: list[tuple[int, tuple[str, int, int, Callable[[], None]]]] = []
            for hid, key in pending:
                if user32.RegisterHotKey(None, hid, key[1] | MOD_NOREPEAT, key[2]):
                    registered.append(hid)
                else:
                    still.append((hid, key))
            pending = still
            if pending and time.monotonic() >= deadline:
                for _, key in pending:
                    self.failures[key[0]] = "注册失败，可能被别的程序占用了"
                break
            if pending:
                self._quit.wait(0.2)
        callbacks = {hid: self._keys[hid - 1][3] for hid in registered}
        self.ok.set()
        try:
            while not self._quit.is_set() and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam in callbacks:
                    # 回调出错不能让线程退出，否则热键从此失灵
                    try:
                        callbacks[msg.wParam]()
                    except Exception as e:  # noqa: BLE001
                        if self.on_error:
                            self.on_error(f"热键处理出错：{e!r}")
        finally:
            for hid in registered:
                user32.UnregisterHotKey(None, hid)

    def stop(self) -> None:
        """让线程退出（热键随之注销）。不会卡住：还在重试注册的话直接停下。"""
        self._quit.set()
        if not self.is_alive():
            return
        self._started.wait(5)
        if self.thread_id:
            user32.PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0)
