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


def relaunch_params(argv: list[str], frozen: bool = False) -> str:
    """以管理员重启时的命令行参数。

    打包成 BetterPP.exe（frozen）时 sys.executable 就是程序本身，只要原样带上后面的参数。
    源码运行时 sys.executable 是 python.exe，一律用 -m betterpp 启动：用 uv run betterpp 启动时
    sys.argv[0] 是一个不带 .exe 的不存在路径，直接拿它当脚本会立刻报错退出。
    """
    if frozen:
        return subprocess.list2cmdline(argv[1:])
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
    info.lpParameters = relaunch_params(sys.argv, frozen=getattr(sys, "frozen", False))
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


def foreground_is_game_or_self() -> bool:
    """前台窗口是不是游戏或者 BetterPP 自己。

    F12 是看按键状态的，别的程序也收得到：浏览器里按 F12 是开发者工具、VS Code 里是跳到定义。
    这时不该把 BetterPP 拉到前面，所以只在游戏或 BetterPP 在前台时才处理。
    """
    fg = user32.GetForegroundWindow()
    if not fg:
        return False
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
    return pid.value == os.getpid() or _process_name(pid.value).lower() == GAME_PROCESS.lower()


def is_minimized(hwnd: int) -> bool:
    return bool(user32.IsIconic(hwnd))


def bring_to_front(hwnd: int) -> bool:
    """把窗口放到前台（最小化了先还原）。Windows 不一定答应，返回是否成功。"""
    if user32.IsIconic(hwnd):
        # 用异步版：游戏刚启动时窗口可能好几秒不响应，同步版会一直等着，截图循环就卡住了
        user32.ShowWindowAsync(hwnd, 9)  # SW_RESTORE
    return bool(user32.SetForegroundWindow(hwnd))


def force_foreground(hwnd: int) -> bool:
    """把自己的窗口放到前台，别的程序（游戏）在前台时也行。

    Windows 一般不让后台程序抢前台（只会在任务栏闪一下）。F12 是看按键状态的、不是系统热键，拿不到这个许可：
    先把自己的输入线程挂到前台窗口的线程上，再放到前台，放完马上解开。
    前台窗口没响应（游戏在加载）时不挂：挂上以后切前台要等它处理消息，界面会跟着卡住。这时只能试一下，多半只闪任务栏。
    """
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    fg = user32.GetForegroundWindow()
    if fg == hwnd:
        return True
    fg_thread = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    me = kernel32.GetCurrentThreadId()
    hung = bool(fg and user32.IsHungAppWindow(fg))
    attached = bool(fg_thread and fg_thread != me and not hung and user32.AttachThreadInput(me, fg_thread, True))
    try:
        user32.BringWindowToTop(hwnd)
        return bool(user32.SetForegroundWindow(hwnd))
    finally:
        if attached:
            user32.AttachThreadInput(me, fg_thread, False)


# 日志浮窗用：盖在游戏上面、不抢焦点，而且 BetterPP 自己截图时截不到它（不挡识别）
WDA_EXCLUDEFROMCAPTURE = 0x11
HWND_TOPMOST = -1
SWP_NOACTIVATE = 0x0010
_set_display_affinity = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.DWORD, use_last_error=True)(
    ("SetWindowDisplayAffinity", user32)
)
_get_display_affinity = ctypes.WINFUNCTYPE(
    wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.DWORD), use_last_error=True
)(("GetWindowDisplayAffinity", user32))
_set_window_pos = ctypes.WINFUNCTYPE(
    wintypes.BOOL,
    wintypes.HWND,
    wintypes.HWND,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.UINT,
    use_last_error=True,
)(("SetWindowPos", user32))


# Windows 10 2004（build 19041）以前，WDA_EXCLUDEFROMCAPTURE 会被当成 WDA_MONITOR：调用照样成功，
# 但窗口在截图里变成一块黑的（会挡住识别），所以旧系统直接当作不支持
EXCLUDE_FROM_CAPTURE_BUILD = 19041


_window_from_point = ctypes.WINFUNCTYPE(wintypes.HWND, wintypes.POINT)(("WindowFromPoint", user32))
_get_ancestor = ctypes.WINFUNCTYPE(wintypes.HWND, wintypes.HWND, wintypes.UINT)(("GetAncestor", user32))
GA_ROOT = 2
VK_TAB = 0x09


def key_held(vk: int) -> bool:
    """这个键现在是不是按着（实际按着的，不分哪个线程）。"""
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def system_keys_held() -> bool:
    """按着 Ctrl / Alt / Win 吗。这时候再发 Tab 会变成 Alt+Tab 之类的系统快捷键，点鼠标也会变成 Alt+点击。
    Shift 不算：跑步时可能一直按着。"""
    return any(key_held(vk) for vk in (0x11, 0x12, 0x5B, 0x5C))  # Ctrl、Alt、左右 Win


def cursor_over(hwnd: int) -> bool:
    """鼠标现在是不是在这个窗口上（左键点下去会落到它身上）。"""
    pt = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(pt)):
        return False
    under = _window_from_point(pt)
    return bool(under) and _get_ancestor(under, GA_ROOT) == hwnd


def exclude_from_capture(hwnd: int) -> bool:
    """让窗口在截图 / 录屏里看不到（人眼照样看得到）。系统太旧或没设上返回 False。"""
    if sys.getwindowsversion().build < EXCLUDE_FROM_CAPTURE_BUILD:
        return False
    if not _set_display_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
        return False
    got = wintypes.DWORD()
    return bool(_get_display_affinity(hwnd, ctypes.byref(got))) and got.value == WDA_EXCLUDEFROMCAPTURE


def place_topmost(hwnd: int, x: int, y: int, width: int, height: int) -> bool:
    """把窗口放到最上层的这个位置（物理像素），不激活它。"""
    return bool(_set_window_pos(hwnd, HWND_TOPMOST, x, y, width, height, SWP_NOACTIVATE))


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
KEYEVENTF_UNICODE = 0x0004
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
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


def _mouse(flags: int, data: int = 0, dx: int = 0, dy: int = 0) -> INPUT:
    # mouseData 是 DWORD：往下滚的负数按补码放进去。dx / dy 是相对移动（配 MOUSEEVENTF_MOVE）
    return INPUT(INPUT_MOUSE, _INPUTUNION(mi=MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, 0)))


class SendInputSink:
    """把自动对话的「按键 / 点击」发给游戏。坐标是游戏画面（客户区）坐标。

    SendInput 发给的是当前前台窗口，所以每次真正按下前都用 can_send 再查一次
    （游戏还在前台、自动对话还开着）：识别 / OCR 期间玩家切走了窗口，按键也不会落到别的程序里。
    """

    def __init__(self, get_window: Callable[[], GameWindow | None], can_send: Callable[[], bool]) -> None:
        self._get_window = get_window
        self._can_send = can_send
        self.can_send = can_send  # 现在发得出按键吗（游戏在前台、没叫停）
        self._left_held = False  # left_down 按下了还没 left_up
        self._right_held = False  # right_down 按下了还没 right_up
        self._keys_held: set[int] = set()  # key_down 按下了还没 key_up 的键

    def press_key(self, vk: int) -> bool:
        if not self._can_send():
            return False
        _send(_key(vk, False))
        time.sleep(0.03)
        _send(_key(vk, True))  # 按下了就一定松开，不管中途状态
        return True

    def hold_key(self, vk: int, seconds: float) -> bool:
        """按住 seconds 秒再松开。按住期间每 20ms 查一次 can_send：游戏切走了、功能关了、程序要退出了就马上松开。

        在调用的线程里等（截图循环会停这么久）：松开写在 finally 里，不管怎么结束都一定松开，不会留下按死的键。
        按满了返回 True；没按下去或中途松开返回 False。
        """
        if not self._can_send():
            return False
        _send(_key(vk, False))
        try:
            return self._wait(seconds)
        finally:
            _send(_key(vk, True))

    def key_down(self, vk: int) -> bool:
        """按下不松（走路、跑步用）。已经按着就不再发。一定要配 key_up / release_all。"""
        if vk in self._keys_held:
            return True
        if not self._can_send():
            return False
        _send(_key(vk, False))
        self._keys_held.add(vk)
        return True

    def key_up(self, vk: int) -> None:
        """松开 key_down 按下的键（不管现在能不能发，按着的键一定要松开）。"""
        if vk in self._keys_held:
            self._keys_held.discard(vk)
            _send(_key(vk, True))

    def release_all(self) -> None:
        """松开所有 key_down 按着的键和左键、右键：停下 / 出错时调，不留按死的键。"""
        for vk in list(self._keys_held):
            self.key_up(vk)
        self.left_up()
        self.right_up()

    def move_relative(self, dx: int, dy: int) -> bool:
        """鼠标相对移动（转视角、按住左键时挪准星）：dx 正 = 往右，dy 正 = 往下。"""
        if not self._can_send():
            return False
        _send(_mouse(MOUSEEVENTF_MOVE, 0, int(dx), int(dy)))
        return True

    def _wait(self, seconds: float) -> bool:
        """等 seconds 秒，每 20ms 查一次 can_send；中途不能发了返回 False。"""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            time.sleep(min(0.02, left))
            if not self._can_send():
                return False
        return True

    def input_busy(self) -> bool:
        """玩家正按着 Ctrl / Alt / Win 或 Tab（工具轮盘开着）：这时候不发 Tab、不点左键，等松开再说。"""
        return system_keys_held() or key_held(VK_TAB)

    def left_click(self) -> bool:
        """在鼠标现在的位置点一下左键（游戏里鼠标是藏起来的，左键 = 用手上的工具）。一定会松开。

        左键会落到鼠标下面的窗口上，不一定是前台窗口：鼠标不在游戏上（按 Alt 放出了鼠标、挪到别的窗口上）就不点。
        """
        win = self._get_window()
        if win is None or not self._can_send() or self.input_busy() or not cursor_over(win.hwnd):
            return False
        _send(_mouse(MOUSEEVENTF_LEFTDOWN))
        try:
            time.sleep(0.05)
        finally:
            _send(_mouse(MOUSEEVENTF_LEFTUP))
        return True

    def left_down(self) -> bool:
        """按下左键不松开（自动钓鱼拉线用），已经按着就什么都不发。条件和 left_click 一样，不能按时返回 False。

        按下以后一定要配一个 left_up（写在 finally 里）。
        """
        win = self._get_window()
        if win is None or not self._can_send() or self.input_busy() or not cursor_over(win.hwnd):
            return False
        if not self._left_held:
            _send(_mouse(MOUSEEVENTF_LEFTDOWN))
            self._left_held = True
        return True

    def left_up(self) -> None:
        """松开 left_down 按下的左键（没按着就什么都不发，不会去松开玩家自己按的左键）。"""
        if self._left_held:
            self._left_held = False
            _send(_mouse(MOUSEEVENTF_LEFTUP))

    def right_down(self) -> bool:
        """按下右键不松开（建造时拖着转镜头用），条件和 left_down 一样。一定要配 right_up / release_all。"""
        win = self._get_window()
        if win is None or not self._can_send() or self.input_busy() or not cursor_over(win.hwnd):
            return False
        if not self._right_held:
            _send(_mouse(MOUSEEVENTF_RIGHTDOWN))
            self._right_held = True
        return True

    def right_up(self) -> None:
        """松开 right_down 按下的右键（没按着就什么都不发）。"""
        if self._right_held:
            self._right_held = False
            _send(_mouse(MOUSEEVENTF_RIGHTUP))

    def wheel(self, delta: int) -> bool:
        """在鼠标现在的位置滚一下（一格 = 120，负 = 往下）。滚轮会落到鼠标下面的窗口上，不在游戏上就不滚。"""
        win = self._get_window()
        if win is None or not self._can_send() or not cursor_over(win.hwnd):
            return False
        _send(_mouse(MOUSEEVENTF_WHEEL, int(delta)))
        return True

    def cursor(self) -> tuple[int, int] | None:
        """鼠标在游戏画面里的位置；不在画面里返回 None。"""
        win = self._get_window()
        if win is None:
            return None
        at = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(at))
        x, y = at.x - win.left, at.y - win.top
        return (x, y) if 0 <= x < win.width and 0 <= y < win.height else None

    def press_cancel(self, vk: int) -> bool:
        """按一下「取消」键。叫停以后也发（手上拖着的花要先收回，直接松开左键就种下去了），但游戏一定要在前台。"""
        win = self._get_window()
        if win is None or not is_foreground(win.hwnd):
            return False
        _send(_key(vk, False))
        time.sleep(0.03)
        _send(_key(vk, True))
        return True

    def hold_left(self, seconds: float) -> bool:
        """按住左键 seconds 秒再松开（抛竿蓄力用）。中途不能发了马上松开，返回 False。"""
        if not self.left_down():
            return False
        try:
            return self._wait(seconds)
        finally:
            self.left_up()

    def wheel_select(self, vk: int, center: tuple[int, int], target: tuple[int, int]) -> bool:
        """按住 vk（Tab）打开工具轮盘，把鼠标从轮盘中心挪到 target（游戏画面坐标），再松开选中它。

        游戏可能看鼠标的移动方向（原始输入），也可能看鼠标停在哪：先分几步相对移动过去，最后再把鼠标放到 target 上。
        Tab 的松开写在 finally 里，一定会松开。中途不能发了（切走了 / 功能关了）返回 False。
        """
        win = self._get_window()
        if win is None or not self._can_send() or self.input_busy():
            return False
        _send(_key(vk, False))
        try:
            if not self._wait(0.35):  # 等轮盘弹出来
                return False
            steps = 6
            dx, dy = target[0] - center[0], target[1] - center[1]
            done_x = done_y = 0
            for i in range(1, steps + 1):
                step_x, step_y = round(dx * i / steps) - done_x, round(dy * i / steps) - done_y
                done_x, done_y = done_x + step_x, done_y + step_y
                _send(_mouse(MOUSEEVENTF_MOVE, dx=step_x, dy=step_y))
                time.sleep(0.02)
            user32.SetCursorPos(int(win.left + target[0]), int(win.top + target[1]))
            return self._wait(0.25)  # 让游戏看到选中了哪个
        finally:
            _send(_key(vk, True))

    def click(self, x: int, y: int) -> bool:
        win = self._get_window()
        if win is None or not self._can_send():
            return False
        old = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(old))
        user32.SetCursorPos(int(win.left + x), int(win.top + y))  # numpy 的整数 ctypes 转不了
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

    def move_to(self, x: int, y: int) -> bool:
        """鼠标移到窗口里的 (x, y)，不点、也不放回原处（砍树前把鼠标挪到画面里）。"""
        win = self._get_window()
        if win is None or not self._can_send():
            return False
        return bool(user32.SetCursorPos(int(win.left + x), int(win.top + y)))

    def scroll(self, x: int, y: int, notches: int) -> bool:
        """鼠标移到 (x, y) 滚动滚轮，notches 为负 = 往下滚。"""
        win = self._get_window()
        if win is None or not self._can_send():
            return False
        old = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(old))
        user32.SetCursorPos(int(win.left + x), int(win.top + y))  # numpy 的整数 ctypes 转不了
        time.sleep(0.05)
        if self._can_send():
            _send(_mouse(MOUSEEVENTF_WHEEL, notches * WHEEL_DELTA))
            time.sleep(0.15)
            sent = True
        else:
            sent = False
        user32.SetCursorPos(old.x, old.y)
        return sent

    def drag(self, x0: int, y0: int, x1: int, y1: int, seconds: float) -> bool:
        """按住左键从 (x0, y0) 拖到 (x1, y1)，拖 seconds 秒，到了停一下再松开（翻列表用）。"""
        win = self._get_window()
        if win is None or not self._can_send():
            return False
        old = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(old))
        user32.SetCursorPos(int(win.left + x0), int(win.top + y0))
        time.sleep(0.05)
        if not self._can_send():
            user32.SetCursorPos(old.x, old.y)
            return False
        _send(_mouse(MOUSEEVENTF_LEFTDOWN))
        steps = max(4, int(seconds / 0.02))
        try:
            for i in range(1, steps + 1):
                if not self._can_send():
                    return False
                x = x0 + (x1 - x0) * i / steps
                y = y0 + (y1 - y0) * i / steps
                user32.SetCursorPos(int(win.left + x), int(win.top + y))
                time.sleep(seconds / steps)
            time.sleep(0.3)  # 停一下再松开，列表不会顺着惯性滑走
            return True
        finally:
            _send(_mouse(MOUSEEVENTF_LEFTUP))
            time.sleep(0.05)
            user32.SetCursorPos(old.x, old.y)

    def type_text(self, text: str) -> bool:
        """一个字一个字打进当前输入框（Unicode 按键，不管输入法和键盘布局）。"""
        for ch in text:
            if not self._can_send():
                return False
            code = ord(ch)
            down = INPUT(INPUT_KEYBOARD, _INPUTUNION(ki=KEYBDINPUT(0, code, KEYEVENTF_UNICODE, 0, 0)))
            up = INPUT(INPUT_KEYBOARD, _INPUTUNION(ki=KEYBDINPUT(0, code, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 0)))
            _send(down)
            time.sleep(0.02)
            _send(up)
            time.sleep(0.03)
        return True


# ---------------------------------------------------------------- 剪贴板、关窗口

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002
WM_CLOSE = 0x0010

kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
kernel32.GlobalLock.restype = wintypes.LPVOID
kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
user32.SetClipboardData.restype = wintypes.HANDLE
user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
user32.GetClipboardData.restype = wintypes.HANDLE
user32.GetClipboardData.argtypes = [wintypes.UINT]
user32.CountClipboardFormats.restype = ctypes.c_int
user32.EnumClipboardFormats.restype = wintypes.UINT
user32.EnumClipboardFormats.argtypes = [wintypes.UINT]
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]


def _open_clipboard() -> bool:
    for _ in range(10):  # 别的程序正开着剪贴板时稍等一下再试
        if user32.OpenClipboard(None):
            return True
        time.sleep(0.05)
    return False


def get_clipboard() -> str | None:
    """读剪贴板里的文字；没有文字或打不开返回 None。"""
    if not _open_clipboard():
        return None
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def clipboard_version() -> int:
    """剪贴板每变一次就换一个的编号。不用打开剪贴板，也不看内容。"""
    return int(user32.GetClipboardSequenceNumber())


def clipboard_has_data() -> bool:
    """剪贴板里有没有东西（文字、图片、文件都算）。不用打开剪贴板。"""
    return user32.CountClipboardFormats() > 0


# 只有这些格式的剪贴板是「纯文字」，存下文字就能原样放回去（CF_TEXT / CF_OEMTEXT / CF_UNICODETEXT / CF_LOCALE）
_PLAIN_TEXT_FORMATS = frozenset({1, 7, 13, 16})


def clipboard_is_plain_text() -> bool:
    """剪贴板里是不是只有文字（从 Word、网页复制的会带格式 / 图片，放回去时会丢）。打不开时返回 False。"""
    if not _open_clipboard():
        return False
    try:
        fmt = user32.EnumClipboardFormats(0)
        while fmt:
            if fmt not in _PLAIN_TEXT_FORMATS:
                return False
            fmt = user32.EnumClipboardFormats(fmt)
        return True
    finally:
        user32.CloseClipboard()


def clear_clipboard() -> bool:
    """清空剪贴板。"""
    if not _open_clipboard():
        return False
    try:
        return bool(user32.EmptyClipboard())
    finally:
        user32.CloseClipboard()


def set_clipboard(text: str) -> bool:
    """把文字放到剪贴板（游戏里点「粘贴」用）。"""
    data = ctypes.create_unicode_buffer(text)
    size = ctypes.sizeof(data)
    if not _open_clipboard():
        return False
    try:
        user32.EmptyClipboard()
        handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, size)
        if not handle:
            return False
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            kernel32.GlobalFree(handle)
            return False
        ctypes.memmove(ptr, data, size)
        kernel32.GlobalUnlock(handle)
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            kernel32.GlobalFree(handle)  # 没放进去，内存还归我们
            return False
        return True  # 放进去以后内存归剪贴板管，不能再释放
    finally:
        user32.CloseClipboard()


def close_window(hwnd: int) -> bool:
    """让窗口自己关掉（和点右上角 X 一样），不强行结束进程。"""
    return bool(user32.PostMessageW(hwnd, WM_CLOSE, 0, 0))


# ---------------------------------------------------------------- 全局热键

MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_NOREMOVE = 0x0000
PM_REMOVE = 0x0001
QS_ALLINPUT = 0x04FF
WATCH_INTERVAL_MS = 30  # 看按键状态的热键（F12）多久看一次

VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_LWIN = 0x5B
VK_RWIN = 0x5C


def modifier_state() -> int:
    """处理按键消息时按着哪些修饰键（hotkey.MOD_* 的组合）。

    读的是本线程按键消息对应的状态，给窗口线程录热键用。
    """
    return _modifiers(lambda vk: bool(user32.GetKeyState(vk) & 0x8000))


def modifiers_held() -> int:
    """键盘上现在实际按着哪些修饰键（hotkey.MOD_* 的组合），哪个线程调都准。"""
    return _modifiers(key_held)


def _modifiers(down: Callable[[int], bool]) -> int:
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
        # 注册不了、改成看按键状态的热键（F12）：(名字, 修饰键, 键码, 回调)
        self._watched: list[tuple[str, int, int, Callable[[], None]]] = []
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
            if vk in hotkey.WATCHED_VKS:
                self._watched.append((name, mods, vk, callback))
            else:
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
        # 看按键状态的热键：上一次看时是不是按着（一开始就按着的不算按下）
        was_down = [self._watched_down(mods, vk) for _, mods, vk, _ in self._watched]
        try:
            while not self._quit.is_set():
                if self._watched:
                    # 有要看按键状态的热键：最多等 WATCH_INTERVAL_MS 就醒来看一次，有消息也醒
                    user32.MsgWaitForMultipleObjects(0, None, False, WATCH_INTERVAL_MS, QS_ALLINPUT)
                    for i, (_, mods, vk, callback) in enumerate(self._watched):
                        down = self._watched_down(mods, vk)
                        if down and not was_down[i]:
                            self._call(callback)
                        was_down[i] = down
                    quit_seen = False
                    while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                        if msg.message == WM_QUIT:
                            quit_seen = True
                            break
                        if msg.message == WM_HOTKEY and msg.wParam in callbacks:
                            self._call(callbacks[msg.wParam])
                    if quit_seen:
                        break
                    continue
                if user32.GetMessageW(ctypes.byref(msg), None, 0, 0) <= 0:
                    break
                if msg.message == WM_HOTKEY and msg.wParam in callbacks:
                    self._call(callbacks[msg.wParam])
        finally:
            for hid in registered:
                user32.UnregisterHotKey(None, hid)

    @staticmethod
    def _watched_down(mods: int, vk: int) -> bool:
        """看按键状态的热键现在是不是按着：键按着，而且按着的修饰键正好是设的那几个。"""
        return key_held(vk) and modifiers_held() == mods

    def _call(self, callback: Callable[[], None]) -> None:
        # 回调出错不能让线程退出，否则热键从此失灵
        try:
            callback()
        except Exception as e:  # noqa: BLE001
            if self.on_error:
                self.on_error(f"热键处理出错：{e!r}")

    def stop(self) -> None:
        """让线程退出（热键随之注销）。不会卡住：还在重试注册的话直接停下。"""
        self._quit.set()
        if not self.is_alive():
            return
        self._started.wait(5)
        if self.thread_id:
            user32.PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0)
