"""热键文字和按键码之间的转换，以及在设置窗口里「按下新热键」时哪些键能用。

热键用 Windows 的 RegisterHotKey 注册：注册了的组合键在整个系统里都会被拦下来，别的程序收不到。
所以单独的字母 / 数字 / 空格这种平时打字要用的键不能当热键，必须搭配 Ctrl / Alt / Win。
"""

from __future__ import annotations

from dataclasses import dataclass

MOD_ALT = 0x1
MOD_CONTROL = 0x2
MOD_SHIFT = 0x4
MOD_WIN = 0x8

# 显示顺序：Ctrl+Alt+Shift+Win+键
_MOD_NAMES = [(MOD_CONTROL, "Ctrl"), (MOD_ALT, "Alt"), (MOD_SHIFT, "Shift"), (MOD_WIN, "Win")]
_MOD_ALIASES = {"CTRL": MOD_CONTROL, "CONTROL": MOD_CONTROL, "ALT": MOD_ALT, "SHIFT": MOD_SHIFT, "WIN": MOD_WIN}

# 按键名 → 虚拟键码
_KEYS: dict[str, int] = {
    "Backspace": 0x08,
    "Tab": 0x09,
    "Enter": 0x0D,
    "Pause": 0x13,
    "Esc": 0x1B,
    "Space": 0x20,
    "PageUp": 0x21,
    "PageDown": 0x22,
    "End": 0x23,
    "Home": 0x24,
    "Left": 0x25,
    "Up": 0x26,
    "Right": 0x27,
    "Down": 0x28,
    "Insert": 0x2D,
    "Delete": 0x2E,
    **{chr(c): c for c in range(ord("0"), ord("9") + 1)},
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{f"Num{i}": 0x60 + i for i in range(10)},
    **{f"F{i}": 0x6F + i for i in range(1, 25)},
}
_NAMES = {vk: name for name, vk in _KEYS.items()}
_UPPER = {name.upper(): vk for name, vk in _KEYS.items()}

# 只是修饰键（Shift / Ctrl / Alt / 左右 Win 等），按下时还在等真正的键
_MODIFIER_VKS = {0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5}
# 单独按下表示「清空热键」
_CLEAR_VKS = {0x1B, 0x08, 0x2E}  # Esc / Backspace / Delete
# 不搭配修饰键就不能用：打字要用的键
_TYPING_VKS = {0x09, 0x0D, 0x20} | set(range(0x30, 0x3A)) | set(range(0x41, 0x5B)) | set(range(0x60, 0x6A))
VK_F12 = 0x7B
# 这些键注册不了全局热键（F12 是 Windows 留给调试器的）：改成热键线程每隔一会儿看一次按键状态。
# 这样不会把键拦下来，游戏照样收得到
WATCHED_VKS = frozenset({VK_F12})
VK_PAUSE = 0x13
# BetterPP 自己会按的键（F2 活动中心、F5 街市导览、Esc 关界面）：按键模拟出来的也会触发全局热键，
# 设成热键的话每日一条龙按 F2 会把自己停了，游戏也收不到这个键
_GAME_VKS = {0x1B: "关界面", 0x71: "打开活动中心", 0x74: "打开街市导览"}


def key_name(vk: int) -> str | None:
    return _NAMES.get(vk)


def format_hotkey(mods: int, vk: int) -> str:
    """(修饰键, 键码) → 「Ctrl+Alt+K」。"""
    parts = [name for bit, name in _MOD_NAMES if mods & bit]
    parts.append(_NAMES.get(vk, f"0x{vk:02X}"))
    return "+".join(parts)


def parse_hotkey(text: str) -> tuple[int, int]:
    """「F10」/「Ctrl+Alt+K」→ (修饰键, 键码)。不认识或者没有主键时抛 ValueError。"""
    mods = 0
    vk = 0
    for part in (p.strip().upper() for p in text.split("+")):
        if part in _MOD_ALIASES:
            mods |= _MOD_ALIASES[part]
        elif part in _UPPER and not vk:
            vk = _UPPER[part]
        else:
            raise ValueError(f"不认识的热键：{text}")
    if not vk:
        raise ValueError(f"热键里没有按键：{text}")
    return mods, vk


def hotkey_problem(mods: int, vk: int) -> str | None:
    """这个组合能不能当全局热键；不能的话返回原因。"""
    name = format_hotkey(mods, vk)
    if vk == VK_PAUSE and mods & MOD_CONTROL:
        return "按着 Ctrl 时 Pause 键会变成 Break 键，Ctrl+Pause 收不到，请换一个"
    if vk in _TYPING_VKS and not mods & (MOD_CONTROL | MOD_ALT | MOD_WIN):
        return f"{name} 平时打字要用，要搭配 Ctrl、Alt 或 Win"
    if vk in _GAME_VKS and not mods:
        return f"{name} BetterPP 自己会按（{_GAME_VKS[vk]}），请换一个，或者搭配 Ctrl、Alt、Shift、Win"
    return None


def check_hotkey(text: str) -> str | None:
    """设置文件里的热键文字能不能用；空字符串（不设）算能用。不能用时返回原因。"""
    if not text.strip():
        return None
    try:
        mods, vk = parse_hotkey(text)
    except ValueError as e:
        return str(e)
    return hotkey_problem(mods, vk)


@dataclass(frozen=True)
class Recorded:
    """在设置窗口里按下一个键的结果。"""

    kind: str  # wait（只按了修饰键，继续等）/ clear（清空）/ set（设成 text）/ reject（不能用，原因在 message）
    text: str = ""
    message: str = ""


def record_key(vk: int, mods: int) -> Recorded:
    """设置窗口里录热键：按下的键码 + 当时按着的修饰键 → 怎么处理。"""
    if vk in _MODIFIER_VKS:
        return Recorded("wait")
    if vk in _CLEAR_VKS and not mods:
        return Recorded("clear")
    if vk not in _NAMES:
        return Recorded("reject", message="不支持这个键，请换一个（F1-F24、字母、数字、方向键等）")
    problem = hotkey_problem(mods, vk)
    if problem:
        return Recorded("reject", message=problem)
    return Recorded("set", text=format_hotkey(mods, vk))
