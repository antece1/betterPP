"""热键文字解析，以及设置窗口里录热键的规则。"""

import pytest

from betterpp import hotkey
from betterpp.hotkey import MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN, record_key


def test_parse_hotkey() -> None:
    assert hotkey.parse_hotkey("F10") == (0, 0x79)
    assert hotkey.parse_hotkey("Ctrl+Alt+K") == (MOD_CONTROL | MOD_ALT, ord("K"))
    assert hotkey.parse_hotkey("ctrl + shift + f24") == (MOD_CONTROL | MOD_SHIFT, 0x87)
    assert hotkey.parse_hotkey("Win+Num5") == (MOD_WIN, 0x65)
    assert hotkey.parse_hotkey("Alt+PageDown") == (MOD_ALT, 0x22)


@pytest.mark.parametrize("text", ["", "Ctrl", "Ctrl+Alt", "F99", "K+L", "Ctrl+?"])
def test_parse_hotkey_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        hotkey.parse_hotkey(text)


@pytest.mark.parametrize("text", ["F8", "Ctrl+Alt+K", "Shift+F1", "Win+Home", "Ctrl+Space"])
def test_format_roundtrip(text: str) -> None:
    assert hotkey.format_hotkey(*hotkey.parse_hotkey(text)) == text


def test_check_hotkey() -> None:
    assert hotkey.check_hotkey("") is None  # 不设
    assert hotkey.check_hotkey("F10") is None
    assert hotkey.check_hotkey("Ctrl+K") is None
    assert hotkey.check_hotkey("K")  # 单个字母会把打字拦掉
    assert hotkey.check_hotkey("Shift+K")
    assert hotkey.check_hotkey("F12") is None  # 注册不了，但会改成看按键状态
    assert hotkey.check_hotkey("Ctrl+Bogus")
    assert hotkey.check_hotkey("Ctrl+Pause")  # 按着 Ctrl 时 Pause 变成 Break，收不到
    assert hotkey.check_hotkey("Pause") is None
    # BetterPP 自己会按的键：单按不行（按键模拟出来的也会触发热键），搭配修饰键可以
    assert "自己会按" in (hotkey.check_hotkey("F2") or "")
    assert "自己会按" in (hotkey.check_hotkey("F5") or "")
    assert "自己会按" in (hotkey.check_hotkey("Esc") or "")
    assert hotkey.check_hotkey("Ctrl+F2") is None
    assert hotkey.check_hotkey("F3") is None


def test_record_modifier_only_waits() -> None:
    assert record_key(0x11, MOD_CONTROL).kind == "wait"  # 只按了 Ctrl
    assert record_key(0xA4, MOD_ALT).kind == "wait"  # 左 Alt


@pytest.mark.parametrize("vk", [0x1B, 0x08, 0x2E])
def test_record_clear(vk: int) -> None:
    assert record_key(vk, 0).kind == "clear"


def test_record_ctrl_delete_is_a_hotkey() -> None:
    r = record_key(0x2E, MOD_CONTROL)
    assert (r.kind, r.text) == ("set", "Ctrl+Delete")


@pytest.mark.parametrize(
    ("vk", "mods", "text"),
    [
        (0x77, 0, "F8"),
        (0x79, MOD_SHIFT, "Shift+F10"),
        (ord("K"), MOD_CONTROL | MOD_ALT, "Ctrl+Alt+K"),
        (0x21, 0, "PageUp"),
        (0x65, MOD_WIN, "Win+Num5"),
    ],
)
def test_record_set(vk: int, mods: int, text: str) -> None:
    r = record_key(vk, mods)
    assert (r.kind, r.text) == ("set", text)


@pytest.mark.parametrize(
    ("vk", "mods"),
    [
        (ord("K"), 0),  # 字母
        (ord("K"), MOD_SHIFT),  # Shift+字母就是大写字母
        (ord("5"), 0),
        (0x20, 0),  # 空格
        (0x0D, 0),  # 回车
        (0xBA, MOD_CONTROL),  # 分号这种符号键不支持
    ],
)
def test_record_reject(vk: int, mods: int) -> None:
    r = record_key(vk, mods)
    assert r.kind == "reject"
    assert r.message


def test_f12_is_watched_not_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    """F12 注册不了全局热键：看按键状态，按下去那一下调一次回调；按着别的修饰键不算；一开始就按着的不算。"""
    import threading
    import time

    from betterpp import win32

    state = {"down": True, "mods": 0}
    monkeypatch.setattr(win32, "key_held", lambda vk: vk == hotkey.VK_F12 and state["down"])
    monkeypatch.setattr(win32, "modifiers_held", lambda: state["mods"])
    calls: list[str] = []
    fired = threading.Event()

    def on_f12() -> None:
        calls.append("f12")
        fired.set()

    t = win32.HotkeyThread({"show": ("F12", on_f12)}, retry_seconds=0)
    t.start()
    assert t.ok.wait(3) and t.failures == {}

    def wait_cycles() -> None:
        time.sleep(win32.WATCH_INTERVAL_MS / 1000 * 4)

    wait_cycles()
    assert calls == []  # 启动时已经按着：不算
    state["down"] = False
    wait_cycles()
    state["down"] = True
    assert fired.wait(2) and calls == ["f12"]
    state["down"] = False
    state["mods"] = hotkey.MOD_SHIFT
    wait_cycles()
    state["down"] = True  # Shift+F12 不是设的热键
    wait_cycles()
    assert calls == ["f12"]
    t.stop()
    t.join(2)
    assert not t.is_alive()
