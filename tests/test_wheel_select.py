"""SendInputSink.wheel_select / left_click：按住 Tab、挪鼠标、一定松开。不真的发按键。"""

import pytest

from betterpp import win32


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    events: list[tuple] = []
    monkeypatch.setattr(win32, "key_held", lambda vk: False)
    monkeypatch.setattr(win32, "cursor_over", lambda hwnd: True)
    monkeypatch.setattr(win32, "_key", lambda vk, up: ("key", vk, up))
    monkeypatch.setattr(win32, "_mouse", lambda flags, data=0, dx=0, dy=0: ("mouse", flags, dx, dy))
    monkeypatch.setattr(win32, "_send", lambda *inputs: events.extend(inputs))
    monkeypatch.setattr(win32.user32, "SetCursorPos", lambda x, y: events.append(("cursor", x, y)))
    return events


WIN = win32.GameWindow(1, 100, 50, 2560, 1440)


def test_wheel_select_moves_to_target_and_releases(sent: list) -> None:
    sink = win32.SendInputSink(lambda: WIN, lambda: True)
    assert sink.wheel_select(0x09, (1280, 720), (1510, 442)) is True
    assert sent[0] == ("key", 0x09, False) and sent[-1] == ("key", 0x09, True)
    moves = [e for e in sent if e[0] == "mouse"]
    assert all(e[1] == win32.MOUSEEVENTF_MOVE for e in moves)
    assert sum(e[2] for e in moves) == 230 and sum(e[3] for e in moves) == -278
    assert ("cursor", 100 + 1510, 50 + 442) in sent


def test_wheel_select_released_when_interrupted(sent: list) -> None:
    calls = {"n": 0}

    def can_send() -> bool:
        calls["n"] += 1
        return calls["n"] < 3

    sink = win32.SendInputSink(lambda: WIN, can_send)
    assert sink.wheel_select(0x09, (1280, 720), (1510, 442)) is False
    assert sent == [("key", 0x09, False), ("key", 0x09, True)]  # 没挪鼠标就松开了


def test_wheel_select_needs_window(sent: list) -> None:
    assert win32.SendInputSink(lambda: None, lambda: True).wheel_select(0x09, (0, 0), (1, 1)) is False
    assert sent == []


def test_left_click_releases(sent: list) -> None:
    sink = win32.SendInputSink(lambda: WIN, lambda: True)
    assert sink.left_click() is True
    assert sent == [("mouse", win32.MOUSEEVENTF_LEFTDOWN, 0, 0), ("mouse", win32.MOUSEEVENTF_LEFTUP, 0, 0)]
    sent.clear()
    assert win32.SendInputSink(lambda: WIN, lambda: False).left_click() is False
    assert sent == []


@pytest.mark.parametrize("vk", [0x11, 0x12, 0x5B, 0x09])
def test_nothing_sent_while_player_holds_keys(sent: list, monkeypatch: pytest.MonkeyPatch, vk: int) -> None:
    """按着 Ctrl / Alt / Win（发 Tab 会变成 Alt+Tab）或 Tab（轮盘开着）：不发 Tab、不点左键。"""
    monkeypatch.setattr(win32, "key_held", lambda k: k == vk)
    sink = win32.SendInputSink(lambda: WIN, lambda: True)
    assert sink.input_busy()
    assert sink.wheel_select(0x09, (1280, 720), (1510, 442)) is False
    assert sink.left_click() is False
    assert sent == []


def test_shift_does_not_block(sent: list, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shift 不拦：跑步时可能一直按着。"""
    monkeypatch.setattr(win32, "key_held", lambda k: k == 0x10)
    assert win32.SendInputSink(lambda: WIN, lambda: True).left_click() is True


def test_no_click_when_cursor_is_off_the_game(sent: list, monkeypatch: pytest.MonkeyPatch) -> None:
    """左键落在鼠标下面的窗口上：鼠标不在游戏上（按 Alt 放出鼠标挪到别处）就不点。"""
    seen: list[int] = []
    monkeypatch.setattr(win32, "cursor_over", lambda hwnd: seen.append(hwnd) or False)
    assert win32.SendInputSink(lambda: WIN, lambda: True).left_click() is False
    assert sent == [] and seen == [WIN.hwnd]


def test_cursor_over_real_call() -> None:
    """真的调一次 Windows：不报错，返回 bool（hwnd 0 永远不是鼠标下面的窗口）。"""
    assert win32.cursor_over(0) is False


def test_move_to_only_when_it_can_send(sent: list) -> None:
    """砍树前把鼠标挪进画面：换算成屏幕坐标，不点；游戏不在前台就不动玩家的鼠标。"""
    win32.SendInputSink(lambda: WIN, lambda: True).move_to(640, 360)
    assert sent == [("cursor", 100 + 640, 50 + 360)]
    assert win32.SendInputSink(lambda: WIN, lambda: False).move_to(1, 1) is False
    assert win32.SendInputSink(lambda: None, lambda: True).move_to(1, 1) is False
    assert len(sent) == 1


def test_right_button_wheel_and_release(sent: list, monkeypatch: pytest.MonkeyPatch) -> None:
    """做菜翻列表、摆花转镜头用：右键停下时一定松开，鼠标不在游戏上就不滚。"""
    monkeypatch.setattr(win32, "cursor_over", lambda _hwnd: True)
    monkeypatch.setattr(win32.SendInputSink, "input_busy", lambda _self: False)
    sink = win32.SendInputSink(lambda: WIN, lambda: True)
    assert sink.right_down() and sink.right_down() and sink.wheel(-120)
    assert len(sent) == 2
    sink.release_all()
    sink.release_all()
    assert len(sent) == 3 and not sink._right_held
    monkeypatch.setattr(win32, "cursor_over", lambda _hwnd: False)
    assert not sink.right_down() and not sink.wheel(120) and len(sent) == 3


def test_cancel_key_still_goes_out_after_a_stop_but_only_to_the_game(
    sent: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """叫停时手上还拖着花：取消键照样发，可是游戏不在前台就不能发给别的程序。"""
    stopped = win32.SendInputSink(lambda: WIN, lambda: False)
    monkeypatch.setattr(win32, "is_foreground", lambda hwnd: hwnd == WIN.hwnd)
    assert not stopped.press_key(0x52) and stopped.press_cancel(0x52) and len(sent) == 2
    monkeypatch.setattr(win32, "is_foreground", lambda _hwnd: False)
    assert not stopped.press_cancel(0x52) and len(sent) == 2
