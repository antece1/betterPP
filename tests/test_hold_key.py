"""SendInputSink.hold_key：按下、按住、一定松开（中途被打断也松开）。不真的发按键。"""

import pytest

from betterpp import win32


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, bool]]:
    events: list[tuple[int, bool]] = []
    monkeypatch.setattr(win32, "_key", lambda vk, up: (vk, up))
    monkeypatch.setattr(win32, "_send", lambda *inputs: events.extend(inputs))
    return events


def test_holds_then_releases(sent: list) -> None:
    sink = win32.SendInputSink(lambda: None, lambda: True)
    assert sink.hold_key(0x46, 0.05) is True
    assert sent == [(0x46, False), (0x46, True)]


def test_not_pressed_when_cannot_send(sent: list) -> None:
    sink = win32.SendInputSink(lambda: None, lambda: False)
    assert sink.hold_key(0x46, 0.05) is False
    assert sent == []


def test_released_early_when_interrupted(sent: list) -> None:
    calls = {"n": 0}

    def can_send() -> bool:
        calls["n"] += 1
        return calls["n"] < 3  # 按下后查两次就「切走了」

    sink = win32.SendInputSink(lambda: None, can_send)
    assert sink.hold_key(0x46, 5) is False  # 不会真的等 5 秒
    assert sent == [(0x46, False), (0x46, True)]


def test_released_on_error(sent: list, monkeypatch: pytest.MonkeyPatch) -> None:
    sink = win32.SendInputSink(lambda: None, lambda: True)

    def boom(_s: float) -> None:
        raise RuntimeError("中途出错")

    monkeypatch.setattr(win32.time, "sleep", boom)
    with pytest.raises(RuntimeError):
        sink.hold_key(0x46, 1)
    assert sent == [(0x46, False), (0x46, True)]
