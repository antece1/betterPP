"""设置窗口：能建出来，开关 / 设置 / 热键录制和设置对得上。不显示窗口、不写设置文件、不注册真的热键。"""

import os
import threading
from typing import ClassVar

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from betterpp import gui, win32
from betterpp.config import ADVANCE_F, OPTION_LAST, AppConfig


class FakeHotkeyThread:
    """代替真的热键线程：记下要注册哪些键，马上「注册成功」。"""

    started: ClassVar[list[dict]] = []

    def __init__(self, bindings: dict, on_error=None, retry_seconds: float = 3.0, labels=None) -> None:
        self.bindings = bindings
        self.failures: dict[str, str] = {}
        self.ok = threading.Event()

    def start(self) -> None:
        FakeHotkeyThread.started.append({k: v[0] for k, v in self.bindings.items()})
        self.ok.set()

    def stop(self) -> None:
        pass

    def join(self, _timeout: float | None = None) -> None:
        pass


@pytest.fixture
def window(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(AppConfig, "save", lambda self, path=None: None)
    monkeypatch.setattr(win32, "HotkeyThread", FakeHotkeyThread)
    monkeypatch.setattr(win32, "modifier_state", lambda: 0)
    app = QApplication.instance() or QApplication([])
    gui.apply_theme("dark")
    w = gui.App(AppConfig())
    yield w
    w.engine.stop()
    w.close()
    app.processEvents()


def test_builds_all_pages(window: gui.App) -> None:
    names = {window.home.objectName(), window.features.objectName(), window.settings_page.objectName()}
    assert names == {"home", "features", "settings"}
    window._poll()
    assert window.start_btn.text() == "启动游戏"


def test_switches_follow_hotkey_toggles(window: gui.App) -> None:
    """热键在别的线程里关掉了自动拾取：两个页面上的开关都跟着变。"""
    window.engine.toggle_pick()
    window._poll()
    assert not window.home_switches["pick"].switch.isChecked()
    assert not window.pick_card.switch.isChecked()
    assert window.home_switches["dialogue"].switch.isChecked()


def test_switch_changes_config(window: gui.App) -> None:
    window.catch_card.switch.setChecked(False)
    assert not window.config.auto_catch.enabled
    assert not window.home_switches["catch"].switch.isChecked()  # 启动页上的同一个开关也跟着变


def test_dialogue_settings_saved(window: gui.App) -> None:
    window.advance.setCurrentIndex(list(gui.ADVANCE_LABELS).index(ADVANCE_F))
    window.option_mode.setCurrentIndex(list(gui.OPTION_LABELS).index(OPTION_LAST))
    window.pause_words.setText("商店; 再见；")
    window._save_dialogue()
    cfg = window.config.auto_dialogue
    assert (cfg.advance, cfg.option_mode, cfg.pause_keywords) == (ADVANCE_F, OPTION_LAST, ["商店", "再见"])


def test_detected_game_path_stays_automatic(window: gui.App) -> None:
    window._detected_game = r"C:\Games\PetitPlanet.exe"
    window.game_path.setText(r"C:\Games\PetitPlanet.exe")
    window._save_quick_start()
    assert window.config.quick_start.game_path == ""  # 没改自动找到的路径 → 仍然自动找
    window.game_path.setText(r'"D:\PP\PetitPlanet.exe"')
    window._save_quick_start()
    assert window.config.quick_start.game_path == r"D:\PP\PetitPlanet.exe"


def test_record_hotkey(window: gui.App) -> None:
    FakeHotkeyThread.started.clear()
    window.start_record("toggle_catch")
    assert window.recording == "toggle_catch"
    window.on_record_key("toggle_catch", 0x78)  # F9
    assert window.config.hotkeys.toggle_catch == "F9"
    assert window.recording is None
    assert FakeHotkeyThread.started[-1]["toggle_catch"] == "F9"  # 录完重新注册了


def test_record_hotkey_rejects_duplicate(window: gui.App) -> None:
    window.start_record("toggle_catch")
    window.on_record_key("toggle_catch", 0x79)  # F10 已经给自动对话用了
    assert window.config.hotkeys.toggle_catch == ""
    assert window.recording == "toggle_catch"
    assert "已经给「自动对话开关」用了" in window.hotkey_cards["toggle_catch"].contentLabel.text()
    window.on_record_key("toggle_catch", 0x1B)  # Esc 清空
    assert window.recording is None


def test_theme_setting(window: gui.App) -> None:
    window.theme.setCurrentIndex(list(gui.THEME_LABELS).index("light"))
    assert window.config.ui_theme == "light"


def test_split_words() -> None:
    assert gui.split_words("a; b；\nc ;；") == ["a", "b", "c"]


def test_clicking_switch_text_does_not_expand_card(window: gui.App) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window.resize(1120, 800)
    window.show()
    window.switchTo(window.features)
    QApplication.processEvents()
    card = window.dialogue_card
    assert not card.isExpand
    QTest.mouseClick(card.switch.label, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert not window.config.auto_dialogue.enabled  # 开关切换了
    assert not card.isExpand  # 卡片没有顺带展开


def test_wheel_over_unfocused_spinbox_does_not_change_delay(window: gui.App) -> None:
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    before = window.delay.value()
    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(window.delay, event)
    assert window.delay.value() == before
    assert window.config.auto_dialogue.before_advance_delay_ms == before


def test_claim_button_and_setting(window: gui.App) -> None:
    calls: list[str] = []
    window.engine.claim_footprint = lambda: calls.append("claim")  # type: ignore[method-assign]
    window.engine.cancel_claim = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window._poll()
    assert window.claim_btn.text() == "领取足迹"
    window.claim_btn.click()
    window.engine.status.claiming = True
    window._poll()
    assert window.claim_btn.text() == "停止领取"
    window.claim_btn.click()
    assert calls == ["claim", "cancel"]
    window.claim_after_enter.setChecked(True)
    assert window.config.footprint.after_enter is True
    assert "claim_footprint" in window._bindings()
