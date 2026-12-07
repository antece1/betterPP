"""设置窗口：能建出来，开关 / 设置 / 热键录制和设置对得上。不显示窗口、不写设置文件、不注册真的热键。"""

import os
import re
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
def window(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr(AppConfig, "save", lambda self, path=None: None)
    monkeypatch.setattr(gui, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(win32, "exclude_from_capture", lambda _h: True)
    monkeypatch.setattr(win32, "place_topmost", lambda h, *rect: True)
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


def test_log_lines_have_milliseconds_and_go_to_file(window: gui.App) -> None:
    window._log("点「络米足迹」图标 (904,428)，等 2 秒")
    window._poll()
    line = window.log_view.toPlainText().splitlines()[-1]
    assert re.fullmatch(r"\d\d:\d\d:\d\d\.\d{3} 点「络米足迹」图标 \(904,428\)，等 2 秒", line)
    assert window.log_file.path().read_text(encoding="utf-8").splitlines()[-1] == line
    assert window.overlay.entries[-1][1] == "点「络米足迹」图标 (904,428)，等 2 秒"


def test_log_switches_saved(window: gui.App) -> None:
    window.log_file_card.switch.setChecked(False)
    assert window.config.log.file is False
    window._log("关了以后不写文件")
    assert not window.log_file.path().exists() or "关了以后" not in window.log_file.path().read_text(encoding="utf-8")
    assert window.overlay_card.switch.isEnabled()
    window.engine.status.window = (0, 0, 2560, 1440)
    window._poll()
    assert window.overlay.isVisible()
    window.overlay_card.switch.setChecked(False)
    assert window.config.log.overlay is False
    window._poll()
    assert not window.overlay.isVisible()


def test_overlay_collapses_repeats_and_follows_game(monkeypatch: pytest.MonkeyPatch) -> None:
    placed: list[tuple] = []
    monkeypatch.setattr(win32, "exclude_from_capture", lambda _h: True)
    monkeypatch.setattr(win32, "place_topmost", lambda h, *rect: placed.append(rect) or True)
    QApplication.instance() or QApplication([])
    from betterpp.overlay import MAX_ENTRIES, LogOverlay

    o = LogOverlay()
    try:
        o.add("10:00:00.000 屏幕上没有能领的卡片了")
        o.add("10:00:00.500 屏幕上没有能领的卡片了")
        o.add("10:00:01.000 点右下角的礼物按钮（第 1 次） (2380,1290)，等 2 秒")
        assert o.entries[0] == ("10:00:00.500", "屏幕上没有能领的卡片了", 2)
        assert len(o.entries) == 2
        for i in range(MAX_ENTRIES + 5):
            o.add(f"10:00:02.{i:03d} 第 {i} 行")
        assert len(o.entries) == MAX_ENTRIES
        o.follow((100, 50, 2560, 1440))
        assert o.isVisible()
        x, y, w, h = placed[-1]
        assert (x, w, h) == (100 + round(2560 * 0.008), round(2560 * 0.26), round(1440 * 0.24))
        assert y + h == 50 + 1440 - round(1440 * 0.02)  # 贴着游戏画面底部
        o.grab()  # 能画出来
        o.follow(None)
        assert not o.isVisible()
    finally:
        o.close()


def test_overlay_not_shown_when_capture_exclusion_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """设不上「截图看不到」：浮窗会挡住识别，干脆不显示。"""
    monkeypatch.setattr(win32, "exclude_from_capture", lambda _h: False)
    monkeypatch.setattr(win32, "place_topmost", lambda h, *rect: True)
    QApplication.instance() or QApplication([])
    from betterpp.overlay import LogOverlay

    o = LogOverlay()
    try:
        assert not o.available
        o.follow((0, 0, 2560, 1440))
        assert not o.isVisible()
    finally:
        o.close()


def test_long_press_settings_saved(window: gui.App) -> None:
    assert window.long_press.isChecked() and window.hold_ms.value() == 1000
    window.hold_ms.setValue(1500)
    assert window.config.auto_pick.hold_ms == 1500
    window.long_press.setChecked(False)
    assert window.config.auto_pick.long_press is False
    assert not window.hold_ms.isEnabled()


def test_bug_feature_card(window: gui.App) -> None:
    assert not window.bug_card.switch.isChecked() and not window.home_switches["bug"].switch.isChecked()
    window.bug_card.switch.setChecked(True)
    assert window.config.auto_bug.enabled and window.home_switches["bug"].switch.isChecked()
    window.equip_net.setChecked(False)
    assert window.config.auto_bug.equip_net is False
    assert "toggle_bug" in window._bindings()


def test_cook_button_and_settings(window: gui.App) -> None:
    calls: list[str] = []
    window.engine.cook = lambda: calls.append("cook")  # type: ignore[method-assign]
    window.engine.cancel_cook = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window._poll()
    assert window.cook_btn.text() == "半自动烹饪"
    window.cook_btn.click()
    window.engine.status.cooking = True
    window._poll()
    assert window.cook_btn.text() == "停止烹饪"
    window.cook_btn.click()
    assert calls == ["cook", "cancel"]
    assert window.recipe.currentData() == "tea"
    window.cook_times.setValue(5)
    assert window.config.cook.max_times == 5
    assert "cook" in window._bindings()


def test_eat_feature_card(window: gui.App) -> None:
    assert window.eat_card.switch.isChecked() and window.home_switches["eat"].switch.isChecked()
    window.eat_card.switch.setChecked(False)
    assert not window.config.auto_eat.enabled and not window.home_switches["eat"].switch.isChecked()
    assert "toggle_eat" in window._bindings()


def test_show_window_hotkey_toggles_window(window: gui.App, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(win32, "force_foreground", lambda _h: calls.append("front") or True)
    monkeypatch.setattr(window.engine, "focus_game", lambda: calls.append("game") or True)
    # 真的最小化会让无边框窗口库去调 Windows（测试里窗口不是真的），换成记一下
    monkeypatch.setattr(window, "showMinimized", lambda: calls.append("min"))
    assert window._bindings()["show_window"][0] == "F12"
    monkeypatch.setattr(win32, "is_foreground", lambda _h: False)
    # 别的程序（浏览器、编辑器）在前台时按 F12：不管
    monkeypatch.setattr(win32, "foreground_is_game_or_self", lambda: False)
    window._bindings()["show_window"][1]()
    window._poll()
    assert calls == [] and not window._window_request.is_set()
    monkeypatch.setattr(win32, "foreground_is_game_or_self", lambda: True)
    window._bindings()["show_window"][1]()  # 热键线程里按下 F12：只记下来
    assert calls == []
    window._poll()
    assert calls == ["front"] and window.isVisible()
    monkeypatch.setattr(win32, "is_foreground", lambda _h: True)  # 已经在最前面：收起来，回到游戏
    window._window_request.set()
    window._poll()
    assert calls == ["front", "min", "game"]


def test_overlay_style_settings(window: gui.App) -> None:
    assert window.overlay_bg_card.switch.isChecked() and window.overlay_font.value() == 16
    window.overlay_bg_card.switch.setChecked(False)
    window.overlay_font.setValue(12)
    assert window.config.log.overlay_background is False and window.config.log.overlay_font_px == 12
    window._poll()
    assert (window.overlay.background, window.overlay.font_px) == (False, 12)


def test_overlay_transparent_background_draws_only_text() -> None:
    from betterpp.overlay import LogOverlay

    app = QApplication.instance() or QApplication([])
    o = LogOverlay()
    try:
        o.resize(400, 200)
        o.add("12:00:00.000 点「开始烹饪」 (2344,1334)，等 3 秒")
        corner = (395, 5)  # 右上角：没有字的地方
        o.set_style(True, 16)
        assert o.grab().toImage().pixelColor(*corner).alpha() > 0  # 有半透明底
        o.set_style(False, 16)
        img = o.grab().toImage()
        assert img.pixelColor(*corner).alpha() == 0  # 透明
        alphas = [img.pixelColor(x, y).alpha() for x in range(0, 400, 2) for y in range(150, 200, 2)]
        assert max(alphas) > 0  # 字还在
    finally:
        o.close()
        app.processEvents()


def test_banner_text_stays_white_after_theme_switch(window: gui.App) -> None:
    """运行中换成浅色主题：横幅上的白字不能变成主题默认的黑字。"""
    from PySide6.QtGui import QPalette

    banner = window.findChild(gui.Banner)
    assert banner is not None
    window.theme.setCurrentIndex(list(gui.THEME_LABELS).index("light"))
    QApplication.processEvents()
    for label in (banner.title, banner.subtitle):
        color = label.palette().color(QPalette.ColorRole.WindowText)
        assert min(color.red(), color.green(), color.blue()) >= 250, label.text()
    assert banner.title.font().pixelSize() == 34
    window.theme.setCurrentIndex(list(gui.THEME_LABELS).index("dark"))
    QApplication.processEvents()
