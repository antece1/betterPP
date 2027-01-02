"""设置窗口：能建出来，开关 / 设置 / 热键录制和设置对得上。不显示窗口、不写设置文件、不注册真的热键。"""

import os
import re
import threading
from pathlib import Path
from typing import ClassVar

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QTime
from PySide6.QtWidgets import QApplication
from qfluentwidgets import qrouter

from betterpp import flow_gui, gui, nettime, win32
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
    monkeypatch.setattr(nettime, "check", lambda *a, **k: None)  # 测试不上网对时
    monkeypatch.setattr("betterpp.petit.runtime_paths.user_dir", lambda: tmp_path)  # 扫描记录也不读真的
    app = QApplication.instance() or QApplication([])
    gui.apply_theme("dark")
    w = gui.App(AppConfig())
    yield w
    w.engine.stop()
    w.close()
    app.processEvents()
    # 真的删掉：留着的话，每建一个新窗口设主题都要把前面所有窗口重新上一遍色，越测越慢
    qrouter.history.clear()  # 组件库自己也记着旧窗口的页面
    qrouter.stackHistories.clear()
    w.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_builds_all_pages(window: gui.App) -> None:
    pages = (window.home, window.daily_page, window.features, window.fish_page, window.settings_page)
    assert {p.objectName() for p in pages} == {"home", "daily", "features", "fish", "settings"}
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
    window.on_record_key("toggle_catch", 0x76)  # F7
    assert window.config.hotkeys.toggle_catch == "F7"
    assert window.recording is None
    assert FakeHotkeyThread.started[-1]["toggle_catch"] == "F7"  # 录完重新注册了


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
    assert window.claim_open_wait.value() == 2
    assert window.claim_card_wait.value() == 3
    assert window.claim_daily_wait.value() == 5
    window.claim_card_wait.setValue(4)
    window.claim_daily_wait.setValue(8)
    assert window.config.footprint.card_wait_s == 4
    assert window.config.footprint.daily_wait_s == 8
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
    assert not hasattr(window, "recipe")  # 菜由玩家自己选
    window.cook_times.setValue(5)
    assert window.config.cook.max_times == 5
    assert "cook" in window._bindings()


def test_fish_has_its_own_page(window: gui.App) -> None:
    assert window.fish_card.window() is window
    assert window.fish_page.isAncestorOf(window.fish_card)  # 在「钓鱼」页上
    assert not window.home.isAncestorOf(window.fish_card)  # 不再挤在启动页
    assert window.fish_card.isExpand  # 设置直接摊开
    window.fish_casts.setValue(5)
    window.fish_eat.setChecked(False)
    assert window.config.fish.max_casts == 5
    assert not window.config.fish.auto_eat


def test_daily_page(window: gui.App) -> None:
    calls: list[object] = []
    panel = window.flow_panel
    panel._run = lambda name, keys: calls.append((name, keys))
    panel._stop = lambda: calls.append("cancel")
    window._poll()
    assert window.daily_btn.text() == "开始"
    window.daily_btn.click()
    window.engine.status.daily = True
    window.engine.status.daily_task = "events"
    window.engine.status.daily_results = {"飞件箱": "完成"}
    window._poll()
    assert window.daily_btn.text() == "停止" and not panel.only_btn.isEnabled()
    assert panel.rows[0].sub.text() == "完成" and panel.rows[1].sub.text() == "正在做…"
    window.daily_btn.click()
    assert calls == [("日常领奖", ["mail", "events", "footprint", "encyclopedia"]), "cancel"]
    window.daily_codes.setText(" ABC123, DEF456 ")
    window.daily_codes.editingFinished.emit()
    window.daily_delete_mail.switch.setChecked(True)
    d = window.config.daily
    assert d.delete_read_mail and d.custom_codes == "ABC123, DEF456"
    assert "daily" in window._bindings()


def test_flow_edit_tasks(window: gui.App) -> None:
    panel, flow = window.flow_panel, window.config.flows.flow
    panel.rows[0].check.click()
    assert not flow.find("mail").on and panel.check_all.text() == "勾了 3/9"
    panel.select("redeem")
    assert not window.daily_codes.isHidden() and window.daily_delete_mail.isHidden()
    panel.move_task(-1)
    assert [t.key for t in flow.tasks][4:6] == ["redeem", "bazaar"] and panel.selected == "redeem"
    panel.remove_task()
    assert flow.find("redeem") is None
    panel.add_task("coastal")  # 排在「关闭游戏」前面
    assert [t.key for t in flow.tasks][-2:] == ["coastal", "close_game"]
    assert "一直钓" in panel.rows[-2].sub.toolTip()
    window.config.fish.patrol_max_minutes = 30
    window._poll()
    assert panel.rows[-2].sub.toolTip() == ""
    calls: list[list[str]] = []
    panel._run = lambda _name, keys: calls.append(keys)
    panel.only_btn.click()
    panel.select("encyclopedia")
    panel.from_btn.click()
    assert calls == [["coastal"], ["encyclopedia", "coastal"]]
    panel.check_all.click()
    assert all(t.on for t in flow.tasks)
    panel.check_all.click()
    assert not any(t.on for t in flow.tasks) and not panel.check_all.isChecked()


def test_flow_tabs_and_timer(window: gui.App, monkeypatch: pytest.MonkeyPatch) -> None:
    panel, flows = window.flow_panel, window.config.flows
    assert panel.tabs.count() == 3
    panel.tabs.setCurrentIndex(1)
    panel._tab_changed(1)
    assert flows.flow.name == "海岸巡逻钓鱼" and [r.key for r in panel.rows] == ["coastal", "close_game"]
    panel.timer_switch.setChecked(True)
    panel.timer_picker.setTime(gui.QTime(6, 5))
    panel._save_timer()
    assert (flows.flow.timed, flows.flow.time) == (True, "06:05")
    panel.add_flow(flow_gui.preset("日常领奖"))  # 重名的加编号
    assert flows.flow.name == "日常领奖 2" and panel.tabs.count() == 4 and not panel.timer_switch.isChecked()
    monkeypatch.setattr(flow_gui, "ask_name", lambda *_a: "无人值守")
    panel.rename_flow()
    assert flows.flow.name == "无人值守" and panel.tabs.tabText(3) == "无人值守"
    monkeypatch.setattr(flow_gui, "confirm", lambda *_a: False)
    panel.delete_flow(0)
    assert len(flows.items) == 4
    monkeypatch.setattr(flow_gui, "confirm", lambda *_a: True)
    panel.delete_flow(0)  # 删别的：还选着原来那套
    assert flows.flow.name == "无人值守" and panel.tabs.currentIndex() == 2
    panel.delete_flow(2)
    assert flows.flow.name == "星空街市绕桥钓鱼" and panel.tabs.count() == 2
    panel.new_blank_flow()
    assert panel.rows == [] and not panel.empty.isHidden() and panel.detail.isHidden()


def test_patrol_fishing_cards(window: gui.App) -> None:
    calls: list[str] = []
    window.engine.patrol = lambda mode: calls.append(mode)  # type: ignore[method-assign]
    window.engine.cancel_patrol = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window.coastal_btn.click()
    window.engine.status.patrol = "coastal"
    window._poll()
    assert window.coastal_btn.text() == "停止" and window.bazaar_btn.text() == "绕桥钓鱼"
    window.bazaar_btn.click()  # 正在跑：点哪个都是停下
    assert calls == ["coastal", "cancel"]
    window.fish_quality.setCurrentIndex(2)
    window.fish_avoid.setChecked(False)
    window.patrol_catches.setValue(20)
    fish = window.config.fish
    assert fish.target_quality == "gold_only" and not fish.avoid_competition and fish.patrol_max_catches == 20
    window.cast_strategy.setCurrentIndex(1)
    window.no_catch_stop.setValue(15)
    window.patrol_minutes.setValue(90)
    window.pond_turn.setChecked(False)
    window.pond_slopes.setChecked(False)
    window.pond_star.setChecked(False)
    window.pond_sprint.setChecked(True)
    window.pond_knock.setChecked(True)
    window.pond_silence.setValue(6)
    assert (fish.cast_strategy, fish.no_catch_stop_min, fish.patrol_max_minutes) == ("flick_cast", 15, 90)
    assert not fish.pond_turn_at_end and not fish.pond_cross_slopes
    assert not fish.pond_star_scan and fish.pond_run_straight
    assert fish.pond_knock_sound and fish.pond_knock_silence_s == 6
    window.coast_reset.setChecked(True)
    window.coast_reset_code.setText(" USA-ABCD1234 ")
    window.coast_reset_code.editingFinished.emit()
    assert fish.coast_auto_reset and fish.coast_reset_code == "USA-ABCD1234"
    window.engine.status.patrol = ""
    window._poll()
    window.pond_btn.click()
    window.engine.status.patrol = "pond"
    window._poll()
    assert calls[-1] == "pond" and window.pond_btn.text() == "停止" and window.coastal_btn.text() == "海岸巡逻"
    assert {"fish_coastal", "fish_bazaar", "fish_pond"} <= set(window._bindings())


def test_buy_anchor_button_and_settings(window: gui.App) -> None:
    calls: list[str] = []
    window.engine.buy_anchor = lambda: calls.append("buy")  # type: ignore[method-assign]
    window.engine.cancel_buy = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window._poll()
    assert window.buy_btn.text() == "购买星锚"
    window.buy_btn.click()
    window.engine.status.buying = True
    window._poll()
    assert window.buy_btn.text() == "停止购买"
    window.buy_btn.click()
    assert calls == ["buy", "cancel"]
    assert window.anchor_count.value() == 3
    window.anchor_count.setValue(2)
    assert window.config.shop.anchor_count == 2
    assert "buy_anchor" in window._bindings()


def test_collect_all_button(window: gui.App) -> None:
    calls: list[str] = []
    window.engine.collect_all = lambda: calls.append("collect")  # type: ignore[method-assign]
    window.engine.cancel_collect = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window._poll()
    assert window.collect_btn.text() == "一键领取"
    window.collect_btn.click()
    window.engine.status.collecting = True
    window._poll()
    assert window.collect_btn.text() == "停止领取"
    window.collect_btn.click()
    assert calls == ["collect", "cancel"]
    assert "collect_all" in window._bindings()


def test_broadcast_feature_card(window: gui.App) -> None:
    assert window.broadcast_card.switch.isChecked() and window.home_switches["broadcast"].switch.isChecked()
    assert window.start_broadcast.isChecked()  # 「快速启动」里的是同一个开关
    window.start_broadcast.setChecked(False)
    assert not window.config.auto_broadcast.enabled and not window.broadcast_card.switch.isChecked()
    window.start_broadcast.setChecked(True)
    assert window.broadcast_card.switch.isChecked()
    window.broadcast_card.switch.setChecked(False)
    assert not window.start_broadcast.isChecked()
    assert not window.config.auto_broadcast.enabled and not window.home_switches["broadcast"].switch.isChecked()
    assert "toggle_broadcast" in window._bindings()
    window.engine.toggle_broadcast()  # 热键线程里切回来：界面跟着变
    window._poll()
    assert window.broadcast_card.switch.isChecked() and window.home_switches["broadcast"].switch.isChecked()


def test_monthly_card_switch(window: gui.App) -> None:
    assert window.monthly_card.isChecked() and window.config.quick_start.monthly_card
    window.monthly_card.setChecked(False)
    assert not window.config.quick_start.monthly_card


def test_radiant_card_and_banner(window: gui.App) -> None:
    assert not window.radiant_card.switch.isChecked() and window.radiant_sound.isChecked()
    window.radiant_card.switch.setChecked(True)
    window.radiant_sound.setChecked(False)
    assert not window.config.radiant.sound and window.config.radiant.enabled
    window.engine.status.window = (0, 0, 2560, 1440)
    window._poll()
    assert not window.banner.isVisible()
    window.radiant_test.click()
    window._poll()
    assert window.banner.isVisible() and "测试" in window.banner.text
    window.banner._until = 0.0  # 时间到了
    window._poll()
    assert not window.banner.isVisible() and not window.banner._timer.isActive()
    window.radiant_card.switch.setChecked(False)
    assert not window.config.radiant.enabled


def test_eat_feature_card(window: gui.App) -> None:
    assert window.eat_card.switch.isChecked() and window.home_switches["eat"].switch.isChecked()
    window.eat_card.switch.setChecked(False)
    assert not window.config.auto_eat.enabled and not window.home_switches["eat"].switch.isChecked()
    assert "toggle_eat" in window._bindings()


def test_jump_feature_card(window: gui.App) -> None:
    assert not window.jump_card.switch.isChecked() and not window.home_switches["jump"].switch.isChecked()
    window._bindings()["toggle_jump"][1]()  # 热键按一下
    window._poll()
    assert window.config.auto_jump.enabled
    assert window.jump_card.switch.isChecked() and window.home_switches["jump"].switch.isChecked()
    window.home_switches["jump"].switch.setChecked(False)
    assert not window.config.auto_jump.enabled and not window.jump_card.switch.isChecked()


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


def test_share_tea_button_and_settings(window: gui.App) -> None:
    calls: list[str] = []
    window.engine.share_tea = lambda: calls.append("tea")  # type: ignore[method-assign]
    window.engine.cancel_tea = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window._poll()
    assert window.tea_btn.text() == "递茶"
    window.tea_btn.click()
    window.engine.status.sharing_tea = True
    window._poll()
    assert window.tea_btn.text() == "停止递茶"
    window.tea_btn.click()
    assert calls == ["tea", "cancel"]
    assert window.tea_count.value() == 10
    window.tea_count.setValue(4)
    assert window.config.tea.count == 4
    assert "share_tea" in window._bindings()


def test_visit_button_and_clipboard(window: gui.App, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str | None] = []
    clip = {"version": 1, "text": "USA-ABCD1234"}
    monkeypatch.setattr(gui.win32, "clipboard_version", lambda: clip["version"])
    monkeypatch.setattr(gui.win32, "get_clipboard", lambda: clip["text"])
    window.engine.visit = lambda text: bool(calls.append(text))  # type: ignore[method-assign]
    window.engine.cancel_visit = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window._poll()
    assert calls == []  # 默认不自动去
    window.visit_btn.click()
    assert calls == ["USA-ABCD1234"]
    window.visit_auto.setChecked(True)
    assert window.config.visit.auto
    window._poll()
    assert len(calls) == 1  # 打开开关之前复制的不算
    clip["version"] = 2
    window._poll()
    window._poll()
    assert calls == ["USA-ABCD1234"] * 2
    clip.update(version=3, text="别的文字")
    window._poll()
    window.engine.status.visiting = True
    clip.update(version=4, text="USA-ABCD1234")  # 拜访途中自己放进去的
    window._poll()
    assert window.visit_btn.text() == "停止拜访"
    window.visit_btn.click()
    assert calls == ["USA-ABCD1234"] * 2 + ["cancel"]


def test_music_button_and_settings(window: gui.App) -> None:
    calls: list[str] = []
    window.engine.play_music = lambda: calls.append("play")  # type: ignore[method-assign]
    window.engine.cancel_music = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window._poll()
    assert window.music_btn.text() == "演奏"
    window.music_btn.click()
    window.engine.status.playing = True
    window._poll()
    assert window.music_btn.text() == "停止演奏"
    window.music_btn.click()
    assert calls == ["play", "cancel"]
    assert window.music_song.currentData() == "小星星"
    window.music_speed.setValue(80)
    window.music_repeat.setValue(3)
    assert (window.config.music.speed_percent, window.config.music.repeat) == (80, 3)
    assert "play_music" in window._bindings()


def test_music_reload_song_files(window: gui.App, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp import music

    monkeypatch.setattr(music, "SONGS_DIR", tmp_path)
    (tmp_path / "吉他").mkdir()
    (tmp_path / "吉他" / "扫弦.txt").write_text("1 6 4 5\n", encoding="utf-8")
    (tmp_path / "练习.txt").write_text("速度 80\n1 2 [35]\n", encoding="utf-8")
    (tmp_path / "写错了.txt").write_text("9\n", encoding="utf-8")
    logs: list[str] = []
    monkeypatch.setattr(window, "_log", logs.append)
    window._reload_songs()
    names = [window.music_song.itemData(i) for i in range(window.music_song.count())]
    recorder = [n for n, s in music.SONGS.items() if s.instrument == music.RECORDER]
    assert names == music.sorted_songs([*recorder, "练习"])  # 按字母（拼音）排
    assert window.music_song.currentData() == "小星星"
    assert any("写错了.txt" in line for line in logs)
    window.music_song.setCurrentIndex(names.index("练习"))
    assert window.config.music.song == "练习"
    window.music_instrument.setCurrentIndex(1)  # 换成吉他：只列吉他的曲子
    assert window.config.music.instrument == "吉他"
    # 内置的吉他曲子只有伴奏，伴奏不进「曲子」
    assert [window.music_song.itemData(i) for i in range(window.music_song.count())] == ["扫弦"]
    assert window.config.music.song == "扫弦"


def test_toggle_log_hotkey(window: gui.App) -> None:
    """热键线程里按「日志开关」只记下来，_poll 在界面线程里切开关、存设置。"""
    if not window.overlay.available:
        pytest.skip("这台电脑用不了浮窗")
    before = window.overlay_card.switch.isChecked()
    window._bindings()["toggle_log"][1]()
    assert window.overlay_card.switch.isChecked() == before
    window._poll()
    assert window.overlay_card.switch.isChecked() == (not before)
    assert window.config.log.overlay == (not before)
    window._bindings()["toggle_log"][1]()
    window._poll()
    assert window.config.log.overlay == before


def test_next_band_start_is_whole_minute() -> None:
    base = 1_800_000_000.0 - 1_800_000_000.0 % 60  # 某个整分钟
    assert gui.next_band_start(base + 20) == base + 60
    assert gui.next_band_start(base + 49.9) == base + 60
    assert gui.next_band_start(base + 52) == base + 120  # 不到 10 秒来不及拿乐器，约下一分钟
    assert gui.next_band_start(base) == base + 60


def test_music_page_and_band(window: gui.App) -> None:
    # 演奏挪到了「音乐」页，乐队在最上面
    assert window.music_page.objectName() == "music"
    assert window.music_page.isAncestorOf(window.music_card)
    assert not window.home.isAncestorOf(window.music_card)
    assert window.music_page.isAncestorOf(window.band_minute_btn)
    assert window.band_minute_card.parent() is window.band_time_card.parent()
    calls: list[object] = []
    window.engine.play_music = lambda start_at=None: calls.append(start_at)  # type: ignore[method-assign]
    window.engine.cancel_music = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window._poll()
    assert window.band_minute_btn.text() == "整分钟开始"
    window.band_minute_btn.click()
    assert len(calls) == 1 and isinstance(calls[0], float) and calls[0] % 60 == 0
    window._poll()
    assert window.band_minute_btn.text() == "取消" and window.band_time_btn.text() == "取消"
    assert "一起开始" in window.band_state.text()
    window.band_time_btn.click()
    assert calls[-1] == "cancel"
    window._poll()
    assert window.band_minute_btn.text() == "整分钟开始"


def test_accompaniment_row(window: gui.App, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp import music

    monkeypatch.setattr(music, "SONGS_DIR", tmp_path)
    (tmp_path / "吉他").mkdir()
    (tmp_path / "吉他" / "扫弦.txt").write_text("1 6 4 5\n", encoding="utf-8")
    (tmp_path / "吉他" / "Shape of You（吉他伴奏）.txt").write_text("2 5 7 1\n", encoding="utf-8")
    window.music_instrument.setCurrentIndex(music.INSTRUMENTS.index(music.GUITAR))
    songs = [window.music_song.itemData(i) for i in range(window.music_song.count())]
    parts = [window.music_accomp.itemData(i) for i in range(window.music_accomp.count())]
    assert "扫弦" in songs and "Shape of You（吉他伴奏）" not in songs  # 伴奏不进「曲子」
    builtin_parts = [n for n, s in music.SONGS.items() if s.instrument == music.GUITAR]
    assert parts == ["", *music.sorted_songs(["Shape of You（吉他伴奏）", *builtin_parts])]
    assert window.music_accomp.currentText() == gui.NO_ACCOMPANIMENT
    window.music_accomp.setCurrentIndex(parts.index("Shape of You（吉他伴奏）"))
    assert window.config.music.accompaniment == "Shape of You（吉他伴奏）"
    window.music_instrument.setCurrentIndex(music.INSTRUMENTS.index(music.RECORDER))
    assert window.config.music.accompaniment == ""  # 换乐器：这种乐器没有这个伴奏


def test_band_start_uses_network_time_and_my_offset(window: gui.App) -> None:
    calls: list[float] = []
    window.engine.play_music = lambda start_at=None: calls.append(start_at)  # type: ignore[method-assign]
    window._time_check = nettime.TimeCheck(offset=0.5, rtt=0.02, server="测试")  # 电脑慢了 0.5 秒
    window.band_ping.setValue(120)
    window.band_offset.setValue(-20)
    assert (window.config.music.band_ping_ms, window.config.music.band_offset_ms) == (120, -20)
    window.band_minute_btn.click()
    at = window._band_at
    assert at is not None and at % 60 == 0  # 按标准时间约的整分钟
    assert calls == [pytest.approx(at - 0.5 - 0.06 - 0.02)]  # 换成本机时间，再按半个 ping 提前 60、微调提前 20 毫秒
    window._poll()
    assert "一起开始" in window.band_state.text()


def test_band_shift_half_ping() -> None:
    assert gui.band_shift(0, 0) == 0
    assert gui.band_shift(120, 0) == pytest.approx(-0.06)  # ping 120：提前 60 毫秒
    assert gui.band_shift(120, 30) == pytest.approx(-0.03)


@pytest.fixture
def quiet(window: gui.App, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> gui.App:
    """不真的出声、曲子文件夹是空的。"""
    from betterpp import music

    monkeypatch.setattr(music, "SONGS_DIR", tmp_path)
    window.preview = gui.preview.PreviewPlayer(lambda _w: True)
    window._reload_songs()
    return window


def test_music_listen_buttons(quiet: gui.App) -> None:
    quiet.listen_btn.click()
    assert quiet.preview.owner == "song" and quiet.listen_btn.text() == "停止试听"
    quiet.listen_band_btn.click()  # 换成一起听
    assert quiet.preview.owner == "band" and quiet.listen_btn.text() == "试听"
    quiet.listen_band_btn.click()
    assert quiet.preview.owner == "" and quiet.listen_band_btn.text() == "四个乐器一起听"


def test_music_tune_window(quiet: gui.App) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from betterpp import music, tune

    quiet._tune()
    w = quiet.tune_window
    assert w is not None and not w.dirty and not w.restore_btn.isEnabled()
    before = w.events
    # 第一个音 1 拖到 3
    box = w.roll._block(w.events[0], 1).center().toPoint()
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(w.roll, left, pos=box)
    QTest.mouseMove(w.roll, box - QPoint(0, 2 * 34))
    QTest.mouseRelease(w.roll, left, pos=box - QPoint(0, 2 * 34))
    assert w.events[0].keys == (3,) and w.events[1:] == before[1:] and w.dirty
    w.undo()
    assert w.events == before and not w.dirty
    w.redo()
    w.ask = lambda: "cancel"
    assert not w.close()  # 没保存，选了「接着改」
    w._toggle(4.0)
    assert (
        quiet.preview.owner == "tune" and w.play_btn.text() == "停止" and w.roll.playhead == pytest.approx(4.0, abs=0.3)
    )
    w._toggle(0.0)
    assert quiet.preview.owner == "" and w.roll.playhead is None
    assert w.save() and not w.dirty and w.restore_btn.isEnabled()
    assert tune.to_events(quiet._chosen_song().score)[0][0].keys == (3,)  # 演奏的就是调过的
    w._restore()
    assert w.events == before and quiet._chosen_song() == music.SONGS["小星星"]
    assert w.close()


def test_tree_page(window: gui.App) -> None:
    calls: list[str] = []
    window.engine.patrol = lambda mode: calls.append(mode)  # type: ignore[method-assign]
    window.engine.cancel_patrol = lambda: calls.append("cancel")  # type: ignore[method-assign]
    assert window.tree_page.isAncestorOf(window.tree_card) and window.tree_card.isExpand
    window.tree_btn.click()
    window.engine.status.patrol = "tree"
    window._poll()
    assert window.tree_btn.text() == "停止" and window.tree_pickup_btn.text() == "拾取掉落物"
    window.tree_btn.click()
    window.engine.status.patrol = ""
    window._poll()
    window.tree_pickup_btn.click()
    assert calls == ["tree", "cancel", "tree_pickup"] and window.tree_btn.text() == "自动砍树"
    assert {"chop_trees", "pickup_drops"} <= set(window._bindings())


def test_tree_settings_saved(window: gui.App) -> None:
    from betterpp.config import TreeConfig

    tree = window.config.tree
    window._save_tree()
    assert tree == TreeConfig()  # 界面显示的就是默认值，没动过的不会被改掉
    window.tree_route.setCurrentIndex(2)
    window.tree_hold.setValue(4.5)
    window.tree_max.setValue(12)
    window.tree_pickup.setChecked(False)
    window.tree_collect.setChecked(True)
    window.tree_sunset.setTime(QTime(18, 30))
    window.tree_pitch.setValue(0.4)
    window.blind_side.setCurrentIndex(1)
    window.blind_boxes["blind_rows"].setValue(7)
    window.blind_hold.setValue(2)
    window._save_tree()
    assert (tree.route, tree.chop_hold_s, tree.max_trees, tree.auto_pickup) == ("side_right", 4.5, 12, False)
    assert (tree.collect_after, tree.sunset, tree.pitch_u) == (True, "18:30", 0.4)
    assert (tree.blind_side, tree.blind_rows, tree.blind_chop_hold_s) == ("left", 7, 2.0)


def test_tree_ranges_match_config() -> None:
    """盲砍数字框能填的范围和设置文件里认的一样。"""
    from betterpp.config import _RANGES

    assert {name: (lo, hi) for name, lo, hi, *_ in gui.BLIND_FIELDS}.items() <= _RANGES.items()


def test_flow_warns_pickup_with_blind_route(window: gui.App) -> None:
    window.flow_panel.add_task("tree_pickup")
    assert window.flow_panel._hint("tree_pickup") == ""
    window.config.tree.route = "blind"
    assert "盲砍" in window.flow_panel._hint("tree_pickup")


def test_recipe_page(window: gui.App) -> None:
    calls: list[str] = []
    window.engine.patrol = lambda mode: calls.append(mode)  # type: ignore[method-assign]
    window.engine.cancel_patrol = lambda: calls.append("cancel")  # type: ignore[method-assign]
    page = window.recipe_page
    buttons = {mode: button for mode, button, _ in (*page.buttons, *window.hybrid_page.buttons)}
    assert set(buttons) == {
        "recipe_plan", "recipe_one", "recipe_explore", "value_cook", "recipe_scan", "bag_scan",
        "flower_scan", "flower_place",
    }  # fmt: skip
    for button in buttons.values():
        button.click()
    window.engine.status.patrol = "value_cook"
    window._poll()
    assert buttons["value_cook"].text() == "停止" and buttons["recipe_plan"].text() == "按清单做"
    buttons["value_cook"].click()
    window.engine.status.patrol = ""
    window._poll()
    assert calls == [*buttons, "cancel"] and buttons["value_cook"].text() == "凑整做菜"
    assert {"recipe_plan", "value_cook", "flower_place"} <= set(window._bindings())


def test_recipe_settings_and_handbook(window: gui.App) -> None:
    from betterpp.config import RecipeConfig

    page, recipes = window.recipe_page, window.config.recipes
    page.list_recipes()
    assert recipes == RecipeConfig() and len(page.shown) > 150  # 打开页面不会改掉设置
    page.search.setText("时鱼汤")
    assert [r.name for r in page.shown] == ["时鱼汤"]
    page.table.selectRow(0)
    assert "时鱼汤" in page.detail.text() and "第 1 格" in page.detail.text()
    page.to_plan.click()
    page.to_plan.click()
    assert recipes.plan == "时鱼汤*1"  # 已经在清单里就不重复加
    page.fields["max_quality"].setCurrentIndex(2)
    page.fields["value_keep"].setValue(4)
    page.fields["reserve"].setText("鲑鱼*6")
    page.fields["value_preview"].setChecked(True)
    assert (recipes.max_quality, recipes.value_keep, recipes.reserve, recipes.value_preview) == (
        "purple", 4, "鲑鱼*6", True,
    )  # fmt: skip


def test_recipe_page_reads_the_scan_again_when_it_ends(window: gui.App) -> None:
    from betterpp.petit.keep import keep_recipes

    window.recipe_page.search.setText("时鱼汤")
    assert window.recipe_page.table.item(0, 5).text() == "没扫描"
    window.engine.status.patrol = "recipe_scan"
    window._poll()
    keep_recipes("default", 5, {"时鱼汤": 4}, [], "2026-12-25T00:00:00Z")
    window.engine.status.patrol = ""
    window._poll()
    assert window.recipe_page.table.item(0, 5).text() == "完美"


def test_hybrid_page(window: gui.App) -> None:
    from betterpp.config import HybridConfig

    page, hybrid = window.hybrid_page, window.config.hybrid
    assert hybrid == HybridConfig()
    page.family.setCurrentIndex(page.family.findData("moon_rose"))
    page.color.setCurrentIndex(page.color.findData("mauve"))
    assert hybrid.target == "moon_rose:mauve" and "粉月季 + 蓝月季" in page.route.text()
    page.fields["stock"].setText("粉月季*3；蓝月季*6；彩虹花*2")
    assert "紫霞月季" in page.next.text() and "彩虹花" in page.stock_card.card.contentLabel.text()
    page.fields["rows"].setValue(3)
    page.fields["cols"].setValue(4)
    page.grid.clicked.emit(5)
    page.brush.setCurrentIndex(1)
    page.grid.clicked.emit(6)
    page.brush.setCurrentIndex(3)
    page.grid.clicked.emit(0)
    assert hybrid.layout[:7] == ["#", "", "", "", "", "粉月季", "蓝月季"]
    assert "粉月季 1 株、蓝月季 1 株" in page.result.text()
    page.grid.grab()  # 画得出来


def test_hybrid_solver_keeps_parents_and_walls(window: gui.App, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from betterpp.petit.hybrid import layout

    monkeypatch.setattr(layout, "STEPS", 50)
    monkeypatch.setattr(layout.solve, "__kwdefaults__", {**layout.solve.__kwdefaults__, "steps": 50})
    page, hybrid = window.hybrid_page, window.config.hybrid
    hybrid.target = "moon_rose:mauve"
    page.fields["stock"].setText("粉月季*2；蓝月季*4")
    page.set_layout(["#", *[""] * 48])
    page.solve_btn.click()
    end = time.monotonic() + 20
    while page._solver is not None and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert hybrid.layout[0] == "#" and hybrid.layout.count("粉月季") == 1 and 1 <= hybrid.layout.count("蓝月季") <= 3
    assert page.solve_btn.text() == "自动排布"
    page.fields["stock"].setText("粉月季*1；蓝月季*1")  # 各留一株就没有了
    page.solve_btn.click()
    while page._solver is not None and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert "排不出来" in page.result.text()


def test_recipe_and_hybrid_ranges_match_config(window: gui.App) -> None:
    from betterpp.config import _CHOICES, _RANGES

    for page in (window.recipe_page, window.hybrid_page):
        for name, field in page.fields.items():
            if name in _RANGES and hasattr(field, "maximum"):
                assert (field.minimum(), field.maximum()) == _RANGES[name], name
            if name in _CHOICES:
                assert {field.itemData(i) for i in range(field.count())} == _CHOICES[name], name


def test_flow_hints_for_cooking_from_the_plan(window: gui.App) -> None:
    window.flow_panel.add_task("recipe_plan")
    assert "空的" in window.flow_panel._hint("recipe_plan")
    window.config.recipes.plan = "天然沙拉*5"
    assert "最前面" in window.flow_panel._hint("recipe_plan")
