"""设置窗口的截图用例：每个用例摆出主窗口的一种状态，检查和 test_gui.py 里对应用例一样的东西，再截一张图。

平时就是普通测试（顺带检查窗口能画出来：截图不是空的、不是一种颜色）。
设了环境变量 BETTERPP_SCREENSHOT_DIR 时，把截图存成 PNG 放到那里，给 README 用（tools/make_screenshots.py）。

截图里不能出现这台电脑的东西：游戏路径、设置文件和日志文件夹都换成假的路径。
"""

import os
import re
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ClassVar

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SHOT_DIR = os.environ.get("BETTERPP_SCREENSHOT_DIR", "")
if SHOT_DIR:
    # offscreen 平台自己找不到系统字体，中文会画成方块；要在建 QApplication 之前设
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from PySide6.QtCore import QEvent, QPoint, QRect
from PySide6.QtGui import QColor, QFontDatabase, QLinearGradient, QPainter, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import qrouter

from betterpp import gui, win32
from betterpp.config import ADVANCE_F, AppConfig
from betterpp.logfile import LogFile

# 截图里显示的假路径（不能露出这台电脑的用户名、真实路径）
FAKE_ROOT = Path(r"D:\Games\BetterPP")
FAKE_GAME = Path(r"D:\Games\PetitPlanet\PetitPlanet.exe")
WINDOW_SIZE = (1120, 800)


class FakeHotkeyThread:
    """代替真的热键线程：记下要注册哪些键，马上「注册成功」。"""

    started: ClassVar[list[dict[str, str]]] = []

    def __init__(
        self,
        bindings: dict,
        on_error: object = None,
        retry_seconds: float = 3.0,
        labels: dict[str, str] | None = None,
    ) -> None:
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


def _settle(ms: int = 0) -> None:
    """让排着的界面事件跑完；ms > 0 时再等这么久（等展开卡片之类的动画走完）。"""
    QApplication.processEvents()
    if ms:
        QTest.qWait(ms)
    QApplication.processEvents()


def _shoot(widget: QWidget, name: str, opaque: bool = True) -> QPixmap:
    """截下 widget，检查画出来了（不是空图、不是一种颜色；opaque 时不透明），设了截图文件夹就存成 PNG。"""
    _settle()
    pixmap = widget.grab()
    _check_painted(pixmap, opaque)
    _save(pixmap, name)
    return pixmap


def _check_painted(pixmap: QPixmap, opaque: bool = True) -> None:
    assert not pixmap.isNull()
    image = pixmap.toImage()
    w, h = image.width(), image.height()
    colors: set[int] = set()
    for y in range(0, h, 7):
        for x in range(0, w, 7):
            colors.add(image.pixel(x, y))
            if opaque:
                assert image.pixelColor(x, y).alpha() == 255, f"({x},{y}) 是透明的"
    assert len(colors) > 1, "整张图只有一种颜色"


def _save(pixmap: QPixmap, name: str) -> None:
    if not SHOT_DIR:
        return
    folder = Path(SHOT_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    assert pixmap.save(str(folder / name), "PNG")


def _app() -> QApplication:
    """拿到 QApplication。存截图时把微软雅黑加进字体库：offscreen 平台不读 .ttc 字体文件，
    不加的话程序里指定的「Microsoft YaHei UI」找不到，会换成别的字体（日志浮窗的时间会变成一种窄的艺术字）。"""
    app = QApplication.instance() or QApplication([])
    if SHOT_DIR and "Microsoft YaHei UI" not in QFontDatabase.families():
        for path in sorted(Path(os.environ["QT_QPA_FONTDIR"]).glob("msyh*.ttc")):
            QFontDatabase.addApplicationFont(str(path))
    return app


def _show_page(window: gui.App, page: QWidget) -> None:
    """切到某一页，等切换动画（新页面从下往上滑进来）走完。"""
    window.switchTo(page)
    _settle(600)


@pytest.fixture
def make_window(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Callable[[str], gui.App]]:
    """建主窗口：theme 是打开程序时的主题（设置里存的 ui_theme）。"""
    monkeypatch.setattr(AppConfig, "save", lambda self, path=None: None)
    # 设置页上显示设置文件和日志文件夹的路径：换成假的。日志文件真的写到 tmp_path
    monkeypatch.setattr(gui, "CONFIG_PATH", FAKE_ROOT / "user" / "config.json")
    monkeypatch.setattr(gui, "LOG_DIR", FAKE_ROOT / "user" / "logs")
    monkeypatch.setattr(gui, "LogFile", lambda enabled, keep_days, _folder: LogFile(enabled, keep_days, tmp_path))
    monkeypatch.setattr(gui, "find_game_exe", lambda _configured: FAKE_GAME)
    monkeypatch.setattr(win32, "is_admin", lambda: True)
    monkeypatch.setattr(win32, "exclude_from_capture", lambda _h: True)
    monkeypatch.setattr(win32, "place_topmost", lambda h, *rect: True)
    monkeypatch.setattr(win32, "HotkeyThread", FakeHotkeyThread)
    monkeypatch.setattr(win32, "modifier_state", lambda: 0)
    app = _app()
    windows: list[gui.App] = []

    def make(theme: str = "dark") -> gui.App:
        config = AppConfig()
        config.ui_theme = theme
        gui.apply_theme(theme)
        w = gui.App(config)
        # 不关的话 offscreen 截图是透明底、白字
        w.setMicaEffectEnabled(False)
        w.resize(*WINDOW_SIZE)
        w.show()
        w.expand_navigation()
        _settle()
        windows.append(w)
        return w

    yield make
    for w in windows:
        w.engine.stop()
        w.close()
        w.deleteLater()
    # 真的删掉：留着的话，设一次主题就要把前面所有窗口重新上一遍色，越测越慢
    qrouter.history.clear()
    qrouter.stackHistories.clear()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gui.apply_theme("dark")  # 浅色主题的用例改过主题，换回来，不影响别的测试
    app.processEvents()


@pytest.fixture
def window(make_window: Callable[[str], gui.App]) -> gui.App:
    return make_window("dark")


def test_home(window: gui.App) -> None:
    """对应 test_builds_all_pages：启动页能建出来，启动按钮是「启动游戏」。"""
    window._poll()
    assert window.stackedWidget.currentWidget() is window.home
    assert window.start_btn.text() == "启动游戏"
    assert window.game_path.text() == str(FAKE_GAME)
    _shoot(window, "01-home.png")


def test_features_dialogue_expanded(window: gui.App) -> None:
    """对应 test_dialogue_settings_saved：自动对话卡片展开，推进对话改成 F 键，设置跟着改。"""
    _show_page(window, window.features)
    window.dialogue_card.setExpand(True)
    _settle(500)
    window.advance.setCurrentIndex(list(gui.ADVANCE_LABELS).index(ADVANCE_F))
    assert window.config.auto_dialogue.advance == ADVANCE_F
    assert window.dialogue_card.isExpand
    assert window.advance.text() == gui.ADVANCE_LABELS[ADVANCE_F]
    _shoot(window, "02-features.png")


def test_hotkey_recording(window: gui.App) -> None:
    """对应 test_record_hotkey：点了「跳过新捕获开关」的热键按钮，正在等按新热键。"""
    _show_page(window, window.hotkeys_page)
    window.start_record("toggle_catch")
    assert window.recording == "toggle_catch"
    assert window.hotkey_buttons["toggle_catch"].text() == "请按下新热键…"
    assert "按下新热键" in window.hotkey_cards["toggle_catch"].contentLabel.text()
    _shoot(window, "03-hotkey-recording.png")
    window.cancel_record("toggle_catch")


def test_hotkey_duplicate(window: gui.App) -> None:
    """对应 test_record_hotkey_rejects_duplicate：按了已经给自动对话用的 F10，红字提示，不改设置。"""
    _show_page(window, window.hotkeys_page)
    window.start_record("toggle_catch")
    window.on_record_key("toggle_catch", 0x79)  # F10 已经给自动对话用了
    assert window.config.hotkeys.toggle_catch == ""
    assert window.recording == "toggle_catch"
    label = window.hotkey_cards["toggle_catch"].contentLabel
    assert "已经给「自动对话开关」用了" in label.text()
    assert gui.WARN_COLOR in label.styleSheet()
    _shoot(window, "04-hotkey-duplicate.png")
    window.cancel_record("toggle_catch")


def test_log_page(window: gui.App) -> None:
    """对应 test_log_lines_have_milliseconds_and_go_to_file：日志每行带毫秒时间，也写进了日志文件。"""
    messages = [
        "找到游戏窗口",
        f"已启动游戏：{FAKE_GAME}",
        "自动进入游戏：看到「开始游戏」「进入游戏」就点",
        "点「开始游戏」 (1280,1180)，等 2 秒",
        "开始领取络米足迹",
        "点「络米足迹」图标 (904,428)，等 2 秒",
        "屏幕上没有能领的卡片了",
        "跳过新捕获提示",
        "看到虫子头上的黄色标记 (1302,655)，点左键挥网",
    ]
    for message in messages:
        window._log(message)
    window._poll()
    _show_page(window, window.log_page)
    lines = window.log_view.toPlainText().splitlines()[-len(messages) :]
    for line, message in zip(lines, messages, strict=True):
        assert re.fullmatch(rf"\d\d:\d\d:\d\d\.\d{{3}} {re.escape(message)}", line)
    assert window.log_file.path().read_text(encoding="utf-8").splitlines()[-len(messages) :] == lines
    _shoot(window, "05-log.png")


def test_settings_page(window: gui.App) -> None:
    """设置页：主题、设置文件、日志开关、关于（新用例，只看建得出来、显示的是假路径）。"""
    _show_page(window, window.settings_page)
    assert window.theme.text() == gui.THEME_LABELS["dark"]
    assert str(FAKE_ROOT) in window.log_file_card.contentLabel.text()
    _shoot(window, "06-settings.png")


def test_light_theme(make_window: Callable[[str], gui.App]) -> None:
    """对应 test_theme_setting：设置里把主题换成浅色，设置跟着改；按浅色主题打开程序，启动页是浅色的。"""
    from qfluentwidgets import isDarkTheme

    window = make_window("dark")
    _show_page(window, window.settings_page)
    window.theme.setCurrentIndex(list(gui.THEME_LABELS).index("light"))
    assert window.config.ui_theme == "light"
    assert not isDarkTheme()
    # 截图用重新打开程序后的窗口：运行中切主题时，组件库会重设横幅标题的样式，标题变成黑字
    light = make_window(window.config.ui_theme)
    assert light.theme.text() == gui.THEME_LABELS["light"]
    light._poll()
    pixmap = _shoot(light, "07-light-theme.png")
    # 背景是浅色的（右下角空白处）
    assert pixmap.toImage().pixelColor(pixmap.width() - 20, pixmap.height() - 20).lightness() > 200


def test_cooking(window: gui.App) -> None:
    """对应 test_cook_button_and_settings：正在烹饪时按钮变成「停止烹饪」，再点一下是停下。"""
    calls: list[str] = []
    window.engine.cook = lambda: calls.append("cook")  # type: ignore[method-assign]
    window.engine.cancel_cook = lambda: calls.append("cancel")  # type: ignore[method-assign]
    window._poll()
    assert window.cook_btn.text() == "半自动烹饪"
    window.cook_btn.click()
    window.engine.status.cooking = True
    window._poll()
    assert window.cook_btn.text() == "停止烹饪"
    # 展开烹饪卡片（做哪道菜、做几份），页面往下滚到这张卡片
    window.cook_card.setExpand(True)
    _settle(500)
    bar = window.home.verticalScrollBar()
    bar.setValue(window.cook_card.mapTo(window.home.view, QPoint(0, 0)).y() - 60)
    _settle(500)
    assert bar.value() > 0
    assert window.cook_card.isExpand
    _shoot(window, "08-cooking.png")
    window.cook_btn.click()
    assert calls == ["cook", "cancel"]


def test_fishing(window: gui.App) -> None:
    """对应 test_fish_has_its_own_page：左边栏单独的「钓鱼」页，设置直接摊开；正在钓时按钮变成「停止钓鱼」。"""
    calls: list[str] = []
    window.engine.fish = lambda: calls.append("fish")  # type: ignore[method-assign]
    window.engine.cancel_fish = lambda: calls.append("cancel")  # type: ignore[method-assign]
    _show_page(window, window.fish_page)
    window._poll()
    assert window.fish_btn.text() == "自动钓鱼"
    window.fish_btn.click()
    window.engine.status.fishing = True
    window._poll()
    assert window.fish_btn.text() == "停止钓鱼"
    assert window.fish_card.isExpand
    _settle(500)
    _shoot(window, "10-fishing.png")
    window.fish_btn.click()
    assert calls == ["fish", "cancel"]


def test_daily(window: gui.App) -> None:
    """对应 test_daily_page：左边栏的「每日一条龙」页，勾要做的几项，点「开始」。"""
    _show_page(window, window.daily_page)
    window._poll()
    assert window.daily_btn.text() == "开始"
    assert [r.key for r in window.flow_panel.rows][:2] == ["mail", "events"]
    _settle(500)
    _shoot(window, "11-daily.png")


def test_overlay(monkeypatch: pytest.MonkeyPatch) -> None:
    """对应 test_overlay_collapses_repeats_and_follows_game：游戏里的日志浮窗，连续一样的日志合成一行（×2）。"""
    monkeypatch.setattr(win32, "exclude_from_capture", lambda _h: True)
    monkeypatch.setattr(win32, "place_topmost", lambda h, *rect: True)
    _app()
    from betterpp import overlay as overlay_mod

    o = overlay_mod.LogOverlay()
    try:
        for line in [
            "10:00:00.000 找到游戏窗口",
            "10:00:00.120 开始领取络米足迹",
            "10:00:00.300 点「络米足迹」图标 (904,428)，等 2 秒",
            "10:00:02.310 屏幕上没有能领的卡片了",
            "10:00:02.810 屏幕上没有能领的卡片了",
            "10:00:03.320 点右下角的礼物按钮（第 1 次） (2380,1290)，等 2 秒",
        ]:
            o.add(line)
        assert o.entries[-2] == ("10:00:02.810", "屏幕上没有能领的卡片了", 2)
        assert len(o.entries) == 5
        # 按 2560x1440 的游戏画面算浮窗大小（和 follow 里一样）
        o.resize(round(2560 * overlay_mod.WIDTH), round(1440 * overlay_mod.HEIGHT))
        shot = o.grab()
        _check_painted(shot, opaque=False)  # 浮窗是半透明的
        # 浮窗半透明：垫一张深色的底图再存，看起来像盖在游戏画面上
        margin = 24
        canvas = QPixmap(shot.width() + 2 * margin, shot.height() + 2 * margin)
        painter = QPainter(canvas)
        grad = QLinearGradient(0, 0, canvas.width(), canvas.height())
        grad.setColorAt(0.0, QColor(58, 96, 80))
        grad.setColorAt(1.0, QColor(96, 128, 150))
        painter.fillRect(QRect(QPoint(0, 0), canvas.size()), grad)
        painter.drawPixmap(margin, margin, shot)
        painter.end()
        _check_painted(canvas)
        _save(canvas, "09-overlay.png")
    finally:
        o.close()
