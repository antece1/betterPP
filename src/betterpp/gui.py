"""设置窗口：PySide6 + Fluent 风格组件（左边导航栏，右边一张张设置卡片，开关、下拉框，改了自动保存）。

几页：
- 启动：快速启动游戏、游戏窗口 / 管理员状态、三个自动功能的总开关
- 自动功能：自动对话、自动拾取、跳过新捕获，每个一张卡片，右上角开关，展开是它的设置
- 热键：点按钮录新热键
- 日志
- 音乐：乐队（几个人约好整分钟 / 指定时间一起开始）、自动演奏（乐器、曲子、速度、遍数）
- 设置（左下角）：主题、设置文件、日志（游戏里的日志浮窗、日志文件）、关于

截图循环（Engine）和热键在别的线程里跑，它们改了开关、写了日志，界面每 200ms 去看一次。
"""

from __future__ import annotations

import contextlib
import io
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTime, QTimer
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QFocusEvent,
    QFont,
    QIcon,
    QKeyEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QVBoxLayout, QWidget

# 这个组件库 import 时会往 stdout 打一行广告，吞掉
with contextlib.redirect_stdout(io.StringIO()):
    from qfluentwidgets import (
        BodyLabel,
        CaptionLabel,
        ComboBox,
        DoubleSpinBox,
        ExpandGroupSettingCard,
        FluentWindow,
        HyperlinkButton,
        InfoBar,
        InfoBarPosition,
        LineEdit,
        NavigationItemPosition,
        PlainTextEdit,
        PrimaryPushButton,
        PushButton,
        ScrollArea,
        SettingCard,
        SettingCardGroup,
        SpinBox,
        SwitchButton,
        Theme,
        TimePicker,
        TitleLabel,
        setTheme,
        setThemeColor,
    )
    from qfluentwidgets import FluentIcon as FIF

from betterpp import __version__, hotkey, nettime, preview, win32
from betterpp.config import (
    ADVANCE_CLICK,
    ADVANCE_F,
    ADVANCE_SPACE,
    CONFIG_PATH,
    OPTION_FIRST,
    OPTION_LAST,
    OPTION_NONE,
    OPTION_RANDOM,
    THEME_AUTO,
    THEME_DARK,
    THEME_LIGHT,
    AppConfig,
)
from betterpp.engine import Engine
from betterpp.flow_gui import FlowPanel
from betterpp.friend_gift import pick_targets
from betterpp.game_start import GAME_EXE, find_game_exe
from betterpp.gift_gui import pick_friends
from betterpp.logfile import LOG_DIR, LogFile, stamp
from betterpp.music import INSTRUMENTS, Song, all_songs, is_accompaniment, songs_dir, sorted_songs
from betterpp.ocr import ocr_available
from betterpp.overlay import LogOverlay, RadiantBanner
from betterpp.tune import tuned_path
from betterpp.tune_gui import TuneWindow
from betterpp.visit import find_code

REPO_URL = "https://github.com/antece1/betterPP"
ACCENT = "#e6a23c"  # 跟游戏里按钮的暖黄色搭

ADVANCE_LABELS = {ADVANCE_SPACE: "空格", ADVANCE_F: "F 键", ADVANCE_CLICK: "点击对话框"}
OPTION_LABELS = {OPTION_FIRST: "第一个", OPTION_LAST: "最后一个", OPTION_RANDOM: "随机", OPTION_NONE: "不自动选"}
THEME_LABELS = {THEME_DARK: "深色", THEME_LIGHT: "浅色", THEME_AUTO: "跟随系统"}
THEMES = {THEME_DARK: Theme.DARK, THEME_LIGHT: Theme.LIGHT, THEME_AUTO: Theme.AUTO}
# 热键设置里的几项：(HotkeyConfig 字段名, 显示名, 说明)
HOTKEY_ACTIONS = [
    ("show_window", "显示 / 收起窗口", "显示 BetterPP 窗口；已经在最前面就收起来、回到游戏。游戏照样收得到这个键"),
    ("toggle_log", "游戏里的日志开关", "显示 / 关掉游戏画面左下角的日志（和设置里「游戏里显示日志」是同一个开关）"),
    ("toggle_dialogue", "自动对话开关", "开 / 关自动对话"),
    ("toggle_pick", "自动拾取开关", "开 / 关自动拾取"),
    ("toggle_catch", "跳过新捕获开关", "开 / 关跳过新捕获提示"),
    ("toggle_bug", "半自动捕虫开关", "开 / 关半自动捕虫"),
    ("toggle_eat", "自动吃饭开关", "开 / 关自动吃饭"),
    ("toggle_jump", "自动跳跃开关", "开 / 关自动跳跃"),
    ("toggle_broadcast", "跳过每日广播开关", "开 / 关跳过每日广播"),
    (
        "toggle_all",
        "全部开关",
        "自动对话、拾取、跳过新捕获、自动吃饭、跳过每日广播：有任何一个开着就全关，都关着就全开",
    ),
    ("claim_footprint", "领取络米足迹", "领一遍常驻和每日的足迹奖励；正在领时再按一次停下"),
    ("cook", "半自动烹饪", "在烹饪台的菜谱界面上反复做选好的菜；正在做时再按一次停下"),
    ("fish", "自动钓鱼", "站在水边拿着鱼竿：自动抛竿、等咬钩、拉线；正在钓时再按一次停下"),
    ("fish_coastal", "海岸巡逻钓鱼", "站在海边沙滩上：沿海岸线走着找鱼影钓；正在跑时再按一次停下"),
    ("fish_bazaar", "星空街市绕桥钓鱼", "站在星空街市拱桥附近：在四个桥角之间来回钓；正在跑时再按一次停下"),
    ("fish_pond", "鱼塘巡逻钓鱼", "站在鱼塘边的白线上：沿白线走着找鱼影钓；正在跑时再按一次停下"),
    ("chop_trees", "自动砍树", "站在铺好的白线起点上：沿线走着砍两边的树；正在跑时再按一次停下"),
    ("pickup_drops", "拾取砍树掉落物", "站在砍树的白线上：沿线走一趟捡掉落物；正在跑时再按一次停下"),
    ("recipe_plan", "按菜谱清单做菜", "先打开烹饪台：照「食谱」页的清单一道道做；正在跑时再按一次停下"),
    ("value_cook", "凑整做菜", "先打开烹饪台、选中「完美」的菜；正在跑时再按一次停下"),
    ("flower_place", "自动摆花", "站在空地前：照「杂交」页排好的花阵摆；正在跑时再按一次停下"),
    ("friend_gift", "去好友家放礼物（测试）", "在大世界里：拜访好友，在赠礼台放友情惊喜礼盒；正在送时再按一次停下"),
    ("water_flowers", "去好友家浇花（测试）", "在大世界里：拜访好友，走到花田用洒水桶浇花；正在浇时再按一次停下"),
    ("daily", "每日一条龙", "跑「每日一条龙」页上选着的那套流程；正在跑时再按一次停下"),
    ("buy_anchor", "快速购买星锚", "在售货柜旁边打开「洛米电视购」买星锚；正在买时再按一次停下"),
    ("collect_all", "一键领取（测试）", "一直点看得到的礼物角标，点完按 Esc 退回手机菜单；正在领时再按一次停下"),
    ("share_tea", "递茶（测试）", "背包里拿上和煦花果茶，按 T 一杯杯递出去；正在递时再按一次停下"),
    ("play_music", "自动演奏（测试）", "拿出乐器、打开演奏界面后按：演奏设置里选的曲子；正在演奏时再按一次停下"),
]
HOTKEY_LABELS = {name: label for name, label, _ in HOTKEY_ACTIONS}
PIER_MODE_LABELS = {"contour": "贴着外圈", "pose": "精确定位"}
QUALITY_LABELS = {"all": "全部鱼影", "gold_priority": "金边优先", "gold_only": "只钓金边"}
TREE_ROUTE_LABELS = {
    "forward": "白线，镜头朝前",
    "side_left": "白线，侧向平移（树在左边）",
    "side_right": "白线，侧向平移（树在右边）",
    "low_angle": "白线，低俯角倒走（实验）",
    "blind": "盲砍（不用铺路）",
}
TREE_GUIDE = [
    (
        FIF.EDIT,
        "白线路",
        "铺一格宽的「耕种土路」，每一格再印「绿茵场」，白线从头到尾连着；不分叉、不绕成圈，可以拐直角弯",
    ),
    (FIF.PIN, "砍树点", "紧贴路边铺一格「原始沙土路」，每棵树一格；同一边两个之间至少空一格，别放在拐角旁边"),
    (FIF.LEAF, "树和灌木", "树紧挨着砍树点种在外侧；树背后三格放灌木或挖水渠，木材就不会滚到后面捡不到"),
    (FIF.REMOVE_FROM, "别放的东西", "路上和路边别放家具，尤其是白色的；侧向平移时两排树之间至少空五格"),
    (FIF.SHOPPING_CART, "身上要有", "背包里有斧头，快捷栏放好食物；跑的时候别动鼠标键盘"),
]
# 盲砍的数字：(TreeConfig 字段名, 最小, 最大, 单位, 名字, 说明)
BLIND_FIELDS = [
    ("blind_rows", 1, 99, " 棵", "每列几棵", "从下往上数，只数树"),
    ("blind_columns", 1, 99, " 列", "一共几列", "从左往右数，不算通道"),
    ("blind_spacing", 0, 19, " 格", "同列两棵之间空几格", "挨着种就是 0"),
    ("blind_across", 2, 21, " 格", "顶上换列的距离", "起点和终点都算一格"),
    ("blind_bridge", 2, 21, " 格", "底下换列的距离", "起点和终点都算一格"),
    ("blind_up_ms", 1, 999, " 毫秒", "往上走一格", "走多了调小，走少了调大"),
    ("blind_down_ms", 1, 999, " 毫秒", "往下走一格", "走多了调小，走少了调大"),
    ("blind_side_ms", 1, 999, " 毫秒", "横着走一格", "走多了调小，走少了调大"),
    ("blind_turn_ms", 1, 99, " 毫秒", "转身", "点一下方向键转身，按多久"),
    ("blind_turn_wait_ms", 0, 2000, " 毫秒", "转身后等多久", "起步、回正、换列时用"),
    ("blind_face_wait_ms", 0, 999, " 毫秒", "面向树后等多久", "等角色转过去再挥斧"),
    ("blind_pickup_wait_ms", 0, 5000, " 毫秒", "挥完斧等多久", "等树倒下再捡"),
    ("blind_pickup_ms", 200, 5000, " 毫秒", "长按拾取多久", "按住 F 的时间"),
]
CAST_STRATEGY_LABELS = {"center_recheck": "落点复核微调", "flick_cast": "甩狙"}
# 几个自动功能：(engine.set_enabled 的参数名, 图标, 名字, 启动页上的说明, 对应热键)
FEATURES = [
    ("dialogue", FIF.CHAT, "自动对话", "自动推进对话、选第一个选项", "toggle_dialogue"),
    ("pick", FIF.LEAF, "自动拾取", "出现「F 拾取」就长按 F，附近的一起捡", "toggle_pick"),
    ("catch", FIF.MESSAGE, "跳过新捕获", "「抓到了！」「上钩了！」「网到了！」气泡自动关掉", "toggle_catch"),
    ("bug", FIF.PIN, "半自动捕虫", "换上捕虫网；自己走到虫子旁边，出现黄色标记就挥网", "toggle_bug"),
    ("eat", FIF.CAFE, "自动吃饭", "弹出「没有力气时无法使用工具」就按一下 Z 吃快捷栏里的食物", "toggle_eat"),
    ("jump", FIF.UP, "自动跳跃", "跑图时右边弹出黄色跳跃提示就按空格，翻过台阶、木栏、草丛", "toggle_jump"),
    ("broadcast", FIF.MEGAPHONE, "跳过每日广播", "每日广播的对话框出来就自动点击翻完", "toggle_broadcast"),
]
WARN_COLOR = "#e5484d"


def split_words(text: str) -> list[str]:
    """「分号隔开」的输入框 → 词列表（中英文分号、换行都算）。"""
    return [p.strip() for p in text.replace(";", "；").replace("\n", "；").split("；") if p.strip()]


def _combo(labels: dict[str, str], current: str) -> ComboBox:
    box = ComboBox()
    for key, label in labels.items():
        box.addItem(label, userData=key)
    keys = list(labels)
    box.setCurrentIndex(keys.index(current) if current in keys else 0)
    box.setMinimumWidth(140)
    return box


class _Switch(SwitchButton):
    """开关。点到开关上的鼠标事件在这里收掉，不再传给外面的卡片（不然点「开 / 关」字会顺带展开 / 收起卡片）。"""

    def mousePressEvent(self, e: QMouseEvent) -> None:
        super().mousePressEvent(e)
        e.accept()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        super().mouseReleaseEvent(e)
        e.accept()


class _SpinBox(SpinBox):
    """数字框：没点进去时滚轮交给页面滚动，不改数值（不然滚页面时经过它会改掉设置并自动保存）。"""

    def __init__(self) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, e: QWheelEvent) -> None:
        if not self.hasFocus():
            e.ignore()
            return
        super().wheelEvent(e)


class _DoubleSpinBox(DoubleSpinBox):
    """带小数的数字框，滚轮同 _SpinBox。"""

    def __init__(self) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, e: QWheelEvent) -> None:
        if not self.hasFocus():
            e.ignore()
            return
        super().wheelEvent(e)


def _switch(on: bool) -> SwitchButton:
    switch = _Switch()
    switch.setOnText("开")
    switch.setOffText("关")
    switch.setChecked(on)
    return switch


def _set_switch(switch: SwitchButton, on: bool) -> None:
    """不触发 checkedChanged 地改开关（热键在别的线程改了状态，界面跟着变）。"""
    if switch.isChecked() != on:
        switch.blockSignals(True)
        switch.setChecked(on)
        switch.blockSignals(False)


NO_ACCOMPANIMENT = "不弹伴奏"
BAND_MIN_LEAD = 10  # 乐队：离开始不到这么多秒就来不及拿出乐器，约下一分钟


def next_band_start(now: float, lead: float = BAND_MIN_LEAD) -> float:
    """乐队的开始时间：下一个整分钟（秒数 00）；离它不到 lead 秒就再往后一分钟。"""
    start = (int(now) // 60 + 1) * 60
    if start - now < lead:
        start += 60
    return float(start)


def band_shift(ping_ms: int, offset_ms: int) -> float:
    """乐队：我这边比约好的时间推后几秒开始（负数 = 提前）。
    按下的音要大约半个 ping 才传到游戏服务器，提前这么久，每个人的音就同时到服务器；再加上自己的微调。"""
    return (offset_ms - ping_ms / 2) / 1000


def _clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


def _add_right(card: SettingCard, widget: QWidget) -> None:
    """把控件放到卡片最右边。"""
    card.hBoxLayout.addWidget(widget, 0, Qt.AlignmentFlag.AlignRight)
    card.hBoxLayout.addSpacing(16)


class Banner(QWidget):
    """启动页顶上的横幅：渐变底色 + 标题。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(170)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 28, 36, 24)
        # 字色用 setTextColor 设（深浅两个主题都是白色）：qfluentwidgets 换主题时会重新给标签上色，
        # 写在样式表里的颜色会被换成主题默认的黑字
        self.title = TitleLabel("BetterPP")
        self.title.setTextColor(QColor(255, 255, 255), QColor(255, 255, 255))
        font = QFont(self.title.font())
        font.setPixelSize(34)
        font.setWeight(QFont.Weight.DemiBold)
        self.title.setFont(font)
        self.subtitle = sub = BodyLabel(
            "星布谷地 · 一键进游戏 · 自动对话 / 拾取 / 吃饭 · 跳过新捕获 / 每日广播 · 领足迹 · 烹饪 · 买星锚 · 一键领取"
        )
        sub.setTextColor(QColor(255, 255, 255, 225), QColor(255, 255, 255, 225))
        font = QFont(sub.font())
        font.setPixelSize(15)
        sub.setFont(font)
        title = self.title
        layout.addWidget(title)
        layout.addWidget(sub)
        layout.addStretch(1)

    def paintEvent(self, _e: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 10, 10)
        grad = QLinearGradient(0, 0, self.width(), self.height())
        # 夜空蓝 → 草地绿（开始界面那颗小星球的配色）
        grad.setColorAt(0.0, QColor(28, 58, 110))
        grad.setColorAt(0.55, QColor(32, 96, 120))
        grad.setColorAt(1.0, QColor(58, 140, 88))
        painter.fillPath(path, grad)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 236, 160, 200))
        w, h = self.width(), self.height()
        for fx, fy, r in (
            (0.62, 0.22, 3),
            (0.74, 0.5, 2),
            (0.83, 0.18, 4),
            (0.9, 0.62, 2),
            (0.7, 0.8, 3),
            (0.95, 0.3, 2),
        ):
            painter.drawEllipse(QRectF(fx * w - r, fy * h - r, 2 * r, 2 * r))


class Page(ScrollArea):
    """一页：可以滚动，里面从上到下排卡片。"""

    def __init__(self, name: str, title: str | None = None) -> None:
        super().__init__()
        self.setObjectName(name)
        self.view = QWidget()
        self.view.setObjectName("view")
        self.column = QVBoxLayout(self.view)
        self.column.setContentsMargins(36, 24, 36, 36)
        self.column.setSpacing(16)
        if title:
            self.column.addWidget(TitleLabel(title))
        # 卡片都排在上面，多出来的高度留在最下面（不然几组卡片之间会被拉开）
        self.column.addStretch(1)
        self.setWidget(self.view)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # 透明底，透出窗口的主题背景
        self.setStyleSheet("ScrollArea, #view { background: transparent; border: none; }")

    def add(self, widget: QWidget) -> QWidget:
        self.column.insertWidget(self.column.count() - 1, widget)
        return widget


class SwitchCard(SettingCard):
    """标题 + 说明 + 右边一个开关。"""

    def __init__(self, icon: FIF, title: str, content: str, on: bool) -> None:
        super().__init__(icon, title, content)
        self.base_content = content
        self.switch = _switch(on)
        _add_right(self, self.switch)


class FeatureCard(ExpandGroupSettingCard):
    """一个自动功能：右上角开关，点开是它的设置。"""

    def __init__(self, icon: FIF, title: str, content: str, on: bool) -> None:
        super().__init__(icon, title, content)
        self.switch = _switch(on)
        self.addWidget(self.switch)


class HotkeyButton(PushButton):
    """点一下进入录制：按下的下一个热键就是新的热键。Esc / 退格清空，点别处取消。"""

    def __init__(self, name: str, app: App) -> None:
        super().__init__()
        self.name = name
        self.app = app
        self.setMinimumWidth(170)
        self.clicked.connect(lambda: app.start_record(name))

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if self.app.recording != self.name:
            super().keyPressEvent(e)
            return
        vk = e.nativeVirtualKey()
        if vk:
            self.app.on_record_key(self.name, vk)
        e.accept()

    def focusOutEvent(self, e: QFocusEvent) -> None:
        self.app.cancel_record(self.name)
        super().focusOutEvent(e)


class App(FluentWindow):
    def __init__(self, config: AppConfig, start_game: bool = False) -> None:
        super().__init__()
        self.config = config
        self._start_game_on_run = start_game
        self.logs: queue.Queue[str] = queue.Queue()
        self.log_file = LogFile(lambda: self.config.log.file, config.log.keep_days, LOG_DIR)
        self.log_file.cleanup()
        self.overlay = LogOverlay()
        self.banner = RadiantBanner()
        self._banner_count = 0
        self._clipboard_version = win32.clipboard_version()  # 打开之前复制的不算
        self.engine = Engine(config, self._log)
        self.hotkey: win32.HotkeyThread | None = None
        # 正在录哪个热键（HotkeyConfig 字段名），没在录是 None
        self.recording: str | None = None
        self._closing = False
        # 热键线程按了「显示 / 收起窗口」：交给界面线程的 _poll 去做
        self._window_request = threading.Event()
        self._log_request = threading.Event()  # 热键线程按了「日志开关」，交给 _poll 在界面线程里切
        # 设置里没填路径时，显示自动找到的路径（没改的话仍然存成空 = 自动找）
        self._detected_game = "" if config.quick_start.game_path else str(find_game_exe("") or "")

        self.setWindowTitle("BetterPP · 星布谷地")
        icon = Path(__file__).parent / "assets" / "betterpp.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1120, 800)
        self.setMinimumSize(820, 600)

        self.home = self._build_home()
        self.features = self._build_features()
        self.daily_page = self._build_daily()
        self.fish_page = self._build_fish()
        self.tree_page = self._build_tree()
        from betterpp.petit_gui import HybridPage, RecipePage  # 它要用这个文件里的卡片，得等这里加载完

        self.recipe_page = RecipePage(config, self._save, self._patrol)
        self.hybrid_page = HybridPage(config, self._save, self._patrol)
        self.hotkeys_page = self._build_hotkeys()
        self.log_page = self._build_log()
        self.music_page = self._build_music()
        self.settings_page = self._build_settings()
        self.addSubInterface(self.home, FIF.HOME, "启动")
        self.addSubInterface(self.daily_page, FIF.DATE_TIME, "每日一条龙")
        self.addSubInterface(self.features, FIF.ROBOT, "自动功能")
        self.addSubInterface(self.fish_page, FIF.LEAF, "钓鱼")
        self.addSubInterface(self.tree_page, FIF.CUT, "砍树")
        self.addSubInterface(self.recipe_page, FIF.CAFE, "食谱")
        self.addSubInterface(self.hybrid_page, FIF.PALETTE, "杂交")
        self.addSubInterface(self.hotkeys_page, FIF.COMMAND_PROMPT, "热键")
        self.addSubInterface(self.log_page, FIF.HISTORY, "日志")
        self.addSubInterface(self.music_page, FIF.MUSIC, "音乐")
        self.addSubInterface(self.settings_page, FIF.SETTING, "设置", NavigationItemPosition.BOTTOM)
        self.navigationInterface.setExpandWidth(180)
        self.navigationInterface.setMinimumExpandWidth(900)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)

    # ------------------------------------------------------------ 启动页

    def _build_home(self) -> Page:
        page = Page("home")
        page.add(Banner())

        game = SettingCardGroup("游戏")
        qs = self.config.quick_start
        self.start_card = ExpandGroupSettingCard(
            FIF.PLAY, "快速启动", "启动星布谷地，自动点「开始游戏」「进入游戏」，进到游戏里就停"
        )
        self.start_btn = PrimaryPushButton(FIF.PLAY_SOLID, "启动游戏")
        self.start_btn.setMinimumWidth(150)
        self.start_btn.clicked.connect(self._quick_start)
        self.start_card.addWidget(self.start_btn)

        path_row = QWidget()
        row = QHBoxLayout(path_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.game_path = LineEdit()
        self.game_path.setPlaceholderText(f"没找到，点「浏览」选 {GAME_EXE}")
        self.game_path.setText(qs.game_path or self._detected_game)
        self.game_path.setMinimumWidth(300)
        self.game_path.editingFinished.connect(self._save_quick_start)
        browse = PushButton(FIF.FOLDER, "浏览")
        browse.clicked.connect(self._browse_game)
        row.addWidget(self.game_path)
        row.addWidget(browse)
        self.start_card.addGroup(FIF.FOLDER, "游戏路径", "空着 = 自动找（启动器的注册表、默认安装位置）", path_row)

        self.auto_enter = _switch(qs.auto_enter)
        self.auto_enter.checkedChanged.connect(self._save_quick_start)
        self.start_card.addGroup(FIF.ROBOT, "自动进入游戏", "自动点「开始游戏」「进入游戏」", self.auto_enter)
        self.on_launch = _switch(qs.on_launch)
        self.on_launch.checkedChanged.connect(self._save_quick_start)
        self.start_card.addGroup(
            FIF.POWER_BUTTON, "打开 BetterPP 时启动游戏", "也可以用 betterpp --start", self.on_launch
        )
        # 和「功能」页、下面的「跳过每日广播」是同一个开关，放这里是因为一进游戏就会碰到
        self.start_broadcast = _switch(self.config.auto_broadcast.enabled)
        self.start_broadcast.checkedChanged.connect(lambda on: self._set_feature("broadcast", on))
        self.start_card.addGroup(
            FIF.MEGAPHONE,
            "自动跳过每日播报",
            "进游戏碰到每日播报就自动点击翻完；每次打开都是开的",
            self.start_broadcast,
        )
        self.monthly_card = _switch(qs.monthly_card)
        self.monthly_card.checkedChanged.connect(self._save_quick_start)
        self.start_card.addGroup(
            FIF.CALENDAR,
            "自动领月卡奖励",
            "走出家门后弹出月卡奖励（「点击任意位置继续」）就自动点掉；没有月卡不影响",
            self.monthly_card,
        )
        game.addSettingCard(self.start_card)

        self.claim_card = ExpandGroupSettingCard(
            FIF.CALENDAR, "领取络米足迹", "打开手机里的络米足迹，领完常驻的卡片和每日的气泡奖励，再关掉"
        )
        self.claim_btn = PushButton(FIF.ACCEPT, "领取足迹")
        self.claim_btn.setMinimumWidth(150)
        self.claim_btn.clicked.connect(self._claim_footprint)
        self.claim_card.addWidget(self.claim_btn)
        self.claim_after_enter = _switch(self.config.footprint.after_enter)
        self.claim_after_enter.checkedChanged.connect(self._save_footprint)
        self.claim_card.addGroup(
            FIF.PLAY, "进游戏后自动领", "用「启动游戏」进到游戏里以后，自动领一次", self.claim_after_enter
        )
        fp = self.config.footprint
        self.claim_open_wait = self._wait_box(fp.open_wait_s)
        self.claim_card.addGroup(
            FIF.STOP_WATCH,
            "打开 / 跳转后等",
            "打开手机和络米足迹、点跳转和分类栏、关页面以后等多久再看",
            self.claim_open_wait,
        )
        self.claim_card_wait = self._wait_box(fp.card_wait_s)
        self.claim_card.addGroup(
            FIF.STOP_WATCH,
            "领完一张卡片后等",
            "卡片翻面、冒星星的动画放完再点下一张（每日礼物也是）",
            self.claim_card_wait,
        )
        self.claim_daily_wait = self._wait_box(fp.daily_wait_s)
        self.claim_card.addGroup(
            FIF.STOP_WATCH, "点「每日」后等", "每日页的数字和进度条滚完、气泡上的礼物出来再点", self.claim_daily_wait
        )
        game.addSettingCard(self.claim_card)

        cook = self.config.cook
        self.cook_card = ExpandGroupSettingCard(
            FIF.CAFE,
            "半自动烹饪",
            "先走到烹饪台、打开菜谱界面、自己点好要做的菜（或者已经点了开始烹饪）再点："
            "反复点「跳过」跳过动画、再点「开始烹饪」，做到做不了为止",
        )
        self.cook_btn = PushButton(FIF.CAFE, "半自动烹饪")
        self.cook_btn.setMinimumWidth(150)
        self.cook_btn.clicked.connect(self._cook)
        self.cook_card.addWidget(self.cook_btn)
        self.cook_times = _SpinBox()
        self.cook_times.setRange(0, 999)
        self.cook_times.setSpecialValueText("做到做不了")
        self.cook_times.setValue(cook.max_times)
        self.cook_times.valueChanged.connect(self._save_cook)
        self.cook_card.addGroup(FIF.SYNC, "最多做几份", "0 = 一直做到材料不够", self.cook_times)
        game.addSettingCard(self.cook_card)

        self.buy_card = ExpandGroupSettingCard(
            FIF.SHOPPING_CART,
            "快速购买星锚",
            "先走到售货柜旁边（出现「F 洛米电视购」）再点：打开商城、点星锚、加到设置的个数、购买",
        )
        self.buy_btn = PushButton(FIF.SHOPPING_CART, "购买星锚")
        self.buy_btn.setMinimumWidth(150)
        self.buy_btn.clicked.connect(self._buy_anchor)
        self.buy_card.addWidget(self.buy_btn)
        self.anchor_count = _SpinBox()
        self.anchor_count.setRange(1, 99)
        self.anchor_count.setValue(self.config.shop.anchor_count)
        self.anchor_count.valueChanged.connect(self._save_shop)
        self.buy_card.addGroup(
            FIF.SHOPPING_CART, "买几个", "今天库存不够就买到库存那么多（「+」变灰为止）", self.anchor_count
        )
        game.addSettingCard(self.buy_card)

        self.tea_card = ExpandGroupSettingCard(
            FIF.CAFE,
            "递茶（测试）",
            "在大世界里点：按 E 拿上和煦花果茶，按 T 分享；头上的表情消失 = 被接走了，等 1 秒再递",
        )
        self.tea_btn = PushButton(FIF.CAFE, "递茶")
        self.tea_btn.setMinimumWidth(150)
        self.tea_btn.clicked.connect(self._share_tea)
        self.tea_card.addWidget(self.tea_btn)
        self.tea_count = _SpinBox()
        self.tea_count.setRange(1, 99)
        self.tea_count.setValue(self.config.tea.count)
        self.tea_count.valueChanged.connect(self._save_tea)
        self.tea_card.addGroup(FIF.CAFE, "递几杯", "每杯都等别人接走了再递下一杯", self.tea_count)
        game.addSettingCard(self.tea_card)

        self.visit_card = ExpandGroupSettingCard(
            FIF.SEND,
            "拜访星空码（测试）",
            "先复制星空码（像 USA-ABCD1234），再点按钮：自动打开星空码界面、粘贴、前往拜访",
        )
        self.visit_btn = PushButton(FIF.SEND, "前往拜访")
        self.visit_btn.setMinimumWidth(150)
        self.visit_btn.clicked.connect(self._visit)
        self.visit_card.addWidget(self.visit_btn)
        self.visit_auto = _switch(self.config.visit.auto)
        self.visit_auto.checkedChanged.connect(self._save_visit)
        self.visit_card.addGroup(
            FIF.ROBOT, "复制了就去", "一复制星空码就弹警报、自动去拜访。复制自己的星空码前先关掉", self.visit_auto
        )
        game.addSettingCard(self.visit_card)

        gift = self.config.gift
        self.gift_card = ExpandGroupSettingCard(
            FIF.PEOPLE,
            "去好友家放礼物（测试）",
            "手机 → 友呼 → 拜访星球，走到赠礼台放友情惊喜礼盒。今天送过的不再去",
        )
        self.gift_btn = PushButton(FIF.PLAY, "去送礼")
        self.gift_btn.setMinimumWidth(150)
        self.gift_btn.clicked.connect(lambda: self._patrol("gift"))
        self.gift_card.addWidget(self.gift_btn)
        self.gift_max = _SpinBox()
        self.gift_max.setRange(1, 75)
        self.gift_max.setValue(gift.max_friends)
        self.gift_max.valueChanged.connect(self._save_gift)
        self.gift_card.addGroup(
            FIF.PEOPLE, "一次送几位", "每位用掉一个友情惊喜礼盒。指定了好友就不看这个，指定几位送几位", self.gift_max
        )
        self.gift_names = LineEdit()
        self.gift_names.setMinimumWidth(260)
        self.gift_names.setPlaceholderText("比如 1，2，3 或者名字；空着 = 从最上面开始")
        self.gift_names.setText(gift.names)
        self.gift_names.editingFinished.connect(self._save_gift)
        self.gift_card.addGroup(
            FIF.TAG, "只送指定的好友", "填名单上第几位或者名字，用逗号隔开；也可以在下面打勾选", self.gift_names
        )
        picker = QWidget()
        picker_row = QHBoxLayout(picker)
        picker_row.setContentsMargins(0, 0, 0, 0)
        self.gift_scan_btn = PushButton(FIF.PLAY, "识别名单")
        self.gift_scan_btn.clicked.connect(lambda: self._patrol("gift_scan"))
        self.gift_pick_btn = PushButton(FIF.PEOPLE, "选好友")
        self.gift_pick_btn.clicked.connect(self._pick_gift_friends)
        picker_row.addWidget(self.gift_scan_btn)
        picker_row.addWidget(self.gift_pick_btn)
        self.gift_card.addGroup(
            FIF.SEARCH, "识别好友名字", "在大世界里点「识别名单」，读完好友列表再点「选好友」打勾", picker
        )
        self.gift_route = LineEdit()
        self.gift_route.setMinimumWidth(260)
        self.gift_route.setPlaceholderText("比如 W0.6 A2")
        self.gift_route.setText(gift.route)
        self.gift_route.editingFinished.connect(self._save_gift)
        self.gift_card.addGroup(
            FIF.ROTATE,
            "走到赠礼台的路线",
            "到码头先拉高视角再走。W0.6 A2 = 按住 W 0.6 秒，再按住 A 2 秒；没走到会自己转着找",
            self.gift_route,
        )
        self.gift_home = _switch(gift.return_home)
        self.gift_home.checkedChanged.connect(self._save_gift)
        self.gift_card.addGroup(FIF.HOME, "送完回家", "全部送完以后点「回家」", self.gift_home)
        game.addSettingCard(self.gift_card)

        water = self.config.water
        self.water_card = ExpandGroupSettingCard(
            FIF.LEAF,
            "去好友家浇花（测试）",
            "拜访好友，看着地图走到围着雪花边的方形花田，用洒水桶一列列浇。今天浇完的不再去",
        )
        self.water_btn = PushButton(FIF.PLAY, "去浇花")
        self.water_btn.setMinimumWidth(150)
        self.water_btn.clicked.connect(lambda: self._patrol("water"))
        self.water_card.addWidget(self.water_btn)
        self.water_names = LineEdit()
        self.water_names.setMinimumWidth(260)
        self.water_names.setPlaceholderText("好友名字，或名单上第几位")
        self.water_names.setText(water.names)
        self.water_names.editingFinished.connect(self._save_water)
        self.water_card.addGroup(FIF.TAG, "给谁浇", "好友的名字或者名单上第几位，几位用逗号隔开", self.water_names)
        self.water_pick_btn = PushButton(FIF.PEOPLE, "选好友")
        self.water_pick_btn.clicked.connect(self._pick_water_friends)
        self.water_card.addGroup(
            FIF.SEARCH, "从名单里选", "先在上面送礼那张卡片里点「识别名单」，再来这里打勾", self.water_pick_btn
        )
        self.water_fields = _SpinBox()
        self.water_fields.setRange(1, 9)
        self.water_fields.setValue(water.fields)
        self.water_fields.valueChanged.connect(self._save_water)
        self.water_card.addGroup(FIF.TILES, "几块花田", "地图上围着雪花边的方形棕色地，从近到远浇", self.water_fields)
        self.water_lanes = _SpinBox()
        self.water_lanes.setRange(1, 30)
        self.water_lanes.setValue(water.lanes)
        self.water_lanes.valueChanged.connect(self._save_water)
        self.water_card.addGroup(FIF.MENU, "一块走几列", "一列能浇到左右三格左右。中间有漏的就加几列", self.water_lanes)
        self.water_route = LineEdit()
        self.water_route.setMinimumWidth(260)
        self.water_route.setPlaceholderText("比如 W2 A0.7 W2.5")
        self.water_route.setText(water.route)
        self.water_route.editingFinished.connect(self._save_water)
        self.water_card.addGroup(
            FIF.ROTATE, "走下码头的路线", "只管离开码头，后面自己看地图走。W2 = 按住 W 2 秒", self.water_route
        )
        self.water_home = _switch(water.return_home)
        self.water_home.checkedChanged.connect(self._save_water)
        self.water_card.addGroup(FIF.HOME, "浇完回家", "全部浇完以后点「回家」", self.water_home)
        game.addSettingCard(self.water_card)

        self.collect_card = SettingCard(
            FIF.HEART,
            "一键领取（测试）",
            "打开手机菜单再点：一直点礼物角标，点完按 Esc 退回菜单；络米足迹的接着领",
        )
        self.collect_btn = PushButton(FIF.HEART, "一键领取")
        self.collect_btn.setMinimumWidth(150)
        self.collect_btn.clicked.connect(self._collect_all)
        _add_right(self.collect_card, self.collect_btn)
        self.collect_card.hBoxLayout.addSpacing(40)  # 和上面带展开箭头的卡片的按钮对齐
        game.addSettingCard(self.collect_card)

        self.window_card = SettingCard(FIF.GAME, "游戏窗口", "没找到")
        self.window_state = CaptionLabel("")
        _add_right(self.window_card, self.window_state)
        game.addSettingCard(self.window_card)

        admin = win32.is_admin()
        self.admin_card = SettingCard(
            FIF.CERTIFICATE,
            "管理员权限",
            "已经是管理员" if admin else "星布谷地以管理员运行，本程序不是管理员时按键会被 Windows 拦掉",
        )
        if not admin:
            btn = PushButton(FIF.SYNC, "以管理员重启")
            btn.clicked.connect(self._relaunch_admin)
            _add_right(self.admin_card, btn)
        game.addSettingCard(self.admin_card)
        page.add(game)

        quick = SettingCardGroup("自动功能")
        self.home_switches: dict[str, SwitchCard] = {}
        for key, icon, title, content, _ in FEATURES:
            card = SwitchCard(icon, title, content, self._feature_on(key))
            card.switch.checkedChanged.connect(lambda on, k=key: self._set_feature(k, on))
            quick.addSettingCard(card)
            self.home_switches[key] = card
        page.add(quick)

        self.last_action = CaptionLabel("上一个动作：-")
        page.add(self.last_action)
        return page

    # ------------------------------------------------------------ 每日一条龙页

    def _build_daily(self) -> Page:
        page = Page("daily", "每日一条龙")
        d = self.config.daily
        self.daily_delete_mail = SwitchCard(
            FIF.DELETE, "领完删除已读飞件", "删了找不回来；默认留着", d.delete_read_mail
        )
        self.daily_delete_mail.switch.checkedChanged.connect(self._save_daily)
        self.daily_builtin_codes = SwitchCard(
            FIF.CERTIFICATE, "用内置的兑换码", "试一遍程序自带的公测兑换码", d.builtin_codes
        )
        self.daily_builtin_codes.switch.checkedChanged.connect(self._save_daily)
        codes_card = SettingCard(FIF.EDIT, "自己填的兑换码", "多个用空格或逗号隔开")
        self.daily_codes = LineEdit()
        self.daily_codes.setMinimumWidth(220)
        self.daily_codes.setPlaceholderText("比如 ABC123 DEF456")
        self.daily_codes.setText(d.custom_codes)
        self.daily_codes.editingFinished.connect(self._save_daily)
        _add_right(codes_card, self.daily_codes)

        # 单独也能用的功能：设置就在原来那一页，两边共用
        def link(title: str, content: str, where: str) -> SettingCard:
            card = SettingCard(FIF.SETTING, title, content)
            button = PushButton(f"去「{where}」页")
            button.clicked.connect(
                lambda: self.switchTo(
                    {"钓鱼": self.fish_page, "砍树": self.tree_page, "食谱": self.recipe_page}.get(where, self.home)
                )
            )
            _add_right(card, button)
            return card

        options: dict[str, list[QWidget]] = {
            "mail": [self.daily_delete_mail],
            "redeem": [self.daily_builtin_codes, codes_card],
            "footprint": [link("等待间隔", "和单独领取时共用", "启动")],
            "gift": [link("送给谁、送几位", "和单独送礼时共用", "启动")],
            "water": [link("给谁浇、浇几块", "和单独浇花时共用", "启动")],
            "coastal": [link("钓几条、钓多久", "和单独钓鱼时共用", "钓鱼")],
            "bazaar_fish": [link("钓几条、钓多久", "和单独钓鱼时共用", "钓鱼")],
            "pond": [link("钓几条、钓多久", "和单独钓鱼时共用", "钓鱼")],
            "tree": [link("怎么走、砍多久", "和单独砍树时共用", "砍树")],
            "tree_pickup": [link("怎么走", "和自动砍树时共用", "砍树")],
            "fish": [link("最多钓几竿", "和单独钓鱼时共用", "钓鱼")],
            "cook": [link("最多做几份", "和单独烹饪时共用", "启动")],
            "recipe_plan": [link("菜谱清单", "和单独做菜时共用", "食谱")],
            "value_cook": [link("凑整做菜的设置", "和单独做菜时共用", "食谱")],
            "buy_anchor": [link("买几个", "和单独购买时共用", "启动")],
            "tea": [link("递几杯", "和单独递茶时共用", "启动")],
        }
        self.flow_panel = FlowPanel(
            self.config, options, self._save, run=self.engine.daily, stop=self.engine.cancel_daily
        )
        self.daily_btn = self.flow_panel.start_btn
        page.add(self.flow_panel)

        common = SettingCardGroup("所有流程共用")
        start_card = SwitchCard(FIF.PLAY, "先启动游戏", "没找到游戏窗口时先快速启动，进到游戏里再开始", d.start_game)
        self.daily_start_game = start_card.switch
        self.daily_start_game.checkedChanged.connect(self._save_daily)
        common.addSettingCard(start_card)
        page.add(common)
        return page

    # ------------------------------------------------------------ 钓鱼页

    def _build_fish(self) -> Page:
        page = Page("fish", "自动钓鱼")
        group = SettingCardGroup("定点钓鱼")
        fish = self.config.fish
        self.fish_card = ExpandGroupSettingCard(
            FIF.LEAF,
            "定点钓鱼",
            "站在水边、拿着鱼竿、面朝水面再点：自动抛竿、等咬钩、拉线（线太紧会松开一下），一竿接一竿",
        )
        self.fish_btn = PushButton(FIF.PLAY, "自动钓鱼")
        self.fish_btn.setMinimumWidth(150)
        self.fish_btn.clicked.connect(self._fish)
        self.fish_card.addWidget(self.fish_btn)
        self.fish_casts = _SpinBox()
        self.fish_casts.setRange(0, 999)
        self.fish_casts.setSpecialValueText("一直钓")
        self.fish_casts.setValue(fish.max_casts)
        self.fish_casts.valueChanged.connect(self._save_fish)
        self.fish_card.addGroup(FIF.SYNC, "最多钓几竿", "0 = 一直钓到手动停下", self.fish_casts)
        self.fish_hold = _SpinBox()
        self.fish_hold.setRange(80, 1500)
        self.fish_hold.setSingleStep(50)
        self.fish_hold.setSuffix(" 毫秒")
        self.fish_hold.setValue(fish.cast_hold_ms)
        self.fish_hold.valueChanged.connect(self._save_fish)
        self.fish_card.addGroup(FIF.SEND, "抛竿蓄力", "抛竿时按住左键多久，越久抛得越远", self.fish_hold)
        self.fish_bite = _SpinBox()
        self.fish_bite.setRange(8, 40)
        self.fish_bite.setSuffix(" 秒")
        self.fish_bite.setValue(fish.bite_timeout_s)
        self.fish_bite.valueChanged.connect(self._save_fish)
        self.fish_card.addGroup(FIF.STOP_WATCH, "等咬钩", "抛出去这么久还没咬钩就收竿重抛", self.fish_bite)
        self.fish_eat = _switch(fish.auto_eat)
        self.fish_eat.checkedChanged.connect(self._save_fish)
        self.fish_card.addGroup(
            FIF.CAFE, "没力气时吃东西", "弹出「没有力气」时按 Z 吃快捷栏里的食物；关掉 = 停下", self.fish_eat
        )
        self.fish_hdr = _switch(fish.hdr_safe)
        self.fish_hdr.checkedChanged.connect(self._save_fish)
        self.fish_card.addGroup(
            FIF.BRIGHTNESS,
            "HDR 防断线",
            "开了 Windows HDR、红线认不出来老断线时打开：拉线时每半秒松开一下（会拉得慢一点）",
            self.fish_hdr,
        )
        group.addSettingCard(self.fish_card)
        self.fish_card.setExpand(True)
        page.add(group)

        patrol = SettingCardGroup("边走边钓（要 AI 模型，装了文字识别的版本才有）")
        self.coastal_card = ExpandGroupSettingCard(
            FIF.GLOBE,
            "海岸巡逻",
            "站在海边沙滩 / 浅滩再点：自动换鱼竿、视角压到俯视，沿海岸线来回走，看到鱼影停下瞄准抛竿收线；"
            "镜头滚轮先拉到最远。别在河塘、水池、城里用",
        )
        self.coastal_btn = PushButton(FIF.PLAY, "海岸巡逻")
        self.coastal_btn.setMinimumWidth(150)
        self.coastal_btn.clicked.connect(lambda: self._patrol("coastal"))
        self.coastal_card.addWidget(self.coastal_btn)
        self.coast_offset = _SpinBox()
        self.coast_offset.setRange(-40, 260)
        self.coast_offset.setSingleStep(5)
        self.coast_offset.setValue(fish.coast_offset_px)
        self.coast_offset.valueChanged.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.ALIGNMENT,
            "离海岸线多远",
            "沿着离水边这么多像素（1280x720 画面）的地方走，越大离水越远",
            self.coast_offset,
        )
        self.coast_reset = _switch(fish.coast_auto_reset)
        self.coast_reset.checkedChanged.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.SYNC,
            "走丢了自动复位",
            "找不到海、或太久没钓到鱼（按下面「多久没钓到就停」）时，拜访一次好友的星球再回家，从自己家码头重新开始；"
            "钓到鱼之前只做一次。要从自己的星球开始",
            self.coast_reset,
        )
        self.coast_reset_code = LineEdit()
        self.coast_reset_code.setMinimumWidth(180)
        self.coast_reset_code.setPlaceholderText("空着 = 去好友家")
        self.coast_reset_code.setText(fish.coast_reset_code)
        self.coast_reset_code.editingFinished.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.LINK,
            "复位时去哪",
            "填星空码（像 USA-ABCD1234）就去那个星球；空着就从好友名单最上面往下试，谁让进去谁家",
            self.coast_reset_code,
        )
        self.coast_pier = _combo(PIER_MODE_LABELS, fish.coast_pier_mode)
        self.coast_pier.currentIndexChanged.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.ROTATE,
            "碰到码头怎么绕",
            "贴着外圈：把码头当成海岸线，沿着边走过去。精确定位：认出码头的准确位置，照固定路线从岸上绕过去",
            self.coast_pier,
        )
        self.coast_sprint = _switch(fish.coast_always_sprint)
        self.coast_sprint.checkedChanged.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.SPEED_HIGH,
            "全程冲刺",
            "一直跑着找鱼，弯道和码头边也不减速；更快，也更容易跑过头",
            self.coast_sprint,
        )
        self.coast_harvest = _switch(fish.coast_record_harvest)
        self.coast_harvest.checkedChanged.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.PIE_SINGLE,
            "渔获统计",
            "钓上来以后认鱼名、稀有度和焕彩，停下时在日志里写一共钓到了什么；鱼塘巡逻也用这个开关",
            self.coast_harvest,
        )
        self.coast_footprints = _switch(fish.coast_claim_footprints)
        self.coast_footprints.checkedChanged.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.TAG,
            "顺手领足迹",
            "开始时和每次钓到鱼以后，右上角络米足迹有礼物就打开领掉；鱼塘巡逻也用这个开关",
            self.coast_footprints,
        )
        self.coast_footprints_time = LineEdit()
        self.coast_footprints_time.setMinimumWidth(180)
        self.coast_footprints_time.setPlaceholderText("空着 = 有礼物就领")
        self.coast_footprints_time.setText(fish.coast_footprints_time)
        self.coast_footprints_time.editingFinished.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.DATE_TIME,
            "每天几点领足迹",
            "填时间（像 05:50）就改成每天到点领一次；要先打开上面的「顺手领足迹」",
            self.coast_footprints_time,
        )
        self.coast_friend = _switch(fish.coast_track_friend)
        self.coast_friend.checkedChanged.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.PEOPLE,
            "追踪友邻走回海边",
            "走丢了、地图上近处也没有海时，在地图上追踪下面这位友邻走过去；友邻在内陆的话会被带偏，所以默认关",
            self.coast_friend,
        )
        self.coast_friend_name = LineEdit()
        self.coast_friend_name.setMinimumWidth(180)
        self.coast_friend_name.setPlaceholderText("艾莎莎尼")
        self.coast_friend_name.setText(fish.coast_track_friend_name)
        self.coast_friend_name.editingFinished.connect(self._save_fish)
        self.coastal_card.addGroup(
            FIF.FEEDBACK, "追踪哪位友邻", "填住在海边的友邻的名字，空着就是艾莎莎尼", self.coast_friend_name
        )
        patrol.addSettingCard(self.coastal_card)

        self.bazaar_card = ExpandGroupSettingCard(
            FIF.SHOPPING_CART,
            "星空街市绕桥",
            "站在星空街市拱桥入口或桥角附近再点：在四个桥角之间按 H 形来回走，每个桥角钓几条再换下一个",
        )
        self.bazaar_btn = PushButton(FIF.PLAY, "绕桥钓鱼")
        self.bazaar_btn.setMinimumWidth(150)
        self.bazaar_btn.clicked.connect(lambda: self._patrol("bazaar"))
        self.bazaar_card.addWidget(self.bazaar_btn)
        self.fish_avoid = _switch(fish.avoid_competition)
        self.fish_avoid.checkedChanged.connect(self._save_fish)
        self.bazaar_card.addGroup(
            FIF.PEOPLE, "别抢别人的鱼", "这个桥角已经有别的玩家在钓，就去下一个桥角", self.fish_avoid
        )
        patrol.addSettingCard(self.bazaar_card)

        self.pond_card = ExpandGroupSettingCard(
            FIF.LEAF,
            "鱼塘巡逻",
            "先沿自己星球的鱼塘边印一条「绿茵场」（就是那条白线），铺在耕种土路上认得最准，石板、草地上也行，中间别断、别分叉；"
            "站在白线上、让线朝画面上方再点：沿白线走，看到鱼影停下来钓；围成一圈就一直绕，普通水和温泉水都认",
        )
        self.pond_btn = PushButton(FIF.PLAY, "鱼塘巡逻")
        self.pond_btn.setMinimumWidth(150)
        self.pond_btn.clicked.connect(lambda: self._patrol("pond"))
        self.pond_card.addWidget(self.pond_btn)
        self.pond_turn = _switch(fish.pond_turn_at_end)
        self.pond_turn.checkedChanged.connect(self._save_fish)
        self.pond_card.addGroup(
            FIF.ROTATE, "到头掉头", "白线走到头就掉头往回走；关掉 = 到头就停。白线围成一圈的话用不到", self.pond_turn
        )
        self.pond_slopes = _switch(fish.pond_cross_slopes)
        self.pond_slopes.checkedChanged.connect(self._save_fish)
        self.pond_card.addGroup(
            FIF.UP,
            "走过斜坡",
            "白线到坡脚断了、坡那头又接上时，走过斜坡接着沿线走；接不上就退回来，再按上面的设置掉头或停下",
            self.pond_slopes,
        )
        self.pond_star = _switch(fish.pond_star_scan)
        self.pond_star.checkedChanged.connect(self._save_fish)
        self.pond_card.addGroup(
            FIF.SYNC,
            "拐角星星处转身找鱼",
            "在白线拐角的内侧贴一颗粉色星星：走到那里会停下，朝水那边转 180 度再转回来，看到鱼影就钓",
            self.pond_star,
        )
        self.pond_sprint = _switch(fish.pond_run_straight)
        self.pond_sprint.checkedChanged.connect(self._save_fish)
        self.pond_card.addGroup(
            FIF.SPEED_HIGH,
            "直道自动跑",
            "关着 = 走一步、松开 W 看清楚、再走下一步；打开 = 直道上按着 W 一直跑，快，但容易漏鱼",
            self.pond_sprint,
        )
        self.pond_knock = _switch(fish.pond_knock_sound)
        self.pond_knock.checkedChanged.connect(self._save_fish)
        self.pond_card.addGroup(
            FIF.VOLUME,
            "听碰钩声",
            "听游戏里鱼碰钩的声音：听到就不提前收竿，一直没听到就早点收竿重抛；游戏要开着音效，录不到就只看画面",
            self.pond_knock,
        )
        self.pond_silence = _SpinBox()
        self.pond_silence.setRange(4, 20)
        self.pond_silence.setSuffix(" 秒")
        self.pond_silence.setValue(fish.pond_knock_silence_s)
        self.pond_silence.valueChanged.connect(self._save_fish)
        self.pond_card.addGroup(FIF.STOP_WATCH, "多久没声音就重抛", "打开「听碰钩声」才用得到", self.pond_silence)
        patrol.addSettingCard(self.pond_card)
        page.add(patrol)

        common = SettingCardGroup("边走边钓的共用设置")
        self.fish_quality = _combo(QUALITY_LABELS, fish.target_quality)
        self.fish_quality.currentIndexChanged.connect(self._save_fish)
        quality_card = SettingCard(FIF.FILTER, "钓哪些鱼影", "海岸巡逻和鱼塘巡逻用；金边 = 高品质鱼影")
        _add_right(quality_card, self.fish_quality)
        common.addSettingCard(quality_card)
        self.cast_strategy = _combo(CAST_STRATEGY_LABELS, fish.cast_strategy)
        self.cast_strategy.currentIndexChanged.connect(self._save_fish)
        strategy_card = SettingCard(
            FIF.SEND,
            "怎么瞄准",
            "海岸巡逻和鱼塘巡逻用；甩狙 = 第一下直接把准星甩过去，远处的鱼更快，头几竿要先量一量镜头",
        )
        _add_right(strategy_card, self.cast_strategy)
        common.addSettingCard(strategy_card)
        self.patrol_catches = _SpinBox()
        self.patrol_catches.setRange(0, 999)
        self.patrol_catches.setSpecialValueText("一直钓")
        self.patrol_catches.setValue(fish.patrol_max_catches)
        self.patrol_catches.valueChanged.connect(self._save_fish)
        catches_card = SettingCard(FIF.SYNC, "最多钓几条", "三种都用；背包满了、没吃的了也会停")
        _add_right(catches_card, self.patrol_catches)
        common.addSettingCard(catches_card)
        self.no_catch_stop = _SpinBox()
        self.no_catch_stop.setRange(0, 240)
        self.no_catch_stop.setSuffix(" 分钟")
        self.no_catch_stop.setSpecialValueText("不限")
        self.no_catch_stop.setValue(fish.no_catch_stop_min)
        self.no_catch_stop.valueChanged.connect(self._save_fish)
        no_catch_card = SettingCard(FIF.STOP_WATCH, "多久没钓到就停", "三种都用；连续这么多分钟一条都没钓到就停下")
        _add_right(no_catch_card, self.no_catch_stop)
        common.addSettingCard(no_catch_card)
        self.patrol_minutes = _SpinBox()
        self.patrol_minutes.setRange(0, 1440)
        self.patrol_minutes.setSuffix(" 分钟")
        self.patrol_minutes.setSpecialValueText("不限")
        self.patrol_minutes.setValue(fish.patrol_max_minutes)
        self.patrol_minutes.valueChanged.connect(self._save_fish)
        minutes_card = SettingCard(FIF.DATE_TIME, "最多钓多久", "三种都用；到时间钓完手上这一竿就停")
        _add_right(minutes_card, self.patrol_minutes)
        common.addSettingCard(minutes_card)
        page.add(common)
        return page

    # ------------------------------------------------------------ 砍树页

    def _build_tree(self) -> Page:
        page = Page("tree", "自动砍树")
        tree = self.config.tree
        group = SettingCardGroup("自动砍树（要 AI 模型，装了文字识别的版本才有；还没在游戏里实测）")
        self.tree_card = ExpandGroupSettingCard(
            FIF.CUT,
            "自动砍树",
            "站在白线起点上、让线朝画面上方再点：自动换斧头，沿线走，到砍树点就砍树、捡木材，走到头停",
        )
        self.tree_btn = PushButton(FIF.PLAY, "自动砍树")
        self.tree_btn.setMinimumWidth(150)
        self.tree_btn.clicked.connect(lambda: self._patrol("tree"))
        self.tree_card.addWidget(self.tree_btn)
        self.tree_route = _combo(TREE_ROUTE_LABELS, tree.route)
        self.tree_route.setMinimumWidth(240)
        self.tree_route.currentIndexChanged.connect(self._save_tree)
        self.tree_card.addGroup(
            FIF.MOVE,
            "怎么走",
            "路两边都有树用镜头朝前；树都在同一边用侧向平移；树冠老挡住路用低俯角；没铺路用盲砍",
            self.tree_route,
        )
        self.tree_hold = self._tree_seconds(tree.chop_hold_s)
        self.tree_card.addGroup(
            FIF.STOP_WATCH, "每棵挥斧多久", "大约 0.95 秒一下；树没倒就调大，倒了还在空挥就调小", self.tree_hold
        )
        self.tree_max = self._tree_number(0, 9999, tree.max_trees, " 棵", "走到头为止")
        self.tree_card.addGroup(FIF.SYNC, "最多砍几棵", "0 = 走到白线尽头为止（盲砍按行列数，不看这个）", self.tree_max)
        self.tree_pickup = self._tree_switch(tree.auto_pickup)
        self.tree_card.addGroup(FIF.LEAF, "自动拾取", "砍完一棵就长按 F 捡木材", self.tree_pickup)
        self.tree_on_move = self._tree_switch(tree.pickup_on_move)
        self.tree_card.addGroup(
            FIF.LEAF, "随手拾取", "走路时碰到「F 拾取」也停下来捡；要先开「自动拾取」", self.tree_on_move
        )
        self.tree_eat = self._tree_switch(tree.auto_eat)
        self.tree_card.addGroup(
            FIF.CAFE, "没力气时吃东西", "弹出「没有力气」时按 Z 吃快捷栏里的食物；关掉 = 停下", self.tree_eat
        )
        self.tree_collect = self._tree_switch(tree.collect_after)
        self.tree_card.addGroup(
            FIF.ROTATE, "砍完往回捡一趟", "走到头以后掉头沿白线走回去，捡漏掉的掉落物（盲砍不行）", self.tree_collect
        )
        self.tree_sunrise = self._tree_clock(tree.sunrise, 7)
        self.tree_card.addGroup(
            FIF.BRIGHTNESS, "日出时间", "和游戏里「气象钟 → 日照」设的一样，没改过就是 07:00", self.tree_sunrise
        )
        self.tree_sunset = self._tree_clock(tree.sunset, 16)
        self.tree_card.addGroup(FIF.QUIET_HOURS, "日落时间", "没改过就是 16:00；镜头朝前时认路要用", self.tree_sunset)
        self.tree_pitch = _DoubleSpinBox()
        self.tree_pitch.setRange(0, 1)
        self.tree_pitch.setSingleStep(0.05)
        self.tree_pitch.setSpecialValueText("不动镜头")
        self.tree_pitch.setValue(tree.pitch_u)
        self.tree_pitch.valueChanged.connect(self._save_tree)
        self.tree_card.addGroup(
            FIF.VIEW, "低俯角的镜头", "只有低俯角倒走用：越小越俯视，越大越平；0 = 用你自己调好的镜头", self.tree_pitch
        )
        group.addSettingCard(self.tree_card)
        self.tree_card.setExpand(True)

        pickup = SettingCard(
            FIF.LEAF,
            "拾取砍树掉落物",
            "不砍树，只沿白线走一趟，看到「F 拾取」就捡；怎么走和上面选的一样（盲砍不行），站在路的一头再点",
        )
        self.tree_pickup_btn = PushButton(FIF.PLAY, "拾取掉落物")
        self.tree_pickup_btn.setMinimumWidth(150)
        self.tree_pickup_btn.clicked.connect(lambda: self._patrol("tree_pickup"))
        _add_right(pickup, self.tree_pickup_btn)
        group.addSettingCard(pickup)
        page.add(group)

        guide = SettingCardGroup("路怎么铺（盲砍不用铺）")
        for icon, title, content in TREE_GUIDE:
            guide.addSettingCard(SettingCard(icon, title, content))
        page.add(guide)

        blind = SettingCardGroup("盲砍")
        self.blind_card = ExpandGroupSettingCard(
            FIF.TILES,
            "树阵和按键时长",
            "站在第一个砍树点正下方一格，先往上走，一列列蛇形砍；不认路也不认树，树要种得整整齐齐",
        )
        self.blind_side = _combo({"right": "往右砍，往右换列", "left": "往左砍，往左换列"}, tree.blind_side)
        self.blind_side.currentIndexChanged.connect(self._save_tree)
        self.blind_card.addGroup(FIF.MOVE, "第一列", "第一列树在你的哪一边", self.blind_side)
        self.blind_boxes: dict[str, SpinBox] = {}
        for name, lo, hi, unit, title, content in BLIND_FIELDS:
            box = self._tree_number(lo, hi, getattr(tree, name), unit)
            self.blind_boxes[name] = box
            self.blind_card.addGroup(FIF.STOP_WATCH if unit == " 毫秒" else FIF.LAYOUT, title, content, box)
        self.blind_hold = self._tree_seconds(tree.blind_chop_hold_s)
        self.blind_card.addGroup(
            FIF.STOP_WATCH, "盲砍每棵挥斧多久", "和白线路线的分开设；树没倒就调大", self.blind_hold
        )
        blind.addSettingCard(self.blind_card)
        page.add(blind)
        return page

    def _tree_switch(self, on: bool) -> SwitchButton:
        switch = _switch(on)
        switch.checkedChanged.connect(self._save_tree)
        return switch

    def _tree_number(self, lo: int, hi: int, value: int, unit: str, zero: str = "") -> SpinBox:
        box = _SpinBox()
        box.setRange(lo, hi)
        box.setSuffix(unit)
        if zero:
            box.setSpecialValueText(zero)
        box.setValue(value)
        box.valueChanged.connect(self._save_tree)
        return box

    def _tree_seconds(self, value: float) -> DoubleSpinBox:
        box = _DoubleSpinBox()
        box.setRange(1, 15)
        box.setSingleStep(0.5)
        box.setSuffix(" 秒")
        box.setValue(value)
        box.valueChanged.connect(self._save_tree)
        return box

    def _tree_clock(self, text: str, default: int) -> TimePicker:
        picker = TimePicker()
        time_ = QTime.fromString(text, "HH:mm")
        picker.setTime(time_ if time_.isValid() else QTime(default, 0))
        picker.timeChanged.connect(self._save_tree)
        return picker

    # ------------------------------------------------------------ 自动功能页

    def _build_features(self) -> Page:
        page = Page("features", "自动功能")
        dlg = self.config.auto_dialogue
        has_ocr = ocr_available()

        card = FeatureCard(FIF.CHAT, "自动对话", "自动推进对话；有选项时按规则选（默认第一个）", dlg.enabled)
        card.switch.checkedChanged.connect(lambda on: self._set_feature("dialogue", on))
        self.advance = _combo(ADVANCE_LABELS, dlg.advance)
        self.advance.currentIndexChanged.connect(self._save_dialogue)
        card.addGroup(
            FIF.RIGHT_ARROW,
            "推进对话",
            "空格最稳：F 在大世界是「交互」，对话刚结束时多按一下可能又搭上话。跳过新捕获也用这个键",
            self.advance,
        )
        self.option_mode = _combo(OPTION_LABELS, dlg.option_mode)
        self.option_mode.currentIndexChanged.connect(self._save_dialogue)
        card.addGroup(FIF.MENU, "有选项时选", "任务相关的金色选项总是优先", self.option_mode)
        self.delay = _SpinBox()
        self.delay.setRange(0, 3000)
        self.delay.setSingleStep(50)
        self.delay.setSuffix(" ms")
        self.delay.setValue(dlg.before_advance_delay_ms)
        self.delay.valueChanged.connect(self._save_dialogue)
        card.addGroup(FIF.STOP_WATCH, "推进前等待", "想看清台词就调大", self.delay)
        self.ocr = _switch(dlg.ocr_enabled and has_ocr)
        self.ocr.setEnabled(has_ocr)
        self.ocr.checkedChanged.connect(self._save_dialogue)
        card.addGroup(
            FIF.FONT, "读选项文字 (OCR)", "关键词功能要用到" if has_ocr else "没装：uv sync --extra ocr", self.ocr
        )
        self.black = _switch(dlg.click_black_screen)
        self.black.checkedChanged.connect(self._save_dialogue)
        card.addGroup(FIF.BRIGHTNESS, "对话结束后点击黑屏", "对话结束 10 秒内碰到黑屏就点一下", self.black)
        self.priority = LineEdit()
        self.priority.setText("；".join(dlg.priority_keywords))
        self.priority.setPlaceholderText("分号隔开")
        self.priority.setMinimumWidth(360)
        self.priority.editingFinished.connect(self._save_dialogue)
        card.addGroup(FIF.ACCEPT, "优先选", "选项里有这些词就选它", self.priority)
        self.pause_words = LineEdit()
        self.pause_words.setText("；".join(dlg.pause_keywords))
        self.pause_words.setMinimumWidth(360)
        self.pause_words.editingFinished.connect(self._save_dialogue)
        card.addGroup(FIF.PAUSE, "不自动选", "选项里有这些词就停下等你选（商店、送礼等菜单）", self.pause_words)
        self.dialogue_card = page.add(card)

        card = FeatureCard(
            FIF.LEAF,
            "自动拾取",
            "出现「F 拾取」提示就按 F；查看、NPC 名字等别的交互不按",
            self.config.auto_pick.enabled,
        )
        card.switch.checkedChanged.connect(lambda on: self._set_feature("pick", on))
        pick = self.config.auto_pick
        self.long_press = _switch(pick.long_press)
        self.long_press.checkedChanged.connect(self._save_pick)
        card.addGroup(
            FIF.LEAF, "长按 F（大范围拾取）", "附近能捡的一起捡起来；关掉 = 点一下 F，只捡选中的那一个", self.long_press
        )
        self.hold_ms = _SpinBox()
        self.hold_ms.setRange(200, 5000)
        self.hold_ms.setSingleStep(100)
        self.hold_ms.setSuffix(" ms")
        self.hold_ms.setValue(pick.hold_ms)
        self.hold_ms.setEnabled(pick.long_press)
        self.hold_ms.valueChanged.connect(self._save_pick)
        card.addGroup(FIF.STOP_WATCH, "长按多久", "长按没触发大范围拾取就调大；按住期间别的自动功能暂停", self.hold_ms)
        self.blacklist = LineEdit()
        self.blacklist.setText("；".join(self.config.auto_pick.blacklist))
        self.blacklist.setMinimumWidth(360)
        self.blacklist.editingFinished.connect(self._save_pick)
        hint = "只对「拾取」后面还带字的提示（如「拾取雪球」）有用"
        hint += "" if has_ocr else "；没装 OCR 时这种一律不捡"
        hint += "。只看选中的那一条，长按时附近的照样会捡"
        card.addGroup(FIF.REMOVE_FROM, "不拾取", hint, self.blacklist)
        self.pick_card = page.add(card)

        card = SwitchCard(
            FIF.MESSAGE,
            "跳过新捕获",
            "抓到 / 钓到 / 网到新东西时的「抓到了！第一次…」气泡，字出来就关掉（没有名字的自言自语气泡也算）",
            self.config.auto_catch.enabled,
        )
        card.switch.checkedChanged.connect(lambda on: self._set_feature("catch", on))
        self.catch_card = page.add(card)

        card = FeatureCard(
            FIF.PIN,
            "半自动捕虫",
            "自己用 WASD 走到虫子旁边，虫子头上出现黄色标记就自动点左键挥网",
            self.config.auto_bug.enabled,
        )
        card.switch.checkedChanged.connect(lambda on: self._set_feature("bug", on))
        self.equip_net = _switch(self.config.auto_bug.equip_net)
        self.equip_net.checkedChanged.connect(self._save_bug)
        card.addGroup(FIF.SYNC, "打开时换上捕虫网", "自动按住 Tab 在工具轮盘上选捕虫网（只换一次）", self.equip_net)
        self.bug_card = page.add(card)

        card = SwitchCard(
            FIF.CAFE,
            "自动吃饭",
            "力气用光、画面上方弹出「没有力气时无法使用工具…」时按一下 Z，吃右下角快捷栏里的食物（一条提示只按一次）",
            self.config.auto_eat.enabled,
        )
        card.switch.checkedChanged.connect(lambda on: self._set_feature("eat", on))
        self.eat_card = page.add(card)

        card = SwitchCard(
            FIF.UP,
            "自动跳跃",
            "跑图遇到台阶、木栏、草丛，右边弹出黄色跳跃提示时按一下空格翻过去（一个提示只按一次，对话时不按）",
            self.config.auto_jump.enabled,
        )
        card.switch.checkedChanged.connect(lambda on: self._set_feature("jump", on))
        self.jump_card = page.add(card)

        card = SwitchCard(
            FIF.MEGAPHONE,
            "跳过每日广播",
            "每日广播（星空背景、下面深色对话框）出来就一直点击 / 按空格往下翻，翻完自己停",
            self.config.auto_broadcast.enabled,
        )
        card.switch.checkedChanged.connect(lambda on: self._set_feature("broadcast", on))
        self.broadcast_card = page.add(card)

        hint = "抓到 / 钓到 / 网到焕彩个体时，游戏上方弹出彩虹横幅；自动钓鱼、捕虫时也提醒"
        card = FeatureCard(
            FIF.PALETTE,
            "抓到焕彩时提醒",
            hint if has_ocr else "要装了文字识别的版本才能用",
            self.config.radiant.enabled,
        )
        card.switch.setEnabled(has_ocr)
        card.switch.checkedChanged.connect(self._save_radiant)
        self.radiant_sound = _switch(self.config.radiant.sound)
        self.radiant_sound.checkedChanged.connect(self._save_radiant)
        card.addGroup(FIF.VOLUME, "提示音", "弹横幅时响一声铃（拜访星空码的警报也用这个）", self.radiant_sound)
        self.radiant_test = PushButton(FIF.PLAY, "试一下")
        self.radiant_test.clicked.connect(lambda: self.engine.alert_radiant("这是测试，抓到焕彩时就是这样"))
        card.addGroup(FIF.VIEW, "看看效果", "点完切回游戏看横幅（显示 8 秒）；游戏没开时只有声音", self.radiant_test)
        self.radiant_card = page.add(card)
        return page

    # ------------------------------------------------------------ 热键页

    def _build_hotkeys(self) -> Page:
        page = Page("hotkeys", "热键")
        page.add(BodyLabel("点右边的按钮，再按下新热键；Esc / 退格清空。游戏在前台时也能用。"))
        group = SettingCardGroup("全局热键")
        self.hotkey_buttons: dict[str, HotkeyButton] = {}
        self.hotkey_cards: dict[str, SettingCard] = {}
        for name, label, content in HOTKEY_ACTIONS:
            card = SettingCard(FIF.COMMAND_PROMPT, label, content)
            btn = HotkeyButton(name, self)
            _add_right(card, btn)
            group.addSettingCard(card)
            self.hotkey_buttons[name] = btn
            self.hotkey_cards[name] = card
        page.add(group)
        self._refresh_hotkey_buttons()
        return page

    # ------------------------------------------------------------ 音乐页

    def _build_music(self) -> Page:
        page = Page("music", "音乐")

        band = SettingCardGroup("乐队（几个人一起演奏）")
        self._band_at: float | None = None  # 约好的开始时间（标准时间，见 _net_now），没在等是 None
        self._time_check: nettime.TimeCheck | None = None  # 网络对时的结果；没对上是 None（用本机时间）
        self._time_checking = False
        self._band_started = False  # 约好以后演奏线程已经开始了（停下了就算这次结束）
        self.band_minute_card = SettingCard(
            FIF.PEOPLE,
            "下一个整分钟开始",
            f"大家在同一分钟里都点：到右边这个整分钟一起按第一个音（不到 {BAND_MIN_LEAD} 秒就约再下一分钟）",
        )
        self.band_next = CaptionLabel("")
        self.band_minute_btn = PrimaryPushButton(FIF.PLAY, "整分钟开始")
        self.band_minute_btn.setMinimumWidth(150)
        self.band_minute_btn.clicked.connect(lambda: self._band_start(next_band_start(self._net_now())))
        _add_right(self.band_minute_card, self.band_next)
        self.band_minute_card.hBoxLayout.addSpacing(12)
        _add_right(self.band_minute_card, self.band_minute_btn)
        band.addSettingCard(self.band_minute_card)

        self.band_time_card = SettingCard(
            FIF.STOP_WATCH, "指定时间开始", "大家约好一个时间（时 : 分 : 秒），都选这个时间点「到点开始」"
        )
        self.band_time = TimePicker(showSeconds=True)
        first = datetime.fromtimestamp(next_band_start(time.time()) + 60)
        self.band_time.setTime(QTime(first.hour, first.minute, 0))
        self.band_time_btn = PushButton(FIF.PLAY, "到点开始")
        self.band_time_btn.setMinimumWidth(150)
        self.band_time_btn.clicked.connect(self._band_start_picked)
        _add_right(self.band_time_card, self.band_time)
        self.band_time_card.hBoxLayout.addSpacing(12)
        _add_right(self.band_time_card, self.band_time_btn)
        band.addSettingCard(self.band_time_card)

        self.band_ping_card = SettingCard(
            FIF.WIFI,
            "我的 ping",
            "填游戏里显示的网络延迟：按它的一半提前开始（音传到服务器要这么久），每个人都填自己的，大家的音同时到",
        )
        self.band_ping = _SpinBox()
        self.band_ping.setRange(0, 1000)
        self.band_ping.setSingleStep(10)
        self.band_ping.setSuffix(" ms")
        self.band_ping.setValue(self.config.music.band_ping_ms)
        self.band_ping.valueChanged.connect(self._save_band_offset)
        _add_right(self.band_ping_card, self.band_ping)
        band.addSettingCard(self.band_ping_card)

        self.band_offset_card = SettingCard(
            FIF.SPEED_HIGH,
            "我这边提前 / 推后（微调）",
            "填了 ping 还差一点点时用：别人听着你慢了就往负的调（提前），快了往正的调",
        )
        self.band_offset = _SpinBox()
        self.band_offset.setRange(-1000, 1000)
        self.band_offset.setSingleStep(10)
        self.band_offset.setSuffix(" ms")
        self.band_offset.setValue(self.config.music.band_offset_ms)
        self.band_offset.valueChanged.connect(self._save_band_offset)
        _add_right(self.band_offset_card, self.band_offset)
        band.addSettingCard(self.band_offset_card)

        self.band_state_card = SettingCard(
            FIF.HISTORY,
            "对时",
            "按网络标准时间开始（每台电脑自己问时间服务器），连不上网才用电脑时间",
        )
        self.band_state = CaptionLabel("")
        self.band_sync_btn = PushButton(FIF.SYNC, "重新对时")
        self.band_sync_btn.clicked.connect(self._check_time)
        _add_right(self.band_state_card, self.band_state)
        self.band_state_card.hBoxLayout.addSpacing(12)
        _add_right(self.band_state_card, self.band_sync_btn)
        band.addSettingCard(self.band_state_card)
        self._check_time()
        page.add(band)

        play = SettingCardGroup("演奏")
        music = self.config.music
        self.music_card = ExpandGroupSettingCard(
            FIF.MUSIC,
            "自动演奏（测试）",
            "先拿出乐器、打开演奏界面（下面一排 1 do 到 7 ti）再点：按简谱一个个按 A S D F J K L",
        )
        self.music_btn = PushButton(FIF.PLAY, "演奏")
        self.music_btn.setMinimumWidth(150)
        self.music_btn.clicked.connect(self._play_music)
        self.music_card.addWidget(self.music_btn)
        self.music_instrument = _combo({name: name for name in INSTRUMENTS}, music.instrument)
        self.music_instrument.currentIndexChanged.connect(self._change_instrument)
        self.music_card.addGroup(
            FIF.MUSIC,
            "使用乐器",
            "竖笛：7 个音（1 do 到 7 ti）；吉他：7 个和弦（C Dm Em F G Am G7）；沙锤：1 轻摇（F）、2 重摇（J）；架子鼓：1 咚（F）、2 哒（J）",
            self.music_instrument,
        )
        songs = all_songs(music.instrument)[0]
        self.music_song = _combo(
            {n: n for n in sorted_songs([n for n in songs if not is_accompaniment(n)])}, music.song
        )
        self.music_song.currentIndexChanged.connect(self._save_music)
        self.music_card.addGroup(FIF.ALBUM, "曲子", "演奏哪一首（只列这种乐器的曲子）", self.music_song)
        self.music_accomp = _combo(
            {"": NO_ACCOMPANIMENT, **{n: n for n in sorted_songs([n for n in songs if is_accompaniment(n)])}},
            music.accompaniment,
        )
        self.music_accomp.currentIndexChanged.connect(self._save_music)
        self.music_card.addGroup(
            FIF.PEOPLE,
            "伴奏",
            "选了伴奏就弹伴奏、不弹上面的曲子（乐队里配别人的主旋律）；名字里有「伴奏」的曲子都在这里",
            self.music_accomp,
        )
        self.preview = preview.PreviewPlayer()
        self.tune_window: TuneWindow | None = None
        self.listen_btn = PushButton(FIF.HEADPHONE, "试听")
        self.listen_btn.clicked.connect(lambda: self._listen("song"))
        self.listen_band_btn = PushButton(FIF.PEOPLE, "四个乐器一起听")
        self.listen_band_btn.clicked.connect(lambda: self._listen("band"))
        listen_row = QWidget()
        listen_layout = QHBoxLayout(listen_row)
        listen_layout.setContentsMargins(0, 0, 0, 0)
        listen_layout.addWidget(self.listen_btn)
        listen_layout.addWidget(self.listen_band_btn)
        self.music_card.addGroup(
            FIF.HEADPHONE,
            "试听",
            "不用开游戏，直接在电脑里放选中的曲子（选了伴奏就放伴奏）；音高和节奏跟游戏里一样，音色是合成的",
            listen_row,
        )
        self.tune_btn = PushButton(FIF.EDIT, "手动调音")
        self.tune_btn.clicked.connect(self._tune)
        self.music_card.addGroup(
            FIF.EDIT,
            "调音",
            "哪个音听着奇怪就自己改：看着每个音边听边拖。改好的另存一份，原版不动，随时能恢复",
            self.tune_btn,
        )
        songs_btn = PushButton(FIF.FOLDER, "打开曲子文件夹")
        songs_btn.clicked.connect(self._open_songs)
        reload_btn = PushButton(FIF.SYNC, "重新读取")
        reload_btn.clicked.connect(self._reload_songs)
        songs_row = QWidget()
        songs_layout = QHBoxLayout(songs_row)
        songs_layout.setContentsMargins(0, 0, 0, 0)
        songs_layout.addWidget(songs_btn)
        songs_layout.addWidget(reload_btn)
        self.music_card.addGroup(
            FIF.DOCUMENT,
            "自己的曲子",
            "每种乐器一个曲子文件夹，里面放 .txt 简谱（文件名就是曲子名，可写一行「速度 72」），放好点「重新读取」",
            songs_row,
        )
        self.music_speed = _SpinBox()
        self.music_speed.setRange(25, 300)
        self.music_speed.setSuffix(" %")
        self.music_speed.setValue(music.speed_percent)
        self.music_speed.valueChanged.connect(self._save_music)
        self.music_card.addGroup(FIF.SPEED_HIGH, "速度", "原速的百分之几（100 = 原速）", self.music_speed)
        self.music_repeat = _SpinBox()
        self.music_repeat.setRange(1, 99)
        self.music_repeat.setValue(music.repeat)
        self.music_repeat.valueChanged.connect(self._save_music)
        self.music_card.addGroup(FIF.SYNC, "演奏几遍", "一遍演奏完空两拍接着下一遍", self.music_repeat)
        self.music_card.setExpand(True)  # 自己一页了，设置直接摊开
        play.addSettingCard(self.music_card)
        page.add(play)
        self._update_band()
        return page

    # ------------------------------------------------------------ 日志 / 设置页

    def _build_log(self) -> Page:
        page = Page("log", "日志")
        self.log_view = PlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(480)
        self.log_view.setMaximumBlockCount(1000)
        font = QFont("Consolas")
        font.setPointSize(10)
        self.log_view.setFont(font)
        page.add(self.log_view)
        return page

    def _build_settings(self) -> Page:
        page = Page("settings", "设置")
        look = SettingCardGroup("外观")
        theme_card = SettingCard(FIF.PALETTE, "主题", "窗口的深色 / 浅色")
        self.theme = _combo(THEME_LABELS, self.config.ui_theme)
        self.theme.currentIndexChanged.connect(self._change_theme)
        _add_right(theme_card, self.theme)
        look.addSettingCard(theme_card)
        page.add(look)

        files = SettingCardGroup("文件")
        cfg_card = SettingCard(FIF.DOCUMENT, "设置文件", str(CONFIG_PATH))
        open_btn = PushButton(FIF.FOLDER, "打开文件夹")
        open_btn.clicked.connect(lambda: _open_folder(CONFIG_PATH.parent))
        _add_right(cfg_card, open_btn)
        files.addSettingCard(cfg_card)
        page.add(files)

        logs = SettingCardGroup("日志")
        self.overlay_card = SwitchCard(
            FIF.HISTORY,
            "游戏里显示日志",
            "游戏画面左下角显示每一步操作：几点几分几秒、点了哪、为什么。鼠标能点穿，不挡识别",
            self.config.log.overlay,
        )
        self.overlay_card.switch.checkedChanged.connect(self._save_log)
        logs.addSettingCard(self.overlay_card)
        self.log_file_card = SwitchCard(
            FIF.SAVE,
            "保存日志文件",
            f"每天一个文件，留 {self.config.log.keep_days} 天：{LOG_DIR}",
            self.config.log.file,
        )
        self.log_file_card.switch.checkedChanged.connect(self._save_log)
        self.overlay_bg_card = SwitchCard(
            FIF.BACKGROUND_FILL,
            "浮窗底色",
            "开 = 半透明深色底；关 = 透明，只有字（字带黑色描边）",
            self.config.log.overlay_background,
        )
        self.overlay_bg_card.switch.checkedChanged.connect(self._save_log)
        self.overlay_font = _SpinBox()
        self.overlay_font.setRange(10, 40)
        self.overlay_font.setSuffix(" px")
        self.overlay_font.setValue(self.config.log.overlay_font_px)
        self.overlay_font.valueChanged.connect(self._save_log)
        self.overlay_font_card = SettingCard(FIF.FONT_SIZE, "浮窗字号", "游戏画面 1440 高时的像素，画面小了按比例缩")
        _add_right(self.overlay_font_card, self.overlay_font)
        log_btn = PushButton(FIF.FOLDER, "打开文件夹")
        log_btn.clicked.connect(lambda: _open_folder(LOG_DIR))
        self.log_file_card.hBoxLayout.insertWidget(self.log_file_card.hBoxLayout.count() - 2, log_btn)
        self.log_file_card.hBoxLayout.insertSpacing(self.log_file_card.hBoxLayout.count() - 2, 12)
        logs.addSettingCard(self.overlay_bg_card)
        logs.addSettingCard(self.overlay_font_card)
        logs.addSettingCard(self.log_file_card)
        page.add(logs)
        if not self.overlay.available:
            self.overlay_card.contentLabel.setText("这台电脑的 Windows 太旧，浮窗会被截图截到、挡住识别，用不了")
            self.overlay_card.switch.setEnabled(False)

        about = SettingCardGroup("关于")
        about_card = SettingCard(FIF.INFO, f"BetterPP v{__version__}", "星布谷地辅助工具 · GPL-3.0 开源")
        _add_right(about_card, HyperlinkButton(REPO_URL, "GitHub"))
        about.addSettingCard(about_card)
        page.add(about)
        return page

    # ------------------------------------------------------------ 开关 / 保存

    def _feature_on(self, key: str) -> bool:
        return {
            "dialogue": self.config.auto_dialogue.enabled,
            "pick": self.config.auto_pick.enabled,
            "catch": self.config.auto_catch.enabled,
            "bug": self.config.auto_bug.enabled,
            "eat": self.config.auto_eat.enabled,
            "jump": self.config.auto_jump.enabled,
            "broadcast": self.config.auto_broadcast.enabled,
        }[key]

    def _set_feature(self, key: str, on: bool) -> None:
        self.engine.set_enabled(**{key: on})
        self._save()
        self._sync_switches()

    def _toggle(self, action: Callable[[], None]) -> None:
        # 热键线程里调用：只改设置，界面由 _poll 跟着变
        action()
        self._save()

    def _save(self) -> bool:
        try:
            self.config.save()
            return True
        except OSError as e:
            self._log(f"保存设置失败：{e}")
            return False

    def _save_dialogue(self, *_args: object) -> None:
        cfg = self.config.auto_dialogue
        cfg.advance = self.advance.currentData()
        cfg.option_mode = self.option_mode.currentData()
        cfg.before_advance_delay_ms = int(self.delay.value())
        cfg.ocr_enabled = bool(self.ocr.isChecked())
        cfg.click_black_screen = bool(self.black.isChecked())
        cfg.priority_keywords = split_words(self.priority.text())
        cfg.pause_keywords = split_words(self.pause_words.text())
        self._save()

    def _save_pick(self, *_args: object) -> None:
        self.config.auto_pick.blacklist = split_words(self.blacklist.text())
        self.config.auto_pick.long_press = bool(self.long_press.isChecked())
        self.config.auto_pick.hold_ms = int(self.hold_ms.value())
        self.hold_ms.setEnabled(self.config.auto_pick.long_press)
        self._save()

    def _save_radiant(self, *_args: object) -> None:
        self.config.radiant.enabled = bool(self.radiant_card.switch.isChecked())
        self.config.radiant.sound = bool(self.radiant_sound.isChecked())
        self._save()

    def _save_quick_start(self, *_args: object) -> None:
        qs = self.config.quick_start
        path = self.game_path.text().strip().strip('"')
        qs.game_path = "" if path == self._detected_game else path
        qs.auto_enter = bool(self.auto_enter.isChecked())
        qs.on_launch = bool(self.on_launch.isChecked())
        qs.monthly_card = bool(self.monthly_card.isChecked())
        self._save()

    def _wait_box(self, seconds: int) -> _SpinBox:
        """络米足迹的等待间隔：1~30 秒，改了马上保存。"""
        box = _SpinBox()
        box.setRange(1, 30)
        box.setSuffix(" 秒")
        box.setValue(seconds)
        box.valueChanged.connect(self._save_footprint)
        return box

    def _save_footprint(self, *_args: object) -> None:
        fp = self.config.footprint
        fp.after_enter = bool(self.claim_after_enter.isChecked())
        fp.open_wait_s = int(self.claim_open_wait.value())
        fp.card_wait_s = int(self.claim_card_wait.value())
        fp.daily_wait_s = int(self.claim_daily_wait.value())
        self._save()

    def _save_cook(self, *_args: object) -> None:
        self.config.cook.max_times = int(self.cook_times.value())
        self._save()

    def _save_fish(self, *_args: object) -> None:
        fish = self.config.fish
        fish.max_casts = int(self.fish_casts.value())
        fish.cast_hold_ms = int(self.fish_hold.value())
        fish.bite_timeout_s = int(self.fish_bite.value())
        fish.auto_eat = bool(self.fish_eat.isChecked())
        fish.hdr_safe = bool(self.fish_hdr.isChecked())
        fish.target_quality = self.fish_quality.currentData()
        fish.coast_offset_px = int(self.coast_offset.value())
        fish.coast_auto_reset = bool(self.coast_reset.isChecked())
        fish.coast_reset_code = self.coast_reset_code.text().strip()
        fish.coast_pier_mode = self.coast_pier.currentData()
        fish.coast_always_sprint = bool(self.coast_sprint.isChecked())
        fish.coast_record_harvest = bool(self.coast_harvest.isChecked())
        fish.coast_claim_footprints = bool(self.coast_footprints.isChecked())
        fish.coast_footprints_time = self.coast_footprints_time.text().strip().replace("：", ":")
        fish.coast_track_friend = bool(self.coast_friend.isChecked())
        fish.coast_track_friend_name = self.coast_friend_name.text().strip()
        fish.avoid_competition = bool(self.fish_avoid.isChecked())
        fish.patrol_max_catches = int(self.patrol_catches.value())
        fish.cast_strategy = self.cast_strategy.currentData()
        fish.no_catch_stop_min = int(self.no_catch_stop.value())
        fish.patrol_max_minutes = int(self.patrol_minutes.value())
        fish.pond_turn_at_end = bool(self.pond_turn.isChecked())
        fish.pond_cross_slopes = bool(self.pond_slopes.isChecked())
        fish.pond_star_scan = bool(self.pond_star.isChecked())
        fish.pond_run_straight = bool(self.pond_sprint.isChecked())
        fish.pond_knock_sound = bool(self.pond_knock.isChecked())
        fish.pond_knock_silence_s = int(self.pond_silence.value())
        self._save()

    def _save_tree(self, *_args: object) -> None:
        tree = self.config.tree
        tree.route = self.tree_route.currentData()
        tree.chop_hold_s = round(float(self.tree_hold.value()), 2)
        tree.max_trees = int(self.tree_max.value())
        tree.auto_pickup = bool(self.tree_pickup.isChecked())
        tree.pickup_on_move = bool(self.tree_on_move.isChecked())
        tree.auto_eat = bool(self.tree_eat.isChecked())
        tree.collect_after = bool(self.tree_collect.isChecked())
        tree.sunrise = self.tree_sunrise.getTime().toString("HH:mm")
        tree.sunset = self.tree_sunset.getTime().toString("HH:mm")
        tree.pitch_u = round(float(self.tree_pitch.value()), 2)
        tree.blind_side = self.blind_side.currentData()
        for name, box in self.blind_boxes.items():
            setattr(tree, name, int(box.value()))
        tree.blind_chop_hold_s = round(float(self.blind_hold.value()), 2)
        self._save()

    def _save_shop(self, *_args: object) -> None:
        self.config.shop.anchor_count = int(self.anchor_count.value())
        self._save()

    def _save_music(self, *_args: object) -> None:
        music = self.config.music
        music.instrument = str(self.music_instrument.currentData())
        music.song = str(self.music_song.currentData() or "")
        music.accompaniment = str(self.music_accomp.currentData() or "")
        music.speed_percent = int(self.music_speed.value())
        music.repeat = int(self.music_repeat.value())
        self._save()

    def _save_tea(self, *_args: object) -> None:
        self.config.tea.count = int(self.tea_count.value())
        self._save()

    def _save_bug(self, *_args: object) -> None:
        self.config.auto_bug.equip_net = bool(self.equip_net.isChecked())
        self._save()

    def _toggle_log(self) -> None:
        """「日志开关」热键：切设置里「游戏里显示日志」那个开关（会一起存下来）。"""
        if not self.overlay.available:
            return
        on = not self.overlay_card.switch.isChecked()
        self.overlay_card.switch.setChecked(on)
        self.logs.put(f"{stamp()} 游戏里的日志：{'开' if on else '关'}")

    def _save_log(self, *_args: object) -> None:
        self.config.log.overlay = bool(self.overlay_card.switch.isChecked())
        self.config.log.file = bool(self.log_file_card.switch.isChecked())
        self.config.log.overlay_background = bool(self.overlay_bg_card.switch.isChecked())
        self.config.log.overlay_font_px = int(self.overlay_font.value())
        self._save()

    def _change_theme(self, *_args: object) -> None:
        self.config.ui_theme = self.theme.currentData()
        apply_theme(self.config.ui_theme)
        self._save()

    def _browse_game(self) -> None:
        current = Path(self.game_path.text().strip().strip('"') or ".")
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"选择 {GAME_EXE}",
            str(current.parent if current.suffix else current),
            f"{GAME_EXE} ({GAME_EXE});;程序 (*.exe)",
        )
        if path:
            self.game_path.setText(str(Path(path)))
            self._save_quick_start()

    def _quick_start(self) -> None:
        if self.engine.status.starting:
            self.engine.cancel_start()
            return
        self._save_quick_start()
        self.engine.quick_start()

    def _claim_footprint(self) -> None:
        if self.claim_btn.property("claiming"):
            self.engine.cancel_claim()
        else:
            self.engine.claim_footprint()

    def _cook(self) -> None:
        # 按按钮上显示的状态来：做完自动停下的那一下、按钮还没刷新时点「停止烹饪」，不能变成又开始做
        if self.cook_btn.property("cooking"):
            self.engine.cancel_cook()
        else:
            self.engine.cook()

    def _save_daily(self, *_args: object) -> None:
        d = self.config.daily
        d.start_game = bool(self.daily_start_game.isChecked())
        d.delete_read_mail = bool(self.daily_delete_mail.switch.isChecked())
        d.builtin_codes = bool(self.daily_builtin_codes.switch.isChecked())
        d.custom_codes = self.daily_codes.text().strip()
        self._save()

    def _patrol(self, mode: str) -> None:
        # 正在跑（哪一种都算）就停下，没跑就开始点的这一种
        if self.engine.status.patrol:
            self.engine.cancel_patrol()
        else:
            self.engine.patrol(mode)

    def _fish(self) -> None:
        # 按按钮上显示的状态来，同 _cook
        if self.fish_btn.property("fishing"):
            self.engine.cancel_fish()
        else:
            self.engine.fish()

    def _buy_anchor(self) -> None:
        # 和烹饪一样按按钮上显示的状态来
        if self.buy_btn.property("buying"):
            self.engine.cancel_buy()
        else:
            self.engine.buy_anchor()

    def _open_songs(self) -> None:
        _open_folder(songs_dir(str(self.music_instrument.currentData())))

    def _change_instrument(self, *_args: object) -> None:
        self.config.music.instrument = str(self.music_instrument.currentData())
        self._reload_songs()

    def _reload_songs(self) -> None:
        """重新读这种乐器的曲子文件夹，更新下拉列表（选着的曲子还在就还选它）。"""
        instrument = str(self.music_instrument.currentData())
        songs, errors = all_songs(instrument)
        current = self.config.music.song
        self.music_song.blockSignals(True)
        self.music_song.clear()
        names = sorted_songs([n for n in songs if not is_accompaniment(n)])
        for name in names:
            self.music_song.addItem(name, userData=name)
        self.music_song.setCurrentIndex(names.index(current) if current in names else 0)
        self.music_song.blockSignals(False)
        accomp = self.config.music.accompaniment
        parts = ["", *sorted_songs([n for n in songs if is_accompaniment(n)])]
        self.music_accomp.blockSignals(True)
        self.music_accomp.clear()
        for name in parts:
            self.music_accomp.addItem(name or NO_ACCOMPANIMENT, userData=name)
        self.music_accomp.setCurrentIndex(parts.index(accomp) if accomp in parts else 0)
        self.music_accomp.blockSignals(False)
        names = sorted_songs(list(songs))
        for err in errors:
            self._log(f"曲子文件读不了：{err}")
        self._log(f"{instrument}的曲子：{'、'.join(names) or '还没有，打开曲子文件夹放 .txt'}")
        self._save_music()

    def _chosen_song(self) -> Song | None:
        """现在选着的：选了伴奏就是伴奏，没选就是曲子（和按「演奏」时弹的一样）。"""
        music = self.config.music
        return all_songs(music.instrument)[0].get(music.accompaniment or music.song)

    def _listen(self, what: str) -> None:
        """试听：what 是 song（只放选中的）或 band（四种乐器一起）；正在放就停下。"""
        playing = self.preview.owner
        self.preview.stop()
        song = self._chosen_song()
        if playing != what and song is not None:
            parts = preview.band_parts(song.name) if what == "band" else {}
            parts[song.instrument] = song
            if what == "band" and len(parts) < len(INSTRUMENTS):
                absent = "、".join(i for i in INSTRUMENTS if i not in parts)
                self._log(f"试听《{preview.base_name(song.name)}》：没有{absent}的谱子，只放{'、'.join(parts)}")
            speed = self.config.music.speed_percent / 100
            if not self.preview.start(preview.mix([preview.render_part(s, speed) for s in parts.values()]), what):
                self._log("试听放不出声音：看看电脑有没有接耳机 / 音箱")
        self._update_listen()

    def _update_listen(self) -> None:
        self.preview.position()  # 放完了会自己收尾
        owner = self.preview.owner
        for button, what, text in (
            (self.listen_btn, "song", "试听"),
            (self.listen_band_btn, "band", "四个乐器一起听"),
        ):
            label = "停止试听" if owner == what else text
            if button.text() != label:
                button.setText(label)

    def _tune(self) -> None:
        """打开选中曲子的调音窗口；已经开着一个就先关掉它（没保存会问）。"""
        song = self._chosen_song()
        if song is None:
            return
        if self.tune_window is not None and not self.tune_window.close():
            return
        self.preview.stop()
        tuned = tuned_path(song.instrument, song.name).exists()
        self.tune_window = TuneWindow(song, self.preview, lambda: self.config.music.speed_percent / 100, tuned)
        self.tune_window.setWindowIcon(self.windowIcon())
        self.tune_window.saved.connect(self._reload_songs)
        self.tune_window.show()

    def _play_music(self) -> None:
        # 和烹饪一样按按钮上显示的状态来
        if self.music_btn.property("playing"):
            self.engine.cancel_music()
        else:
            self.engine.play_music()

    def _band_start(self, at: float) -> None:
        """乐队：约好 at 一起开始（马上去拿乐器、打开演奏界面，到点按第一个音）；正在等 / 演奏时点 = 取消。"""
        if self._band_at is not None or self.music_btn.property("playing"):
            self.engine.cancel_music()
            self._band_at = None
            self._band_started = False
            self._update_band()
            return
        self._band_at = at
        self._band_started = False
        offset = self._time_check.offset if self._time_check is not None else 0.0
        shift = band_shift(self.config.music.band_ping_ms, self.config.music.band_offset_ms)
        local = at - offset + shift  # 标准时间 → 本机时间，再按 ping 和微调提前 / 推后
        extra = f"，我这边{'推后' if shift > 0 else '提前'} {abs(shift) * 1000:.0f} 毫秒" if shift else ""
        self._log(f"乐队：约好 {_clock(at)} 一起开始（{self._time_note()}{extra}），先拿出乐器、打开演奏界面")
        self.engine.play_music(local)
        self._update_band()

    def _net_now(self) -> float:
        """标准时间：本机时间加上网络对时量出来的差（没对上就是本机时间）。"""
        return time.time() + (self._time_check.offset if self._time_check is not None else 0.0)

    def _time_note(self) -> str:
        if self._time_check is None:
            return "没连上时间服务器，用电脑自己的时间" if not self._time_checking else "正在对时"
        ms = self._time_check.offset * 1000
        fast = "慢" if ms > 0 else "快"
        return f"已对时：电脑{fast} {abs(ms):.0f} 毫秒，误差 ±{self._time_check.rtt * 500:.0f} 毫秒"

    def _check_time(self) -> None:
        """在后台问时间服务器（要一两秒），问完 _update_band 会显示。"""
        if self._time_checking:
            return
        self._time_checking = True

        def run() -> None:
            result = nettime.check()
            if result is not None:
                self._time_check = result
            self._time_checking = False
            self._log(f"对时：{self._time_note()}" + (f"（{result.server}）" if result else ""))

        threading.Thread(target=run, name="nettime", daemon=True).start()

    def _save_band_offset(self, *_args: object) -> None:
        self.config.music.band_offset_ms = int(self.band_offset.value())
        self.config.music.band_ping_ms = int(self.band_ping.value())
        self._save()

    def _band_start_picked(self) -> None:
        if self._band_at is not None or self.music_btn.property("playing"):
            self._band_start(0.0)  # 取消
            return
        picked = self.band_time.getTime()
        now = self._net_now()
        at = datetime.fromtimestamp(now).replace(
            hour=picked.hour(), minute=picked.minute(), second=picked.second(), microsecond=0
        )
        if at.timestamp() - now < BAND_MIN_LEAD:
            self._log(f"乐队：{at:%H:%M:%S} 已经过了或太近（要至少提前 {BAND_MIN_LEAD} 秒），选晚一点的时间")
            return
        self._band_start(at.timestamp())

    def _update_band(self) -> None:
        """每 200ms：电脑时间、下一个整分钟、乐队在等还是在演奏，按钮在「开始」和「取消」之间切。"""
        now = self._net_now()
        playing = bool(self.engine.status.playing)
        if self._band_at is not None:
            if playing:
                self._band_started = True
            elif self._band_started or now > self._band_at + 5:  # 演奏完 / 停下了 / 没开始成（日志里有原因）
                self._band_at = None
                self._band_started = False
        self.band_next.setText(_clock(next_band_start(now)))
        if self._band_at is None:
            state = f"现在 {_clock(now)} · {self._time_note()}"
        elif now < self._band_at:
            state = f"现在 {_clock(now)} · 等 {_clock(self._band_at)} 一起开始，还有 {int(self._band_at - now) + 1} 秒"
        else:
            state = f"现在 {_clock(now)} · {_clock(self._band_at)} 开始的，正在演奏"
        self.band_state.setText(state)
        busy = self._band_at is not None or playing
        for btn, idle in ((self.band_minute_btn, "整分钟开始"), (self.band_time_btn, "到点开始")):
            if btn.property("busy") != busy:
                btn.setProperty("busy", busy)
                btn.setText("取消" if busy else idle)
                btn.setIcon(FIF.CLOSE if busy else FIF.PLAY)

    def _visit(self) -> None:
        if self.visit_btn.property("visiting"):
            self.engine.cancel_visit()
        else:
            self.engine.visit(win32.get_clipboard())

    def _save_visit(self, *_args: object) -> None:
        self.config.visit.auto = bool(self.visit_auto.isChecked())
        self._save()

    def _pick_gift_friends(self) -> None:
        g = self.config.gift
        if not g.known:
            self.engine.log("还没有好友名单：先点「识别名单」")
            return
        chosen = pick_friends(list(g.known), pick_targets(g.names, g.known)[0], self)
        if chosen is not None:
            self.gift_names.setText("，".join(chosen))
            self._save_gift()

    def _pick_water_friends(self) -> None:
        known = list(self.config.gift.known)
        if not known:
            self.engine.log("还没有好友名单：先点送礼卡片里的「识别名单」")
            return
        chosen = pick_friends(known, pick_targets(self.config.water.names, known)[0], self, "给谁浇花", "只给打勾的浇")
        if chosen is not None:
            self.water_names.setText("，".join(chosen))
            self._save_water()

    def _save_water(self, *_args: object) -> None:
        w = self.config.water
        w.names = self.water_names.text().strip()
        w.fields = int(self.water_fields.value())
        w.lanes = int(self.water_lanes.value())
        w.route = self.water_route.text().strip()
        w.return_home = bool(self.water_home.isChecked())
        self._save()

    def _save_gift(self, *_args: object) -> None:
        g = self.config.gift
        g.max_friends = int(self.gift_max.value())
        g.names = self.gift_names.text().strip()
        g.route = self.gift_route.text().strip()
        g.return_home = bool(self.gift_home.isChecked())
        self._save()

    def _watch_clipboard(self) -> None:
        """「复制了就去」开着时，剪贴板一变就看是不是星空码。拜访途中自己放进去的不算。"""
        version = win32.clipboard_version()
        if version == self._clipboard_version:
            return
        self._clipboard_version = version
        if not self.config.visit.auto or self.engine.status.visiting:
            return
        code = find_code(win32.get_clipboard())
        if code is not None:
            self.engine.visit(code)

    def _share_tea(self) -> None:
        # 和烹饪一样按按钮上显示的状态来
        if self.tea_btn.property("sharing"):
            self.engine.cancel_tea()
        else:
            self.engine.share_tea()

    def _collect_all(self) -> None:
        # 和烹饪一样按按钮上显示的状态来
        if self.collect_btn.property("collecting"):
            self.engine.cancel_collect()
        else:
            self.engine.collect_all()

    def _relaunch_admin(self) -> None:
        # 新进程起来要注册同样的热键、操作同一个游戏：先把这边的热键放掉、截图循环暂停
        self.engine.paused.set()
        self._stop_hotkey()
        if win32.relaunch_as_admin():
            self.close()
            return
        self.engine.paused.clear()
        self._start_hotkey(retry_seconds=0)  # 是自己刚放掉的，注册不上就是被占了，不用重试
        self._log("以管理员重启没有成功（UAC 被取消，或新进程启动后立即退出）")

    # ------------------------------------------------------------ 热键

    def _bindings(self) -> dict[str, tuple[str, Callable[[], None]]]:
        hk = self.config.hotkeys
        return {
            "toggle_dialogue": (hk.toggle_dialogue, lambda: self._toggle(self.engine.toggle_dialogue)),
            "toggle_pick": (hk.toggle_pick, lambda: self._toggle(self.engine.toggle_pick)),
            "toggle_catch": (hk.toggle_catch, lambda: self._toggle(self.engine.toggle_catch)),
            "toggle_bug": (hk.toggle_bug, lambda: self._toggle(self.engine.toggle_bug)),
            "toggle_eat": (hk.toggle_eat, lambda: self._toggle(self.engine.toggle_eat)),
            "toggle_jump": (hk.toggle_jump, lambda: self._toggle(self.engine.toggle_jump)),
            "toggle_broadcast": (hk.toggle_broadcast, lambda: self._toggle(self.engine.toggle_broadcast)),
            "toggle_all": (hk.toggle_all, lambda: self._toggle(self.engine.toggle_all)),
            "claim_footprint": (hk.claim_footprint, self.engine.toggle_claim),
            "show_window": (hk.show_window, self._request_window_toggle),
            "toggle_log": (hk.toggle_log, self._log_request.set),
            "cook": (hk.cook, self.engine.toggle_cook),
            "fish": (hk.fish, self.engine.toggle_fish),
            "daily": (hk.daily, self.engine.toggle_daily),
            "fish_coastal": (hk.fish_coastal, lambda: self.engine.toggle_patrol("coastal")),
            "fish_bazaar": (hk.fish_bazaar, lambda: self.engine.toggle_patrol("bazaar")),
            "fish_pond": (hk.fish_pond, lambda: self.engine.toggle_patrol("pond")),
            "chop_trees": (hk.chop_trees, lambda: self.engine.toggle_patrol("tree")),
            "pickup_drops": (hk.pickup_drops, lambda: self.engine.toggle_patrol("tree_pickup")),
            "recipe_plan": (hk.recipe_plan, lambda: self.engine.toggle_patrol("recipe_plan")),
            "value_cook": (hk.value_cook, lambda: self.engine.toggle_patrol("value_cook")),
            "flower_place": (hk.flower_place, lambda: self.engine.toggle_patrol("flower_place")),
            "friend_gift": (hk.friend_gift, lambda: self.engine.toggle_patrol("gift")),
            "water_flowers": (hk.water_flowers, lambda: self.engine.toggle_patrol("water")),
            "buy_anchor": (hk.buy_anchor, self.engine.toggle_buy),
            "collect_all": (hk.collect_all, self.engine.toggle_collect),
            "share_tea": (hk.share_tea, self.engine.toggle_tea),
            "play_music": (hk.play_music, self.engine.toggle_music),
        }

    def _start_hotkey(self, retry_seconds: float = 3.0, announce: bool = False) -> None:
        """起热键线程。不在这里等注册结果（注册不上时要重试几秒，等的话窗口会卡住），由 _hotkey_ready 去看。"""
        thread = win32.HotkeyThread(
            self._bindings(), on_error=self._log, retry_seconds=retry_seconds, labels=HOTKEY_LABELS
        )
        self.hotkey = thread
        thread.start()
        QTimer.singleShot(50, lambda: self._hotkey_ready(thread, announce))

    def _hotkey_ready(self, thread: win32.HotkeyThread, announce: bool) -> None:
        if thread is not self.hotkey or self._closing:
            return  # 已经换成新的线程了
        if not thread.ok.is_set():
            QTimer.singleShot(100, lambda: self._hotkey_ready(thread, announce))
            return
        for name in self.hotkey_cards:
            if name != self.recording:
                self._set_hotkey_note(name, thread.failures.get(name, ""))
        for name, reason in thread.failures.items():
            self._log(f"热键「{HOTKEY_LABELS[name]}」{getattr(self.config.hotkeys, name)} 不能用：{reason}")
        if announce:
            keys = "，".join(f"{HOTKEY_LABELS[name]} {key}" for name, key in self.working_hotkeys().items())
            self._log(f"已启动。热键：{keys or '没有'}")

    def working_hotkeys(self) -> dict[str, str]:
        """真正注册上、按了会起作用的热键：{名字: 热键文字}。"""
        thread = self.hotkey
        if thread is None or not thread.ok.is_set() or self.recording is not None:
            return {}
        hk = self.config.hotkeys
        return {
            name: getattr(hk, name)
            for name, _, _ in HOTKEY_ACTIONS
            if getattr(hk, name) and name not in thread.failures
        }

    def _stop_hotkey(self) -> None:
        if self.hotkey:
            self.hotkey.stop()
            self.hotkey.join(1)
            self.hotkey = None

    def _set_hotkey_note(self, name: str, problem: str) -> None:
        """卡片的说明行：平时是这个热键干什么，有问题时换成问题（红字）。"""
        card = self.hotkey_cards[name]
        default = next(content for n, _, content in HOTKEY_ACTIONS if n == name)
        card.contentLabel.setText(f"⚠ {problem}" if problem else default)
        card.contentLabel.setStyleSheet(f"color: {WARN_COLOR};" if problem else "")

    def _refresh_hotkey_buttons(self) -> None:
        for name, btn in self.hotkey_buttons.items():
            if name != self.recording:
                btn.setText(getattr(self.config.hotkeys, name) or "未设置")

    def start_record(self, name: str) -> None:
        if self.recording == name:
            return
        if self.recording is not None:
            self.cancel_record(self.recording)
        # 已注册的热键按下去窗口收不到（被系统拦走了），录之前先全部放掉
        self._stop_hotkey()
        self.recording = name
        btn = self.hotkey_buttons[name]
        btn.setText("请按下新热键…")
        self._set_hotkey_note(name, "")
        self.hotkey_cards[name].contentLabel.setText("按下新热键；Esc / 退格清空，点别处取消")
        btn.setFocus()
        btn.grabKeyboard()

    def on_record_key(self, name: str, vk: int) -> None:
        if self.recording != name:
            return
        result = hotkey.record_key(vk, win32.modifier_state())
        if result.kind == "wait":
            return
        if result.kind == "reject":
            self._set_hotkey_note(name, result.message)
            return
        text = result.text if result.kind == "set" else ""
        if text:
            new = hotkey.parse_hotkey(text)
            for other, label, _ in HOTKEY_ACTIONS:
                value = getattr(self.config.hotkeys, other)
                if other != name and value and hotkey.check_hotkey(value) is None and hotkey.parse_hotkey(value) == new:
                    self._set_hotkey_note(name, f"{text} 已经给「{label}」用了")
                    return
        setattr(self.config.hotkeys, name, text)
        self._save()
        self._log(f"热键「{HOTKEY_LABELS[name]}」改为 {text or '未设置'}")
        self._finish_record()

    def cancel_record(self, name: str) -> None:
        if self.recording == name:
            self._finish_record()

    def _finish_record(self) -> None:
        name = self.recording
        self.recording = None
        if name is not None:
            self.hotkey_buttons[name].releaseKeyboard()
            self._set_hotkey_note(name, "")
        self._refresh_hotkey_buttons()
        if self._closing:
            return
        # 刚才是自己放掉的，不用等别的进程：注册不上就是被占用了，不重试（免得卡几秒）
        self._start_hotkey(retry_seconds=0)

    # ------------------------------------------------------------ 日志 / 状态

    def _log(self, text: str) -> None:
        # 可能从截图线程 / 热键线程调用，放进队列由界面线程显示。时间在这里记（精确到毫秒），不是显示的时候
        line = f"{stamp()} {text}"
        self.log_file.write(line)
        self.logs.put(line)

    def _sync_switches(self) -> None:
        for key, card in self.home_switches.items():
            _set_switch(card.switch, self._feature_on(key))
        _set_switch(self.dialogue_card.switch, self._feature_on("dialogue"))
        _set_switch(self.pick_card.switch, self._feature_on("pick"))
        _set_switch(self.catch_card.switch, self._feature_on("catch"))
        _set_switch(self.bug_card.switch, self._feature_on("bug"))
        _set_switch(self.eat_card.switch, self._feature_on("eat"))
        _set_switch(self.jump_card.switch, self._feature_on("jump"))
        _set_switch(self.broadcast_card.switch, self._feature_on("broadcast"))
        _set_switch(self.start_broadcast, self._feature_on("broadcast"))

    def _poll(self) -> None:
        while not self.logs.empty():
            line = self.logs.get()
            self.log_view.appendPlainText(line)
            self.overlay.add(line)
            message = line.split(" ", 1)[-1]
            if message.startswith(("启动游戏失败", "没找到游戏", "保存设置失败", "领取络米足迹超时", "络米足迹被关掉")):
                InfoBar.warning("", message, parent=self, position=InfoBarPosition.TOP_RIGHT, duration=5000)
        st = self.engine.status
        if st.game_found:
            self.window_card.contentLabel.setText(f"{st.size[0]}x{st.size[1]}")
            self.window_state.setText("在前台" if st.foreground else "不在前台")
        else:
            self.window_card.contentLabel.setText("没找到（游戏没开，或者还在启动）")
            self.window_state.setText("")
        self.last_action.setText(f"上一个动作：{st.last_action or '-'}")
        if self._window_request.is_set():
            self._window_request.clear()
            self._toggle_window()
        if self._log_request.is_set():
            self._log_request.clear()
            self._toggle_log()
        self.overlay.set_style(self.config.log.overlay_background, self.config.log.overlay_font_px)
        self.overlay.follow(st.window if self.config.log.overlay and not self._closing else None)
        self._watch_clipboard()
        visiting = st.visiting
        if self.visit_btn.property("visiting") != visiting:
            self.visit_btn.setProperty("visiting", visiting)
            self.visit_btn.setText("停止拜访" if visiting else "前往拜访")
            self.visit_btn.setIcon(FIF.PAUSE if visiting else FIF.SEND)
        count, title, text = st.banner
        if count != self._banner_count:
            self._banner_count = count
            self.banner.alert(title, text)
        self.banner.follow(None if self._closing else st.window)
        starting = st.starting
        if self.start_btn.property("starting") != starting:
            self.start_btn.setProperty("starting", starting)
            self.start_btn.setText("停止自动进入" if starting else "启动游戏")
            self.start_btn.setIcon(FIF.PAUSE if starting else FIF.PLAY_SOLID)
        claiming = st.claiming
        if self.claim_btn.property("claiming") != claiming:
            self.claim_btn.setProperty("claiming", claiming)
            self.claim_btn.setText("停止领取" if claiming else "领取足迹")
            self.claim_btn.setIcon(FIF.PAUSE if claiming else FIF.ACCEPT)
        cooking = st.cooking
        if self.cook_btn.property("cooking") != cooking:
            self.cook_btn.setProperty("cooking", cooking)
            self.cook_btn.setText("停止烹饪" if cooking else "半自动烹饪")
            self.cook_btn.setIcon(FIF.PAUSE if cooking else FIF.CAFE)
        patrol = st.patrol
        for mode, btn, idle in (
            ("coastal", self.coastal_btn, "海岸巡逻"),
            ("bazaar", self.bazaar_btn, "绕桥钓鱼"),
            ("pond", self.pond_btn, "鱼塘巡逻"),
            ("tree", self.tree_btn, "自动砍树"),
            ("tree_pickup", self.tree_pickup_btn, "拾取掉落物"),
            *self.recipe_page.buttons,
            *self.hybrid_page.buttons,
            ("gift", self.gift_btn, "去送礼"),
            ("water", self.water_btn, "去浇花"),
            ("gift_scan", self.gift_scan_btn, "识别名单"),
        ):
            running = patrol == mode
            if btn.property("running") != running:
                btn.setProperty("running", running)
                btn.setText("停止" if running else idle)
                btn.setIcon(FIF.PAUSE if running else FIF.PLAY)
        self.recipe_page.refresh(patrol)
        self.hybrid_page.refresh(patrol)
        picks = f"选好友（{len(self.config.gift.known)}）"
        if self.gift_pick_btn.text() != picks:
            self.gift_pick_btn.setText(picks)
        self.flow_panel.refresh(st.daily, st.daily_task, st.daily_results)
        fishing = st.fishing
        if self.fish_btn.property("fishing") != fishing:
            self.fish_btn.setProperty("fishing", fishing)
            self.fish_btn.setText("停止钓鱼" if fishing else "自动钓鱼")
            self.fish_btn.setIcon(FIF.PAUSE if fishing else FIF.PLAY)
        buying = st.buying
        if self.buy_btn.property("buying") != buying:
            self.buy_btn.setProperty("buying", buying)
            self.buy_btn.setText("停止购买" if buying else "购买星锚")
            self.buy_btn.setIcon(FIF.PAUSE if buying else FIF.SHOPPING_CART)
        playing = st.playing
        if self.music_btn.property("playing") != playing:
            self.music_btn.setProperty("playing", playing)
            self.music_btn.setText("停止演奏" if playing else "演奏")
            self.music_btn.setIcon(FIF.PAUSE if playing else FIF.PLAY)
        self._update_listen()
        self._update_band()
        sharing = st.sharing_tea
        if self.tea_btn.property("sharing") != sharing:
            self.tea_btn.setProperty("sharing", sharing)
            self.tea_btn.setText("停止递茶" if sharing else "递茶")
            self.tea_btn.setIcon(FIF.PAUSE if sharing else FIF.CAFE)
        collecting = st.collecting
        if self.collect_btn.property("collecting") != collecting:
            self.collect_btn.setProperty("collecting", collecting)
            self.collect_btn.setText("停止领取" if collecting else "一键领取")
            self.collect_btn.setIcon(FIF.PAUSE if collecting else FIF.HEART)
        self._sync_switches()
        working = self.working_hotkeys()
        for key, _, _, _, hk_name in FEATURES:
            card = self.home_switches[key]
            hk = working.get(hk_name)
            card.contentLabel.setText(f"{card.base_content}　·　热键 {hk}" if hk else card.base_content)

    def _request_window_toggle(self) -> None:
        """热键线程里按了「显示 / 收起窗口」：只在游戏或 BetterPP 在前台时记下来，交给 _poll 去做。

        F12 不会被拦下，别的程序也收得到；在浏览器、编辑器里按 F12 不该把 BetterPP 拉出来。
        """
        if win32.foreground_is_game_or_self():
            self._window_request.set()

    def _toggle_window(self) -> None:
        """「显示 / 收起窗口」热键：不在最前面就拿到最前面，已经在最前面就最小化、把游戏放回前台。"""
        hwnd = int(self.winId())
        if self.isVisible() and not self.isMinimized() and win32.is_foreground(hwnd):
            self.showMinimized()
            self.engine.focus_game()
            return
        # 只去掉「最小化」，原来是最大化的话还是最大化
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        win32.force_foreground(hwnd)

    def closeEvent(self, e: QCloseEvent) -> None:
        if self.tune_window is not None and not self.tune_window.close():
            e.ignore()  # 调音没保存，选了「接着改」
            return
        self.preview.stop()
        self._closing = True
        self._timer.stop()
        self.overlay.close()
        self.banner.close()
        # 不只是叫停：等后台线程停下，把按着的键 / 左键松开，再退出
        self.engine.shutdown()
        if self.recording is not None:
            self.hotkey_buttons[self.recording].releaseKeyboard()
            self.recording = None
        self._stop_hotkey()
        super().closeEvent(e)

    def run(self) -> None:
        self.engine.start()
        self._start_hotkey(announce=True)
        if self._start_game_on_run:
            self.engine.quick_start()
        self._timer.start(200)
        self._poll()
        self.show()
        self.expand_navigation()

    def expand_navigation(self) -> None:
        """左边导航栏默认展开（图标 + 文字）；窗口拉窄到 900 以下会自动收起。"""
        if self.width() >= 900:
            self.navigationInterface.expand(useAni=False)


def apply_theme(name: str) -> None:
    setTheme(THEMES.get(name, Theme.DARK))
    setThemeColor(ACCENT)


def _open_folder(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.startfile(path)


def main(config: AppConfig, start_game: bool = False) -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(config.ui_theme)
    window = App(config, start_game)
    window.run()
    sys.exit(app.exec())
