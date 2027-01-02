"""「每日一条龙」页的主体：上面一排流程页签，左边任务列表（打勾、点选），右边选着的任务的说明、顺序和设置。

只管界面和改 config.flows；开始 / 停下由外面传进来的 run、stop 做，任务自己的设置卡片也由外面做好传进来。
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, QTime
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    IconWidget,
    LineEdit,
    MessageBox,
    MessageBoxBase,
    PrimaryPushButton,
    PushButton,
    RoundMenu,
    StrongBodyLabel,
    SubtitleLabel,
    SwitchButton,
    TabBar,
    TabCloseButtonDisplayMode,
    TimePicker,
    ToolButton,
)
from qfluentwidgets import FluentIcon as FIF

from betterpp.config import AppConfig
from betterpp.flow import ENDLESS, PRESETS, TASKS, Flow, FlowTask, preset

ICONS = {
    "mail": FIF.MAIL,
    "events": FIF.CALENDAR,
    "footprint": FIF.HEART,
    "encyclopedia": FIF.LIBRARY,
    "bazaar": FIF.SHOPPING_CART,
    "redeem": FIF.TAG,
    "gift": FIF.PEOPLE,
    "water": FIF.LEAF,
    "coastal": FIF.GLOBE,
    "bazaar_fish": FIF.SHOPPING_CART,
    "pond": FIF.LEAF,
    "tree": FIF.CUT,
    "tree_pickup": FIF.LEAF,
    "fish": FIF.LEAF,
    "cook": FIF.CAFE,
    "recipe_plan": FIF.MENU,
    "value_cook": FIF.CAFE,
    "buy_anchor": FIF.SHOPPING_CART,
    "tea": FIF.CAFE,
    "close_game": FIF.POWER_BUTTON,
}


class NameDialog(MessageBoxBase):
    """给流程起名字。"""

    def __init__(self, title: str, name: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.edit = LineEdit()
        self.edit.setText(name)
        self.edit.setMaxLength(20)
        self.edit.setMinimumWidth(320)
        self.edit.selectAll()
        self.viewLayout.addWidget(SubtitleLabel(title))
        self.viewLayout.addWidget(self.edit)
        self.yesButton.setText("确定")
        self.cancelButton.setText("取消")


def ask_name(title: str, name: str, parent: QWidget) -> str:
    """弹窗问名字；取消返回空字符串。"""
    dialog = NameDialog(title, name, parent)
    return dialog.edit.text().strip() if dialog.exec() else ""


def confirm(title: str, text: str, parent: QWidget) -> bool:
    box = MessageBox(title, text, parent)
    box.yesButton.setText("删除")
    box.cancelButton.setText("取消")
    return bool(box.exec())


class TaskRow(CardWidget):
    """任务列表里的一行：勾、图标、名字，下面一行小字是状态或提醒。"""

    def __init__(self, key: str, on: bool) -> None:
        super().__init__()
        self.key = key
        self.setFixedHeight(58)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 6, 12, 6)
        row.setSpacing(10)
        self.check = CheckBox()
        self.check.setChecked(on)
        self.check.setFixedWidth(24)
        self.check.setAccessibleName(TASKS[key].title)
        icon = IconWidget(ICONS[key])
        icon.setFixedSize(18, 18)
        texts = QVBoxLayout()
        texts.setSpacing(0)
        self.title = BodyLabel(TASKS[key].title)
        self.sub = CaptionLabel("")
        self.sub.setTextColor("#606060", "#a0a0a0")
        texts.addStretch(1)
        texts.addWidget(self.title)
        texts.addWidget(self.sub)
        texts.addStretch(1)
        row.addWidget(self.check)
        row.addWidget(icon)
        row.addLayout(texts, 1)

    def set_sub(self, text: str) -> None:
        if self.sub.toolTip() != text or not self.sub.text():
            self.sub.setToolTip(text)
            self.sub.setText(self.sub.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, 215))
        self.sub.setVisible(bool(text))

    def set_selected(self, on: bool) -> None:
        font = self.title.font()
        font.setBold(on)
        self.title.setFont(font)
        # 选着的那行用主题色描边
        self.setStyleSheet("TaskRow { border: 1px solid #e6a23c; border-radius: 5px; }" if on else "")


class FlowPanel(QWidget):
    def __init__(
        self,
        config: AppConfig,
        options: dict[str, list[QWidget]],
        save: Callable[[], None],
        run: Callable[[str, list[str]], None],
        stop: Callable[[], None],
    ) -> None:
        super().__init__()
        self.config = config
        self.flows = config.flows
        self.options = options
        self._save = save
        self._run = run
        self._stop = stop
        self.running = False
        self.selected = ""
        self.rows: list[TaskRow] = []
        self._loading = False  # 正在照着设置摆控件：这时候控件发的信号不是用户改的
        self._progress: tuple[str, dict[str, str]] = ("", {})

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)
        root.addLayout(self._build_bar())
        body = QHBoxLayout()
        body.setSpacing(20)
        body.addWidget(self._build_list(), 0, Qt.AlignmentFlag.AlignTop)
        body.addWidget(self._build_detail(), 1, Qt.AlignmentFlag.AlignTop)
        root.addLayout(body)
        self._load_tabs()
        self._load_flow()

    # ------------------------------------------------------------ 摆控件

    def _build_bar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.tabs = TabBar()
        self.tabs.setMovable(False)
        self.tabs.setScrollable(True)
        self.tabs.setTabMaximumWidth(170)
        self.tabs.setTabShadowEnabled(False)
        self.tabs.setCloseButtonDisplayMode(TabCloseButtonDisplayMode.ON_HOVER)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.tabs.tabCloseRequested.connect(self.delete_flow)
        self.tabs.tabBarDoubleClicked.connect(lambda _i: self.rename_flow())
        self.tabs.tabAddRequested.connect(self._show_new_menu)
        self.rename_btn = ToolButton(FIF.EDIT)
        self.rename_btn.setToolTip("给这套流程改名")
        self.rename_btn.clicked.connect(self.rename_flow)
        self.start_btn = PrimaryPushButton(FIF.PLAY_SOLID, "开始")
        self.start_btn.setMinimumWidth(120)
        self.start_btn.clicked.connect(self._start_clicked)
        bar.addWidget(self.tabs, 1)
        bar.addWidget(self.rename_btn)
        bar.addWidget(self.start_btn)
        return bar

    def _build_list(self) -> QWidget:
        box = QWidget()
        box.setFixedWidth(310)
        self.list_layout = QVBoxLayout(box)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(6)
        head = QHBoxLayout()
        self.check_all = CheckBox("")
        self.check_all.clicked.connect(self._toggle_all)
        self.add_btn = PushButton(FIF.ADD, "添加任务")
        self.add_btn.clicked.connect(self._show_add_menu)
        head.addWidget(self.check_all, 1)
        head.addWidget(self.add_btn)
        self.list_layout.addLayout(head)
        self.empty = CaptionLabel("这套流程还是空的，点「添加任务」")
        self.list_layout.addWidget(self.empty)
        return box

    def _build_detail(self) -> QWidget:
        box = QWidget()
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(10)
        self.detail = QWidget()
        inner = QVBoxLayout(self.detail)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(10)
        self.detail_title = SubtitleLabel("")
        self.detail_note = BodyLabel("")
        self.detail_note.setWordWrap(True)
        self.only_btn = PushButton(FIF.PLAY, "只做这项")
        self.only_btn.clicked.connect(lambda: self._run(self.flows.flow.name, [self.selected]))
        self.from_btn = PushButton(FIF.DOWN, "从这项往下做")
        self.from_btn.clicked.connect(self._run_from)
        self.up_btn = ToolButton(FIF.UP)
        self.up_btn.setToolTip("往上移")
        self.up_btn.clicked.connect(lambda: self.move_task(-1))
        self.down_btn = ToolButton(FIF.DOWN)
        self.down_btn.setToolTip("往下移")
        self.down_btn.clicked.connect(lambda: self.move_task(1))
        self.remove_btn = ToolButton(FIF.DELETE)
        self.remove_btn.setToolTip("从这套流程里去掉")
        self.remove_btn.clicked.connect(self.remove_task)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        for w in (self.only_btn, self.from_btn):
            actions.addWidget(w)
        actions.addStretch(1)
        for w in (self.up_btn, self.down_btn, self.remove_btn):
            actions.addWidget(w)
        inner.addWidget(self.detail_title)
        inner.addWidget(self.detail_note)
        inner.addLayout(actions)
        for cards in self.options.values():
            for card in cards:
                inner.addWidget(card)
        col.addWidget(self.detail)

        self.timer_card = CardWidget()
        row = QHBoxLayout(self.timer_card)
        row.setContentsMargins(16, 12, 16, 12)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(StrongBodyLabel("每天定时开始"))
        hint = CaptionLabel("BetterPP 要一直开着；错过了不补")
        hint.setTextColor("#606060", "#a0a0a0")
        texts.addWidget(hint)
        self.timer_switch = SwitchButton()
        self.timer_switch.setOnText("开")
        self.timer_switch.setOffText("关")
        self.timer_switch.checkedChanged.connect(self._save_timer)
        self.timer_picker = TimePicker()
        self.timer_picker.timeChanged.connect(self._save_timer)
        row.addLayout(texts, 1)
        row.addWidget(self.timer_picker)
        row.addSpacing(8)
        row.addWidget(self.timer_switch)
        col.addWidget(self.timer_card)
        return box

    # ------------------------------------------------------------ 照设置刷新

    def _load_tabs(self) -> None:
        self._loading = True
        while self.tabs.count():
            self.tabs.removeTab(self.tabs.count() - 1)
        for i, flow in enumerate(self.flows.items):
            self.tabs.addTab(f"flow{i}", flow.name)
        self.tabs.setCurrentIndex(self.flows.items.index(self.flows.flow))
        self._loading = False

    def _load_flow(self, select: str = "") -> None:
        flow = self.flows.flow
        self._loading = True
        for row in self.rows:
            self.list_layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        self.rows = []
        for task in flow.tasks:
            row = TaskRow(task.key, task.on)
            row.check.clicked.connect(lambda _on=False, r=row: self._check(r))
            row.clicked.connect(lambda key=task.key: self.select(key))
            self.list_layout.addWidget(row)
            self.rows.append(row)
        self.empty.setVisible(not self.rows)
        hour, minute = flow.time.split(":")
        self.timer_picker.setTime(QTime(int(hour), int(minute)))
        self.timer_switch.setChecked(flow.timed)
        self._loading = False
        keys = [t.key for t in flow.tasks]
        self.select(select if select in keys else (keys[0] if keys else ""))
        self._refresh_list()

    def select(self, key: str) -> None:
        self.selected = key
        for row in self.rows:
            row.set_selected(row.key == key)
        self.detail.setVisible(bool(key))
        for k, cards in self.options.items():
            for card in cards:
                card.setVisible(k == key)
        if key:
            self.detail_title.setText(TASKS[key].title)
            self.detail_note.setText(TASKS[key].note)
            keys = [t.key for t in self.flows.flow.tasks]
            self.up_btn.setEnabled(keys.index(key) > 0)
            self.down_btn.setEnabled(keys.index(key) < len(keys) - 1)

    def _hint(self, key: str) -> str:
        """没在跑的时候名字下面的小字：只提醒会影响后面任务的。"""
        fish = self.config.fish
        limited = fish.max_casts if key == "fish" else fish.patrol_max_catches or fish.patrol_max_minutes
        if key == "tree_pickup" and self.config.tree.route == "blind":
            return "盲砍没有白线，没法沿路捡"
        if key in ENDLESS and not limited:
            return "没设上限：会一直钓，后面的要等它停"
        if key == "recipe_plan" and not self.config.recipes.plan.strip():
            return "「食谱」页的菜谱清单还是空的"
        if key in ("cook", "recipe_plan", "value_cook") and self.rows and self.rows[0].key != key:
            return "要先打开菜谱界面，建议移到最前面"
        if key == "close_game":
            return "最后才关"
        return ""

    def _refresh_list(self) -> None:
        tasks = self.flows.flow.tasks
        on = sum(t.on for t in tasks)
        self.check_all.setText(f"勾了 {on}/{len(tasks)}")
        self.check_all.setChecked(bool(tasks) and on == len(tasks))
        self.add_btn.setEnabled(len(tasks) < len(TASKS))
        current, results = self._progress
        for row in self.rows:
            if row.key == current:
                row.set_sub("正在做…")
            else:
                row.set_sub(results.get(TASKS[row.key].label) or self._hint(row.key))

    def refresh(self, running: bool, current: str, results: dict[str, str]) -> None:
        """界面每 200ms 调一次：开始 / 停止按钮、正在做哪一项、各项结果。"""
        if running != self.running:
            self.running = running
            self.start_btn.setText("停止" if running else "开始")
            self.start_btn.setIcon(FIF.PAUSE if running else FIF.PLAY_SOLID)
            self.only_btn.setEnabled(not running)
            self.from_btn.setEnabled(not running)
        self._progress = (current, dict(results))
        self._refresh_list()

    # ------------------------------------------------------------ 用户点的

    def _changed(self) -> None:
        self._save()
        self._refresh_list()

    def _start_clicked(self) -> None:
        # 按按钮上显示的状态来：刚做完、按钮还没刷新时点「停止」，不能变成又开始
        if self.running:
            self._stop()
        else:
            self._run(self.flows.flow.name, self.flows.flow.keys())

    def _run_from(self) -> None:
        self._run(self.flows.flow.name, self.flows.flow.keys(self.selected))

    def _check(self, row: TaskRow) -> None:
        task = self.flows.flow.find(row.key)
        if task is not None:
            task.on = row.check.isChecked()
            self._changed()

    def _toggle_all(self) -> None:
        on = not all(t.on for t in self.flows.flow.tasks)
        for task, row in zip(self.flows.flow.tasks, self.rows, strict=True):
            task.on = on
            row.check.setChecked(on)
        self._changed()

    def _tab_changed(self, index: int) -> None:
        if self._loading or not 0 <= index < len(self.flows.items):
            return
        self.flows.current = index
        self._load_flow()
        self._save()

    def _save_timer(self, *_args: object) -> None:
        if self._loading:
            return
        flow = self.flows.flow
        flow.timed = bool(self.timer_switch.isChecked())
        flow.time = self.timer_picker.getTime().toString("HH:mm")
        self._save()

    def add_task(self, key: str) -> None:
        flow = self.flows.flow
        if flow.find(key) is not None:
            return
        # 关游戏反正最后做：新加的排在它前面，列表看着也是对的
        at = len(flow.tasks)
        if at and flow.tasks[-1].key == "close_game":
            at -= 1
        flow.tasks.insert(at, FlowTask(key))
        self._load_flow(key)
        self._save()

    def remove_task(self) -> None:
        flow = self.flows.flow
        flow.tasks = [t for t in flow.tasks if t.key != self.selected]
        self._load_flow()
        self._save()

    def move_task(self, step: int) -> None:
        tasks = self.flows.flow.tasks
        i = [t.key for t in tasks].index(self.selected)
        j = i + step
        if 0 <= j < len(tasks):
            tasks[i], tasks[j] = tasks[j], tasks[i]
            self._load_flow(self.selected)
            self._save()

    def add_flow(self, flow: Flow) -> None:
        flow.name = self.flows.unique_name(flow.name)
        self.flows.items.append(flow)
        self.flows.current = len(self.flows.items) - 1
        self._load_tabs()
        self._load_flow()
        self._save()

    def new_blank_flow(self) -> None:
        name = ask_name("新流程叫什么", self.flows.unique_name("我的流程"), self.window())
        if name:
            self.add_flow(Flow(name))

    def rename_flow(self) -> None:
        flow = self.flows.flow
        name = ask_name("改名", flow.name, self.window())
        if name and name != flow.name:
            flow.name = self.flows.unique_name(name)
            self._load_tabs()
            self._save()

    def delete_flow(self, index: int) -> None:
        if len(self.flows.items) <= 1:
            MessageBox("删不了", "至少要留一套流程", self.window()).exec()
            return
        if not confirm("删除流程", f"删掉「{self.flows.items[index].name}」？删了找不回来。", self.window()):
            return
        current = self.flows.flow
        # 换一个新列表，不在原地删：引擎线程可能正在看定时
        self.flows.items = [f for i, f in enumerate(self.flows.items) if i != index]
        self.flows.current = self.flows.items.index(current) if current in self.flows.items else max(0, index - 1)
        self._load_tabs()
        self._load_flow()
        self._save()

    def _show_add_menu(self) -> None:
        menu = RoundMenu(parent=self)
        for key, info in TASKS.items():
            if self.flows.flow.find(key) is None:
                menu.addAction(Action(ICONS[key], info.title, triggered=lambda _=False, k=key: self.add_task(k)))
        menu.exec(self.add_btn.mapToGlobal(self.add_btn.rect().bottomLeft()))

    def _show_new_menu(self) -> None:
        menu = RoundMenu(parent=self)
        menu.addAction(Action(FIF.ADD, "空白流程", triggered=lambda _=False: self.new_blank_flow()))
        menu.addSeparator()
        for name, _tasks in PRESETS:
            menu.addAction(Action(name, triggered=lambda _=False, n=name: self.add_flow(preset(n))))
        menu.exec(self.tabs.addButton.mapToGlobal(self.tabs.addButton.rect().bottomLeft()))
