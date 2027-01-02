"""「食谱」页和「杂交」页：菜谱速查、做菜和扫描、花色配方、花阵排布、摆花。

只管界面和改 config.recipes / config.hybrid；任务由外面传进来的 patrol 开始或停下，算花阵在自己的线程里。
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPaintEvent, QPen, QShowEvent
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QHeaderView, QTableWidgetItem, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ComboBox,
    ExpandGroupSettingCard,
    LineEdit,
    PlainTextEdit,
    PushButton,
    SettingCard,
    SettingCardGroup,
    SpinBox,
    SwitchButton,
    TableWidget,
)
from qfluentwidgets import FluentIcon as FIF

from betterpp.config import AppConfig, HybridConfig
from betterpp.gui import Page, _add_right, _combo, _SpinBox, _switch
from betterpp.petit.cooking import handbook
from betterpp.petit.cooking.record import read_inventory, read_record
from betterpp.petit.hybrid import data, flowers, layout
from betterpp.petit.hybrid.flowers import Flower, Recipe
from betterpp.petit.hybrid.garden import M1, M3, Garden, check_garden, estimate, spawn_rate
from betterpp.petit.jobs import OBSTACLE, counted, scanned_flowers
from betterpp.petit.shared.current_account import default_account_key

QUALITIES = {"white": "白", "blue": "蓝及以下", "purple": "紫及以下", "gold": "都行"}
LEAST = {"best": "只做多卖 0.4 的", "good": "多卖 0.2 也做", "even": "不少卖就做"}
VALUE_TIERS = {
    "value_fruit": ("水果", {"tree": "李子、芒果", "islet_tree": "苹果、牛油果、仙人掌果", "crop": "草莓、菠萝、甜瓜",
                           "bred": "火龙果等培育品种", "limited": "蓝莓（沐雪季）"}),
    "value_vegetable": ("蔬菜", {"bamboo": "竹笋", "crop": "番茄等普通作物", "mushroom": "蘑菇", "bred": "大蒜等培育品种"}),
    "value_fish": ("鱼和海鲜", {"home": "普通湖海鱼", "beach": "赶海的海鲜", "islet": "常驻星屿的鱼和海鲜",
                              "limited": "沐雪季的鱼和海鲜"}),
    "value_flower": ("花", {"shop": "商店有种子的花", "islet": "常驻星屿的花", "bred": "培育出来的蓝、紫、金花",
                           "limited": "冰凌花（沐雪季）"}),
}  # fmt: skip
WATER = {n: f"{n} 次" if n else "没有" for n in range(5)}


class SettingsPage(Page):
    """设置控件直接连到设置的字段：改了就写进去、存盘。buttons：(任务, 按钮, 没在跑时的字)，由主窗口统一换「停止」。"""

    def __init__(
        self, name: str, title: str, section: Any, save: Callable[[], None], patrol: Callable[[str], None]
    ) -> None:
        super().__init__(name, title)
        self.section = section
        self.save = save
        self.patrol = patrol
        self.buttons: list[tuple[str, PushButton, str]] = []
        self.fields: dict[str, QWidget] = {}
        self._running = ""

    def put(self, name: str, value: object) -> None:
        if getattr(self.section, name) != value:
            setattr(self.section, name, value)
            self.save()
            self.changed(name)

    def changed(self, name: str) -> None:
        """一项设置改了以后要跟着变的。"""

    def choice(self, name: str, labels: dict[Any, str]) -> ComboBox:
        box = _combo(labels, getattr(self.section, name))
        box.currentIndexChanged.connect(lambda *_: self.put(name, box.currentData()))
        self.fields[name] = box
        return box

    def number(self, name: str, low: int, high: int, unit: str = "", zero: str = "") -> SpinBox:
        box = _SpinBox()
        box.setRange(low, high)
        box.setSuffix(unit)
        if zero:
            box.setSpecialValueText(zero)
        box.setValue(getattr(self.section, name))
        box.valueChanged.connect(lambda value: self.put(name, int(value)))
        self.fields[name] = box
        return box

    def switch(self, name: str) -> SwitchButton:
        switch = _switch(getattr(self.section, name))
        switch.checkedChanged.connect(lambda on: self.put(name, bool(on)))
        self.fields[name] = switch
        return switch

    def line(self, name: str, hint: str) -> LineEdit:
        edit = LineEdit()
        edit.setText(getattr(self.section, name))
        edit.setPlaceholderText(hint)
        edit.setMinimumWidth(320)
        edit.textChanged.connect(lambda text: self.put(name, text.strip()))
        self.fields[name] = edit
        return edit

    def button(self, mode: str, text: str) -> PushButton:
        button = PushButton(FIF.PLAY, text)
        button.setMinimumWidth(150)
        button.clicked.connect(lambda: self.patrol(mode))
        self.buttons.append((mode, button, text))
        return button

    def task(self, mode: str, icon: FIF, title: str, content: str, text: str) -> SettingCard:
        card = SettingCard(icon, title, content)
        _add_right(card, self.button(mode, text))
        return card

    def refresh(self, running: str) -> None:
        """主窗口每次刷新都调：扫描刚做完就重新读记录。"""
        if self._running and not running:
            self.scanned(self._running)
        self._running = running

    def scanned(self, mode: str) -> None:
        """任务 mode 刚停下。"""


def _wrapped(text: str = "") -> BodyLabel:
    label = BodyLabel(text)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


# ---------------------------------------------------------------- 食谱


class RecipePage(SettingsPage):
    COLUMNS = ("菜名", "分类", "力气", "最少花", "卖", "解锁 / 熟练度")

    def __init__(self, config: AppConfig, save: Callable[[], None], patrol: Callable[[str], None]) -> None:
        super().__init__("recipes", "食谱", config.recipes, save, patrol)
        self.record: dict[str, Any] = {}
        self.shown: list[Any] = []
        self._build_cooking()
        self._build_value()
        self._build_scans()
        self._build_handbook()
        self.load_records()

    def _build_cooking(self) -> None:
        group = SettingCardGroup("按清单做菜（要文字识别；还没在游戏里实测）")
        card = ExpandGroupSettingCard(
            FIF.MENU, "按菜谱清单做菜", "先走到灶台打开烹饪界面再点：自己翻菜谱找到清单上的菜，一道道做够份数"
        )
        card.addWidget(self.button("recipe_plan", "按清单做"))
        self.plan = PlainTextEdit()
        self.plan.setPlainText(self.section.plan)
        self.plan.setPlaceholderText("一行一道，比如：\n天然沙拉*5\n时鱼汤*3（鲑鱼，自动）\n菌菇汤*0")
        self.plan.setFixedSize(360, 130)
        self.plan.textChanged.connect(lambda: self.put("plan", self.plan.toPlainText().strip()))
        row = card.addGroup(
            FIF.EDIT,
            "菜谱清单",
            "菜名*份数，0 = 做到食材用完；括号里可以指定每一格放什么，不写就让游戏自己选",
            self.plan,
        )
        row.setFixedHeight(154)
        card.addGroup(
            FIF.TAG, "食材最高用到什么品质", "碰到更好的就停下，不会用掉", self.choice("max_quality", QUALITIES)
        )
        card.addGroup(FIF.TAG, "食材最高用到几星", "有星级的鱼虾才分", self.number("max_stars", 1, 3, " 星"))
        card.addGroup(
            FIF.HEART, "留着不用的食材", "写法：鲑鱼*6；香菇*3", self.line("reserve", "名字*留几个，分号隔开")
        )
        card.addGroup(
            FIF.SYNC,
            "没写份数时做几份",
            "「做选中的菜」也看这个",
            self.number("max_portions", 0, 999, " 份", "做到食材用完"),
        )
        card.addGroup(FIF.UP, "每轮自动加到最多份", "关掉 = 用游戏里现在的份数", self.switch("auto_max_batch"))
        card.addGroup(FIF.ACCEPT, "熟练度当天加满就换下一道", "只想练熟练度时打开", self.switch("stop_when_daily_full"))
        group.addSettingCard(card)
        self.cook_card = card
        group.addSettingCard(
            self.task(
                "recipe_one", FIF.CAFE, "做选中的菜", "先在菜谱里点好一道菜再点，品质、份数照上面的设置", "做选中的菜"
            )
        )
        explore = ExpandGroupSettingCard(
            FIF.SEARCH, "自动探索菜谱", "先打开烹饪界面：用自由烹饪把还没学会的菜各做一份，做出来就学会了（会用掉食材）"
        )
        explore.addWidget(self.button("recipe_explore", "自动探索"))
        explore.addGroup(FIF.EDIT, "要探索的菜", "菜名，顿号隔开", self.line("explore", "比如：菌菇汤、海鲜大铺面"))
        group.addSettingCard(explore)
        self.add(group)

    def _build_value(self) -> None:
        group = SettingCardGroup("凑整做菜")
        card = ExpandGroupSettingCard(
            FIF.CAFE, "凑整做菜",
            "「完美」的菜按食材价加两成、四舍五入卖：先在菜谱里选中一道完美的菜，自动挑能多卖钱的食材搭配",
        )  # fmt: skip
        card.addWidget(self.button("value_cook", "凑整做菜"))
        card.addGroup(FIF.SHOPPING_CART, "多卖多少才做", "每份最多能多卖 0.4 碎钱", self.choice("value_least", LEAST))
        card.addGroup(FIF.VIEW, "只算不做", "把搭配写进日志，不做菜，也不用食材", self.switch("value_preview"))
        card.addGroup(FIF.SYNC, "最多做几份", "", self.number("value_portions", 0, 999, " 份", "做到凑不出为止"))
        for name, (kind, tiers) in VALUE_TIERS.items():
            box = self.choice(name, tiers)
            box.setMinimumWidth(220)
            card.addGroup(FIF.LEAF, f"{kind}用到哪一档", "选的这一档和更容易得到的都用", box)
        card.addGroup(FIF.TAG, "食材最高用到什么品质", "", self.choice("value_quality", QUALITIES))
        card.addGroup(FIF.TAG, "食材最高用到几星", "", self.number("value_stars", 1, 3, " 星"))
        card.addGroup(
            FIF.HEART, "每种食材留几个", "每个星级都留这么多", self.number("value_keep", 0, 999, " 个", "不留")
        )
        group.addSettingCard(card)
        self.add(group)

    def _build_scans(self) -> None:
        group = SettingCardGroup("扫描（先打开烹饪界面）")
        group.addSettingCard(
            self.task(
                "recipe_scan", FIF.LIBRARY, "扫描菜谱", "从头到尾翻一遍菜谱，记下学会了哪些、熟练度多少", "扫描菜谱"
            )
        )
        self.bag_card = self.task(
            "bag_scan", FIF.LIBRARY, "扫描食材库存", "翻一遍灶台的食材列表，记下每种有几个", "扫描库存"
        )
        group.addSettingCard(self.bag_card)
        self.add(group)

    def _build_handbook(self) -> None:
        self.add(BodyLabel("菜谱速查"))
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        self.search = LineEdit()
        self.search.setPlaceholderText("搜菜名、分类或食材")
        self.search.textChanged.connect(self.list_recipes)
        self.sort = _combo(handbook.SORTS, "default")
        self.sort.setMinimumWidth(190)
        self.sort.currentIndexChanged.connect(self.list_recipes)
        self.to_plan = PushButton(FIF.ADD, "加到清单")
        self.to_plan.clicked.connect(self._add_to_plan)
        row.addWidget(self.search, 1)
        row.addWidget(self.sort)
        row.addWidget(self.to_plan)
        self.add(bar)
        self.table = TableWidget()
        self.table.setColumnCount(len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setFixedHeight(360)
        self.table.itemSelectionChanged.connect(self._show_recipe)
        self.add(self.table)
        self.detail = _wrapped("点一道菜看它要什么食材")
        self.add(self.detail)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self.shown and not self.search.text():
            self.list_recipes()  # 一百多行，第一次打开这页才填，不拖慢程序启动

    def list_recipes(self, *_: object) -> None:
        self.shown = handbook.sort_recipes(handbook.search(self.search.text()), self.sort.currentData())
        self.table.setRowCount(len(self.shown))
        for row, recipe in enumerate(self.shown):
            value = handbook.recipe_value(recipe.name)
            texts = (
                recipe.name, handbook.CATEGORIES.get(recipe.category, recipe.category), str(recipe.stamina),
                str(value.cost) if value else "—", str(value.sale) if value else "—",
                handbook.state_text(self.record, recipe.name) or "没扫描",
            )  # fmt: skip
            for column, text in enumerate(texts):
                self.table.setItem(row, column, QTableWidgetItem(text))
        self.table.clearSelection()

    def _chosen(self) -> Any:
        rows = self.table.selectionModel().selectedRows()
        return self.shown[rows[0].row()] if rows else None

    def _show_recipe(self) -> None:
        recipe = self._chosen()
        if recipe is not None:
            self.detail.setText(handbook.describe(recipe))

    def _add_to_plan(self) -> None:
        recipe = self._chosen()
        if recipe is not None and recipe.name not in self.plan.toPlainText():
            self.plan.setPlainText(f"{self.plan.toPlainText().rstrip()}\n{recipe.name}*1".strip())

    def load_records(self) -> None:
        """读扫描记下的菜谱和库存。记录坏了就当没扫过，不影响别的。"""
        try:
            key = default_account_key()
            self.record = read_record(key)
            kinds = sum(any(n and n.count for n in numbers) for numbers in read_inventory(key).numbers.values())
        except (OSError, RuntimeError, ValueError):
            self.record, kinds = {}, 0
        if kinds:
            self.bag_card.setContent(f"翻一遍灶台的食材列表，记下每种有几个。上次扫到 {kinds} 种有货的食材")
        if self.shown:
            self.list_recipes()

    def scanned(self, mode: str) -> None:
        if mode in ("recipe_scan", "bag_scan", "recipe_plan", "recipe_explore", "value_cook"):
            self.load_records()


# ---------------------------------------------------------------- 杂交


class GardenGrid(QWidget):
    """画一块花田；点一格就报是第几格。"""

    clicked = Signal(int)
    CELL = 34

    def __init__(self) -> None:
        super().__init__()
        self.rows = self.cols = 0
        self.cells: list[str] = []
        self.setSizePolicy(self.sizePolicy().Policy.Fixed, self.sizePolicy().Policy.Fixed)

    def show_cells(self, rows: int, cols: int, cells: list[str]) -> None:
        self.rows, self.cols, self.cells = rows, cols, cells
        self.setFixedSize(cols * self.CELL + 1, rows * self.CELL + 1)
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setPixelSize(13)
        painter.setFont(font)
        for index, cell in enumerate(self.cells):
            row, col = divmod(index, self.cols)
            box = QRect(col * self.CELL, row * self.CELL, self.CELL, self.CELL)
            painter.setPen(QPen(QColor(128, 128, 128, 120)))
            painter.setBrush(QColor(90, 90, 90) if cell == OBSTACLE else Qt.BrushStyle.NoBrush)
            painter.drawRect(box)
            flower = flowers.flower_names().get(cell)
            if flower is not None:
                back, fore = data.SWATCHES[flower.color]
                painter.setBrush(QColor(back))
                painter.drawEllipse(box.adjusted(3, 3, -3, -3))
                painter.setPen(QColor(fore))
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, flower.name[0])
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        at = event.position().toPoint()
        row, col = at.y() // self.CELL, at.x() // self.CELL
        if 0 <= row < self.rows and 0 <= col < self.cols:
            self.clicked.emit(row * self.cols + col)


class HybridPage(SettingsPage):
    section: HybridConfig
    solved = Signal(object)  # 后台算完了：Layout 或者 None

    def __init__(self, config: AppConfig, save: Callable[[], None], patrol: Callable[[str], None]) -> None:
        super().__init__("hybrid", "花卉杂交", config.hybrid, save, patrol)
        self.owned = scanned_flowers()
        self._solver: threading.Thread | None = None
        self._cancel = threading.Event()
        self.solved.connect(self._show_solved)
        self._build_recipe()
        self._build_garden()
        self._build_place()
        self._fill_colors()
        self.changed("")

    # ------------------------------------------------ 配方

    def _build_recipe(self) -> None:
        group = SettingCardGroup("配方（从 MaaPetit 搬来的社区资料，游戏没公布过）")
        card = SettingCard(FIF.PALETTE, "想配的花", "选花系和花色，下面是怎么一代代配出来")
        now = self.recipe().flower
        self.family = _combo({key: name for key, name, _ in data.FAMILIES}, now.family)
        self.color = ComboBox()
        self.color.setMinimumWidth(140)
        self.family.currentIndexChanged.connect(self._fill_colors)
        self.color.currentIndexChanged.connect(self._pick_color)
        _add_right(card, self.family)
        _add_right(card, self.color)
        group.addSettingCard(card)
        self.stock_card = ExpandGroupSettingCard(FIF.LIBRARY, "手头的花", "还没扫描")
        self.stock_card.addWidget(self.button("flower_scan", "扫描花卉库存"))
        self.stock_card.addGroup(
            FIF.EDIT, "自己填", "空着 = 用扫描到的。写法：粉月季*5；蓝月季*3", self.line("stock", "名字*几株，分号隔开")
        )
        group.addSettingCard(self.stock_card)
        self.add(group)
        self.route = _wrapped()
        self.add(self.route)
        self.next = _wrapped()
        self.add(self.next)

    def recipe(self) -> Recipe:
        """想配的花用哪条配方；设置里写的认不出来就用第一条。"""
        family, _, color = self.section.target.partition(":")
        return next((r for r in flowers.RECIPES if (r.family, r.result) == (family, color)), flowers.RECIPES[0])

    def _fill_colors(self, *_: object) -> None:
        family, now = self.family.currentData(), self.recipe().flower
        self.color.blockSignals(True)
        self.color.clear()
        for recipe in {r.result: r for r in flowers.family_recipes(family)}.values():
            self.color.addItem(flowers.color_name(family, recipe.result), userData=recipe.result)
        found = self.color.findData(now.color) if now.family == family else 0
        self.color.setCurrentIndex(max(0, found))
        self.color.blockSignals(False)
        self._pick_color()

    def _pick_color(self, *_: object) -> None:
        if self.color.currentData():
            self.put("target", f"{self.family.currentData()}:{self.color.currentData()}")

    def stock(self) -> dict[Flower, int]:
        """手头每种花几株：自己填了就按填的，不然用扫描到的。"""
        typed, _ = counted(self.section.stock)
        names = flowers.flower_names()
        return {names[name]: count for name, count in (typed or self.owned).items() if name in names and count > 0}

    def changed(self, name: str) -> None:
        if name == "stock":
            self._log_stock()
        recipe, stock = self.recipe(), self.stock()
        owned = {flower.key for flower in stock}
        quality = flowers.QUALITY_NAMES[flowers.quality(recipe.flower)]
        steps = flowers.breeding_steps(recipe.flower, owned)
        self.route.setText(
            f"{recipe.text}（{quality}色品质）\n{flowers.tree_text(recipe.flower)}\n"
            + "还要配：" + "；".join(step.text for step in steps)
        )  # fmt: skip
        ready = flowers.next_recipes(owned, {flower.key: count for flower, count in stock.items()})
        self.next.setText(
            "手头的花下一步能配出：" + "；".join(r.text for r in ready) if ready
            else "手头的花下一步能配出：没有（先扫描花卉库存，或者自己填）"
        )  # fmt: skip
        self._fill_brushes()
        self._show_garden()
        self._log_stock()

    def _log_stock(self) -> None:
        stock = self.stock()
        source = "自己填的" if counted(self.section.stock)[0] else "上次扫描到的"
        unknown = [n for n in counted(self.section.stock)[0] if n not in flowers.flower_names()]
        unknown += counted(self.section.stock)[1]
        text = (
            f"{source}：{len(stock)} 种、{sum(stock.values())} 株"
            if stock
            else "还没扫描，也没填：排布时当作随便几株都有"
        )
        self.stock_card.card.setContent(text + (f"；认不出：{'、'.join(unknown)}" if unknown else ""))

    def scanned(self, mode: str) -> None:
        if mode == "flower_scan":
            self.owned = scanned_flowers()
            self.changed("")

    # ------------------------------------------------ 花阵

    def _build_garden(self) -> None:
        group = SettingCardGroup("花阵")
        card = ExpandGroupSettingCard(
            FIF.TILES, "自动排布", "照手头的花和花田大小，找开出目标花色最多的摆法，要几秒到十几秒"
        )
        self.solve_btn = PushButton(FIF.PLAY, "自动排布")
        self.solve_btn.setMinimumWidth(150)
        self.solve_btn.clicked.connect(self.solve)
        card.addWidget(self.solve_btn)
        card.addGroup(FIF.LAYOUT, "几行", "自动摆花一边最多 15 格", self.number("rows", 1, layout.MAX_SIDE, " 行"))
        card.addGroup(FIF.LAYOUT, "几列", "", self.number("cols", 1, layout.MAX_SIDE, " 列"))
        card.addGroup(FIF.LEAF, "四周是空草地", "苗可以长到花田外面；靠墙、靠水就关掉", self.switch("open_grass"))
        card.addGroup(FIF.HEART, "好友来浇水", "越多越容易出苗", self.choice("guest_water", WATER))
        card.addGroup(FIF.HEART, "友邻来浇水", "和好友的加在一起", self.choice("npc_water", WATER))
        card.addGroup(FIF.CANCEL, "不要串色", "宁可少开几朵，也不开出别的花色", self.switch("avoid_byproducts"))
        card.addGroup(
            FIF.HELP, "估算规则", "没成功时只锁定自己更接近实测，默认用它",
            self.choice("model", {M3: "没成功只锁自己", M1: "没成功两株都锁"}),
        )  # fmt: skip
        group.addSettingCard(card)
        self.add(group)
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(CaptionLabel("点格子放："))
        self.brush = ComboBox()
        self.brush.setMinimumWidth(160)
        row.addWidget(self.brush)
        self.clear_btn = PushButton(FIF.DELETE, "清空")
        self.clear_btn.clicked.connect(lambda: self.set_layout([""] * (self.section.rows * self.section.cols)))
        row.addWidget(self.clear_btn)
        row.addStretch(1)
        self.add(bar)
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        self.grid = GardenGrid()
        self.grid.clicked.connect(self._paint_cell)
        column.addWidget(self.grid)
        self.add(holder)
        self.result = _wrapped()
        self.add(self.result)

    def _fill_brushes(self) -> None:
        parents = list(dict.fromkeys(flower.name for flower in self.recipe().parents))
        wanted = [*parents, "空着", "障碍物"]
        if [self.brush.itemText(i) for i in range(self.brush.count())] != wanted:
            self.brush.clear()
            for text in wanted:
                self.brush.addItem(text, userData={"空着": "", "障碍物": OBSTACLE}.get(text, text))
            self.brush.setCurrentIndex(0)

    def cells(self) -> list[str]:
        """现在的花阵；和设的大小对不上（刚改了行列）就是空的。"""
        section = self.section
        same = (section.layout_rows, section.layout_cols) == (section.rows, section.cols)
        size = section.rows * section.cols
        return list(section.layout) if same and len(section.layout) == size else [""] * size

    def set_layout(self, cells: list[str]) -> None:
        section = self.section
        section.layout, section.layout_rows, section.layout_cols = cells, section.rows, section.cols
        self.save()
        self._show_garden()

    def _paint_cell(self, index: int) -> None:
        cells = self.cells()
        cells[index] = self.brush.currentData() or ""
        self.set_layout(cells)

    def garden(self) -> Garden:
        cells, names = self.cells(), flowers.flower_names()
        section = self.section
        return Garden(
            section.rows, section.cols, tuple(names.get(cell) for cell in cells),
            tuple(cell == OBSTACLE for cell in cells), section.open_grass,
        )  # fmt: skip

    def rate(self) -> float:
        return spawn_rate(self.section.model, self.section.guest_water, self.section.npc_water)

    def _show_garden(self) -> None:
        garden, target = self.garden(), self.recipe().flower
        self.grid.show_cells(garden.rows, garden.cols, self.cells())
        if not garden.plants():
            self.result.setText("还没有花阵：点「自动排布」，或者自己点格子放")
            return
        check = check_garden(garden, {target})
        guess = estimate(garden, {target}, self.rate(), model=self.section.model, samples=512)
        needs = "、".join(f"{name} {count} 株" for name, count in garden.needs().items())
        self.result.setText(
            f"要用：{needs}\n第二天平均开出 {target.name} {guess.target:.2f} 朵，至少一朵的机会 {guess.at_least_one:.0%}；"
            f"别的新花色 {guess.byproduct:.2f} 朵，亲本的复制 {guess.clone:.2f} 株"
            + (f"；{check.blocked} 株四周堵死了，主动不了" if check.blocked else "")
            + "\n（照社区实测的规则估的，游戏更新后可能不准）"
        )

    def solve(self) -> None:
        """后台算；正在算就停下，用已经找到的最好的。"""
        if self._solver is not None:
            self._cancel.set()
            return
        section, recipe, stock = self.section, self.recipe(), self.stock()
        for parent in dict.fromkeys(recipe.parents) if stock else ():
            stock[parent] = max(0, stock.get(parent, 0) - section.keep_parents)
        obstacles = [cell == OBSTACLE for cell in self.cells()]
        rows, cols, rate = section.rows, section.cols, self.rate()
        options = {
            "open_grass": section.open_grass,
            "avoid_byproducts": section.avoid_byproducts,
            "model": section.model,
        }
        self._cancel.clear()

        def work() -> None:
            found = None
            try:
                found = layout.solve(
                    [recipe], rows, cols, stock or None, rate,
                    obstacles=obstacles, should_stop=self._cancel.is_set, **options,
                )  # fmt: skip
            finally:
                self.solved.emit((found, obstacles, rows, cols))

        self._solver = threading.Thread(target=work, daemon=True, name="hybrid-layout")
        self.solve_btn.setText("停下，用现在的")
        self._solver.start()

    def _show_solved(self, outcome: tuple[layout.Layout | None, list[bool], int, int]) -> None:
        self._solver = None
        self.solve_btn.setText("自动排布")
        found, obstacles, rows, cols = outcome
        if (rows, cols) != (self.section.rows, self.section.cols):
            return  # 算的时候改了大小，这份用不上了
        if found is None:
            self.result.setText("排不出来：手头的亲本不够配一对（摆花时每种还要留几株），或者没有地方出苗")
            return
        self.set_layout(
            [
                OBSTACLE if wall else cell.name if cell else ""
                for cell, wall in zip(found.garden.cells, obstacles, strict=True)
            ]
        )

    # ------------------------------------------------ 摆花

    def _build_place(self) -> None:
        group = SettingCardGroup("自动摆花（要文字识别；还没在游戏里实测）")
        card = ExpandGroupSettingCard(
            FIF.LEAF, "自动摆花", "站在空地前再点：自己打开星球建设，照上面的花阵一株株拖过去。摆的时候别动镜头"
        )
        card.addWidget(self.button("flower_place", "自动摆花"))
        card.addGroup(
            FIF.HEART, "每种花留几株", "包里留着做母株，不够就不开始", self.number("keep_parents", 0, 99, " 株")
        )
        modes = {"new": "新摆一阵", "resume": "接着上次没摆完的", "restart": "场地清空了，重摆"}
        place = self.choice("place_mode", modes)
        place.setMinimumWidth(200)
        card.addGroup(FIF.SYNC, "怎么开始", "上次没摆完时要选后两种，不然不会开始", place)
        group.addSettingCard(card)
        self.add(group)
