"""游戏里的日志浮窗：盖在游戏画面左下角，显示最近的操作（几点几分几秒、点了哪、为什么）。

- 鼠标点击直接穿过它落到游戏上，也不会抢走游戏的焦点
- BetterPP 自己截图时看不到它（SetWindowDisplayAffinity），不会挡住左下角的识别。
  代价是截图软件 / 录屏里也看不到它；系统太旧设不上的话就不显示浮窗
- 游戏不在前台、最小化时藏起来
- 底色可以关掉（只剩带描边的字），字号可以调
"""

from __future__ import annotations

import time

from PySide6.QtCore import QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from betterpp import win32

MAX_ENTRIES = 30  # 留多少条（画的时候从最新的往上画，画满为止）
# 浮窗占游戏画面的比例和位置
WIDTH = 0.26
HEIGHT = 0.24
MARGIN_X = 0.008
MARGIN_Y = 0.02
BASE_HEIGHT = 1440  # 字号是游戏画面这么高时的像素，画面小了按比例缩
DEFAULT_FONT_PX = 16
BACKGROUND = QColor(16, 16, 20, 165)
OUTLINE_COLOR = QColor(0, 0, 0, 220)  # 没有底色时字的描边
TIME_COLOR = QColor(170, 170, 180)
TEXT_COLOR = QColor(245, 245, 245)
NEWEST_COLOR = QColor(255, 214, 120)


class LogOverlay(QWidget):
    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("BetterPP 日志")
        # (时间, 内容, 连续出现了几次)
        self.entries: list[tuple[str, str, int]] = []
        self._rect: tuple[int, int, int, int] | None = None
        self.background = True
        self.font_px = DEFAULT_FONT_PX
        # 先建好原生窗口、设好「截图看不到」，再显示：一帧都不能被自己截到
        self.available = win32.exclude_from_capture(int(self.winId()))

    def set_style(self, background: bool, font_px: int) -> None:
        """底色开 / 关、字号（游戏画面 1440 高时的像素）。"""
        if (background, font_px) != (self.background, self.font_px):
            self.background = background
            self.font_px = font_px
            if self.isVisible():
                self.update()

    def add(self, line: str) -> None:
        """加一行日志（「时间 内容」）。和上一条内容一样就只把次数 +1、时间换成新的。"""
        when, _, text = line.partition(" ")
        if self.entries and self.entries[-1][1] == text:
            self.entries[-1] = (when, text, self.entries[-1][2] + 1)
        else:
            self.entries.append((when, text, 1))
            del self.entries[:-MAX_ENTRIES]
        if self.isVisible():
            self.update()

    def place(self, window: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """浮窗在屏幕上的位置：游戏画面的左下角。"""
        left, top, width, height = window
        w = round(width * WIDTH)
        h = round(height * HEIGHT)
        return left + round(width * MARGIN_X), top + height - h - round(height * MARGIN_Y), w, h

    def follow(self, window: tuple[int, int, int, int] | None) -> None:
        """跟着游戏窗口（客户区的屏幕坐标 left, top, 宽, 高，物理像素）放好；None = 藏起来。"""
        if window is None or not self.available:
            if self.isVisible():
                self.hide()
            self._rect = None
            return
        rect = self.place(window)
        hwnd = int(self.winId())
        if not self.isVisible():
            win32.place_topmost(hwnd, *rect)
            self.show()
            self._rect = None  # 显示以后再放一次（Qt 显示时可能挪回它记的位置）
        if rect != self._rect:
            self._rect = rect
            win32.place_topmost(hwnd, *rect)
            self.update()
        else:
            # 游戏切到前台时会把自己提到最上面，每次都重新把浮窗提上来（不动位置）
            win32.place_topmost(hwnd, *rect)

    def paintEvent(self, _e: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        if self.background:
            radius = max(4.0, self.height() * 0.025)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(BACKGROUND)
            painter.drawRoundedRect(QRectF(self.rect()), radius, radius)

        font = QFont("Microsoft YaHei UI")
        # 按浮窗自己的高度（Qt 的逻辑像素）算：游戏画面是物理像素，系统缩放 125% / 150% 时两者不一样
        font.setPixelSize(max(8, round(self.font_px * self.height() / (BASE_HEIGHT * HEIGHT))))
        painter.setFont(font)
        fm = QFontMetrics(font)
        pad = max(4, round(fm.height() * 0.45))
        time_width = fm.horizontalAdvance("00:00:00.000") + pad
        text_left = pad + time_width
        text_width = max(10, self.width() - text_left - pad)
        bottom = self.height() - pad
        flags = Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        for i, (when, text, count) in enumerate(reversed(self.entries)):
            shown = f"{text}  ×{count}" if count > 1 else text
            box = fm.boundingRect(QRect(0, 0, text_width, 10000), flags, shown)
            top = bottom - box.height()
            if top < pad:
                break
            self._text(painter, QRect(pad, top, time_width, fm.height()), Qt.AlignmentFlag.AlignLeft, when, TIME_COLOR)
            color = NEWEST_COLOR if i == 0 else TEXT_COLOR
            self._text(painter, QRect(text_left, top, text_width, box.height()), flags, shown, color)
            bottom = top - round(fm.height() * 0.15)
        painter.end()

    def _text(self, painter: QPainter, rect: QRect, flags: object, text: str, color: QColor) -> None:
        """画一段字；没有底色时先在四周错开 1 像素画一圈黑色当描边，亮的游戏画面上也看得清。"""
        if not self.background:
            painter.setPen(OUTLINE_COLOR)
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                painter.drawText(rect.translated(dx, dy), flags, text)
        painter.setPen(color)
        painter.drawText(rect, flags, text)


BANNER_SECONDS = 8.0
# 横幅占游戏画面的比例：上方正中
BANNER_WIDTH = 0.46
BANNER_HEIGHT = 0.11
BANNER_TOP = 0.08


class RadiantBanner(LogOverlay):
    """彩虹横幅（焕彩提醒、拜访星空码）：放在游戏画面上方正中，颜色一直流动，几秒后自己收起来。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("BetterPP 提醒")
        self.title = ""
        self.text = ""
        self._until = float("-inf")
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self.update)

    def alert(self, title: str, text: str) -> None:
        self.title = title
        self.text = text
        self._until = time.monotonic() + BANNER_SECONDS

    def place(self, window: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        left, top, width, height = window
        w = round(width * BANNER_WIDTH)
        return left + (width - w) // 2, top + round(height * BANNER_TOP), w, round(height * BANNER_HEIGHT)

    def follow(self, window: tuple[int, int, int, int] | None) -> None:
        super().follow(window if time.monotonic() < self._until else None)
        if self.isVisible() != self._timer.isActive():
            if self.isVisible():
                self._timer.start()
            else:
                self._timer.stop()

    def paintEvent(self, _e: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        rainbow = QLinearGradient(0, 0, self.width(), 0)
        shift = time.monotonic() * 0.35
        for i in range(9):
            rainbow.setColorAt(i / 8, QColor.fromHsvF((i / 8 - shift) % 1.0, 0.75, 1.0))
        edge = max(2.0, self.height() * 0.05)
        box = QRectF(self.rect()).adjusted(edge, edge, -edge, -edge)
        painter.setPen(QPen(QBrush(rainbow), edge))
        painter.setBrush(QColor(16, 16, 20, 215))
        painter.drawRoundedRect(box, box.height() / 3, box.height() / 3)

        painter.setPen(QPen(QBrush(rainbow), 1))
        font = QFont("Microsoft YaHei UI")
        font.setBold(True)
        font.setPixelSize(max(12, round(self.height() * 0.34)))
        while font.pixelSize() > 9 and QFontMetrics(font).horizontalAdvance(self.title) > box.width() * 0.94:
            font.setPixelSize(font.pixelSize() - 1)
        painter.setFont(font)
        top = QRectF(box.x(), box.y() + box.height() * 0.06, box.width(), box.height() * 0.5)
        painter.drawText(top, Qt.AlignmentFlag.AlignCenter, self.title)
        font.setBold(False)
        font.setPixelSize(max(9, round(self.height() * 0.19)))
        painter.setFont(font)
        painter.setPen(TEXT_COLOR)
        line = QRectF(box.x() + box.height() / 3, box.y() + box.height() * 0.56, box.width() - box.height() / 1.5, 0)
        line.setHeight(box.height() * 0.34)
        shown = QFontMetrics(font).elidedText(self.text, Qt.TextElideMode.ElideRight, int(line.width()))
        painter.drawText(line, Qt.AlignmentFlag.AlignCenter, shown)
        painter.end()
