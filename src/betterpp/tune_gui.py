"""「手动调音」窗口：一排排格子上看到每个音，边听边改。改音的规则在 tune，声音在 preview。"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QColor, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QHBoxLayout, QMessageBox, QVBoxLayout, QWidget

with contextlib.redirect_stdout(io.StringIO()):
    from qfluentwidgets import (
        BodyLabel,
        CaptionLabel,
        PrimaryPushButton,
        PushButton,
        ScrollArea,
        SpinBox,
        SubtitleLabel,
        SwitchButton,
        isDarkTheme,
    )
    from qfluentwidgets import FluentIcon as FIF

from betterpp import preview, tune
from betterpp.music import DRUM, GUITAR, MARACAS, RECORDER, Song, all_songs

# 每种乐器每个键叫什么（从 1 起）
KEY_LABELS = {
    RECORDER: ("1 do", "2 re", "3 mi", "4 fa", "5 so", "6 la", "7 ti"),
    GUITAR: ("1 C", "2 Dm", "3 Em", "4 F", "5 G", "6 Am", "7 G7"),
    MARACAS: ("1 轻摇", "2 重摇"),
    DRUM: ("1 咚", "2 哒"),
}
BEAT_W = 76  # 一拍多宽
ROW_H = 34
HEAD_H = 24  # 顶上写小节号的一条
LABEL_W = 58  # 左边写音名的一条
EDGE = 7  # 离音块右边这么近算拖长短


class NoteRoll(QWidget):
    """横着是时间、竖着是音高的格子。点音块选中，上下拖换音，左右拖挪时间，拖右边缘改长短，双击空格子加音。"""

    picked = Signal(int)  # 点了一个音（按下的键），放出来听一下
    edited = Signal(object, int, int)  # 改完了：(新的音, 选中第几个, 选中和弦里哪个键)
    selected = Signal()

    def __init__(self, instrument: str) -> None:
        super().__init__()
        self.instrument = instrument
        self.labels = KEY_LABELS[instrument]
        self.events: tune.Events = ()
        self.total = 0.0
        self.lines: list[float] = []
        self.index = -1  # 选中 events 里第几个；-1 没选
        self.key = 0  # 选中的是这个音里的哪个键
        self.playhead: float | None = None  # 播放到第几拍
        self._drag: tuple[str, QPointF, tune.Events, int] | None = None  # (拖什么, 按下的位置, 拖之前的音, 拖之前的键)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFixedHeight(HEAD_H + ROW_H * len(self.labels) + 2)

    def load(self, events: tune.Events, total: float, lines: list[float]) -> None:
        self.events, self.total, self.lines = events, total, lines
        self.setFixedWidth(int(LABEL_W + total * BEAT_W) + 40)
        if self.index >= len(events) or self.index < 0 or self.key not in events[self.index].keys:
            self.index, self.key = -1, 0
        self.update()

    def x_of(self, beat: float) -> float:
        return LABEL_W + beat * BEAT_W

    def _block(self, e: tune.Event, key: int) -> QRectF:
        y = HEAD_H + (len(self.labels) - key) * ROW_H
        return QRectF(self.x_of(e.start) + 1, y + 3, max(5.0, e.beats * BEAT_W - 2), ROW_H - 6)

    def _hit(self, p: QPointF) -> tuple[int, int] | None:
        for i, e in enumerate(self.events):
            for key in e.keys:
                if self._block(e, key).adjusted(-1, 0, 1, 0).contains(p):
                    return i, key
        return None

    def _key_at(self, y: float) -> int:
        return min(max(len(self.labels) - int((y - HEAD_H) // ROW_H), 1), len(self.labels))

    def paintEvent(self, e: QPaintEvent) -> None:
        dark = isDarkTheme()
        ink = QColor(255, 255, 255) if dark else QColor(0, 0, 0)

        def shade(alpha: int) -> QColor:
            return QColor(ink.red(), ink.green(), ink.blue(), alpha)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, right = e.rect().left(), e.rect().right()
        bottom = HEAD_H + ROW_H * len(self.labels)
        end = self.x_of(self.total)
        for row in range(len(self.labels)):
            painter.fillRect(QRectF(LABEL_W, HEAD_H + row * ROW_H, end - LABEL_W, ROW_H), shade(14 if row % 2 else 6))
        first = max(0, int((left - LABEL_W) / BEAT_W))
        painter.setPen(shade(22))
        for beat in range(first, int(min(self.total, (right - LABEL_W) / BEAT_W + 1)) + 1):
            painter.drawLine(QPointF(self.x_of(beat), HEAD_H), QPointF(self.x_of(beat), bottom))
        start = 0.0
        for n, line in enumerate(self.lines, 1):
            x = self.x_of(start)
            if left - 60 <= x <= right:
                painter.setPen(shade(110))
                painter.drawLine(QPointF(x, 4), QPointF(x, bottom))
                painter.drawText(QPointF(x + 4, HEAD_H - 7), str(n))
            start = line
        for i, event in enumerate(self.events):
            if self.x_of(event.end) < left or self.x_of(event.start) > right:
                continue
            for key in event.keys:
                box = self._block(event, key)
                chosen = i == self.index and key == self.key
                now = self.playhead is not None and event.start <= self.playhead < event.end
                color = QColor("#e6a23c") if chosen else QColor("#3fa66b") if now else QColor("#4a86c5")
                painter.setPen(QPen(ink, 2) if chosen else Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawRoundedRect(box, 5, 5)
                if box.width() >= 14:
                    painter.setPen(QColor(255, 255, 255))
                    painter.drawText(box, Qt.AlignmentFlag.AlignCenter, str(key))
        if self.playhead is not None:
            painter.setPen(QPen(QColor("#e05252"), 2))
            painter.drawLine(QPointF(self.x_of(self.playhead), 0), QPointF(self.x_of(self.playhead), bottom))
        # 音名跟着滚动，一直留在左边
        edge = float(max(0, -self.pos().x()))
        painter.fillRect(QRectF(edge, 0, LABEL_W - 4, bottom), QColor(43, 43, 43) if dark else QColor(245, 245, 245))
        painter.setPen(ink)
        for row, label in enumerate(reversed(self.labels)):
            box = QRectF(edge + 6, HEAD_H + row * ROW_H, LABEL_W - 10, ROW_H)
            painter.drawText(box, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()
        hit = self._hit(e.position())
        if hit is None:
            self.index, self.key = -1, 0
        else:
            self.index, self.key = hit
            box = self._block(self.events[self.index], self.key)
            edge = e.position().x() > box.right() - EDGE and box.width() > 2 * EDGE
            self._drag = ("length" if edge else "note", e.position(), self.events, self.key)
            self.picked.emit(self.key)
        self.selected.emit()
        self.update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._drag is None:
            hit = self._hit(e.position())
            shape = Qt.CursorShape.ArrowCursor
            if hit is not None:
                box = self._block(self.events[hit[0]], hit[1])
                near = e.position().x() > box.right() - EDGE and box.width() > 2 * EDGE
                shape = Qt.CursorShape.SizeHorCursor if near else Qt.CursorShape.PointingHandCursor
            self.setCursor(shape)
            return
        kind, origin, before, old = self._drag
        by = round((e.position().x() - origin.x()) / BEAT_W / tune.STEP) * tune.STEP
        if kind == "length":
            self.events = tune.resize(before, self.index, by, self.total)
        else:
            events = tune.move_start(before, self.index, by) if by else before
            new = self._key_at(e.position().y())
            changed = tune.set_key(events, self.index, old, new)
            key = new if new in changed[self.index].keys and (changed is not events or new == old) else old
            if key != self.key:
                self.picked.emit(key)
            self.events, self.key = changed, key
        self.selected.emit()
        self.update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if self._drag is None or e.button() != Qt.MouseButton.LeftButton:
            return
        before, self._drag = self._drag[2], None
        if self.events != before:
            self.edited.emit(self.events, self.index, self.key)

    def mouseDoubleClickEvent(self, e: QMouseEvent) -> None:
        p = e.position()
        if self._hit(p) is not None or p.y() < HEAD_H or not LABEL_W <= p.x() < self.x_of(self.total):
            return
        key = self._key_at(p.y())
        beat = (p.x() - LABEL_W) / BEAT_W
        events, index = tune.add(self.events, beat, key, self.total, tune.can_chord(self.instrument))
        self.picked.emit(key)
        if events != self.events:
            self.edited.emit(events, index, key)


class TuneWindow(QWidget):
    """一首曲子的调音窗口。改好点「保存」才写文件；saved 通知主窗口重新读曲子。"""

    saved = Signal()

    def __init__(self, song: Song, player: preview.PreviewPlayer, speed: Callable[[], float], tuned: bool) -> None:
        super().__init__()
        self.player = player
        self.speed = speed  # 主界面上设的速度（1.0 = 原速），试听时一样算进去
        self.ask = self._ask_unsaved  # 关窗口时有没保存的改动：问一下（测试里换掉）
        self.setWindowTitle(f"手动调音 - {song.name}")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setObjectName("tune")
        self.setStyleSheet(f"#tune {{ background: {'#202020' if isDarkTheme() else '#f9f9f9'}; }}")
        self.resize(1120, 520)

        self.title = SubtitleLabel()
        self.play_btn = PrimaryPushButton(FIF.PLAY, "从头听")
        self.play_btn.clicked.connect(lambda: self._toggle(0.0))
        self.here_btn = PushButton(FIF.PLAY, "从选中的音听")
        self.here_btn.clicked.connect(self._play_here)
        self.band_switch = SwitchButton()
        self.band_switch.setOnText("和别的乐器一起听")
        self.band_switch.setOffText("只听这个乐器")
        self.undo_btn = PushButton(FIF.RETURN, "撤销")
        self.undo_btn.clicked.connect(self.undo)
        self.redo_btn = PushButton(FIF.ROTATE, "重做")
        self.redo_btn.clicked.connect(self.redo)
        self.bpm = SpinBox()
        self.bpm.setRange(20, 300)
        self.bpm.setSuffix(" 拍/分")
        self.bpm.valueChanged.connect(lambda v: self._change(replace(self.song, bpm=int(v))))
        self.hold = SwitchButton()
        self.hold.setOnText("长音按住")
        self.hold.setOffText("长音不按住")
        self.hold.checkedChanged.connect(lambda on: self._change(replace(self.song, hold=bool(on))))

        self.roll = NoteRoll(song.instrument)
        self.roll.picked.connect(self._hear)
        self.roll.selected.connect(self._show_selected)
        self.roll.edited.connect(self._edited)
        self.scroll = ScrollArea()
        self.scroll.setWidget(self.roll)
        self.scroll.setStyleSheet(
            "ScrollArea, ScrollArea > QWidget > QWidget { background: transparent; border: none; }"
        )
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFixedHeight(self.roll.height() + 24)
        self.scroll.horizontalScrollBar().valueChanged.connect(lambda _v: self.roll.update())

        self.info = BodyLabel()
        self.note_buttons: dict[str, PushButton] = {}
        actions: tuple[tuple[str, Callable[[], None]], ...] = (
            ("高一个", lambda: self.shift_key(1)),
            ("低一个", lambda: self.shift_key(-1)),
            ("早一点", lambda: self.shift_start(-tune.STEP)),
            ("晚一点", lambda: self.shift_start(tune.STEP)),
            ("短一点", lambda: self.stretch(-tune.STEP)),
            ("长一点", lambda: self.stretch(tune.STEP)),
            ("删掉", self.delete),
        )
        for text, action in actions:
            button = PushButton(text)
            button.clicked.connect(action)
            self.note_buttons[text] = button
        tips = CaptionLabel(
            "点音块听一下；上下拖换音，左右拖挪时间，拖右边缘改长短；双击空格子加音。"
            "键盘：方向键换音 / 挪时间，Delete 删掉，空格播放 / 停止，Ctrl+Z 撤销。改一个音，别的音不会跟着错位。"
        )
        tips.setWordWrap(True)
        self.restore_btn = PushButton(FIF.HISTORY, "恢复原版")
        self.restore_btn.clicked.connect(self._restore)
        self.save_btn = PrimaryPushButton(FIF.SAVE, "保存")
        self.save_btn.clicked.connect(self.save)
        self.message = CaptionLabel("")

        column = QVBoxLayout(self)
        column.setContentsMargins(24, 18, 24, 18)
        column.setSpacing(12)
        column.addWidget(self.title)
        top = QHBoxLayout()
        for widget in (self.play_btn, self.here_btn, self.band_switch):
            top.addWidget(widget)
        top.addStretch(1)
        for widget in (self.hold, self.bpm, self.undo_btn, self.redo_btn):
            top.addWidget(widget)
        column.addLayout(top)
        column.addWidget(self.scroll)
        column.addWidget(self.info)
        middle = QHBoxLayout()
        for button in self.note_buttons.values():
            middle.addWidget(button)
        middle.addStretch(1)
        column.addLayout(middle)
        column.addWidget(tips)
        column.addStretch(1)
        last = QHBoxLayout()
        last.addWidget(self.restore_btn)
        last.addWidget(self.message)
        last.addStretch(1)
        last.addWidget(self.save_btn)
        column.addLayout(last)
        for button in self.findChildren(PushButton):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # 空格 / 方向键留给音符格子

        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._tick)
        self._load(song, tuned)

    # ------------------------------------------------------------ 状态

    def _load(self, song: Song, tuned: bool) -> None:
        self.song = song  # score 只在保存 / 播放时重新写，改的时候以 self.events 为准
        self.tuned = tuned
        self.events, self.total = tune.to_events(song.score)
        self.lines = tune.bar_lines(song.score)
        self._undo: list[tuple[Song, tune.Events]] = []
        self._redo: list[tuple[Song, tune.Events]] = []
        self._clean = (song, self.events)
        self.roll.index = -1
        self._refresh()

    @property
    def dirty(self) -> bool:
        return (self.song, self.events) != self._clean

    def _refresh(self) -> None:
        self.title.setText(
            f"{self.song.name} · {self.song.instrument}{'（调过音）' if self.tuned else ''}{' *' if self.dirty else ''}"
        )
        for widget in (self.bpm, self.hold):
            widget.blockSignals(True)
        self.bpm.setValue(self.song.bpm)
        self.hold.setChecked(self.song.hold)
        for widget in (self.bpm, self.hold):
            widget.blockSignals(False)
        self.roll.load(self.events, self.total, self.lines)
        self.undo_btn.setEnabled(bool(self._undo))
        self.redo_btn.setEnabled(bool(self._redo))
        self.save_btn.setEnabled(self.dirty)
        self.restore_btn.setEnabled(self.tuned)
        self._show_selected()

    def _show_selected(self) -> None:
        i = self.roll.index
        for button in self.note_buttons.values():
            button.setEnabled(i >= 0)
        self.here_btn.setEnabled(i >= 0)
        if i < 0:
            self.info.setText("还没选音：点一个音块")
            return
        e = self.roll.events[i]
        bar = sum(line <= e.start + tune.EPS for line in self.lines)
        beat = e.start - (self.lines[bar - 1] if bar else 0.0) + 1
        label = KEY_LABELS[self.song.instrument][self.roll.key - 1]
        self.info.setText(f"第 {bar + 1} 小节第 {beat:g} 拍：{label}，长 {e.beats:g} 拍")

    def _push(self, song: Song, events: tune.Events) -> None:
        if (song, events) == (self.song, self.events):
            return
        self._undo.append((self.song, self.events))
        self._redo.clear()
        self.song, self.events = song, events
        self.message.setText("")
        self._refresh()

    def _change(self, song: Song) -> None:
        if song.bpm != self.song.bpm and self.player.owner == "tune":
            self.player.stop()  # 正在放的还是旧速度，播放线会对不上
        self._push(song, self.events)

    def _edited(self, events: tune.Events, index: int, key: int) -> None:
        self.roll.index, self.roll.key = index, key
        self._push(self.song, events)

    def undo(self) -> None:
        self._step(self._undo, self._redo)

    def redo(self) -> None:
        self._step(self._redo, self._undo)

    def _step(self, source: list[tuple[Song, tune.Events]], other: list[tuple[Song, tune.Events]]) -> None:
        if source:
            other.append((self.song, self.events))
            self.song, self.events = source.pop()
            self._refresh()

    # ------------------------------------------------------------ 改选中的音

    def shift_key(self, by: int) -> None:
        i, old = self.roll.index, self.roll.key
        new = old + by
        if i < 0 or not 1 <= new <= len(self.roll.labels):
            return
        events = tune.set_key(self.events, i, old, new)
        if events != self.events:
            self._hear(new)
            self._edited(events, i, new)

    def shift_start(self, by: float) -> None:
        if self.roll.index >= 0:
            self._edited(tune.move_start(self.events, self.roll.index, by), self.roll.index, self.roll.key)

    def stretch(self, by: float) -> None:
        if self.roll.index >= 0:
            self._edited(tune.resize(self.events, self.roll.index, by, self.total), self.roll.index, self.roll.key)

    def delete(self) -> None:
        i, key = self.roll.index, self.roll.key
        if i < 0:
            return
        events = tune.remove(self.events, i, key)
        if not events:
            self.message.setText("最后一个音不能删")
            return
        self.roll.index, self.roll.key = -1, 0
        self._push(self.song, events)

    def keyPressEvent(self, e: QKeyEvent) -> None:
        ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        key = e.key()
        if ctrl and key == Qt.Key.Key_Z:
            self.undo()
        elif ctrl and key == Qt.Key.Key_Y:
            self.redo()
        elif ctrl and key == Qt.Key.Key_S:
            self.save()
        elif key == Qt.Key.Key_Up:
            self.shift_key(1)
        elif key == Qt.Key.Key_Down:
            self.shift_key(-1)
        elif key == Qt.Key.Key_Left:
            self.shift_start(-tune.STEP)
        elif key == Qt.Key.Key_Right:
            self.shift_start(tune.STEP)
        elif key == Qt.Key.Key_Delete:
            self.delete()
        elif key == Qt.Key.Key_Space:
            self._toggle_here()
        else:
            super().keyPressEvent(e)

    # ------------------------------------------------------------ 听

    def current_song(self) -> Song:
        """现在改成的样子（还没存的也算）。"""
        return replace(self.song, score=tune.to_score(self.events, self.total, self.lines))

    def _hear(self, key: int) -> None:
        """点一个音：只响这一下。整首在放的时候不打断。"""
        if self.player.owner == "tune":
            return
        sound = preview.tone(self.song.instrument, key)
        self.player.start(preview.mix([np.concatenate([np.zeros(800, np.float32), sound])]), "note")

    def _toggle_here(self) -> None:
        i = self.roll.index
        self._toggle(self.events[i].start if i >= 0 else 0.0)

    def _play_here(self) -> None:
        """「从选中的音听」：正在放也从这里重新放。"""
        if self.player.owner == "tune":
            self.player.stop()
        self._toggle_here()

    def _beat_seconds(self) -> float:
        return 60.0 / (self.song.bpm * self.speed())

    def _toggle(self, beat: float) -> None:
        if self.player.owner == "tune":
            self.player.stop()
            self._tick()
            return
        song = self.current_song()
        songs = {self.song.instrument: song}
        if self.band_switch.isChecked():
            songs = {**preview.band_parts(self.song.name), **songs}
            missing = "没有别的乐器配这首，只放这一个" if len(songs) == 1 else ""
            if any(s.bpm != song.bpm for s in songs.values()):
                missing = "别的乐器速度和这个不一样，一起弹会对不上"
            self.message.setText(missing)
        pcm = preview.mix([preview.render_part(s, self.speed()) for s in songs.values()])
        if not self.player.start(
            pcm, "tune", preview.LEAD + beat * self._beat_seconds() - (0.05 if beat else preview.LEAD)
        ):
            self.message.setText("放不出声音：看看电脑有没有接耳机 / 音箱")
            return
        self._timer.start()
        self._tick()

    def _tick(self) -> None:
        at = self.player.position() if self.player.owner == "tune" else None
        playing = at is not None
        self.play_btn.setText("停止" if playing else "从头听")
        self.play_btn.setIcon(FIF.PAUSE if playing else FIF.PLAY)
        if at is None:
            self._timer.stop()
            self.roll.playhead = None
            self.roll.update()
            return
        self.roll.playhead = min(max(0.0, (at - preview.LEAD) / self._beat_seconds()), self.total)
        x = int(self.roll.x_of(self.roll.playhead))
        bar = self.scroll.horizontalScrollBar()
        width = self.scroll.viewport().width()
        if not bar.value() + LABEL_W <= x <= bar.value() + width * 0.85:
            bar.setValue(x - LABEL_W - 40)  # 播放线快出去了：翻到下一屏
        self.roll.update()

    # ------------------------------------------------------------ 存 / 恢复 / 关

    def save(self) -> bool:
        if not self.dirty:
            return True
        song = self.current_song()
        try:
            tune.save_tuned(song)
        except (OSError, ValueError) as e:
            self.message.setText(f"没存上：{e}")
            return False
        self.song, self.tuned = song, True
        self._clean = (song, self.events)
        self._undo.clear()
        self._redo.clear()
        self._refresh()
        self.message.setText("存好了，在游戏里演奏就是这个版本；原版没动，点「恢复原版」能换回来")
        self.saved.emit()
        return True

    def _restore(self) -> None:
        self.player.stop()
        try:
            tune.restore_original(self.song.instrument, self.song.name)
        except OSError as e:
            self.message.setText(f"没恢复成：{e}")
            return
        song = all_songs(self.song.instrument)[0].get(self.song.name)
        self.saved.emit()
        if song is None:  # 原来的曲子已经没有了
            self._clean = (self.song, self.events)
            self.close()
            return
        self._load(song, False)
        self.message.setText("换回原版了（调过的那份改名成 .bak，还在「调音」文件夹里）")

    def _ask_unsaved(self) -> str:
        box = QMessageBox(self)
        box.setWindowTitle("手动调音")
        box.setText("改的还没保存，要保存吗？")
        save = box.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        drop = box.addButton("不保存", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("接着改", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return {save: "save", drop: "drop"}.get(box.clickedButton(), "cancel")

    def closeEvent(self, e: QCloseEvent) -> None:
        if self.dirty:
            answer = self.ask()
            if answer == "cancel" or (answer == "save" and not self.save()):
                e.ignore()
                return
            self._clean = (self.song, self.events)
        self._timer.stop()
        if self.player.owner in ("tune", "note"):
            self.player.stop()
        super().closeEvent(e)
