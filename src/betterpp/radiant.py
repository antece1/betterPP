"""焕彩提醒：抓到 / 钓到 / 网到焕彩个体时，读出气泡里的「焕彩」就提醒（彩虹横幅 + 声音）。

焕彩个体弹出的是和「第一次抓到了…」一样的没有名字牌的气泡，字里有「…的焕彩个体」「焕发了新光彩」（字样参考 MaaPetit）。
只看画面，不按键。
"""

from __future__ import annotations

import io
import re
import threading
import time
import wave
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from betterpp import vision
from betterpp.config import RadiantConfig

# 「焕」偶尔会认成形近 / 同音的字
RADIANT_TEXT = re.compile(r"[焕换唤涣炫]彩|新光彩")

READ_INTERVAL = 0.2  # 读完一次隔多久再读：跳过新捕获最快 0.5 秒就把气泡关了，中间至少要读到一次整句
SAME_TEXT_RATIO = 0.0005  # 气泡里字的占比差不到这么多 = 字没变
SAME_TEXT_READS = 2  # 字没变时最多读这么多次，气泡一直开着也不会一直认字
READ_WIDTH = 480  # 认字前把气泡缩到这么宽
GONE_SECONDS = 1.0  # 气泡没了这么久，下一个气泡才算新的（同一只的几句话只提醒一次）


class TextReader(Protocol):
    def lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]: ...


class RadiantAlert:
    """每帧调用 on_frame；认出焕彩返回 "radiant" 并调用 on_alert(气泡里的字)，没有返回 None。"""

    def __init__(
        self,
        config: RadiantConfig,
        reader: TextReader | None,
        on_alert: Callable[[str], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.reader = reader
        self.on_alert = on_alert
        self.clock = clock
        self._alerted = False
        self._last_seen = float("-inf")
        self._next_read = float("-inf")
        self._read_ratio = -1.0
        self._same_reads = 0

    def on_frame(self, frame: np.ndarray) -> str | None:
        if not self.config.enabled or self.reader is None:
            return None
        bubble = vision.find_nameless_bubble(frame)
        if bubble is None:
            return None
        now = self.clock()
        if now - self._last_seen > GONE_SECONDS:
            self._alerted = False
            self._read_ratio = -1.0
        self._last_seen = now
        if self._alerted or not bubble.has_text or now < self._next_read:
            return None
        if abs(bubble.text_ratio - self._read_ratio) > SAME_TEXT_RATIO:
            self._read_ratio = bubble.text_ratio
            self._same_reads = 0
        if self._same_reads >= SAME_TEXT_READS:
            return None
        self._same_reads += 1
        text = "".join(line for line, _ in self.reader.lines(_text_image(frame)))
        self._last_seen = self.clock()  # 认字用掉的时间不算气泡没了
        self._next_read = self._last_seen + READ_INTERVAL
        if not RADIANT_TEXT.search(text):
            return None
        self._alerted = True
        self.on_alert(text)
        return "radiant"


def _text_image(frame: np.ndarray) -> np.ndarray:
    """气泡里的字，缩小再上下补成方的：认字会把短边放大到 736，扁长的图放大以后很慢（0.66 秒 → 0.32 秒）。"""
    x0, y0 = vision.scaled_point(frame, vision.BOX_TEXT_AREA[:2])
    x1, y1 = vision.scaled_point(frame, vision.BOX_TEXT_AREA[2:])
    height = round(READ_WIDTH * (y1 - y0) / (x1 - x0))
    text = cv2.resize(frame[y0:y1, x0:x1], (READ_WIDTH, height), interpolation=cv2.INTER_AREA)
    pad = (READ_WIDTH - height) // 2
    return cv2.copyMakeBorder(text, pad, pad, 0, 0, cv2.BORDER_REPLICATE)


def _chime() -> bytes:
    """一串往上走的铃声（do mi sol do），约 1.3 秒的 WAV。"""
    rate = 44100
    out = np.zeros(int(rate * 1.3))
    for i, freq in enumerate((1046.5, 1318.5, 1568.0, 2093.0)):
        start = int(rate * 0.12 * i)
        t = np.arange(len(out) - start) / rate
        out[start:] += (np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)) * np.exp(-4 * t)
    pcm = (out / np.abs(out).max() * 0.5 * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())
    return buf.getvalue()


def play_chime() -> None:
    """在另一个线程里放提示音，不耽误截图。"""

    def run() -> None:
        import winsound

        try:
            winsound.PlaySound(_chime(), winsound.SND_MEMORY)
        except RuntimeError:
            pass  # 没有声音设备

    threading.Thread(target=run, daemon=True, name="chime").start()
