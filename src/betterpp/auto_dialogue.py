"""自动对话：自动推进对话、自动选择选项。

每 50ms 截一帧，每 200ms 最多处理一次；在对话里就按一次空格（打字中按 = 补完这句，已显示完按 = 下一句），
有选项就按规则选一个；对话结束后黑屏就点一下。画面识别见 vision.py。

顺序：
1. 两次处理至少隔 interval_ms（默认 200ms）；点完选项后再等 after_option_delay_ms。
2. 在对话里：
   - 有选项 → 等选项稳定（连续两次识别一样）→ 选：优先关键词 > 暂停关键词（不选，等人）> 金色任务选项 > 按设置选第一个 / 最后一个 / 随机。
   - 没选项 → 按一次推进键（默认空格）。
3. 不在对话里：如果开了黑屏点击，且刚结束对话 10 秒内，黑屏时点一下。
"""

from __future__ import annotations

import random
import re
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol

import numpy as np

from betterpp import vision
from betterpp.config import (
    ADVANCE_CLICK,
    ADVANCE_F,
    OPTION_LAST,
    OPTION_NONE,
    OPTION_RANDOM,
    AutoDialogueConfig,
)

VK_SPACE = 0x20
VK_F = 0x46

# 对话框消失后还算「刚对话完」的秒数
PLAYING_FLAG_DISAPPEAR_SECONDS = 10.0
# 黑屏点击的最短间隔
BLACK_CLICK_INTERVAL = 1.2
# 判断「绕回同一个菜单」的时间窗
OPTION_LOOP_WINDOW = 60.0
# 推进前等待的上限
MAX_DELAY_MS = 3000


def _normalize(text: str) -> str:
    """OCR 结果只留汉字和字母，去掉标点和偶尔多读出的数字，避免同一个选项每次读出来不一样。"""
    return re.sub(r"[^一-鿿A-Za-z]", "", text)


class InputSink(Protocol):
    """自动对话往游戏发操作的接口。坐标是游戏画面坐标。"""

    def press_key(self, vk: int) -> bool:
        """发出去了返回 True；游戏已不在前台 / 已关掉自动对话时不发，返回 False。"""
        ...

    def click(self, x: int, y: int) -> bool: ...


class OptionReader(Protocol):
    """读选项文字（OCR）。"""

    def read(self, frame: np.ndarray, rect: vision.Rect) -> str: ...


class AutoDialogue:
    """每帧调用 on_frame；返回这一帧做了什么（给日志和测试看），没做事返回 None。"""

    def __init__(
        self,
        config: AutoDialogueConfig,
        sink: InputSink,
        reader: OptionReader | None = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
        rng: random.Random | None = None,
    ) -> None:
        self.config = config
        self.sink = sink
        self.reader = reader
        self.clock = clock
        self.log = log
        self.rng = rng or random.Random()
        self.reset()

    def reset(self) -> None:
        """开关自动对话时清空状态。"""
        self._prev_execute = float("-inf")
        self._prev_playing = float("-inf")
        self._prev_black_click = float("-inf")
        self._wait_until = float("-inf")
        self._advance_due: float | None = None
        self._option_sig: tuple | None = None
        self._option_seen = 0
        self._option_clicks: dict[tuple, deque[float]] = {}
        self._last_log = ""

    # ------------------------------------------------------------ 主流程

    def on_frame(self, frame: np.ndarray) -> str | None:
        now = self.clock()
        if now < self._wait_until:
            return None
        if now - self._prev_execute < self.config.interval_ms / 1000:
            return None
        self._prev_execute = now

        state = vision.analyze(frame)
        if state.in_dialogue:
            self._prev_playing = now
            if state.options:
                self._advance_due = None
                return self._choose_option(frame, state.options, now)
            self._option_sig = None
            self._option_seen = 0
            return self._advance(frame, now)

        self._advance_due = None
        self._option_sig = None
        self._option_seen = 0
        return self._click_black_screen(frame, now)

    # ------------------------------------------------------------ 推进对话

    def _advance(self, frame: np.ndarray, now: float) -> str | None:
        # 推进前等待：不在截图线程里 sleep，
        # 而是记一个到点时间，到点那一帧重新看过画面还在对话才按，等待期间切走窗口 / 关掉也不会误发。
        delay = min(max(self.config.before_advance_delay_ms, 0), MAX_DELAY_MS) / 1000
        if delay > 0:
            if self._advance_due is None:
                self._advance_due = now + delay
            if now < self._advance_due:
                return None
            self._advance_due = None
        if self.config.advance == ADVANCE_CLICK:
            sent = self.sink.click(*vision.scaled_point(frame, vision.BOX_CENTER))
        elif self.config.advance == ADVANCE_F:
            sent = self.sink.press_key(VK_F)
        else:
            sent = self.sink.press_key(VK_SPACE)
        return "advance" if sent else None

    # ------------------------------------------------------------ 选项

    def _choose_option(self, frame: np.ndarray, options: list[vision.DialogueOption], now: float) -> str:
        s = vision.scale_of(frame)
        unit = 20 * s
        sig = tuple((round(o.rect.y / unit), round(o.rect.h / unit), o.gold) for o in options)
        if sig == self._option_sig:
            self._option_seen += 1
        else:
            self._option_sig = sig
            self._option_seen = 1
        # 选项是一个个弹出来的，等识别结果连续几次一样再选，免得只看到第一个就按「最后一个」点了
        if self._option_seen < max(1, self.config.option_stable_checks):
            return "options-settling"

        texts = self._read_texts(frame, options)
        cfg = self.config

        if texts is not None:
            for i, text in enumerate(texts):
                if any(k and k in text for k in cfg.priority_keywords):
                    return self._click_option(frame, options, i, sig, texts, now, f"优先关键词：{text}")
            for text in texts:
                hit = next((k for k in cfg.pause_keywords if k and k in text), None)
                if hit:
                    self._log_once(f"选项含「{hit}」，不自动选，请手动选择")
                    return "options-paused"

        if cfg.option_mode == OPTION_NONE:
            self._log_once("有选项，设置为不自动选，请手动选择")
            return "options-manual"

        gold = [i for i, o in enumerate(options) if o.gold]
        if gold:
            idx = gold[0]
            reason = "金色任务选项"
        elif cfg.option_mode == OPTION_LAST:
            idx, reason = len(options) - 1, "最后一个选项"
        elif cfg.option_mode == OPTION_RANDOM:
            idx, reason = self.rng.randrange(len(options)), "随机选项"
        else:
            idx, reason = 0, "第一个选项"
        return self._click_option(frame, options, idx, sig, texts, now, reason)

    def _click_option(
        self,
        frame: np.ndarray,
        options: list[vision.DialogueOption],
        idx: int,
        sig: tuple,
        texts: list[str] | None,
        now: float,
        reason: str,
    ) -> str:
        # 同一组选项反复出现 → 多半是选完又回到同一个菜单（比如邻居的「聊一聊」），停下等人。
        # 只在读得出文字、而且不止一个选项时判断：不读文字的话，所有「两个选项」长得都一样，
        # 正常剧情也会被拦；只有一个选项的是普通回话（「嗯。」这种会反复出现），不会绕圈。
        key = None
        if texts is not None and len(options) > 1:
            key = tuple(_normalize(t) for t in texts)
            clicks = self._option_clicks.setdefault(key, deque())
            while clicks and now - clicks[0] > OPTION_LOOP_WINDOW:
                clicks.popleft()
            if len(clicks) >= max(1, self.config.option_loop_limit):
                self._log_once("同一组选项反复出现，可能在绕圈，已停止自动选择，请手动选择")
                return "options-loop"

        option = options[idx]
        if not self.sink.click(*option.rect.center):
            return None
        if key is not None:
            self._option_clicks[key].append(now)
            self._forget_old_clicks(now)
        label = f"「{texts[idx]}」" if texts else f"第 {idx + 1}/{len(options)} 个"
        self._log(f"选择{label}（{reason}）")
        self._wait_until = now + self.config.after_option_delay_ms / 1000
        self._option_sig = None
        self._option_seen = 0
        return f"option {idx}"

    def _forget_old_clicks(self, now: float) -> None:
        for k in [k for k, v in self._option_clicks.items() if not v or now - v[-1] > OPTION_LOOP_WINDOW]:
            del self._option_clicks[k]

    def _read_texts(self, frame: np.ndarray, options: list[vision.DialogueOption]) -> list[str] | None:
        if not self.config.ocr_enabled or self.reader is None:
            return None
        try:
            return [self.reader.read(frame, o.rect) for o in options]
        except Exception as e:  # noqa: BLE001 - OCR 出错不影响主流程，退回不读文字
            self._log_once(f"OCR 出错，按不读文字处理：{e}")
            return None

    # ------------------------------------------------------------ 黑屏

    def _click_black_screen(self, frame: np.ndarray, now: float) -> str | None:
        if not self.config.click_black_screen:
            return None
        if now - self._prev_playing > PLAYING_FLAG_DISAPPEAR_SECONDS:
            return None
        if now - self._prev_black_click <= BLACK_CLICK_INTERVAL:
            return None
        rate = vision.black_ratio(frame)
        # 差不多全黑是在加载，不点
        if not (0.5 <= rate < 0.99):
            return None
        h, w = frame.shape[:2]
        if not self.sink.click(w // 2, h // 2):
            return None
        self._prev_black_click = now
        self._log(f"点击黑屏（黑色占比 {rate:.2f}）")
        return "black"

    # ------------------------------------------------------------ 日志

    def _log(self, text: str) -> None:
        self._last_log = text
        self.log(text)

    def _log_once(self, text: str) -> None:
        if text != self._last_log:
            self._log(text)
