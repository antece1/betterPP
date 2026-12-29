"""快速启动：找到游戏、启动它，再自动点开始界面的按钮，直到进入游戏。

开始界面底部只有一个黄字按钮，要点两次：
1. 「开始游戏」：点了以后开始下载 / 加载数据（「数据加载中… 10%」），按钮消失；
2. 加载完同一个位置变成「进入游戏」：点了才真正进游戏（过场加载画面 → 大世界或一段对话）。
所以这里不分第几步，看到按钮就点，看到大世界 / 对话就算完成。

游戏更新后点「开始游戏」会先弹「下载资源」之类的弹窗，背景压暗，黄字按钮认不出来；
下载完按钮也可能和截图模板不一样。这时用文字识别兜底（区域和按钮字参考 MaaPetit 的开始游戏流程）：
弹窗里点「开始下载」「立即更新」「确认」这类，底部点「进入游戏」「点击进入」；
画面上有「下载」「加载」「%」这类进度字时算还在动，不算超时。
"""

from __future__ import annotations

import time
import winreg
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from betterpp import vision

GAME_EXE = "PetitPlanet.exe"
# 启动器（HoYoPlay）的默认安装位置
DEFAULT_GAME_DIRS = [
    Path(r"C:\Program Files\HoYoPlay\games\Petit Planet Game"),
    Path(r"C:\Program Files\miHoYo Launcher\games\Petit Planet Game"),
]
# 启动器在注册表里记的安装目录：HKCU\<这里>\<版本号>\hyg_xxx 的 GameInstallPath。
# 国际服是 Cognosphere\HYP\1_0\hyg_global，国服是 miHoYo\HYP\1_1\hyg_cn。hyg 开头的才是星布谷地。
REGISTRY_ROOTS = [r"Software\Cognosphere\HYP", r"Software\miHoYo\HYP"]

# 按钮要连续几帧都看到才点（按钮淡入的那一帧不点）
BUTTON_STABLE_CHECKS = 2
# 点完以后按钮还在，隔多久再点一次（第一次可能没点上）
RETRY_SECONDS = 5.0
# 连续几帧都在游戏里才算进去了
IN_GAME_STABLE_CHECKS = 3
# 认不出黄字按钮时，多久用文字识别看一次画面（文字识别要一两百毫秒）
OCR_INTERVAL = 1.0
# 文字识别的区域，1280x720 下的 (x, y, 宽, 高)
DIALOG_ROI = (320, 180, 640, 380)  # 屏幕中间的弹窗
ENTER_ROI = (480, 545, 320, 95)  # 底部的大按钮
PROGRESS_ROI = (0, 480, 1280, 240)  # 下半屏：下载 / 加载进度
# 弹窗里会点的按钮字，按先后找；两个字的要整行就是这两个字（「下载资源」这种标题不算按钮）；
# 含「取消」「退出」「稍后」的一律不点
DIALOG_BUTTONS = ("开始下载", "立即更新", "立即下载", "确认下载", "下载", "更新", "确认", "确定", "重启")
DIALOG_NEVER = ("取消", "退出", "稍后", "关闭")
ENTER_BUTTONS = ("进入游戏", "点击进入", "开始游戏")
PROGRESS_WORDS = ("下载", "更新", "加载", "解压", "校验", "资源", "%", "MB", "GB")
# 进度日志最多多久记一次
PROGRESS_LOG_SECONDS = 60.0


class TextReader(Protocol):
    def lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]: ...


class ClickSink(Protocol):
    def click(self, x: int, y: int) -> bool: ...


def _subkeys(key: winreg.HKEYType) -> list[str]:
    names: list[str] = []
    i = 0
    while True:
        try:
            names.append(winreg.EnumKey(key, i))
        except OSError:
            return names
        i += 1


def _subkeys_of(parent: winreg.HKEYType, name: str) -> list[str]:
    """parent 下面 name 这个键的子键名；打不开就当没有。"""
    try:
        with winreg.OpenKey(parent, name) as key:
            return _subkeys(key)
    except OSError:
        return []


def registry_install_dirs() -> list[Path]:
    """启动器在注册表里记的星布谷地安装目录（可能一个都没有）。"""
    found: list[Path] = []
    for root in REGISTRY_ROOTS:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, root) as hyp:
                for version in _subkeys(hyp):
                    for game in _subkeys_of(hyp, version):
                        if not game.lower().startswith("hyg_"):
                            continue
                        try:
                            with winreg.OpenKey(hyp, rf"{version}\{game}") as g:
                                value, _ = winreg.QueryValueEx(g, "GameInstallPath")
                        except OSError:
                            continue  # 某一个键读不了，不影响后面的
                        if isinstance(value, str) and value.strip():
                            found.append(Path(value.strip()))
        except OSError:
            continue
    return found


def find_game_exe(configured: str, registry: Callable[[], list[Path]] = registry_install_dirs) -> Path | None:
    """找 PetitPlanet.exe：先用设置里填的路径，再看注册表，最后看默认安装位置。

    设置里可以填 exe 本身，也可以只填游戏文件夹。
    """
    candidates: list[Path] = []
    if configured.strip():
        p = Path(configured.strip().strip('"'))
        candidates.append(p if p.suffix.lower() == ".exe" else p / GAME_EXE)
    candidates += [d / GAME_EXE for d in registry()]
    candidates += [d / GAME_EXE for d in DEFAULT_GAME_DIRS]
    for exe in candidates:
        if exe.is_file():
            return exe
    return None


class AutoEnter:
    """看着开始界面，按钮出来就点，进到游戏里就结束。每帧调一次 on_frame。"""

    def __init__(
        self,
        sink: ClickSink,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = lambda _: None,
        reader: TextReader | None = None,
        ocr_dialogs: bool = True,
        after_broadcast_wait: float = 0.0,
    ) -> None:
        """ocr_dialogs=False：先不认字点弹窗里的「确认」「确定」「更新」之类（游戏本来就在运行时，
        画面上的弹窗多半是游戏里的确认框），等看到开始界面的按钮再开始点。

        after_broadcast_wait：看过每日广播（今天第一次进）的话，看到大世界后再等这么多秒才算进到游戏，
        给月卡奖励留时间弹出来；领完了可以提前设成 0。"""
        self.sink = sink
        self.clock = clock
        self.log = log
        self.reader = reader
        # 最近一次有进展（点了按钮 / 看到下载、加载进度）的时间：超时从这里算起
        self.progress_at = clock()
        self._next_ocr = 0.0
        self._last_progress_log = -1e9
        self.done = False
        self.clicks = 0
        self._button_seen = 0
        self._in_game_seen = 0
        self.after_broadcast_wait = after_broadcast_wait
        self._in_game_since = 0.0
        self._last_click = -1e9
        self._last_text = ""
        self._ocr_dialogs = ocr_dialogs
        self._broadcast_seen = False  # 看到过每日广播：早就过了开始界面，不再认字
        self._past_title = False  # 进过游戏画面（大世界 / 对话）了：之后的弹窗都是游戏里的，不再点
        self._last_progress: tuple[str, ...] = ()  # 上次认到的下载 / 加载进度字

    @property
    def title_passed(self) -> bool:
        """点过「进入游戏」，或者已经看到广播 / 游戏画面：开始界面过去了。"""
        return self._past_title or self._broadcast_seen or "进入" in self._last_text

    def on_frame(self, frame: np.ndarray) -> str | None:
        """处理一帧。返回做了什么："enter-click"（点了按钮）、"entered"（进到游戏了），没做事返回 None。"""
        if self.done:
            return None
        if self._broadcast_seen and vision.is_dialogue_box(frame)[0]:
            # 广播第一句之后是普通的白色对话框：还在广播里，要等看到大世界才算进到游戏
            self._in_game_seen = 0
            self._button_seen = 0
            self.progress_at = self.clock()
            return None
        if vision.in_game(frame):
            self._past_title = True
            self._button_seen = 0
            now = self.clock()
            if self._in_game_seen == 0:
                self._in_game_since = now
            self._in_game_seen += 1
            wait = self.after_broadcast_wait if self._broadcast_seen else 0.0
            if self._in_game_seen >= IN_GAME_STABLE_CHECKS and now - self._in_game_since >= wait:
                self.done = True
                return "entered"
            return None
        self._in_game_seen = 0
        if vision.broadcast_bubble(frame):
            # 刚进游戏先放每日广播：已经过了开始界面，但还不算进到大世界（算的话会马上去领足迹、跑一条龙）。
            # 这里什么都不做，留给「跳过每日广播」去翻
            self._broadcast_seen = True
            self._button_seen = 0
            self.progress_at = self.clock()
            return None

        button = vision.find_title_button(frame)
        if button is None:
            self._button_seen = 0
            return self._by_text(frame)
        self._ocr_dialogs = True  # 看到开始界面了：这里的弹窗是更新 / 下载提示，可以点
        self._button_seen += 1
        if self._button_seen < BUTTON_STABLE_CHECKS:
            return None
        now = self.clock()
        # 换了一个按钮（「开始游戏」→「进入游戏」）马上点；同一个按钮还在，隔一会儿再点
        if button.text == self._last_text and now - self._last_click < RETRY_SECONDS:
            return None
        if not self.sink.click(*button.rect.center):
            return None  # 游戏不在前台等，下一帧再试
        self._last_click = now
        self._last_text = button.text
        self.clicks += 1
        self.progress_at = now
        self.log(f"点「{button.text}」")
        return "enter-click"

    # ------------------------------------------------------------ 文字识别兜底

    def _lines(self, frame: np.ndarray, roi: tuple[int, int, int, int]) -> list[tuple[str, tuple[int, int]]]:
        """roi（1280x720）里认出来的每行字和它中心的画面坐标。"""
        assert self.reader is not None
        h, w = frame.shape[:2]
        sx, sy = w / 1280, h / 720
        x0, y0 = round(roi[0] * sx), round(roi[1] * sy)
        x1, y1 = min(w, round((roi[0] + roi[2]) * sx)), min(h, round((roi[1] + roi[3]) * sy))
        if x1 <= x0 or y1 <= y0:
            return []
        out = []
        for text, (bx, by, bw, bh) in self.reader.lines(frame[y0:y1, x0:x1]):
            out.append((text.replace(" ", ""), (x0 + bx + bw // 2, y0 + by + bh // 2)))
        return out

    def _waiting_retry(self, text: str) -> bool:
        """刚点过这个字，还没到再点的时候。"""
        return text == self._last_text and self.clock() - self._last_click < RETRY_SECONDS

    def _click_text(self, text: str, point: tuple[int, int], where: str) -> str | None:
        now = self.clock()
        if not self.sink.click(*point):
            return None
        self._last_click = now
        self._last_text = text
        self.clicks += 1
        self.progress_at = now
        self.log(f"点{where}的「{text}」（认字找到的） {point}")
        return "enter-click"

    def _by_text(self, frame: np.ndarray) -> str | None:
        """认不出黄字按钮：用文字识别找弹窗按钮、底部按钮，没有就看是不是在下载 / 加载。"""
        if self.reader is None or self._broadcast_seen or self.clock() < self._next_ocr:
            return None
        try:
            return self._read_and_click(frame)
        finally:
            # 从认完字算起：2560 的画面认一次要一秒多，从开始算的话每一帧都在认字，
            # 引擎会嫌截图太旧，自动对话、跳过每日广播一直轮不到
            self._next_ocr = self.clock() + OCR_INTERVAL

    def _read_and_click(self, frame: np.ndarray) -> str | None:
        now = self.clock()
        # 还没确认在开始界面、或者已经进过游戏：弹窗里的「确认」「确定」可能是游戏里的（退出游戏、删邮件、花钱），不点
        dialog = self._lines(frame, DIALOG_ROI) if self._ocr_dialogs and not self._past_title else []
        for word in DIALOG_BUTTONS:
            for text, point in dialog:
                if any(no in text for no in DIALOG_NEVER) or self._waiting_retry(text):
                    continue
                if text == word or (len(word) >= 4 and word in text and len(text) <= 6):
                    return self._click_text(text, point, "弹窗里")
        for text, point in self._lines(frame, ENTER_ROI):
            if any(word in text for word in ENTER_BUTTONS):
                self._ocr_dialogs = True  # 底部是「进入游戏」之类：在开始界面上
                if not self._waiting_retry(text):
                    return self._click_text(text, point, "底部")
        progress = [text for text, _ in self._lines(frame, PROGRESS_ROI) if any(w in text for w in PROGRESS_WORDS)]
        if progress:
            key = tuple(sorted(progress))
            if key != self._last_progress:
                # 进度字变了才算有进展：卡在同一个百分比、一直挂着的「资源版本」之类不算，不然永远不超时
                self._last_progress = key
                self.progress_at = now
            if now - self._last_progress_log >= PROGRESS_LOG_SECONDS:
                self._last_progress_log = now
                self.log(f"还在下载 / 加载（{progress[0]}），接着等")
        return None
