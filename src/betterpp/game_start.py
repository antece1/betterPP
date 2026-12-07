"""快速启动：找到游戏、启动它，再自动点开始界面的按钮，直到进入游戏。

开始界面底部只有一个黄字按钮，要点两次：
1. 「开始游戏」：点了以后开始下载 / 加载数据（「数据加载中… 10%」），按钮消失；
2. 加载完同一个位置变成「进入游戏」：点了才真正进游戏（过场加载画面 → 大世界或一段对话）。
所以这里不分第几步，看到按钮就点，看到大世界 / 对话就算完成。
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
    ) -> None:
        self.sink = sink
        self.clock = clock
        self.log = log
        self.done = False
        self.clicks = 0
        self._button_seen = 0
        self._in_game_seen = 0
        self._last_click = -1e9
        self._last_text = ""

    def on_frame(self, frame: np.ndarray) -> str | None:
        """处理一帧。返回做了什么："enter-click"（点了按钮）、"entered"（进到游戏了），没做事返回 None。"""
        if self.done:
            return None
        if vision.in_game(frame):
            self._button_seen = 0
            self._in_game_seen += 1
            if self._in_game_seen >= IN_GAME_STABLE_CHECKS:
                self.done = True
                return "entered"
            return None
        self._in_game_seen = 0

        button = vision.find_title_button(frame)
        if button is None:
            self._button_seen = 0
            return None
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
        self.log(f"点「{button.text}」")
        return "enter-click"
