# SPDX-License-Identifier: AGPL-3.0-only
# 接口形状照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# daily/runtime.py、navigation/controller.py、game_keys.py，里面的实现是 BetterPP 自己的；
# FrameCache、panel_x / panel_roi / scale_bottom_anchored_roi、match_scores、anisotropic_scale 直接搬自它。
"""搬来的砍树代码和游戏窗口之间的一层：截图、按键、转镜头、文字识别、模型。

砍树代码按上游的样子调用 Runtime（看画面、等待、写日志）和 ForegroundInput（按住 / 松开键），这里把它们接到
win32.SendInputSink 上。画面坐标都是 1280x720，点击时再换算回真正的窗口大小。

游戏切到后台时：按着的键全松开，停在原地等；切回来以后 generation 加一，走路那边看到它变了就知道这一步没走完。
"""

from __future__ import annotations

import re
import time
import unicodedata
import zlib
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generic, Protocol, TypeVar

import cv2
import numpy as np

from betterpp import fishing_vision as fv
from betterpp import vision as game_vision
from betterpp.fish_aim import is_sprinting

Frame = np.ndarray
MaskBool = np.ndarray
F32Array = np.ndarray
I16Array = np.ndarray
U8Array = np.ndarray
T = TypeVar("T")

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "tree"
MODELS = ASSETS / "models"

BASE_W, BASE_H = 1280, 720
MAX_CAMERA_PIXELS = 8192
MAX_CAMERA_DY = 300
RATIO_TOLERANCE = 0.04  # 比 16:9 宽出这么多才算带鱼屏

VK_LSHIFT = 0xA0
VK_TAB = 0x09
MOUSE_RETRY_S = 2.0  # 左键按不下去（鼠标不在游戏上、正按着 Alt）时再试这么久
NO_FRAME_TRIES = 10

CENTER_TOAST_ROI = (260, 110, 760, 250)
BLOCKING_PROMPT_ROI = (300, 540, 680, 180)
BLOCKING_MODAL_ROI = (120, 90, 1040, 480)
BLOCKING_DISMISS_POINT = (640, 675)
MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS = ("联机生机值已耗尽",)
DISMISS_PROMPTS = ("点击空白处", "点击任意处", "点击任意位置", "点击屏幕任意")
DISMISS_FORBID = ("购买", "续费", "充值", "支付", "前往", "退出游戏", "确定退出", "兑换", "出售", "删除")

TOOL_TAB_ROI = (1160, 535, 110, 95)
ROD_ACTION_ROI = fv.ROD_ACTION_ROI
TOOL_TAB_CC_THRESHOLD = fv.TOOL_TAB_CC_THRESHOLD
TOOL_TAB_SQ_THRESHOLD = fv.TOOL_TAB_SQ_THRESHOLD
ROD_ACTION_SCALES = fv.ROD_ACTION_SCALES
DIM_ROD_MIN_BRIGHTNESS = fv.DIM_ROD_MIN_BRIGHTNESS
DIM_ROD_CC_THRESHOLD = fv.DIM_ROD_CC_THRESHOLD
WHEEL_SEARCH_ROI = (390, 115, 500, 485)
WHEEL_BADGE_ROI = (1035, 40, 235, 110)
WHEEL_CENTER_XY = (640, 360)
WHEEL_ROD_SCALES = (1.05, 1.0, 0.95, 0.90, 0.85)
INTERACT_F_CC_THRESHOLD = 0.84

SERVER_TZ = timezone(timedelta(hours=8))  # 国服的钟


class NavigationError(ValueError):
    """这一趟走不下去了（输入发不出去、画面拿不到）。"""


class TaskStopped(NavigationError):
    """用户按了停止。"""


@dataclass(frozen=True)
class OCRHit:
    text: str
    box: tuple[int, int, int, int]
    score: float = 1.0

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)


# ====================================================================== 按键


@dataclass(frozen=True)
class Binding:
    kind: str  # key / mouse
    code: int


_KEYS: dict[str, Binding] = {
    "forward": Binding("key", ord("W")),
    "left": Binding("key", ord("A")),
    "backward": Binding("key", ord("S")),
    "right": Binding("key", ord("D")),
    "interact": Binding("key", ord("F")),
    "tool_ring": Binding("key", VK_TAB),
    "toggle_run": Binding("key", VK_LSHIFT),
    "food": Binding("key", ord("Z")),
    "primary_action": Binding("mouse", 0),
}


class GameKeys:
    """砍树用到的游戏键位（官方默认键位）。"""

    def get(self, name: str) -> Binding:
        return _KEYS[name]


class TreeIO(Protocol):
    """往游戏发操作、拿截图（引擎那边实现，坐标是窗口里的真实像素）。"""

    def grab(self) -> np.ndarray | None: ...

    def ready(self) -> bool: ...  # 现在发得出按键：游戏在前台

    def press_key(self, vk: int) -> bool: ...

    def key_down(self, vk: int) -> bool: ...

    def key_up(self, vk: int) -> None: ...

    def move_relative(self, dx: int, dy: int) -> bool: ...

    def move_to(self, x: int, y: int) -> bool: ...

    def left_down(self) -> bool: ...

    def left_up(self) -> None: ...

    def click(self, x: int, y: int) -> bool: ...


class TextLines(Protocol):
    def lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]: ...


class _Job:
    """上游的输入都是「发出去，再 wait() 看成没成」。这里发的时候就知道了。"""

    def __init__(self, succeeded: bool) -> None:
        self.succeeded = succeeded

    def wait(self) -> _Job:
        return self


class Controller:
    def __init__(self, io: TreeIO, adapter: ForegroundInput) -> None:
        self.io = io
        self.adapter = adapter

    def post_key_down(self, key: int) -> _Job:
        return _Job(self.io.key_down(key))

    def post_key_up(self, key: int) -> _Job:
        self.io.key_up(key)
        return _Job(True)

    def post_click_key(self, key: int) -> _Job:
        return _Job(self.io.press_key(key))


class ForegroundInput:
    """按住 / 松开游戏键。停下、切走都会先把按着的键松开。"""

    def __init__(
        self,
        io: TreeIO,
        stopped: Callable[[], bool],
        log: Callable[[str], None] = print,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.io = io
        self.stopped = stopped
        self.bindings = GameKeys()
        self.controller = Controller(io, self)
        self.held: set[int] = set()
        self.buttons: set[int] = set()
        self.generation = 0  # 每次从后台回来加一
        self._log = log
        self._sleep = sleep
        self._clock = clock

    def foreground(self) -> bool:
        return self.io.ready()

    def check(self) -> None:
        """能发按键才返回：停了抛 TaskStopped；游戏在后台就松开键等它回来。"""
        if self.stopped():
            self.release()
            raise TaskStopped("任务已停止。")
        if self.io.ready():
            return
        self.release()
        self._log("游戏不在前台，先停在原地等")
        while not self.io.ready():
            if self.stopped():
                raise TaskStopped("任务已停止。")
            self._sleep(0.2)
        self.generation += 1
        self._log("游戏回到前台，接着来")

    def release(self) -> None:
        for key in list(self.held):
            self.release_key(key)
        for button in list(self.buttons):
            self.release_mouse(button)

    def release_key(self, key: int) -> None:
        if key in self.held:
            self.held.discard(key)
            self.io.key_up(key)

    def release_mouse(self, button: int) -> None:
        if button in self.buttons:
            self.buttons.discard(button)
            self.io.left_up()

    def click_mouse(self, button: int, seconds: float = 0.05) -> bool:
        self._down(Binding("mouse", button))
        try:
            self.wait(seconds, restore=False)
            return True
        finally:
            self.release_mouse(button)

    def hold(self, action: str, seconds: float) -> None:
        with self.pressed(action):
            self.wait(seconds)

    @contextmanager
    def pressed(self, action: str) -> Generator[None, None, None]:
        """按住一个键；本来就按着的不重复按，退出时也不松开它。"""
        binding = self.bindings.get(action)
        if binding.code in (self.buttons if binding.kind == "mouse" else self.held):
            self.check()
            yield
            return
        try:
            self._down(binding)
            yield
        finally:
            if binding.kind == "mouse":
                self.release_mouse(binding.code)
            else:
                self.release_key(binding.code)

    def _down(self, binding: Binding) -> None:
        self.check()
        if binding.kind == "key":
            if binding.code not in self.held:
                if not self.io.key_down(binding.code):
                    self.check()  # 正好这时切走了：等回来再按一次
                    if not self.io.key_down(binding.code):
                        raise NavigationError("按键发不出去。")
                self.held.add(binding.code)
            return
        if binding.code != 0:
            raise NavigationError("只会用鼠标左键。")
        if binding.code in self.buttons:
            return
        deadline = self._clock() + MOUSE_RETRY_S
        while not self.io.left_down():
            self.check()
            if self._clock() >= deadline:
                raise NavigationError("左键按不下去：鼠标要在游戏画面上，也别按着 Alt / Ctrl / Win。")
            self._sleep(0.1)
        self.buttons.add(binding.code)

    def wait(self, seconds: float, *, restore: bool = True) -> None:
        """等 seconds 秒。restore：中途切走过，回来以后把原来按着的键再按回去，等完剩下的时间。"""
        bindings = [*(Binding("key", k) for k in self.held), *(Binding("mouse", b) for b in self.buttons)]
        generation = self.generation
        deadline = self._clock() + seconds
        while (left := deadline - self._clock()) > 0:
            paused_from = self._clock()
            self.check()
            if self.generation != generation:
                generation = self.generation
                deadline += self._clock() - paused_from  # 在后台等的时间不算
                if restore:
                    for binding in bindings:
                        self._down(binding)
            self._sleep(min(0.05, max(0.0, left)))


def relative_camera(controller: Controller, dx: int, dy: int, *, humanize: bool | str | None = None) -> bool:
    """转镜头：鼠标相对移动。和上游一样，横向超过 8192、纵向超过 300 不发。humanize 是上游的设置，这里没有。"""
    del humanize
    if type(dx) is not int or type(dy) is not int or abs(dx) > MAX_CAMERA_PIXELS or abs(dy) > MAX_CAMERA_DY:
        return False
    controller.adapter.check()
    return controller.io.move_relative(dx, dy)


# ====================================================================== 画面


@dataclass(frozen=True)
class Viewport:
    aspect_dev: float = 1.0  # 窗口宽高比 ÷ 16:9：大于 1 更宽，小于 1 更方


class Runtime:
    """看画面、等待、认字、写日志。detail 的日志是一步步的细节，只在 verbose 时写。"""

    def __init__(
        self,
        io: TreeIO,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        reader: TextLines | None = None,
        *,
        verbose: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.io = io
        self.reader = reader
        self.verbose = verbose
        self.viewport = Viewport()
        self.game_keys = GameKeys()
        self._should_stop = should_stop
        self._log = log
        self._sleep = sleep
        self._clock = clock
        self._native = (BASE_W, BASE_H)
        self.last_message = ""
        self._input = ForegroundInput(io, should_stop, log, sleep, clock)
        self.controller = self._input.controller

    @property
    def stopped(self) -> bool:
        return bool(self._should_stop())

    @property
    def capture_vertical_scale(self) -> float:
        """窗口比 16:9 方（16:10）时，截图拉成 16:9 以后纵向缩了多少。"""
        return min(1.0, self.viewport.aspect_dev)

    @property
    def capture_horizontal_scale(self) -> float:
        """窗口比 16:9 宽时，截图压成 16:9 以后横向缩了多少。"""
        return min(1.0, 1.0 / self.viewport.aspect_dev)

    def _foreground_input(self) -> ForegroundInput:
        return self._input

    def sleep(self, seconds: float) -> None:
        """等一会儿；按了停止马上返回，调用的地方自己看 stopped。"""
        deadline = self._clock() + seconds
        while (left := deadline - self._clock()) > 0 and not self.stopped:
            self._sleep(min(0.05, left))

    def log(self, text: str, *, detail: bool = False, after_stop: bool = False) -> None:
        if detail and not self.verbose:
            return
        if self.stopped and not after_stop:
            return
        if not detail:
            self.last_message = text
        self._log(text)

    def capture(self) -> Frame | None:
        """一帧 1280x720 的画面。游戏在后台就等着；在前台却一直拿不到图返回 None。"""
        for _ in range(NO_FRAME_TRIES):
            self._input.check()
            frame = self.io.grab()
            if frame is not None and frame.ndim == 3 and frame.size > 0:
                h, w = frame.shape[:2]
                self._native = (w, h)
                self.viewport = Viewport((w * BASE_H) / (h * BASE_W))
                return fv.to_base(np.ascontiguousarray(frame[:, :, :3]))
            self._sleep(0.05)
        return None

    def _to_native(self, x: int, y: int) -> tuple[int, int]:
        w, h = self._native
        return round(x * w / BASE_W), round(y * h / BASE_H)

    def click(self, x: int, y: int, *, post_delay: float = 0.45) -> bool:
        self._input.check()
        done = self.io.click(*self._to_native(x, y))
        self.sleep(post_delay)
        return done

    def move(self, x: int, y: int) -> bool:
        self._input.check()
        return self.io.move_to(*self._to_native(x, y))

    def press_key(self, name: str, *, post_delay: float = 0.4) -> bool:
        self._input.check()
        done = self.io.press_key(self.game_keys.get(name).code)
        self.sleep(post_delay)
        return done

    def hold_key(self, name: str, seconds: float) -> bool:
        self._input.hold(name, seconds)
        return True

    def ocr(self, *, roi: Sequence[int], frame: Frame | None = None, anchor: str = "auto") -> list[OCRHit]:
        """认 roi（x, y, 宽, 高）里的字。没装文字识别返回空的。"""
        del anchor
        source = self.capture() if frame is None else frame
        if self.reader is None or source is None:
            return []
        x, y, w, h = (max(0, int(v)) for v in roi)
        return [
            OCRHit(text, (bx + x, by + y, bw, bh))
            for text, (bx, by, bw, bh) in self.reader.lines(source[y : y + h, x : x + w])
        ]

    def find_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int],
        frame: Frame | None = None,
        ignore_case: bool = False,
    ) -> OCRHit | None:
        words = [patterns] if isinstance(patterns, str) else list(patterns)
        hits = self.ocr(roi=roi, frame=frame)
        for word in words:
            for hit in hits:
                if (word.casefold() in hit.text.casefold()) if ignore_case else (word in hit.text):
                    return hit
        return None


class DialogueDetector:
    """画面上是不是开着对话框（这时候按 Z、左键都会点到对话上）。"""

    def __init__(
        self,
        *,
        vertical_scale_fn: Callable[[], float] | None = None,
        horizontal_scale_fn: Callable[[], float] | None = None,
    ) -> None:
        del vertical_scale_fn, horizontal_scale_fn

    def detect(self, frame: Frame) -> str | None:
        return "dialogue" if game_vision.is_dialogue_box(frame)[0] else None


def dismiss_blocking_popup(runtime: Runtime, frame: Frame | None = None) -> tuple[bool, Frame | None]:
    """右下角工具栏不见了时：挡着的是「点击空白处继续」这类弹窗就点掉（月卡、获得物品）。返回（点掉了没有，新的一帧）。

    只认写着「点击空白处 / 任意位置」的，有购买、前往、退出这些字的一律不点。上游认得的其他弹窗没搬。
    """
    current = runtime.capture() if frame is None else frame
    dismissed = False
    for _ in range(3):
        if current is None or runtime.stopped:
            break
        prompt = "".join(h.text for h in runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=current))
        if not any(word in prompt for word in DISMISS_PROMPTS):
            break
        modal = "".join(h.text for h in runtime.ocr(roi=BLOCKING_MODAL_ROI, frame=current))
        if any(word in prompt + modal for word in DISMISS_FORBID):
            break
        runtime.log("有弹窗挡着，点空白处关掉。")
        runtime.click(*BLOCKING_DISMISS_POINT, post_delay=0.6)
        dismissed = True
        current = runtime.capture()
    return dismissed, current


def _is_sprinting(frame: Frame, *, vertical_scale: float = 1.0, horizontal_scale: float = 1.0) -> bool:
    del vertical_scale, horizontal_scale
    return is_sprinting(frame)


def server_now(now: datetime | None = None) -> datetime:
    """游戏服务器的时间；没带时区的当成已经是服务器时间。"""
    if now is None:
        return datetime.now(SERVER_TZ)
    return now.replace(tzinfo=SERVER_TZ) if now.tzinfo is None else now.astimezone(SERVER_TZ)


# ====================================================================== 图像小工具（搬自上游）


class FrameCache(Generic[T]):
    """同一帧的识别结果留着给下一个要用的。按画面大小、类型、整帧 CRC32 和 context 认是不是同一帧。"""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._entries: list[tuple[tuple[object, ...], T]] = []

    def clear(self) -> None:
        # 正在算的那一次只会写进旧列表
        self._entries = []

    def get_or_compute(self, frame: Frame, context: tuple[object, ...], compute: Callable[[], T]) -> T:
        entries = self._entries
        try:
            key = (frame.shape, frame.dtype.str, zlib.crc32(np.ascontiguousarray(frame)), *context)
        except (BufferError, MemoryError, OverflowError, TypeError):
            return compute()
        for cached_key, value in entries:
            if cached_key == key:
                return value
        value = compute()
        entries.insert(0, (key, value))
        del entries[self._capacity :]
        return value


def freeze_masks(*masks: Frame | None) -> None:
    """几个地方共用的掩码设成只读，免得一处改了影响别处。"""
    for mask in masks:
        if mask is not None:
            mask.flags.writeable = False


def panel_x(x: int, horizontal_scale: float = 1.0) -> int:
    """画面中间的界面：1280x720 里的 x 在横向压窄了的画面里落在哪。"""
    if horizontal_scale >= 0.999:
        return int(x)
    return round(BASE_W / 2 + (x - BASE_W / 2) * horizontal_scale)


def panel_roi(roi: tuple[int, int, int, int], horizontal_scale: float = 1.0) -> tuple[int, int, int, int]:
    x, y, w, h = roi
    left = panel_x(x, horizontal_scale)
    return (left, y, max(1, panel_x(x + w, horizontal_scale) - left), h)


def match_scores(crop: Frame, template: Frame) -> tuple[float, float, int, int]:
    """（颜色有多像, 形状有多像, x, y），取形状最像的那个位置；放不下返回全 0。"""
    if crop.shape[0] < template.shape[0] or crop.shape[1] < template.shape[1]:
        return (0.0, 0.0, 0, 0)
    _, cc_val, _, cc_loc = cv2.minMaxLoc(cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED))
    lx, ly = int(cc_loc[0]), int(cc_loc[1])
    patch = crop[ly : ly + template.shape[0], lx : lx + template.shape[1]]
    sq_val = float(cv2.matchTemplate(patch, template, cv2.TM_SQDIFF_NORMED)[0, 0])
    return (1.0 - sq_val, float(cc_val), lx, ly)


def anisotropic_scale(image: Frame, scale_x: float = 1.0, scale_y: float = 1.0) -> Frame:
    height, width = image.shape[:2]
    target = (max(1, round(width * scale_x)), max(1, round(height * scale_y)))
    if target == (width, height):
        return image
    interpolation = cv2.INTER_AREA if scale_x < 1.0 or scale_y < 1.0 else cv2.INTER_CUBIC
    return np.ascontiguousarray(cv2.resize(image, target, interpolation=interpolation))


def scale_bottom_anchored_roi(
    roi: tuple[int, int, int, int], vertical_scale: float, *, pad_y: int = 0
) -> tuple[int, int, int, int]:
    """贴着画面底边的界面：1280x720 里的框在纵向压扁了的画面里落在哪。"""
    scale = float(vertical_scale)
    if abs(scale - 1.0) < 1e-6:
        return roi
    scale = max(0.5, min(1.5, scale))
    x, y, w, h = roi
    top = max(0, min(BASE_H - 1, round(BASE_H + (y - BASE_H) * scale) - pad_y))
    bottom = max(top + 1, min(BASE_H, round(BASE_H + (y + h - BASE_H) * scale) + pad_y))
    return (x, top, w, bottom - top)


def normalize_zh_ocr(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def typed_words(raw: str | Iterable[str] | None, normalize: Callable[[str], str]) -> tuple[str, ...]:
    """一串词（逗号、顿号隔开，或者列表）去掉空的和重复的。"""
    words = re.split(r"[,，、;；\n]+", raw) if isinstance(raw, str) else list(raw or ())
    return tuple(dict.fromkeys(w for w in map(normalize, words) if w))


class TreeCounter:
    """砍到第几棵了。路线代码每砍一棵报一次，job.py 拿去显示。"""

    def __init__(self) -> None:
        self.on_count: Callable[[int], None] | None = None


tree_counter = TreeCounter()


def report_tree_count(count: int, unit: str = "points") -> None:
    del unit
    if tree_counter.on_count is not None:
        tree_counter.on_count(count)
