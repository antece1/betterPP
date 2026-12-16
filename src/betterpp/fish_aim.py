# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# - agent/coastal_vision.py：FishShadow / select_fish_shadows / match_fish_shadow / reacquire_nearby_fish、
#   CoastalVision 的抛竿落点识别（模板 + 椭圆环 + _refine_white_reticle + 红圈）、aim_and_cast_reticle（只留 strict 模式）
# - agent/fishing_vision.py：set_left_hold、is_idle_hud、retract_cast_and_wait、retract_if_line_still_active、
#   ensure_fishing_rod_equipped
# - agent/navigation/controller.py：relative_camera 的限幅；agent/navigation/beacon_nav.py：_is_sprinting
# - agent/game_keys.py：默认键位
# 改动：MaaFramework 的 runtime / adapter 换成 BetterPP 的 FishIO；拉线直接用 BetterPP auto_fish.AutoFish.reel；
# 识鱼灵敏度在线自适应（CoastalAdaptiveTracker 的分支系数）没搬，只留了「鼠标移动量 → 准星像素」增益的自学习。
"""两种巡逻钓鱼共用的部分：操作游戏的上下文 FishCtx、鱼影数据、抛竿落点（准星）识别、按住左键瞄准抛竿。

坐标都按 1280x720 算（FishCtx.capture 先把截图缩到 1280x720）。

瞄准抛竿（aim_and_cast_reticle）：
按住左键后镜头锁住，鼠标相对移动改成挪抛竿落点（准星）。准星三种样子：
- 虚线圈（miss）：落在水上，但下面没有鱼；
- 实线发光圈（hit）：正对着鱼，这时松手就抛过去；
- 红圈（red）：落在陆地上，这时松手不会抛竿（用来取消）。
流程：每帧找准星 → 用前后两帧的移动量自学「每像素要发多少鼠标移动量」→ 准星变实线就松手；
否则跟着鱼影（模型每帧重新找）一步步挪过去，离得远步子大、近了步子小；到了鱼中心还是虚线就围着它
6 个方向各探一下；挪了很大一步准星却不动 = 到了最远抛竿距离；都不行就把准星拖到陆地（红圈）再松手取消。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from betterpp import fish_models, vision
from betterpp import fishing_vision as fv
from betterpp.auto_fish import AutoFish, Eyes, FishView
from betterpp.config import FishConfig

# 游戏默认键位（MaaPetit game_keys.py 的默认值）
VK_W = 0x57
VK_A = 0x41
VK_S = 0x53
VK_D = 0x44
VK_TAB = 0x09
VK_Z = 0x5A
VK_F = 0x46
VK_M = 0x4D
VK_SPACE = 0x20
VK_LSHIFT = 0xA0
MOVE_KEYS = {"forward": VK_W, "left": VK_A, "backward": VK_S, "right": VK_D}

ASSETS = Path(__file__).parent / "assets" / "fishing"
BASE_W, BASE_H = fv.BASE_SIZE
PLAYER_SCREEN_CENTER = (640.0, 420.0)
MAX_CAMERA_PIXELS = 8192  # relative_camera 一次最多横向挪这么多
MAX_CAMERA_DY = 300  # 一次最多纵向挪这么多（多了游戏会丢）

# 画面中上方的提示（「没有力气」「离水面近一点」「背包已满」），1280x720 的 (x, y, 宽, 高)
CENTER_TOAST_ROI = (260, 110, 760, 250)
NO_STAMINA_TEXTS = ("力气", "体力不足", "饱食度不足")
REJECT_CAST_TEXTS = ("离水面", "无法钓鱼", "不可钓鱼", "不能钓鱼", "太远")
BAG_FULL_TEXTS = ("背包", "鱼竿损坏", "工具耐久", "鱼饵")
LINE_SNAP_TEXTS = ("断", "鱼跑了", "逃走", "脱钩")
MAX_EAT_ATTEMPTS = 2

# 右下角奔跑按钮的金色光晕（1280x720 的 x, y, 宽, 高）
SPRINT_GLOW_ROI = (1205, 655, 43, 40)

# 工具轮盘：中心和默认的鱼竿格子（1280x720）
WHEEL_CENTER_XY = (640, 360)
WHEEL_ROD_DEFAULT_XY = (642, 206)

FindText = Callable[[np.ndarray, tuple[int, int, int, int], str], "tuple[int, int] | None"]


class FishIO(Protocol):
    """巡逻钓鱼往游戏发操作、拿截图的接口（引擎那边实现）。"""

    def grab(self) -> np.ndarray | None: ...

    def press_key(self, vk: int) -> bool: ...

    def hold_key(self, vk: int, seconds: float) -> bool: ...

    def key_down(self, vk: int) -> bool: ...

    def key_up(self, vk: int) -> None: ...

    def move_relative(self, dx: int, dy: int) -> bool: ...

    def left_down(self) -> bool: ...

    def left_up(self) -> None: ...

    def click(self, x: int, y: int) -> bool: ...

    def release_all(self) -> None: ...


class Stopped(Exception):
    """用户按了停止：从任何深处直接跳回 run()，run() 的 finally 里松开所有键。"""


# ====================================================================== 操作上下文


class _ReelSink:
    """把 FishIO 包成 auto_fish 拉线要的 FishSink。"""

    def __init__(self, io: FishIO) -> None:
        self.io = io

    def press_key(self, vk: int) -> bool:
        return self.io.press_key(vk)

    def left_click(self) -> bool:
        if not self.io.left_down():
            return False
        try:
            time.sleep(0.05)
        finally:
            self.io.left_up()
        return True

    def hold_left(self, seconds: float) -> bool:
        if not self.io.left_down():
            return False
        try:
            time.sleep(seconds)
        finally:
            self.io.left_up()
        return True

    def left_down(self) -> bool:
        return self.io.left_down()

    def left_up(self) -> None:
        self.io.left_up()


class _RoiEyes(Eyes):
    """auto_fish 的眼睛，换成共用的 FishingVision，并把找红线的范围换成这个模式的水面范围。"""

    def __init__(self, fish: fv.FishingVision, red_roi: fv.Region) -> None:
        self.fish = fish
        self.red_roi = red_roi

    def red_line(self, view: FishView, region: fv.Region | None, ignore: list[fv.Segment]) -> fv.Segment | None:
        return self.fish.detect_red_line(view.base, region or self.red_roi, ignore)


@dataclass
class ReelOutcome:
    outcome: str  # caught / new_catch / timeout / focus_lost / stopped
    red_events: int


class FishCtx:
    """巡逻钓鱼的操作上下文：截图（缩到 1280x720）、按键、转镜头、停下检查、日志限频，以及和定点钓鱼共用的
    右下角工具栏判断、收竿、切鱼竿、拉线。"""

    def __init__(
        self,
        io: FishIO,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        find_text: FindText | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        fish_vision: fv.FishingVision | None = None,
    ) -> None:
        self.io = io
        self.should_stop = should_stop
        self._log = log
        self.find_text = find_text
        self._sleep = sleep
        self.clock = clock
        self.fish = fish_vision or fv.FishingVision()
        self.native: np.ndarray | None = None
        self.base: np.ndarray | None = None
        self.vscale = 1.0  # 截图被拉成 16:9 时的纵向比例（16:9 窗口 = 1.0）
        self._held: set[int] = set()
        self._left_held = False  # 左键是不是这里按下去还没松开
        self._last_log: dict[str, float] = {}

    # ------------------------------------------------------------ 基础

    @property
    def stopped(self) -> bool:
        return bool(self.should_stop())

    def check(self) -> None:
        if self.should_stop():
            raise Stopped()

    def wait(self, seconds: float) -> None:
        """等 seconds 秒（分小段等，中途按了停止马上抛 Stopped）。"""
        end = self.clock() + max(0.0, seconds)
        while True:
            self.check()
            left = end - self.clock()
            if left <= 0:
                return
            self._sleep(min(0.05, left))

    def log(self, message: str) -> None:
        self._log(message)

    def log_every(self, key: str, message: str, interval_s: float = 8.0) -> None:
        """同一类日志 interval_s 秒内只写一次。"""
        now = self.clock()
        last = self._last_log.get(key)
        if last is not None and now - last < interval_s:
            return
        self._last_log[key] = now
        self._log(message)

    def capture(self) -> np.ndarray:
        """拿一帧，缩成 1280x720 返回。游戏不在前台（拿不到图）时一直等，不算失败。

        等的时候先把按着的键和左键松开：不然 W、左键会一直按在别的程序里（左键按着 = 在别的程序里拖动、选字）。
        游戏回到前台以后，键重新按下去（走路接着走）；左键不再按回去（瞄准到一半的画面已经变了），
        left_held 变成 False，瞄准那边看到就取消这次瞄准。
        """
        paused_keys: list[int] = []
        while True:
            self.check()
            frame = self.io.grab()
            if frame is not None and getattr(frame, "ndim", 0) == 3 and frame.size > 0:
                break
            if self._held and not paused_keys:
                paused_keys = sorted(self._held)
                for vk in paused_keys:
                    self.io.key_up(vk)  # _held 不动：调用方还当它按着，回来再按下去
            if self._left_held:
                self.left_up()
                self.log("游戏切到后台了：先松开左键，这次瞄准不要了")
            self._sleep(0.2)
        for vk in paused_keys:
            if vk in self._held and not self.io.key_down(vk):
                self._held.discard(vk)
        frame = frame[:, :, :3]
        h, w = frame.shape[:2]
        self.native = frame
        self.vscale = (BASE_H * w) / float(BASE_W * h)
        self.base = fv.to_base(np.ascontiguousarray(frame))
        return self.base

    def _native_for(self, base: np.ndarray) -> tuple[np.ndarray, float, float]:
        """base 是最近一帧就给原尺寸的图和缩放比例，不然就用 base 本身。"""
        if base is self.base and self.native is not None:
            h, w = self.native.shape[:2]
            return self.native, w / float(BASE_W), h / float(BASE_H)
        return base, 1.0, 1.0

    # ------------------------------------------------------------ 输入

    def camera(self, dx: int, dy: int) -> bool:
        """转镜头（或按着左键时挪准星）。和 MaaPetit relative_camera 一样：横向超过 8192、纵向超过 300 不发。"""
        self.check()
        dx, dy = int(dx), int(dy)
        if abs(dx) > MAX_CAMERA_PIXELS or abs(dy) > MAX_CAMERA_DY:
            return False
        if dx == 0 and dy == 0:
            return True
        return self.io.move_relative(dx, dy)

    def key_down(self, vk: int) -> None:
        self.check()
        if self.io.key_down(vk):
            self._held.add(vk)

    def key_up(self, vk: int) -> None:
        self._held.discard(vk)
        self.io.key_up(vk)

    def release_keys(self) -> None:
        """松开这里按下的所有键（不管停没停）。"""
        for vk in list(self._held):
            self.key_up(vk)

    def hold_keys(self, names: Iterable[str], seconds: float) -> None:
        """同时按住几个移动键 seconds 秒，一定会松开。"""
        vks = [MOVE_KEYS[n] for n in names]
        try:
            for vk in vks:
                self.key_down(vk)
            self.wait(seconds)
        finally:
            for vk in reversed(vks):
                self.key_up(vk)

    def tap_key(self, vk: int, hold_s: float = 0.04) -> None:
        try:
            self.key_down(vk)
            self.wait(hold_s)
        finally:
            self.key_up(vk)

    def click_base(self, x: int, y: int) -> bool:
        """点 1280x720 坐标下的一点（换算成原尺寸再点）。"""
        self.check()
        if self.native is not None:
            h, w = self.native.shape[:2]
            return self.io.click(round(x * w / BASE_W), round(y * h / BASE_H))
        return self.io.click(int(x), int(y))

    def left_down(self) -> bool:
        self.check()
        ok = self.io.left_down()
        if ok:
            self._left_held = True
        return ok

    def left_up(self) -> None:
        self._left_held = False
        self.io.left_up()

    @property
    def left_held(self) -> bool:
        """左键是不是这里按着（游戏切到后台时 capture 会把它松开）。"""
        return self._left_held

    def click_left(self, seconds: float = 0.08) -> None:
        """在原地点一下左键（收竿），一定会松开。"""
        if not self.left_down():
            return
        try:
            self.wait(seconds)
        finally:
            self.left_up()

    def pitch_to_top_down(self, steps: int = 12, dy_step: int = 240, settle_s: float = 0.12) -> None:
        """把镜头一点点压到最俯视。"""
        for _ in range(steps):
            self.camera(0, dy_step)
            self.wait(0.03)
        self.wait(settle_s)

    def unwind_yaw(self, yaw_dx: int) -> None:
        """把转过的横向角度分几步转回来（每步最多 240）。"""
        rem = -int(yaw_dx)
        while rem != 0:
            step = max(-240, min(240, rem))
            self.camera(step, 0)
            rem -= step
            self.wait(0.06)

    # ------------------------------------------------------------ 找字

    def find_any(self, base: np.ndarray, roi: tuple[int, int, int, int], texts: Iterable[str]) -> str | None:
        """在 1280x720 的 roi (x, y, 宽, 高) 里找 texts 里的任意一个，找到返回那个词。没装 OCR 返回 None。

        先用空字符串问一次「这一块有没有字」（RapidOCR 的 find 是子串匹配），没字就不再逐个找，省 OCR。
        """
        if self.find_text is None:
            return None
        img, sx, sy = self._native_for(base)
        x, y, w, h = roi
        box = (round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy))
        if self.find_text(img, box, "") is None:
            return None
        for text in texts:
            if self.find_text(img, box, text) is not None:
                return text
        return None

    # ------------------------------------------------------------ 右下角工具栏

    def is_idle_hud(self, base: np.ndarray | None) -> bool:
        """回到空闲了（没在抛竿 / 收线）：Tab 标记或空闲位置的鱼竿图标在。"""
        if base is None:
            return False
        return self.fish.is_tool_visible(base) or self.fish.is_rod_equipped(base)

    def is_rod_active(self, base: np.ndarray) -> bool:
        return self.fish.is_rod_active(base)

    def is_cast_line_active(self, base: np.ndarray | None) -> bool:
        if base is None or self.is_idle_hud(base):
            return False
        return self.is_rod_active(base)

    def stamina_toast(self, base: np.ndarray, *, ocr: bool = False) -> bool:
        """「没有力气时无法使用工具」提示在。ocr=True 时认不出模板再用 OCR 找一次（和 MaaPetit 一样只在关键处用）。"""
        img, _, _ = self._native_for(base)
        if vision.find_hungry_toast(img) is not None:
            return True
        return ocr and self.find_any(base, CENTER_TOAST_ROI, NO_STAMINA_TEXTS) is not None

    def catch_bubble(self, base: np.ndarray) -> bool:
        """「钓到了！」这种没有名字牌的气泡（MaaPetit 里是 DialogueDetector）。"""
        img, _, _ = self._native_for(base)
        return vision.find_nameless_bubble(img) is not None

    def is_sprinting(self, base: np.ndarray | None) -> bool:
        return is_sprinting(base)

    def retract_cast_and_wait(self, timeout_s: float = 2.4, retries: int = 2) -> bool:
        """点一下左键收竿，等右下角回到空闲。重试前先看是不是已经空闲了（免得对空闲的鱼竿又抛一竿）。"""
        for attempt in range(max(1, int(retries))):
            if attempt > 0 and self.is_idle_hud(self.capture()):
                return True
            self.click_left(0.08)
            deadline = self.clock() + timeout_s
            while self.clock() < deadline:
                self.wait(0.15)
                frame = self.capture()
                if self.is_idle_hud(frame):
                    # 空闲的鱼竿图标比 Tab 标记早 0.2~0.3 秒回来：等 Tab 淡入
                    if not self.fish.is_tool_visible(frame):
                        settle_until = min(deadline, self.clock() + 0.45)
                        while self.clock() < settle_until:
                            self.wait(0.10)
                            if self.fish.is_tool_visible(self.capture()):
                                break
                    return True
        return False

    def retract_if_line_still_active(self, ref: np.ndarray | None, settle_s: float = 0.18) -> np.ndarray | None:
        """松手后再确认一次线是不是真的在水里，在才收竿（只凭旧图收竿可能对空闲的鱼竿又抛一竿）。"""
        if ref is None or self.is_idle_hud(ref) or not self.is_rod_active(ref):
            return ref
        if settle_s > 0:
            self.wait(settle_s)
        live = self.capture()
        if not self.is_idle_hud(live) and self.is_rod_active(live):
            self.retract_cast_and_wait()
            return self.capture()
        return live

    def ensure_rod_equipped(self, max_attempts: int = 3) -> bool:
        """手上不是鱼竿就用工具轮盘（按住 Tab）切成鱼竿。

        和 MaaPetit 的差别：BetterPP 没有轮盘里鱼竿格子的模板，只按默认位置 (642, 206) 挪过去；
        「轮盘开着」「鱼竿高亮」靠 OCR（有的话）判断，没有 OCR 就按固定时间等。
        """
        curr = self.capture()
        if self.fish.is_rod_equipped(curr):
            return True
        if self.is_rod_active(curr):
            self.left_up()
            self.wait(0.35)
            chk = self.capture()
            if self.fish.is_rod_equipped(chk):
                self.log("手上的鱼竿正在瞄准，已经松开左键回到空闲")
                return True
            if not self.fish.is_tool_visible(chk):
                self.retract_cast_and_wait()
                chk = self.capture()
                if self.fish.is_rod_equipped(chk):
                    self.log("线还在水里，已经收竿")
                    return True
            if self.is_rod_active(chk):
                self.log("手上已经是鱼竿（在瞄准 / 线在水里），不用切换")
                return True
        # TODO(MaaPetit dismiss_fishing_blocking_popup)：右下角工具栏被月卡 / 好友总结之类的弹窗挡住时先关弹窗，这里没搬
        for attempt in range(max(1, int(max_attempts))):
            self.check()
            vx = WHEEL_ROD_DEFAULT_XY[0] - WHEEL_CENTER_XY[0]
            vy = round((WHEEL_ROD_DEFAULT_XY[1] - WHEEL_CENTER_XY[1]) / self.vscale)
            try:
                self.key_down(VK_TAB)
                self.wait(0.28)
                wheel = self.capture()
                if self.find_text is not None and self.find_any(wheel, (1035, 40, 235, 110), ("工具",)) is None:
                    self.wait(0.22)
                self.camera(vx, vy)
                self.wait(0.15)
                # 没法确认鱼竿格子高亮了：再往同方向推一把（鼠标锁定时）
                self.camera(round(vx * 1.4), round(vy * 1.4))
                self.wait(0.12)
            finally:
                self.key_up(VK_TAB)
            self.wait(0.42)
            after = self.capture()
            if self.find_text is not None and self.find_any(after, (1035, 40, 235, 110), ("工具",)) is not None:
                # 轮盘是「按一下开、再按一下关」的：直接点鱼竿格子
                self.click_base(*WHEEL_ROD_DEFAULT_XY)
                self.wait(0.42)
                after = self.capture()
            if self.fish.is_rod_equipped(after):
                self.log("手上不是鱼竿：已经用工具轮盘切成鱼竿")
                return True
            if attempt + 1 < max_attempts:
                self.wait(0.22)
                if self.fish.is_rod_equipped(self.capture()):
                    self.log("手上不是鱼竿：已经用工具轮盘切成鱼竿")
                    return True
        self.log("没能自动切成鱼竿：确认工具轮盘里有鱼竿，或者手动拿出鱼竿再开始")
        return False

    # ------------------------------------------------------------ 吃东西 / 拉线

    def eat(self) -> bool:
        """按 Z 吃快捷栏里的食物，最多吃 MAX_EAT_ATTEMPTS 次。吃完提示消失了返回 True。

        MaaPetit 看的是右下角饥饿值，BetterPP 没有那个识别，这里看「没有力气」提示。
        """
        for _ in range(MAX_EAT_ATTEMPTS):
            frame = self.capture()
            if self.is_cast_line_active(frame):
                self.retract_cast_and_wait()
            self.io.press_key(VK_Z)
            self.log("没有力气了：按 Z 吃快捷栏里的食物")
            self.wait(2.0)
            if not self.stamina_toast(self.capture()):
                return True
        return False

    def reel(self, reel_timeout_s: float, red_roi: fv.Region) -> ReelOutcome:
        """咬钩后按住左键收线（红线时松一下），直接用定点钓鱼的拉线规则。"""
        config = FishConfig(reel_timeout_s=round(reel_timeout_s), hdr_safe=False)
        fisher = AutoFish(
            config,
            _ReelSink(self.io),
            self.io.grab,
            should_stop=self.should_stop,
            eyes=_RoiEyes(self.fish, red_roi),
            clock=self.clock,
            sleep=self._sleep,
        )
        res = fisher.reel()
        return ReelOutcome(res.outcome, res.red_events)

    def dismiss_bubble(self) -> None:
        """按空格关掉「钓到了！」气泡（最多 8 次）。"""
        for _ in range(8):
            frame = self.capture()
            if not self.catch_bubble(frame):
                return
            self.io.press_key(VK_SPACE)
            self.wait(0.45)

    def line_snapped(self) -> bool:
        """收线后中间弹了「鱼线断了」「鱼跑了」之类的提示（没 OCR 时认为没断）。"""
        return self.find_any(self.capture(), CENTER_TOAST_ROI, LINE_SNAP_TEXTS) is not None


def is_sprinting(frame: np.ndarray | None) -> bool:
    """右下角奔跑按钮有暖金色光晕 = 正在奔跑。和外圈背景比，挡掉晴天金色沙滩透出来的误判。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
        return False
    h, w = frame.shape[:2]
    rx, ry, rw, rh = SPRINT_GLOW_ROI
    if h < ry + rh or w < rx + rw:
        return False
    pad = 12
    ox0, oy0 = max(0, rx - pad), max(0, ry - pad)
    ox1, oy1 = min(w, rx + rw + pad), min(h, ry + rh + pad)
    ext_hsv = cv2.cvtColor(frame[oy0:oy1, ox0:ox1], cv2.COLOR_BGR2HSV)
    ix0, iy0 = rx - ox0, ry - oy0
    ix1, iy1 = ix0 + rw, iy0 + rh
    eh, es, ev = ext_hsv[:, :, 0], ext_hsv[:, :, 1], ext_hsv[:, :, 2]
    gold_all = (eh >= 15) & (eh <= 36) & (es >= 75) & (ev >= 155)
    gold_hi = (eh >= 15) & (eh <= 36) & (es >= 135) & (ev >= 200)
    inner_gold_m = gold_all[iy0:iy1, ix0:ix1]
    inner_gold = float(np.mean(inner_gold_m))
    if inner_gold < 0.08 or inner_gold >= 0.92:
        return False  # 没有金光 / 整片均匀亮金（沙滩透底）
    inner_s = es[iy0:iy1, ix0:ix1]
    inner_v = ev[iy0:iy1, ix0:ix1]
    if float(np.std(inner_v)) < 12.0 and float(np.std(inner_s)) < 18.0:
        return False
    outer_count = int(gold_all.size) - int(inner_gold_m.size)
    if outer_count <= 0:
        return False
    outer_mask = np.ones(gold_all.shape, dtype=bool)
    outer_mask[iy0:iy1, ix0:ix1] = False
    outer_gold_m = gold_all & outer_mask
    outer_gold = float(np.count_nonzero(outer_gold_m)) / float(outer_count)
    inner_hi = float(np.mean(gold_hi[iy0:iy1, ix0:ix1]))
    outer_hi = float(np.count_nonzero(gold_hi & outer_mask)) / float(outer_count)
    hi_boost = inner_hi >= 0.08 and (inner_hi - outer_hi) >= 0.08
    if outer_gold >= 0.20:
        if hi_boost:
            return True
        if (inner_gold - outer_gold) < 0.08:
            return False
        in_s_med = float(np.median(inner_s[inner_gold_m]))
        out_s_med = float(np.median(es[outer_gold_m]))
        in_v_med = float(np.median(inner_v[inner_gold_m]))
        out_v_med = float(np.median(ev[outer_gold_m]))
        return (in_s_med - out_s_med) >= 18.0 or (in_v_med - out_v_med) >= 16.0
    return (inner_gold - outer_gold) >= 0.08 or hi_boost


# ====================================================================== 鱼影


FISH_TARGET_QUALITIES = ("all", "gold_priority", "gold_only")
RECAST_SEARCH_RADIUS_PX = 260.0
CAST_TARGET_SNAP_RADIUS = 150.0
CAST_TARGET_HIT_RADIUS = 95.0


@dataclass(frozen=True)
class FishShadow:
    cx: float
    cy: float
    area_px: int
    peak_contrast: float  # 模型的置信度 x 100
    box: tuple[int, int, int, int]
    dist_to_player: float
    is_gold: bool = False
    source: str = "ai_fish"  # ai_fish / ai_gold


def normalize_fish_target_quality(raw: object) -> str:
    val = str(raw or "all").strip().lower()
    return val if val in FISH_TARGET_QUALITIES else "all"


def select_fish_shadows(fishes: list[FishShadow], target_quality: str = "all") -> list[FishShadow]:
    """按钓鱼策略排鱼影：all 原样；gold_priority 金边排前面；gold_only 只留金边。"""
    policy = normalize_fish_target_quality(target_quality)
    if not fishes or policy == "all":
        return list(fishes)
    if policy == "gold_only":
        return [f for f in fishes if f.is_gold]
    return [f for f in fishes if f.is_gold] + [f for f in fishes if not f.is_gold]


def match_fish_shadow(
    fishes: Iterable[FishShadow], xy: tuple[float, float], *, max_distance: float, is_gold: bool | None = None
) -> FishShadow | None:
    """在 max_distance 以内找离 xy 最近的鱼影（is_gold 给了就只要同一种）。"""
    best = None
    best_distance = max_distance
    for fish in fishes:
        if is_gold is not None and fish.is_gold != is_gold:
            continue
        distance = math.hypot(fish.cx - xy[0], fish.cy - xy[1])
        if distance <= max_distance and (best is None or distance < best_distance):
            best, best_distance = fish, distance
    return best


def reacquire_nearby_fish(
    ctx: FishCtx,
    target: FishShadow,
    detect_candidates: Callable[[np.ndarray], Iterable[FishShadow]],
    *,
    first_frame: np.ndarray | None = None,
    search_radius_px: float = 145.0,
) -> tuple[FishShadow, np.ndarray] | None:
    """原地再看几帧，找刚才那条鱼（收竿 / 吃完东西以后补抛用）。"""
    for attempt in range(3):
        if attempt:
            ctx.wait(0.15)
        frame = first_frame if attempt == 0 and first_frame is not None else ctx.capture()
        nearest = match_fish_shadow(
            detect_candidates(frame), (target.cx, target.cy), max_distance=search_radius_px, is_gold=target.is_gold
        )
        if nearest is not None:
            return nearest, frame
    return None


def fish_from_detections(dets: Iterable[fish_models.FishDetection]) -> list[FishShadow]:
    return [
        FishShadow(
            cx=d.cx,
            cy=d.cy,
            area_px=d.area_px,
            peak_contrast=round(d.confidence * 100.0, 1),
            box=d.box,
            dist_to_player=d.dist_to_player,
            is_gold=d.is_gold,
            source="ai_gold" if d.is_gold else "ai_fish",
        )
        for d in dets
    ]


# ====================================================================== 准星（抛竿落点）识别

_BOBBER_SCALES = (0.80, 0.88, 0.96, 1.0, 1.08, 1.16)
_BOBBER_MATCH_THRESHOLD = 0.56
_ELLIPSE_THETAS = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False, dtype=np.float32)
_ELLIPSE_COS = np.cos(_ELLIPSE_THETAS)
_ELLIPSE_SIN = np.sin(_ELLIPSE_THETAS)
_RED_THETAS = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False, dtype=np.float32)
_RED_COS = np.cos(_RED_THETAS)
_RED_SIN = np.sin(_RED_THETAS)

# 到了鱼影中心还是虚线圈：围着它这 6 个方向各探一下（1280x720 像素）
MICRO_SWEEP_OFFSETS: tuple[tuple[int, int], ...] = ((42, 0), (28, -32), (-28, -32), (-42, 0), (-28, 32), (28, 32))


@dataclass(frozen=True)
class CastReticle:
    state: str  # "hit" | "miss" | "red"
    cx: int
    cy: int
    score: float
    coverage: float
    transitions: int
    inner_bright: int


def cast_hud_mask(h: int, w: int) -> np.ndarray:
    """挡住不透明的界面按钮（顶栏、左下 Q/C/Enter、右下工具栏），不挡旁边的水。"""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:90, :] = 255
    hud[633:, :192] = 255
    hud[515:, 1150:] = 255
    return hud


def whiteness_highpass(bgr: np.ndarray, *, hsv: np.ndarray | None = None) -> np.ndarray:
    """提取白色细轮廓（准星的白圈），不受浪花、深浅水渐变影响。"""
    hsv_arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    v = hsv_arr[:, :, 2].astype(np.float32)
    s = hsv_arr[:, :, 1].astype(np.float32)
    wmap = np.clip(v - 0.45 * s, 0.0, 255.0)
    h, w = wmap.shape[:2]
    small = cv2.resize(wmap, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=2.5, sigmaY=2.5)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(wmap - bg, 0.0, 255.0).astype(np.uint8)


def split_reticle_move(dx: int, dy: int, *, max_dy_chunk: int = 260) -> list[tuple[int, int]]:
    """纵向超过 ±260 的挪动拆成两步（relative_camera 纵向最多 ±300）。"""
    if dx == 0 and dy == 0:
        return []
    if abs(dy) <= max_dy_chunk:
        return [(dx, dy)]
    dx1 = round(dx * 0.5)
    dy1 = round(dy * 0.5)
    return [(dx1, dy1), (dx - dx1, dy - dy1)]


class ReticleVision:
    """抛竿落点识别：白色浮标模板（高通滤波后匹配）+ 椭圆环连续度分实线 / 虚线 + 准星分类模型细判 + 红圈。"""

    def __init__(self, image_root: Path = ASSETS, classifier: fish_models.ReticleClassifier | None = None) -> None:
        self._image_root = image_root
        self._classifier = classifier
        self._templates: list[tuple[str, float, np.ndarray]] = []
        self._templates_half: list[tuple[str, float, np.ndarray]] = []
        self._last_scale: float | None = None
        self._vscale = 1.0
        self._load_templates(1.0)

    @property
    def classifier(self) -> fish_models.ReticleClassifier:
        if self._classifier is None:
            self._classifier = fish_models.get_reticle_classifier()
        return self._classifier

    def _load_gray(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.ndim != 2:
            return None
        return np.ascontiguousarray(raw)

    def _load_templates(self, vertical_scale: float) -> None:
        self._vscale = vertical_scale
        self._last_scale = None
        self._templates.clear()
        self._templates_half.clear()
        for name, filename in (("miss", "cast_bobber_miss.png"), ("hit", "cast_bobber_hit.png")):
            base = self._load_gray(filename)
            if base is None:
                continue
            th, tw = base.shape[:2]
            for scale in _BOBBER_SCALES:
                sw = max(8, round(tw * scale))
                sh = max(8, round(th * scale * vertical_scale))
                if (sw, sh) == (tw, th):
                    scaled = base
                else:
                    interp = cv2.INTER_AREA if sw <= tw and sh <= th else cv2.INTER_CUBIC
                    scaled = cv2.resize(base, (sw, sh), interpolation=interp)
                scaled_c = np.ascontiguousarray(scaled)
                self._templates.append((name, scale, scaled_c))
                half = cv2.resize(
                    scaled_c, (max(5, round(sw * 0.5)), max(5, round(sh * 0.5))), interpolation=cv2.INTER_AREA
                )
                self._templates_half.append((name, scale, np.ascontiguousarray(half)))

    @property
    def ready(self) -> bool:
        return bool(self._templates)

    def _match_in_crop(
        self,
        hp_crop: np.ndarray,
        ox: int,
        oy: int,
        best: tuple[float, float, int, int] | None = None,
        *,
        fast_scale: float | None = None,
    ) -> tuple[float, float, int, int] | None:
        ch, cw = hp_crop.shape[:2]
        templates = self._templates
        if fast_scale is not None:
            # 先试上次匹配到的尺度附近，够清楚就直接用
            near = [t for t in templates if abs(t[1] - fast_scale) <= 0.14]
            rest = [t for t in templates if abs(t[1] - fast_scale) > 0.14]
            for _, scale, tpl in near:
                th, tw = tpl.shape[:2]
                if ch < th or cw < tw:
                    continue
                _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED))
                if best is None or float(mv) > best[0]:
                    best = (float(mv), scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
            if best is not None and best[0] >= max(_BOBBER_MATCH_THRESHOLD + 0.12, 0.72):
                return best
            templates = rest
        for _, scale, tpl in templates:
            th, tw = tpl.shape[:2]
            if ch < th or cw < tw:
                continue
            _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED))
            if best is None or float(mv) > best[0]:
                best = (float(mv), scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
        return best

    def _classify_ring(
        self, hsv_roi: np.ndarray, ox: int, oy: int, score: float, scale: float, cx: int, cy: int
    ) -> CastReticle | None:
        """沿浮标下方的椭圆看一圈：亮的部分连成一整圈 = 实线（hit），断断续续 = 虚线（miss）。"""
        rh, rw = hsv_roi.shape[:2]
        lx = cx - ox
        ly = cy - oy
        vertical_scale = self._vscale
        y_offset = round(8.0 * scale * vertical_scale)
        ry_center_l = ly + y_offset
        v = hsv_roi[:, :, 2].astype(np.float32)
        s = hsv_roi[:, :, 1].astype(np.float32)
        ring_map = np.clip(v - 0.35 * s, 0.0, 255.0)
        best_ring: dict[str, float] | None = None
        rx_lo = max(36, round(48.0 * scale))
        rx_hi = min(92, round(72.0 * scale))
        dr_vec = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)[:, None]
        cos_row = _ELLIPSE_COS[None, :]
        sin_row = _ELLIPSE_SIN[None, :]
        for rx in range(rx_lo, rx_hi, 2):
            x2 = np.clip(np.round(lx + (rx + dr_vec) * cos_row).astype(np.intp), 0, rw - 1)
            xi = np.clip(np.round(lx + rx * 0.72 * _ELLIPSE_COS).astype(np.intp), 0, rw - 1)
            for base_aspect in (0.48, 0.56, 0.64, 0.72, 0.80):
                aspect = base_aspect * vertical_scale
                ry = rx * aspect
                y2 = np.clip(np.round(ry_center_l + (ry + dr_vec * aspect) * sin_row).astype(np.intp), 0, rh - 1)
                vals = ring_map[y2, x2].max(axis=0)
                yi = np.clip(np.round(ry_center_l + ry * 0.72 * _ELLIPSE_SIN).astype(np.intp), 0, rh - 1)
                contrast = vals - ring_map[yi, xi]
                mean_c = float(np.mean(contrast))
                if best_ring is None or mean_c > best_ring["mean_c"]:
                    # vals 门槛不能低于 145：虚线圈的线段之间有一层淡淡的光晕（110~138），低了会把虚线当成整圈
                    on = (contrast >= 32.0) & (vals >= 145.0)
                    best_ring = {
                        "mean_c": mean_c,
                        "cov72": float(np.mean(on)),
                        "tr": float(np.sum(on != np.roll(on, 1))),
                        "p50": float(np.percentile(contrast, 50)),
                    }
        if best_ring is not None and best_ring["cov72"] >= 0.30 and best_ring["mean_c"] >= 22.0:
            p_v = v[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            p_s = s[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            ib = int(np.sum((p_v >= 200.0) & (p_s <= 130.0)))
            tr = int(best_ring["tr"])
            cov = float(best_ring["cov72"])
            p50 = float(best_ring["p50"])
            is_hit = (
                (cov >= 0.58 and tr <= 10)
                or (cov >= 0.50 and tr <= 6)
                or (tr <= 10 and ib >= 170 * vertical_scale and p50 >= 65.0)
            )
            self._last_scale = scale
            return CastReticle("hit" if is_hit else "miss", cx, cy + y_offset, score, cov, tr, ib)
        return None

    def _refine_white_reticle(
        self, bgr: np.ndarray, hit_ret: CastReticle | None, score: float, scale: float, cx: int, cy: int
    ) -> CastReticle | None:
        """用准星分类模型再判一次白圈：模型很确定是 solid / miss / red 就以模型为准。"""
        clf = self.classifier
        if not clf.ready:
            return hit_ret
        vertical_scale = self._vscale
        y_offset = round(8.0 * scale * vertical_scale)
        rcx = hit_ret.cx if hit_ret is not None else cx
        rcy = hit_ret.cy if hit_ret is not None else (cy + y_offset)
        if hit_ret is None and score < 0.72:
            return None
        cls = clf.classify(bgr, rcx, rcy, vertical_scale=vertical_scale)
        if cls is None:
            return hit_ret
        if cls.label == "none" and cls.confidence >= 0.80:
            return None
        if hit_ret is not None:
            if cls.label == "solid" and cls.confidence >= 0.72:
                return CastReticle(
                    "hit",
                    hit_ret.cx,
                    hit_ret.cy,
                    hit_ret.score,
                    hit_ret.coverage,
                    hit_ret.transitions,
                    hit_ret.inner_bright,
                )
            if cls.label == "miss" and cls.confidence >= 0.50:
                return CastReticle(
                    "miss",
                    hit_ret.cx,
                    hit_ret.cy,
                    hit_ret.score,
                    hit_ret.coverage,
                    hit_ret.transitions,
                    hit_ret.inner_bright,
                )
            if cls.label == "red" and cls.confidence >= 0.78:
                return CastReticle(
                    "red",
                    hit_ret.cx,
                    hit_ret.cy,
                    cls.confidence,
                    hit_ret.coverage,
                    hit_ret.transitions,
                    hit_ret.inner_bright,
                )
            return hit_ret
        # 很亮的浅水 / 雪地上环的对比度不够，但浮标模板匹配得很好：模型很确定时也认
        if cls.label == "solid" and cls.confidence >= 0.85:
            self._last_scale = scale
            return CastReticle("hit", rcx, rcy, score, cls.confidence, 0, 0)
        if cls.label == "miss" and cls.confidence >= 0.85:
            self._last_scale = scale
            return CastReticle("miss", rcx, rcy, score, cls.confidence, 30, 0)
        return None

    def detect(
        self, bgr: np.ndarray, *, hint_xy: tuple[int, int] | None = None, vertical_scale: float = 1.0
    ) -> CastReticle | None:
        """找准星并分类。hint_xy 给了先在它附近 360x280 里找（快很多）。"""
        if abs(vertical_scale - self._vscale) > 1e-6:
            self._load_templates(vertical_scale)
        h, w = bgr.shape[:2]
        hud = cast_hud_mask(h, w)
        if self._templates and hint_xy is not None:
            hx, hy = int(hint_xy[0]), int(hint_xy[1])
            x0, y0 = max(0, hx - 180), max(0, hy - 140)
            x1, y1 = min(w, hx + 180), min(h, hy + 140)
            if (x1 - x0) >= 80 and (y1 - y0) >= 80:
                sub_bgr = bgr[y0:y1, x0:x1]
                sub_hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
                sub_hp = whiteness_highpass(sub_bgr, hsv=sub_hsv)
                sub_hp[hud[y0:y1, x0:x1] > 0] = 0
                local_best = self._match_in_crop(sub_hp, x0, y0, fast_scale=self._last_scale)
                if local_best is not None and local_best[0] >= _BOBBER_MATCH_THRESHOLD:
                    score, scale, cx, cy = local_best
                    if (cx - x0) >= 95 and (x1 - cx) >= 95 and (cy - y0) >= 95 and (y1 - cy) >= 95:
                        hit_ret = self._classify_ring(sub_hsv, x0, y0, score, scale, cx, cy)
                    else:
                        rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                        rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                        ring_hsv = cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
                        hit_ret = self._classify_ring(ring_hsv, rx0, ry0, score, scale, cx, cy)
                    hit_ret = self._refine_white_reticle(bgr, hit_ret, score, scale, cx, cy)
                    if hit_ret is not None:
                        return hit_ret

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # 1. 整张图：先半分辨率粗找浮标，再在最像的 4 处全分辨率细找 + 椭圆环判断
        if self._templates:
            hp = whiteness_highpass(bgr, hsv=hsv)
            hp[hud > 0] = 0
            best: tuple[float, float, int, int] | None = None
            if self._templates_half and h >= 120 and w >= 120:
                hp_half = cv2.resize(hp, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                hh_img, hw_img = hp_half.shape[:2]
                peaks: list[tuple[float, int, int]] = []
                coarse_floor = _BOBBER_MATCH_THRESHOLD - 0.16
                for idx_t, (_, _, tpl_h) in enumerate(self._templates_half):
                    if len(self._templates_half) >= 12 and (idx_t % 2 == 1):
                        continue
                    th, tw = tpl_h.shape[:2]
                    if hh_img < th or hw_img < tw:
                        continue
                    _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(hp_half, tpl_h, cv2.TM_CCOEFF_NORMED))
                    if float(mv) >= coarse_floor:
                        peaks.append((float(mv), (int(ml[0]) + tw // 2) * 2, (int(ml[1]) + th // 2) * 2))
                peaks.sort(key=lambda item: item[0], reverse=True)
                chosen: list[tuple[int, int]] = []
                for _, px, py in peaks:
                    if all(abs(px - ox) > 28 or abs(py - oy) > 28 for ox, oy in chosen):
                        chosen.append((px, py))
                        if len(chosen) >= 4:
                            break
                for px, py in chosen:
                    x0, y0 = max(0, px - 52), max(0, py - 52)
                    x1, y1 = min(w, px + 52), min(h, py + 52)
                    best = self._match_in_crop(hp[y0:y1, x0:x1], x0, y0, best)
            else:
                best = self._match_in_crop(hp, 0, 0)
            if best is not None and best[0] >= _BOBBER_MATCH_THRESHOLD:
                score, scale, cx, cy = best
                rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                hit_ret = self._classify_ring(hsv[ry0:ry1, rx0:rx1], rx0, ry0, score, scale, cx, cy)
                hit_ret = self._refine_white_reticle(bgr, hit_ret, score, scale, cx, cy)
                if hit_ret is not None:
                    return hit_ret

        # 2. 落在陆地上的空心红圈（实心的红灯笼、红色道具不算）
        clf = self.classifier
        has_ai = clf.ready
        vs = self._vscale
        min_red_px = (90 if has_ai else 120) * vs
        min_red_fill = 0.032 if has_ai else 0.042
        max_red_aspect = 1.68 if has_ai else 1.55

        def scan_red_mask(red_mask: np.ndarray, *, require_ai: bool = False) -> tuple[CastReticle | None, bool]:
            if int(cv2.countNonZero(red_mask)) < min_red_px:
                return (None, False)
            dil_r = cv2.dilate(red_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            num_r, _, stats_r, _ = cv2.connectedComponentsWithStats(dil_r)
            had_oversized = False
            for lbl in range(1, num_r):
                x, y, bw, bh, _ = (int(v) for v in stats_r[lbl])
                if bw > 130 or bh / vs > 115:
                    had_oversized = True
                    continue
                if not (42 <= bw <= 130 and 32 <= bh / vs <= 115):
                    continue
                aspect = bw * vs / max(1, bh)
                if not (0.85 <= aspect <= max_red_aspect):
                    continue
                px = int(cv2.countNonZero(red_mask[y : y + bh, x : x + bw]))
                if px > 2200 * vs:
                    had_oversized = True
                    continue
                fill_ratio = px / float(bw * bh)
                if not (min_red_px <= px <= 2200 * vs and min_red_fill <= fill_ratio <= 0.34):
                    continue
                rcx = x + bw / 2.0
                rcy = y + bh / 2.0
                rx_e = bw * 0.40
                ry_e = bh * 0.40
                ring_hits = 0
                mid_hits = 0
                for c_th, s_th in zip(_RED_COS, _RED_SIN, strict=True):
                    px1 = round(rcx + rx_e * float(c_th))
                    py1 = round(rcy + ry_e * float(s_th))
                    if (
                        0 <= px1 < w
                        and 0 <= py1 < h
                        and np.any(red_mask[max(0, py1 - 2) : py1 + 3, max(0, px1 - 2) : px1 + 3] > 0)
                    ):
                        ring_hits += 1
                    px2 = round(rcx + rx_e * 0.52 * float(c_th))
                    py2 = round(rcy + ry_e * 0.52 * float(s_th))
                    if 0 <= px2 < w and 0 <= py2 < h and red_mask[py2, px2] > 0:
                        mid_hits += 1
                cx_i, cy_i = round(rcx), round(rcy)
                cy_pad = max(6, round(10 * vs))
                center_px = int(
                    cv2.countNonZero(
                        red_mask[
                            max(0, cy_i - cy_pad) : min(h, cy_i + cy_pad + 1), max(0, cx_i - 12) : min(w, cx_i + 13)
                        ]
                    )
                )
                if has_ai and ring_hits >= 11 and mid_hits <= 9 and center_px >= 6 * vs:
                    cls = clf.classify(bgr, cx_i, cy_i, vertical_scale=vs)
                    if cls is not None:
                        if cls.label == "red" and cls.confidence >= 0.70:
                            return (
                                CastReticle("red", cx_i, cy_i, cls.confidence, ring_hits / 36.0, mid_hits, px),
                                had_oversized,
                            )
                        continue
                if (not require_ai) and ring_hits >= 16 and mid_hits <= 6 and center_px >= 12 * vs:
                    return (CastReticle("red", cx_i, cy_i, fill_ratio, ring_hits / 36.0, mid_hits, px), had_oversized)
            return (None, had_oversized)

        red = (((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172)) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 150)).astype(
            np.uint8
        ) * 255
        red[hud > 0] = 0
        red_hit, had_oversized = scan_red_mask(red, require_ai=False)
        if red_hit is not None:
            return red_hit
        # 夕阳下橙红沙滩和细红圈连成一大块：用顶帽变换单独取出细红线，要模型确认
        if had_oversized and has_ai:
            b_ch = bgr[:, :, 0].astype(np.int16)
            g_ch = bgr[:, :, 1].astype(np.int16)
            r_ch = bgr[:, :, 2].astype(np.int16)
            red_prom = np.clip(r_ch - np.maximum(g_ch, b_ch), 0, 255).astype(np.uint8)
            red_th = cv2.morphologyEx(
                red_prom, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            )
            red_local = (
                (red_th >= 22)
                & ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
                & (hsv[:, :, 1] >= 100)
                & (hsv[:, :, 2] >= 130)
            ).astype(np.uint8) * 255
            red_local[hud > 0] = 0
            red_hit_local, _ = scan_red_mask(red_local, require_ai=True)
            if red_hit_local is not None:
                return red_hit_local
        return None


# ====================================================================== 瞄准抛竿


FishDetectFn = Callable[[np.ndarray, "tuple[float, float] | None"], list[FishShadow]]


@dataclass
class AimGain:
    """学到的「鼠标移动量 / 准星像素」比例，整次巡逻里一直沿用（MaaPetit 存在 CoastalAdaptiveTracker 里）。"""

    x: float | None = None
    y: float | None = None


@dataclass(frozen=True)
class AimResult:
    status: str  # "hit_cast" | "cancelled" | "stamina"
    frame: np.ndarray | None
    drop_xy: tuple[int, int] | None = None
    cancel_reason: str | None = (
        None  # on_target_miss / out_of_range / no_reticle / target_lost / timeout / input_busy / left_lost / 别的中止原因
    )
    target_source: str | None = None
    rejected_sources: tuple[str, ...] = ()
    target_is_gold: bool = False


def update_gain(gain: float, sent: int, moved: float) -> float | None:
    """准星这一步实际挪了 moved 像素（发了 sent 的鼠标移动量）→ 更新后的增益；这一步不能用来算返回 None。

    发的量 ≥ 40、挪了 ≥ 6 像素才算；算出来的比例要在 0.35~12 之间（不然是识别跳了），再和旧值 55/45 混合。
    """
    if abs(sent) < 40 or abs(moved) < 6:
        return None
    obs = float(sent) / float(moved)
    if not 0.35 <= obs <= 12.0:
        return None
    return 0.55 * gain + 0.45 * obs


def servo_step(
    ex: float, ey: float, dist: float, state: str, gain_x: float, gain_y: float, calibrated: bool
) -> tuple[int, int]:
    """准星往鱼挪一步的鼠标移动量：离得远（>150）大步，75~150 中步，近了小步；增益还没学到时步子再小一点。"""
    if dist > 150.0:
        scale_boost = 0.92 if state == "red" else 0.85
        max_dx = 460 if state == "red" else 320
        max_dy = 250 if state == "red" else 210
    elif dist > 75.0:
        scale_boost, max_dx, max_dy = 0.68, 260, 180
    else:
        scale_boost, max_dx, max_dy = 0.55, 160, 125
    if not calibrated:
        scale_boost = min(scale_boost, 0.78)
        max_dx = min(max_dx, 360)
    dx = int(max(-max_dx, min(max_dx, round(ex * gain_x * scale_boost))))
    dy = int(max(-max_dy, min(max_dy, round(ey * gain_y * scale_boost))))
    if dx == 0 and abs(ex) >= 5.0:
        dx = 24 if ex > 0 else -24
    if dy == 0 and abs(ey) >= 5.0:
        dy = 24 if ey > 0 else -24
    return dx, dy


def cancel_land_target(ocean_side: str | None, attempt: int) -> tuple[int, int]:
    """取消抛竿时把准星拖到哪（1280x720）：海在左就拖到右下的陆地，海在右就拖到左下；前 4 次 y=570，之后 y=630。"""
    land_dir = 1 if ocean_side == "left" else -1
    return (640 + land_dir * 240, 570 if attempt < 4 else 630)


def _fish_tracking_radius(dt: float) -> float:
    return max(75.0, min(145.0, 55.0 + 180.0 * max(0.0, dt)))


def aim_and_cast_reticle(
    ctx: FishCtx,
    reticle: ReticleVision,
    *,
    initial_target: FishShadow,
    fish_detector: FishDetectFn,
    exclude_in_detector: bool = False,
    ocean_side: str | None = None,
    timeout_s: float = 4.5,
    target_quality: str = "all",
    cancel_direction: str | None = None,
    gain_store: AimGain | None = None,
    abort_check: Callable[[np.ndarray, CastReticle | None], str | None] | None = None,
) -> AimResult:
    """按住左键，把准星一步步挪到 initial_target 这条鱼上，变成实线圈就松手抛竿（MaaPetit 的 strict 模式）。

    fish_detector(画面, 排除点) 返回当前画面上的鱼影（锁住的瞄准镜头下每帧重新找，跟着鱼走）。
    exclude_in_detector=True（海边）：把准星位置当排除点交给 fish_detector（模型那边挖掉准星光圈的椭圆）；
    False（星空街市）：fish_detector 拿到 None，这里再去掉准星附近 72x50 以内的框。
    cancel_direction="down"：取消时一直往下拖（星空街市，脚下就是陆地）；否则拖到 ocean_side 对面的陆地。
    abort_check(画面, 准星) 返回非空字符串就马上中止（取消原因就是这个字符串）。
    """
    strict = True
    track_coastal_target = ocean_side in ("left", "right")
    quality_policy = normalize_fish_target_quality(target_quality)
    ctx.release_keys()

    target_x: float | None = initial_target.cx
    target_y: float | None = initial_target.cy
    target_area = int(initial_target.area_px)
    target_is_gold = bool(initial_target.is_gold)
    target_source: str | None = initial_target.source
    cancel_reason: str | None = None
    rejected_sources: list[str] = []
    fish_vx = fish_vy = 0.0
    vel_samples = 0
    last_fish_at = ctx.clock()
    # 实测大约 3.5~4.5 鼠标移动量对应 1 个准星像素；第一竿从保守的 3.2 开始，看实际挪动自学，后面几竿沿用
    gain_x = gain_y = 3.2
    gain_calibrated = False
    if gain_store is not None:
        if gain_store.x is not None and 0.5 <= gain_store.x <= 10.0:
            gain_x = float(gain_store.x)
            gain_calibrated = True
        if gain_store.y is not None and 0.5 <= gain_store.y <= 10.0:
            gain_y = float(gain_store.y)
            gain_calibrated = True
    prev_ret: CastReticle | None = None
    prev_move: tuple[int, int] | None = None
    drop_xy: tuple[int, int] | None = None
    best_ring = (0.0, 99, 0)
    clamped_streak = 0
    missing_ret_streak = 0
    on_target_miss_steps = 0
    micro_probe_active = False
    probe_anchor: tuple[float, float] | None = None
    probe_scale = 1.0
    probe_stuck_steps = 0
    center_nudges_done = 0
    hit_cast = False
    abort_triggered = False
    last_ret: CastReticle | None = None
    # 按住左键后瞄准镜头会挪 / 拉近：initial_target 还是按之前的画面算的，要在锁住的镜头下重新对上
    first_live_snap = True
    live_fish_synced = False
    target_misses = 0
    last_frame = ctx.capture()
    vertical_scale = ctx.vscale
    gain_y /= vertical_scale

    def detect(img: np.ndarray, hint: tuple[int, int] | None = None) -> CastReticle | None:
        return reticle.detect(img, hint_xy=hint, vertical_scale=vertical_scale)

    def store_gain() -> None:
        if gain_store is not None:
            gain_store.x = round(max(0.5, min(10.0, gain_x)), 4)
            gain_store.y = round(max(0.5, min(10.0, gain_y * vertical_scale)), 4)

    if not ctx.left_down():
        # 按着 Ctrl / Alt / Win / Tab，或者鼠标不在游戏上：左键按不下去。这时候别瞄准，
        # 不然后面取消瞄准往陆地拖的那几下没按着左键，转的是真的镜头
        ctx.log_every("aim-no-lmb", "按不下左键（按着 Ctrl/Alt/Win/Tab，或者鼠标不在游戏上），这次不瞄准")
        ctx.wait(0.3)
        return AimResult(
            "cancelled",
            last_frame,
            None,
            cancel_reason="input_busy",
            target_source=target_source,
            target_is_gold=target_is_gold,
        )
    try:
        ctx.wait(0.25)
        aim_deadline = ctx.clock() + timeout_s
        while ctx.clock() < aim_deadline:
            frame = ctx.capture()
            if not ctx.left_held:
                cancel_reason = "left_lost"  # 游戏切到后台，左键已经松开了
                break
            now_t = ctx.clock()
            last_frame = frame
            hint_xy: tuple[int, int] | None = None
            if prev_ret is not None and prev_ret.state in ("hit", "miss"):
                if prev_move is not None:
                    hint_xy = (
                        round(prev_ret.cx + prev_move[0] / max(gain_x, 1.0)),
                        round(prev_ret.cy + prev_move[1] / max(gain_y, 1.0)),
                    )
                else:
                    hint_xy = (prev_ret.cx, prev_ret.cy)
            ret = detect(frame, hint_xy)
            last_ret = ret
            if abort_check is not None:
                abort_reason = abort_check(frame, ret)
                if abort_reason:
                    cancel_reason = str(abort_reason)
                    abort_triggered = True
                    break
            if ret is None:
                missing_ret_streak += 1
                # 准星没出来时才用 OCR 看是不是没力气了（OCR 慢，瞄准时不每帧做）
                if missing_ret_streak == 2 and ctx.stamina_toast(frame, ocr=True):
                    return AimResult("stamina", frame, None)
                if missing_ret_streak >= 6:
                    cancel_reason = "no_reticle"
                    ctx.log_every("aim-no-reticle", "按住左键后没认出抛竿落点，取消这次瞄准")
                    break
                ctx.wait(0.07)
                continue
            missing_ret_streak = 0

            if ret.state in ("hit", "miss"):
                drop_xy = (ret.cx, ret.cy)
                if ret.coverage > best_ring[0] or (
                    abs(ret.coverage - best_ring[0]) < 0.02 and ret.transitions < best_ring[1]
                ):
                    best_ring = (ret.coverage, ret.transitions, ret.inner_bright)

            # 先自学增益（就算这一步就命中了也要记下来给后面的竿用）
            if prev_ret is not None and prev_move is not None:
                new_gx = update_gain(gain_x, prev_move[0], ret.cx - prev_ret.cx)
                new_gy = update_gain(gain_y, prev_move[1], ret.cy - prev_ret.cy)
                if new_gx is not None:
                    gain_x = new_gx
                if new_gy is not None:
                    gain_y = new_gy
                if new_gx is not None or new_gy is not None:
                    gain_calibrated = True
                    store_gain()

            # 实线圈马上松手（离锁定的鱼太远的不算：可能是别的鱼）
            hit_allowed = True
            if (
                strict
                and (track_coastal_target or quality_policy == "gold_only")
                and target_x is not None
                and target_y is not None
                and math.hypot(ret.cx - target_x, ret.cy - target_y) > CAST_TARGET_HIT_RADIUS
            ):
                hit_allowed = False
            if ret.state == "hit" and hit_allowed:
                # 镜头锁住以后真的看到过这条鱼、增益也学到了：命中点偏离鱼中心 14~90 像素时往中心收一次，
                # 收完不是实线就马上退回原来的实线点
                if (
                    center_nudges_done == 0
                    and live_fish_synced
                    and gain_calibrated
                    and target_source in ("ai_fish", "ai_gold")
                    and target_x is not None
                    and target_y is not None
                    and (now_t - last_fish_at) <= 0.45
                ):
                    edge_dx = target_x - ret.cx
                    edge_dy = target_y - ret.cy
                    edge_dist = math.hypot(edge_dx, edge_dy)
                    lower_left = (
                        track_coastal_target
                        and target_x < PLAYER_SCREEN_CENTER[0]
                        and target_y > PLAYER_SCREEN_CENTER[1]
                    )
                    nudge_limit = 90.0 if lower_left else 78.0
                    if 14.0 < edge_dist <= nudge_limit:
                        center_nudges_done += 1
                        step_frac = min(45.0, edge_dist * 0.80) / edge_dist
                        cdx = int(max(-240, min(240, round(edge_dx * step_frac * gain_x))))
                        cdy = int(max(-180, min(180, round(edge_dy * step_frac * gain_y))))
                        if abs(cdx) >= 10 or abs(cdy) >= 10:
                            prev_ret = ret
                            prev_move = (cdx, cdy)
                            ctx.camera(cdx, cdy)
                            ctx.wait(0.065)
                            post = ctx.capture()
                            last_frame = post
                            if not ctx.left_held:
                                cancel_reason = "left_lost"  # 游戏切到后台，左键松开了：别再转镜头
                                break
                            post_hint = (round(ret.cx + cdx / max(gain_x, 1.0)), round(ret.cy + cdy / max(gain_y, 1.0)))
                            post_ret = detect(post, post_hint)
                            if (
                                post_ret is not None
                                and post_ret.state == "hit"
                                and (
                                    not track_coastal_target
                                    or math.hypot(post_ret.cx - target_x, post_ret.cy - target_y) <= edge_dist
                                )
                            ):
                                drop_xy = (post_ret.cx, post_ret.cy)
                                hit_cast = True
                                ctx.log(f"落点往鱼中心收了一下（原来偏 {edge_dist:.0f} 像素），实线圈锁住，松手抛竿")
                                break
                            ctx.camera(-cdx, -cdy)
                            ctx.wait(0.065)
                            back = ctx.capture()
                            last_frame = back
                            if not ctx.left_held:
                                cancel_reason = "left_lost"
                                break
                            back_ret = detect(back, (ret.cx, ret.cy))
                            if (
                                back_ret is not None
                                and back_ret.state == "hit"
                                and (
                                    not track_coastal_target
                                    or math.hypot(back_ret.cx - ret.cx, back_ret.cy - ret.cy) <= 40.0
                                )
                            ):
                                drop_xy = (back_ret.cx, back_ret.cy)
                                hit_cast = True
                                ctx.log("落点退回原来的实线圈，松手抛竿")
                                break
                            continue
                # 海边的实线锁定说了算：不做预判提前量，马上松手（提前量只在定点模式用）
                hit_cast = True
                drop_xy = (ret.cx, ret.cy)
                ctx.log(f"落点实线圈套住鱼影（cov={ret.coverage:.2f}, tr={ret.transitions}），松手抛竿")
                break

            # 跟踪鱼影：锁住的镜头下每帧重新找，准星自己的光圈附近的「鱼」不要
            ret_exclude = (float(ret.cx), float(ret.cy)) if ret.state in ("hit", "miss") else None
            if exclude_in_detector:
                all_fishes = fish_detector(frame, None if track_coastal_target and first_live_snap else ret_exclude)
            else:
                raw_det = fish_detector(frame, None)
                if ret_exclude is not None and not first_live_snap:
                    all_fishes = [
                        f for f in raw_det if abs(f.cx - ret_exclude[0]) > 72.0 or abs(f.cy - ret_exclude[1]) > 50.0
                    ]
                else:
                    all_fishes = raw_det
            fishes = select_fish_shadows(all_fishes, quality_policy)
            if track_coastal_target:
                assert target_x is not None and target_y is not None
                xy = (target_x, target_y)
                dt_f = now_t - last_fish_at
                radius = CAST_TARGET_SNAP_RADIUS if first_live_snap else _fish_tracking_radius(dt_f)
                matched = match_fish_shadow(fishes, xy, max_distance=radius, is_gold=target_is_gold)
                under_ring = ret_exclude is not None and (
                    ((target_x - ret.cx) / 78.0) ** 2 + ((target_y - ret.cy) / 54.0) ** 2 <= 1.0
                )
                if matched is None and target_is_gold and not first_live_snap:
                    matched = match_fish_shadow(all_fishes, xy, max_distance=55.0)  # 金边会闪：近处的照样跟
                fishes = [matched] if matched is not None else []
                if matched is not None or (live_fish_synced and under_ring):
                    target_misses = 0
                else:
                    target_misses += 1
                    if target_misses >= 3:
                        cancel_reason = "target_lost"
                        ctx.log("瞄准时跟丢了那条鱼，取消这次抛竿")
                        break
                    prev_ret, prev_move = ret, None
                    ctx.wait(0.08)
                    continue
            if fishes:
                if first_live_snap:
                    first_live_snap = False
                    picked = min(
                        fishes, key=lambda f: (0 if f.is_gold else 1, math.hypot(f.cx - ret.cx, f.cy - ret.cy))
                    )
                    target_x, target_y = picked.cx, picked.cy
                    target_area = int(picked.area_px)
                    target_is_gold = picked.is_gold
                    target_source = picked.source
                    live_fish_synced = True
                    fish_vx = fish_vy = 0.0
                    vel_samples = 0
                    last_fish_at = now_t
                elif target_x is not None and target_y is not None:
                    if quality_policy == "gold_priority" and not target_is_gold and fishes[0].is_gold:
                        target_x, target_y = fishes[0].cx, fishes[0].cy
                        target_area = int(fishes[0].area_px)
                        target_is_gold = True
                        target_source = fishes[0].source
                        live_fish_synced = True
                        micro_probe_active = False
                        probe_anchor = None
                        on_target_miss_steps = 0
                        probe_stuck_steps = 0
                        fish_vx = fish_vy = 0.0
                        vel_samples = 0
                        last_fish_at = now_t
                    else:
                        tx0, ty0 = target_x, target_y
                        nearest = min(fishes, key=lambda f: math.hypot(f.cx - tx0, f.cy - ty0))
                        dt_f = now_t - last_fish_at
                        if math.hypot(nearest.cx - target_x, nearest.cy - target_y) <= _fish_tracking_radius(dt_f):
                            if 0.04 <= dt_f <= 0.60:
                                inst_vx = (nearest.cx - target_x) / dt_f
                                inst_vy = (nearest.cy - target_y) / dt_f
                                if math.hypot(inst_vx, inst_vy) <= 220.0:
                                    fish_vx = 0.50 * fish_vx + 0.50 * inst_vx
                                    fish_vy = 0.50 * fish_vy + 0.50 * inst_vy
                                    vel_samples += 1
                            target_x, target_y = nearest.cx, nearest.cy
                            target_area = max(target_area, int(nearest.area_px))
                            target_is_gold = target_is_gold or nearest.is_gold
                            target_source = nearest.source
                            live_fish_synced = True
                            last_fish_at = now_t
                        elif ret.state == "red":
                            target_x, target_y = fishes[0].cx, fishes[0].cy
                            target_area = int(fishes[0].area_px)
                            target_is_gold = fishes[0].is_gold
                            target_source = fishes[0].source
                            live_fish_synced = True
                            micro_probe_active = False
                            probe_anchor = None
                            on_target_miss_steps = 0
                            probe_stuck_steps = 0
                            fish_vx = fish_vy = 0.0
                            vel_samples = 0
                            last_fish_at = now_t
            elif quality_policy == "gold_only" and target_x is not None and target_y is not None and all_fishes:
                # 已经锁定的金边鱼金边闪了一帧：75 像素内的照样跟，不跳到别的普通鱼
                tx0, ty0 = target_x, target_y
                nearest_any = min(all_fishes, key=lambda f: math.hypot(f.cx - tx0, f.cy - ty0))
                if math.hypot(nearest_any.cx - target_x, nearest_any.cy - target_y) <= 75.0:
                    dt_f = now_t - last_fish_at
                    if 0.04 <= dt_f <= 0.60:
                        inst_vx = (nearest_any.cx - target_x) / dt_f
                        inst_vy = (nearest_any.cy - target_y) / dt_f
                        if math.hypot(inst_vx, inst_vy) <= 220.0:
                            fish_vx = 0.50 * fish_vx + 0.50 * inst_vx
                            fish_vy = 0.50 * fish_vy + 0.50 * inst_vy
                            vel_samples += 1
                    target_x, target_y = nearest_any.cx, nearest_any.cy
                    target_area = max(target_area, int(nearest_any.area_px))
                    last_fish_at = now_t
            # 一阵子没对上鱼：速度衰减，免得准星按旧速度漂进空水里
            if (now_t - last_fish_at) > 0.60:
                fish_vx *= 0.4
                fish_vy *= 0.4
                if math.hypot(fish_vx, fish_vy) < 15.0:
                    fish_vx = fish_vy = 0.0
                    vel_samples = 0

            fish_speed = math.hypot(fish_vx, fish_vy)
            lead_x = lead_y = 0.0
            if vel_samples >= 2 and fish_speed >= 26.0 and target_x is not None:
                # 预判浮标飞 0.45 秒，最多提前 42 像素
                lead_dist = min(42.0, fish_speed * 0.45)
                lead_x = (fish_vx / fish_speed) * lead_dist
                lead_y = (fish_vy / fish_speed) * lead_dist

            # 发了很大一步准星却几乎没动 = 到最远抛竿距离了
            if prev_ret is not None and prev_move is not None:
                sent_dx, sent_dy = prev_move
                moved = math.hypot(ret.cx - prev_ret.cx, ret.cy - prev_ret.cy)
                big_step = math.hypot(sent_dx, sent_dy) >= 90.0
                if micro_probe_active:
                    clamped_streak = 0
                    probe_stuck_steps = probe_stuck_steps + 1 if big_step and moved < 6.0 else 0
                    if probe_stuck_steps >= 3:
                        cancel_reason = "out_of_range"
                        ctx.log("围着鱼微调时落点连着几步都没动（到最远抛竿距离了），放弃这条鱼")
                        break
                elif big_step and moved < 6.0:
                    probe_stuck_steps = 0
                    clamped_streak += 1
                else:
                    probe_stuck_steps = 0
                    clamped_streak = 0
                if clamped_streak >= 3:
                    cancel_reason = "out_of_range"
                    ctx.log("落点到了最远抛竿距离还够不着鱼，放弃这条鱼")
                    break

            assert target_x is not None and target_y is not None
            aim_x = target_x + lead_x
            aim_y = target_y + lead_y
            ex = aim_x - ret.cx
            ey = aim_y - ret.cy
            dist = math.hypot(target_x - ret.cx, target_y - ret.cy)
            if (
                micro_probe_active
                and probe_anchor is not None
                and math.hypot(target_x - probe_anchor[0], target_y - probe_anchor[1]) > 48.0
            ):
                micro_probe_active = False  # 鱼游远了：回到正常跟踪
                probe_anchor = None
                on_target_miss_steps = 0
                probe_stuck_steps = 0
            if (dist <= 34.0 and ret.state == "miss") or (
                micro_probe_active and probe_anchor is not None and ret.state in ("miss", "red")
            ):
                # 准星到了鱼中心还是虚线：围着它 6 个方向各探一下（大鱼探 1.35 倍远），探完还不行 = 不是真鱼
                if not micro_probe_active or probe_anchor is None:
                    micro_probe_active = True
                    probe_anchor = (float(target_x), float(target_y))
                    probe_scale = 1.35 if target_area >= 450 else 1.0
                    on_target_miss_steps = 1
                    probe_stuck_steps = 0
                else:
                    on_target_miss_steps += 1
                if on_target_miss_steps > len(MICRO_SWEEP_OFFSETS):
                    cancel_reason = "on_target_miss"
                    ctx.log(
                        "落点围着鱼影 6 个方向都探过了还是虚线圈，不是真鱼，取消抛竿"
                        f"（最好 cov={best_ring[0]:.2f}, tr={best_ring[1]}, 面积 {target_area}）"
                    )
                    break
                off_x, off_y = MICRO_SWEEP_OFFSETS[on_target_miss_steps - 1]
                probe_x = probe_anchor[0] + off_x * probe_scale
                probe_y = probe_anchor[1] + off_y * probe_scale
                dx = int(max(-320, min(320, round((probe_x - ret.cx) * gain_x))))
                dy = int(max(-220, min(220, round((probe_y - ret.cy) * gain_y))))
            else:
                dx, dy = servo_step(ex, ey, dist, ret.state, gain_x, gain_y, gain_calibrated)
            prev_ret = ret
            prev_move = (dx, dy)
            for step_dx, step_dy in split_reticle_move(dx, dy):
                ctx.camera(step_dx, step_dy)
            ctx.wait(0.065)

        cancelled_on_red = False
        if not hit_cast:
            if cancel_reason is None:
                ctx.log(f"瞄准超时还没套住鱼（最好 cov={best_ring[0]:.2f}, tr={best_ring[1]}），取消抛竿")

            def accept_cancel_pull_hit(r_cand: CastReticle | None) -> bool:
                """往陆地拖的路上碰巧变成实线（离鱼不远）：直接抛。"""
                nonlocal target_source
                if abort_triggered or cancel_reason == "target_lost" or r_cand is None or r_cand.state != "hit":
                    return False
                if quality_policy == "gold_only":
                    return False
                near_target = (
                    target_x is not None
                    and target_y is not None
                    and math.hypot(r_cand.cx - target_x, r_cand.cy - target_y) <= 110.0
                )
                if (
                    track_coastal_target or cancel_reason in ("out_of_range", "on_target_miss") or target_is_gold
                ) and not near_target:
                    return False
                if cancel_reason == "on_target_miss":
                    if target_source is not None:
                        rejected_sources.append(target_source)
                    target_source = None
                return True

            if cancel_reason == "left_lost":
                pass  # 左键已经松开了：往陆地拖只会转真的镜头，不拖
            elif abort_triggered and last_ret is not None and last_ret.state == "red":
                cancelled_on_red = True
            elif cancel_direction == "down":
                for _ in range(5):
                    ctx.camera(0, 240)
                    ctx.wait(0.07)
                    chk = ctx.capture()
                    last_frame = chk
                    if not ctx.left_held:
                        break  # 游戏切到后台，左键松开了：别再拖
                    r_chk = last_ret = detect(chk)
                    if accept_cancel_pull_hit(r_chk):
                        assert r_chk is not None
                        drop_xy = (r_chk.cx, r_chk.cy)
                        hit_cast = True
                        ctx.log("往回拖的路上落点变成实线圈套住鱼影，松手抛竿")
                        break
                    if r_chk is not None and r_chk.state == "red":
                        cancelled_on_red = True
                        break
            else:
                r_hint = last_ret
                for attempt in range(7):
                    land_tx, land_ty = cancel_land_target(ocean_side, attempt)
                    if r_hint is not None:
                        drag_dx = int(max(-480, min(480, round((land_tx - r_hint.cx) * gain_x))))
                        drag_dy = int(max(-260, min(260, round((land_ty - r_hint.cy) * gain_y))))
                        if abs(drag_dx) < 35 and abs(drag_dy) < 35:
                            drag_dx, drag_dy = 0, 150  # 那一点还是水：同一列继续往下
                    else:
                        land_dir = 1 if ocean_side == "left" else -1
                        drag_dx, drag_dy = land_dir * 260, 180
                    for cdx, cdy in split_reticle_move(drag_dx, drag_dy, max_dy_chunk=260):
                        ctx.camera(cdx, cdy)
                    ctx.wait(0.065)
                    chk = ctx.capture()
                    last_frame = chk
                    if not ctx.left_held:
                        break  # 游戏切到后台，左键松开了：别再拖
                    r_chk = last_ret = detect(chk)
                    r_hint = r_chk
                    if accept_cancel_pull_hit(r_chk):
                        assert r_chk is not None
                        drop_xy = (r_chk.cx, r_chk.cy)
                        hit_cast = True
                        ctx.log("往回拖的路上落点变成实线圈套住鱼影，松手抛竿")
                        break
                    if r_chk is not None and r_chk.state == "red":
                        cancelled_on_red = True
                        break
    finally:
        ctx.left_up()

    if not hit_cast:
        # 在红圈（陆地）上松手很快回到空闲；在水上松手可能真抛出去了，多等一会儿再收竿
        settle_deadline = ctx.clock() + (0.55 if cancelled_on_red else 1.05)
        chk = last_frame
        while ctx.clock() < settle_deadline:
            ctx.wait(0.15)
            chk = ctx.capture()
            if ctx.is_idle_hud(chk):
                break
        if not cancelled_on_red:
            chk = ctx.retract_if_line_still_active(chk)
        return AimResult(
            "cancelled",
            chk,
            drop_xy,
            cancel_reason=cancel_reason or "timeout",
            target_source=target_source,
            rejected_sources=tuple(rejected_sources),
            target_is_gold=target_is_gold,
        )
    return AimResult(
        "hit_cast",
        last_frame,
        drop_xy,
        target_source=target_source,
        rejected_sources=tuple(rejected_sources),
        target_is_gold=target_is_gold,
    )


# ====================================================================== 抛出去以后：等咬钩、拉线


@dataclass
class CastOutcome:
    outcome: str  # caught / miss / escaped / stamina / new_catch 算 caught
    frame: np.ndarray | None = None  # stamina 时是当时的画面；收竿回到空闲后是空闲画面（可以原地补抛）


EscapeCheck = Callable[[np.ndarray, float], bool]


def finish_cast_and_reel(
    ctx: FishCtx,
    *,
    bite_timeout: float,
    reel_timeout: float,
    cast_idx: int,
    red_roi: fv.Region,
    escape_check: EscapeCheck | None = None,
) -> CastOutcome:
    """确认抛进水里 → 等金色鱼钩（escape_check(画面, 已等秒数) 返回 True = 鱼游走了，提前收竿）→ 拉线 → 关气泡。

    两种模式共用（MaaPetit 里各写了一份，只有「鱼游走了」的判断不一样，这里用 escape_check 传进来）。
    """
    fish = ctx.fish
    # 1. 抛出去以后右下角 Tab 标记会消失
    cast_confirm_deadline = ctx.clock() + 2.2
    cast_confirmed = False
    exhausted = False
    check = ctx.capture()
    while ctx.clock() < cast_confirm_deadline:
        ctx.wait(0.12)
        check = ctx.capture()
        if not fish.is_tool_visible(check):
            if ctx.stamina_toast(check, ocr=True):
                exhausted = True
            else:
                cast_confirmed = True
            break
    if not exhausted and not cast_confirmed:
        check = ctx.capture()
        exhausted = ctx.stamina_toast(check, ocr=True)
    if exhausted:
        return CastOutcome("stamina", check)
    if not cast_confirmed:
        if ctx.find_any(check, CENTER_TOAST_ROI, REJECT_CAST_TEXTS) is not None:
            ctx.log("游戏提示离水面太远，这竿没抛出去")
        else:
            ctx.log(f"第 {cast_idx} 竿没确认抛进水里")
        ctx.wait(0.45)
        return CastOutcome("miss")

    # 2. 等咬钩
    bite_start = ctx.clock()
    bite_deadline = bite_start + bite_timeout
    bite: fv.BiteHit | None = None
    early_bubble = False
    cast_cancelled = False
    cancelled_by_stamina = False
    escaped = False
    tab_return_streak = 0
    frame = check
    while ctx.clock() < bite_deadline:
        frame = ctx.capture()
        now_b = ctx.clock()
        bite = fish.detect_bite(frame)
        if bite is not None:
            break
        if ctx.catch_bubble(frame):
            early_bubble = True
            break
        # TODO(MaaPetit dismiss_fishing_blocking_popup / detect_friend_summary_popup)：等咬钩时弹出好友互动总结就关掉，没搬
        if (now_b - bite_start) >= 1.8:
            if fish.is_tool_visible(frame):
                tab_return_streak += 1
                if tab_return_streak >= 3:
                    cast_cancelled = True
                    cancelled_by_stamina = ctx.stamina_toast(frame, ocr=True)
                    break
            else:
                tab_return_streak = 0
        if escape_check is not None and escape_check(frame, now_b - bite_start):
            escaped = True
            break
        ctx.wait(0.06)

    if cast_cancelled:
        return CastOutcome("stamina", frame) if cancelled_by_stamina else CastOutcome("miss")
    if bite is None and not early_bubble:
        if escaped:
            ctx.log(f"第 {cast_idx} 竿浮漂附近的鱼游走了，提前收竿再找")
        else:
            ctx.log(f"第 {cast_idx} 竿等了 {bite_timeout:.0f} 秒没咬钩，收竿再找")
        outcome = "escaped" if escaped else "miss"
        if ctx.retract_cast_and_wait():
            idle = ctx.capture()
            if ctx.is_idle_hud(idle):
                return CastOutcome(outcome, idle)
        return CastOutcome(outcome)

    # 3. 拉线
    reel_outcome = "new_catch" if early_bubble else "timeout"
    red_events = 0
    if bite is not None:
        ctx.log(f"第 {cast_idx} 竿咬钩了，按住左键收线")
        res = ctx.reel(reel_timeout, red_roi)
        reel_outcome = res.outcome
        red_events = res.red_events
    ctx.check()
    red = f"（线太紧松开了 {red_events} 次）" if red_events else ""
    if reel_outcome == "new_catch":
        ctx.dismiss_bubble()
        ctx.log(f"第 {cast_idx} 竿钓上来了，弹出了「钓到了！」气泡{red}")
        return CastOutcome("caught")
    if reel_outcome == "caught":
        if ctx.line_snapped():
            ctx.log(f"第 {cast_idx} 竿线断了 / 鱼跑了，不算钓到")
            return CastOutcome("miss")
        ctx.log(f"第 {cast_idx} 竿钓上来了{red}")
        return CastOutcome("caught")
    ctx.log(f"第 {cast_idx} 竿没拉上来（{reel_outcome}）")
    return CastOutcome("miss")
