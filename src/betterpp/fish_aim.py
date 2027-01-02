# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# - agent/coastal_vision.py：FishShadow / select_fish_shadows / match_fish_shadow / reacquire_nearby_fish、
#   CoastalVision 的抛竿落点识别（模板 + 椭圆环 + _refine_white_reticle + 红圈）；瞄准抛竿在 cast_aim.py
# - agent/fishing_vision.py：set_left_hold、is_idle_hud、retract_cast_and_wait、retract_if_line_still_active、
#   ensure_fishing_rod_equipped
# - agent/navigation/controller.py：relative_camera 的限幅；agent/navigation/beacon_nav.py：_is_sprinting
# - agent/game_keys.py：默认键位
# 改动：MaaFramework 的 runtime / adapter 换成 BetterPP 的 FishIO；拉线直接用 BetterPP auto_fish.AutoFish.reel。
"""几种巡逻钓鱼共用的部分：操作游戏的上下文 FishCtx、鱼影数据、抛竿落点（准星）识别、抛出去以后等咬钩拉线、到时间停下。

坐标都按 1280x720 算（FishCtx.capture 先把截图缩到 1280x720）。

准星三种样子：
- 虚线圈（miss）：落在水上，但下面没有鱼；
- 实线发光圈（hit）：正对着鱼，这时松手就抛过去；
- 红圈（red）：落在陆地上，这时松手不会抛竿（用来取消）。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from betterpp import fish_models, vision
from betterpp import fishing_vision as fv
from betterpp.auto_fish import AutoFish, Eyes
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
BAG_FULL_TEXTS = ("背包", "鱼竿损坏", "工具耐久", "鱼饵", "联机生机值已耗尽", "生机值已耗尽")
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


class PatrolLimits:
    """巡逻钓鱼的两个时间上限（分钟，0 = 不限）：连续没钓到鱼、总时长。只在一竿结束以后才看，不会中途丢下鱼。"""

    def __init__(self, no_catch_min: int = 0, max_minutes: int = 0) -> None:
        self.no_catch_min = max(0, int(no_catch_min))
        self.max_minutes = max(0, int(max_minutes))
        self.started_at = 0.0
        self.last_catch_at = 0.0

    def start(self, now: float) -> None:
        self.started_at = self.last_catch_at = now

    def note_catch(self, now: float) -> None:
        self.last_catch_at = now

    def only_no_catch(self, now: float) -> bool:
        """太久没钓到鱼，但总时长还没到。"""
        out = bool(self.max_minutes) and now - self.started_at >= self.max_minutes * 60
        return not out and bool(self.no_catch_min) and now - self.last_catch_at >= self.no_catch_min * 60

    def reached(self, now: float) -> str:
        """到上限了返回停下的原因，没到返回空字符串。"""
        if self.max_minutes and now - self.started_at >= self.max_minutes * 60:
            return f"已经钓了 {self.max_minutes} 分钟，到了设定的时间，停下"
        if self.no_catch_min and now - self.last_catch_at >= self.no_catch_min * 60:
            return f"连续 {self.no_catch_min} 分钟没钓到鱼，停下"
        return ""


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
        self.yaw_px = 0  # 镜头一共横着转了多少（右正左负），按着左键挪准星的不算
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
        moved = self.io.move_relative(dx, dy)
        if moved and not self.left_held:
            self.yaw_px += dx
        return moved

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
        # 右下角工具栏被月卡 / 好友总结之类的弹窗挡住：海岸巡逻在调用这里之前就关掉了（coastal_watch）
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

    def reel(self, reel_timeout_s: float, red_roi: fv.Region, watch: CatchWatch | None = None) -> ReelOutcome:
        """咬钩后按住左键收线（红线时松一下），直接用定点钓鱼的拉线规则。"""
        config = FishConfig(reel_timeout_s=round(reel_timeout_s), hdr_safe=False)
        sink = _ReelSink(self.io)

        def grab() -> np.ndarray | None:
            frame = self.io.grab()
            if watch is None or frame is None or not watch.reel_frame(frame, sink.left_up):
                return frame
            return self.io.grab()  # 刚关掉一个弹窗：重新截一张，收线循环会自己再按住左键

        if watch is not None:
            watch.reel_started()
        fisher = AutoFish(
            config,
            sink,
            grab,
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
    bank_offset: tuple[int, int] | None = field(default=None, compare=False)  # 贴岸的鱼：往水里挪多少才放得下落点圈
    lead_water: np.ndarray | None = field(default=None, compare=False, repr=False)  # 找到它那一帧的水面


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


def split_reticle_move(
    dx: int, dy: int, *, max_dy_chunk: int = 260, max_dx_chunk: int | None = None
) -> list[tuple[int, int]]:
    """太大的挪动平均拆成几步（relative_camera 纵向最多 ±300）；max_dx_chunk 给了横向也限。"""
    if dx == 0 and dy == 0:
        return []
    count = max(1, math.ceil(abs(dy) / max_dy_chunk))
    if max_dx_chunk is not None:
        count = max(count, math.ceil(abs(dx) / max_dx_chunk))
    xs = [round(dx * i / count) for i in range(count + 1)]
    ys = [round(dy * i / count) for i in range(count + 1)]
    return [(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(count)]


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


@dataclass
class CastOutcome:
    outcome: str  # caught / miss / escaped / stamina / new_catch 算 caught
    frame: np.ndarray | None = None  # stamina 时是当时的画面；收竿回到空闲后是空闲画面（可以原地补抛）
    # 下面几个只有传了 watch、认得出来时才有
    name: str | None = None  # 鱼名
    rarity: str | None = None  # gold / purple / None
    is_radiant: bool = False  # 焕彩
    is_new: bool = False  # 弹了「钓到了！」气泡
    cause: str | None = None  # no_knock = 一直没听到碰钩声，提前收的竿


class KnockGate(Protocol):
    """听碰钩声（betterpp.maapetit.fishing_audio.KnockGate）。"""

    silence_seconds: float

    def arm(self) -> None: ...

    @property
    def available(self) -> bool: ...

    def knocks(self) -> int: ...

    def silent_seconds(self) -> float: ...


class CatchWatch(Protocol):
    """等咬钩、收线时顺带看弹窗，钓上来后认鱼名（海岸巡逻用，见 coastal_watch）。"""

    def bite_wait_popup(self, frame: np.ndarray) -> bool: ...

    def dismiss_popup(self, frame: np.ndarray) -> tuple[bool, np.ndarray]: ...

    def reel_started(self) -> None: ...

    def reel_frame(self, frame: np.ndarray, left_up: Callable[[], None]) -> bool: ...

    def settle(self, *, bubble: bool) -> CastOutcome: ...


EscapeCheck = Callable[[np.ndarray, float], bool]


def _catch_tag(done: CastOutcome) -> str:
    return (f"「{done.name}」" if done.name else "") + ("【焕彩】" if done.is_radiant else "")


def finish_cast_and_reel(
    ctx: FishCtx,
    *,
    bite_timeout: float,
    reel_timeout: float,
    cast_idx: int,
    red_roi: fv.Region,
    escape_check: EscapeCheck | None = None,
    watch: CatchWatch | None = None,
    reset_escape: Callable[[], None] | None = None,
    knock_gate: KnockGate | None = None,
) -> CastOutcome:
    """确认抛进水里 → 等金色鱼钩（escape_check(画面, 已等秒数) 返回 True = 鱼游走了，提前收竿）→ 拉线 → 关气泡。

    knock_gate：听到鱼碰钩就不按「鱼游走了」提前收竿；落水后一直没听到就提前收竿重抛。声音用不了时只看画面。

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
    escaped = no_knock = False
    tab_return_streak = 0
    hidden_streak = 0
    next_popup_check = bite_start + 1.2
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
        if watch is not None and now_b >= next_popup_check:
            next_popup_check = now_b + 1.2
            hidden = not ctx.is_idle_hud(frame) and not ctx.is_cast_line_active(frame)
            hidden_streak = hidden_streak + 1 if hidden else 0
            cleared = watch.bite_wait_popup(frame)
            if not cleared and hidden_streak >= 2:  # 右下角鱼竿图标两次都看不到：可能被没见过样子的弹窗挡着
                hidden_streak = 0
                cleared = watch.dismiss_popup(frame)[0]
                if not cleared:
                    next_popup_check = now_b + 5.0
            if cleared:
                tab_return_streak = 0
                if reset_escape is not None:
                    reset_escape()
                continue
        if (now_b - bite_start) >= 1.8:
            if fish.is_tool_visible(frame):
                tab_return_streak += 1
                if tab_return_streak >= 3:
                    cast_cancelled = True
                    cancelled_by_stamina = ctx.stamina_toast(frame, ocr=True)
                    break
            else:
                tab_return_streak = 0
        silent: float | None = None
        knocking = False
        if knock_gate is not None and knock_gate.available:
            silent = knock_gate.silent_seconds()
            knocking = knock_gate.knocks() > 0 and silent < knock_gate.silence_seconds
        if escape_check is not None and not knocking and escape_check(frame, now_b - bite_start):
            escaped = True
            break
        if knock_gate is not None and silent is not None and silent >= knock_gate.silence_seconds:
            no_knock = True
            break
        ctx.wait(0.06)

    if cast_cancelled:
        return CastOutcome("stamina", frame) if cancelled_by_stamina else CastOutcome("miss")
    if bite is None and not early_bubble:
        if escaped:
            ctx.log(f"第 {cast_idx} 竿浮漂附近的鱼游走了，提前收竿再找")
        elif no_knock:
            ctx.log(f"第 {cast_idx} 竿一直没听到鱼碰钩的声音，提前收竿重抛")
        else:
            ctx.log(f"第 {cast_idx} 竿等了 {bite_timeout:.0f} 秒没咬钩，收竿再找")
        outcome = "escaped" if escaped else "miss"
        cause = "no_knock" if no_knock else None
        if ctx.retract_cast_and_wait():
            idle = ctx.capture()
            if ctx.is_idle_hud(idle):
                return CastOutcome(outcome, idle, cause=cause)
        return CastOutcome(outcome, cause=cause)

    # 3. 拉线
    reel_outcome = "new_catch" if early_bubble else "timeout"
    red_events = 0
    if bite is not None:
        ctx.log(f"第 {cast_idx} 竿咬钩了，按住左键收线")
        res = ctx.reel(reel_timeout, red_roi, watch)
        reel_outcome = res.outcome
        red_events = res.red_events
    ctx.check()
    red = f"（线太紧松开了 {red_events} 次）" if red_events else ""
    if reel_outcome == "new_catch":
        done = CastOutcome("caught")
        if watch is not None:
            done = watch.settle(bubble=True)
        else:
            ctx.dismiss_bubble()
        ctx.log(f"第 {cast_idx} 竿钓上来了{_catch_tag(done)}，弹出了「钓到了！」气泡{red}")
        return done
    if reel_outcome == "caught":
        if ctx.line_snapped():
            ctx.log(f"第 {cast_idx} 竿线断了 / 鱼跑了，不算钓到")
            return CastOutcome("miss")
        done = watch.settle(bubble=False) if watch is not None else CastOutcome("caught")
        ctx.log(f"第 {cast_idx} 竿钓上来了{_catch_tag(done)}{red}")
        return done
    ctx.log(f"第 {cast_idx} 竿没拉上来（{reel_outcome}）")
    return CastOutcome("miss")
