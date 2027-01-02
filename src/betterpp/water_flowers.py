# SPDX-License-Identifier: AGPL-3.0-only
# 拜访好友和看地图用的是移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，
# AGPL-3.0-only）的 friend_gift.py、map_return.py；认花田、走路和浇花是 BetterPP 自己写的。
"""去好友家浇花（测试中）。

拜访跟送礼一样：Esc 打开手机 → 友呼 → 星空好友里选一位 → 互动 → 拜访星球 → 过场动画按 Esc 跳过 → 等到码头。
然后按路线走下码头，按 M 开地图找那几块方形的花田和自己的箭头，关地图走一段，再开地图核对，直到走进花田。
长按 Tab 换成洒水桶，按 T 进「精准种植」，确认选中的是「只浇水」，按住左键一列一列地走，走完还有绿框（没浇过）就再点左键，
整块走完还有没浇到的列就再走一遍。花田外面那圈白色小雪花是边界，只在圈里走。

精准种植里左键也可能是铲子或施肥，所以每次按左键前都要先看到「只浇水」，看不到就停，免得把好友的花铲了。
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from datetime import date
from typing import NamedTuple, Protocol

import cv2
import numpy as np

from betterpp.config import WaterConfig
from betterpp.daily import VK_ESCAPE, Roi, TextReader
from betterpp.friend_gift import HOME_ROI, FriendGift, GiftIO, parse_names, parse_route, same_name
from betterpp.maa_runtime import MaaRuntime
from betterpp.map_return import _close_map_safely, _is_map_open, detect_offscreen_player_dir, open_map

VK_TAB = 0x09
VK_T = 0x54
VK_Z = 0x5A
VK_3 = 0x33
W, A, S, D = (ord(c) for c in "WASD")
KEY_ANGLE = {W: 0.0, D: 90.0, S: 180.0, A: 270.0}  # 按这个键时，人朝视角的哪一边走

# 下面的坐标都是 1280x720 的
MAP_VIEW: Roi = (75, 65, 1115, 435)  # 地图上没被按钮挡住的部分
MAP_TITLE_ROI: Roi = (20, 20, 260, 50)  # 左上角「某某星」
VIEW_CENTER = (632, 282)
FIELD_LOW = (5, 120, 70)  # 深棕色的花田
FIELD_HIGH = (16, 215, 205)
FIELD_MIN_AREA = 6000
FIELD_RATIO = (0.85, 1.18)  # 方的才算，长条的不要
FIELD_FILL = 0.78
SNOW_GAP = 16  # 雪花边在棕色地外面这么宽的一条里
SNOW_MIN = 0.12  # 四边都要有这么多小白点
SAME_FIELD = 60  # 中心离得比这近就是同一块
ARROW_LOW = (8, 185, 215)  # 自己的橙色箭头
ARROW_HIGH = (19, 255, 255)
ARROW_AREA = (45, 400)
DRAG = (300, 200)  # 一次拖多少，留一半以上重叠好对位置
MAX_RINGS = 3
SHIFT_SEARCH = 70
SHIFT_SCORE = 0.55

TITLE_ROI: Roi = (60, 20, 160, 45)  # 「精准种植」
SELECTED_ROI: Roi = (440, 560, 400, 32)  # 选中那一格上面的名字
WHEEL_ROI: Roi = (380, 120, 530, 480)
WHEEL_CENTER = (642, 371)
WHEEL_RADIUS = 165
# 洒水桶默认在左下，不在就把九格挨个试一遍（0 = 正上方，顺时针）
WHEEL_ANGLES = (200, 160, 120, 80, 40, 0, 320, 280, 240)
BUCKET = "洒水桶"
ONLY_WATER = "只浇水"
GREEN_ROI: Roi = (300, 240, 680, 360)
GREEN_LOW = (48, 130, 225)
GREEN_HIGH = (68, 255, 255)
GREEN_MIN = 150  # 绿框至少这么多像素
GREEN_CLICKS = 4

NEAR = 9.0  # 离目标这么近就算到了
MAX_MOVES = 45
MAX_STUCK = 6
MAX_HOLD = 3.0
FIRST_SPEED = 30.0  # 一秒在地图上走多少像素，走过一段以后按实际的算
MOVED = 4.0
TURN_PX = 18.0  # 鼠标挪多少转 1 度，转过一次以后按实际的算
ALIGNED = 7.0
LANE_BURSTS = 6
MAX_ROUNDS = 3  # 有没浇到的列，最多再走几遍
TIRED = re.compile("没有力气|力气不足|没力气|太饿")


class WaterIO(GiftIO, Protocol):
    def left_down(self) -> bool: ...

    def left_up(self) -> None: ...


class Field(NamedTuple):
    """一块花田在地图上的位置（以刚打开地图时的画面为准）。"""

    x: float
    y: float
    w: float
    h: float
    snowy: bool = False  # 外面围着一圈雪花

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


class Player(NamedTuple):
    x: float
    y: float
    heading: float  # 0 = 地图上方，顺时针


class CannotWater(Exception):
    """浇不下去了，原因写在里面。"""


def _angle(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


def _snow_mask(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dots = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    return (dots > 28) & (cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1] < 95)


def _snowy(snow: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """棕色地的四边外面是不是都有白色小雪花。"""
    g = SNOW_GAP
    strips = (
        snow[y - g : y - 1, x : x + w].any(axis=0),
        snow[y + h : y + h + g - 1, x : x + w].any(axis=0),
        snow[y : y + h, x - g : x - 1].any(axis=1),
        snow[y : y + h, x + w : x + w + g - 1].any(axis=1),
    )
    return min(float(s.mean()) if s.size else 0.0 for s in strips) >= SNOW_MIN


def find_fields(frame: np.ndarray) -> list[Field]:
    """地图画面里完整露出来的方形花田，大的在前。"""
    x, y, w, h = MAP_VIEW
    hsv = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(FIELD_LOW, np.uint8), np.array(FIELD_HIGH, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    snow = _snow_mask(frame)
    out: list[tuple[float, Field]] = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        # 人和名字会盖住一块边，按外轮廓撑满了算
        area = cv2.contourArea(contour)
        bx, by, bw, bh = cv2.boundingRect(contour)
        whole = bx > 0 and by > 0 and bx + bw < w and by + bh < h
        if not whole or area < FIELD_MIN_AREA or area / (bw * bh) < FIELD_FILL:
            continue
        if FIELD_RATIO[0] <= bw / bh <= FIELD_RATIO[1]:
            out.append((area, Field(x + bx, y + by, bw, bh, _snowy(snow, x + bx, y + by, bw, bh))))
    return [f for _, f in sorted(out, key=lambda t: -t[0])]


def find_player(frame: np.ndarray) -> Player | None:
    """自己的橙色箭头：最长的那条边挨着人，对着它的尖是朝向。返回人站的地方。"""
    x, y, w, h = MAP_VIEW
    hsv = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(ARROW_LOW, np.uint8), np.array(ARROW_HIGH, np.uint8))
    best: tuple[float, Player] | None = None
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(contour)
        if not ARROW_AREA[0] <= area <= ARROW_AREA[1]:
            continue
        outer, triangle = cv2.minEnclosingTriangle(contour)
        if triangle is None or outer <= 0 or area / outer < 0.62:
            continue
        p = triangle.reshape(3, 2)
        sides = [float(np.hypot(*(p[(i + 1) % 3] - p[(i + 2) % 3]))) for i in range(3)]
        if max(sides) > 45 or min(sides) < 9:
            continue
        i = int(np.argmax(sides))  # 对着最长边的那个角
        base = (p[(i + 1) % 3] + p[(i + 2) % 3]) / 2
        dx, dy = (p[i] - base).tolist()
        player = Player(x + float(base[0]), y + float(base[1]), math.degrees(math.atan2(dx, -dy)) % 360)
        if best is None or area / outer > best[0]:
            best = (area / outer, player)
    return best[1] if best else None


def map_shift(before: np.ndarray, after: np.ndarray, guess: tuple[int, int]) -> tuple[float, float]:
    """拖完地图，画面内容挪了多少。从没动到猜的位置都比对（拖到地图边上会少走），对不上就信猜的。"""
    x, y, w, h = MAP_VIEW
    # 缩到一半再比，快得多，差一个像素不要紧
    a, b = (
        cv2.resize(
            cv2.cvtColor(f[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY),
            None,
            fx=0.5,
            fy=0.5,
            interpolation=cv2.INTER_AREA,
        )
        for f in (before, after)
    )
    h, w = a.shape
    gx, gy, reach = round(guess[0] / 2), round(guess[1] / 2), SHIFT_SEARCH // 2
    size, found = 45, []
    for cy in range(0, h - size + 1, 28):
        for cx in range(0, w - size + 1, 46):
            tile = a[cy : cy + size, cx : cx + size]
            left = max(0, cx + min(0, gx) - reach)
            top = max(0, cy + min(0, gy) - reach)
            right = min(w, cx + max(0, gx) + size + reach)
            bottom = min(h, cy + max(0, gy) + size + reach)
            if tile.std() < 9:
                continue
            score = cv2.matchTemplate(b[top:bottom, left:right], tile, cv2.TM_CCOEFF_NORMED)
            _, value, _, (u, v) = cv2.minMaxLoc(score)
            if value >= SHIFT_SCORE:
                found.append((left + u - cx, top + v - cy))
    if found:
        # 地砖是重复的花纹，有的块会对错地方：听说法一样的那些
        all_ = np.array(found, np.float32)
        votes = [(np.abs(all_ - one).max(axis=1) <= 6) for one in all_]
        best = max(votes, key=np.count_nonzero)
        if np.count_nonzero(best) >= 3:
            dx, dy = np.median(all_[best], axis=0)
            return 2 * float(dx), 2 * float(dy)
    return float(guess[0]), float(guess[1])


def green_frames(frame: np.ndarray) -> bool:
    """人旁边有没有绿框，有 = 那一格还没浇。"""
    x, y, w, h = GREEN_ROI
    hsv = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(GREEN_LOW, np.uint8), np.array(GREEN_HIGH, np.uint8))
    return int(np.count_nonzero(mask)) >= GREEN_MIN


def _rings() -> list[tuple[int, int]]:
    """从正中心一圈一圈往外看：每一步都只挪一格。"""
    path, x, y = [(0, 0)], 0, 0
    for leg in range(1, 4 * MAX_RINGS + 2):
        dx, dy = ((-1, 0), (0, 1), (1, 0), (0, -1))[(leg - 1) % 4]  # 左、下、右、上
        for _ in range((leg + 1) // 2):
            x, y = x + dx, y + dy
            if max(abs(x), abs(y)) <= MAX_RINGS:
                path.append((x, y))
    return path


class WaterFlowers(FriendGift):
    """run() 阻塞到做完或被停下。结果看 stop_reason 和 summary()。"""

    config: WaterConfig  # type: ignore[assignment]
    io: WaterIO

    def __init__(
        self,
        config: WaterConfig,
        io: WaterIO,
        reader: TextReader | None,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        **kwargs: object,
    ) -> None:
        super().__init__(config, io, reader, should_stop, log, **kwargs)  # type: ignore[arg-type]
        self.runtime = MaaRuntime(io, reader, should_stop, log)  # type: ignore[arg-type]
        self.runtime.screen = self.screen
        self._forget()

    def _forget(self) -> None:
        """换一位好友，地图上记的都作废。"""
        self.fields: list[Field] = []
        self.player: Player | None = None
        self.yaw: float | None = None  # 视角朝地图的哪个方向
        self.speed = FIRST_SPEED
        self.turn_px = TURN_PX
        self._offset = (0.0, 0.0)  # 地图从正中心拖开了多少

    def summary(self) -> str:
        text = f"浇了 {len(self.given)} 位"
        if self.given:
            text += f"（{'、'.join(self.given)}）"
        if self.skipped:
            text += "，没浇完：" + "、".join(f"{n}（{why}）" for n, why in self.skipped.items())
        return text

    def _run(self) -> None:
        if not self.screen.can_read:
            self.stop_reason = "没装文字识别（OCR），认不出按钮上的字"
            return
        try:
            route = parse_route(self.config.route)
        except ValueError as e:
            self.stop_reason = f"路线写错了：{e}"
            return
        if not parse_names(self.config.names):
            self.stop_reason = "还没填给谁浇花"
            return
        day: date = self.today()
        if self.config.given_day != day.isoformat():
            self.config.given_day = day.isoformat()
            self.config.given_names = []
        self._tried = list(self.config.given_names)
        self._away = self.screen.first_text("回家", HOME_ROI) is not None
        here = self._already_there() if self._away else None
        if here is not None:
            self._tried.append(here)
            self.log(f"已经在「{here}」家了，直接去花田")
            self._record(here, self._water([]))
        if not self._load_targets():
            self._return_to_main_hud()
            return
        while (friend := self._next_friend()) is not None:
            self._tried.append(friend.name)
            self._record(friend.name, self._visit(friend) or self._water(route))
        for name in self._targets:
            if not any(same_name(name, t) for t in self._tried):
                self.skipped[name] = "名单里没找到"
        self.stop_reason = self.stop_reason or ("都浇完了" if not self.skipped else "有几位没浇完")
        self._return_to_main_hud()
        if self._away and self.config.return_home and not self._go_home():
            self.stop_reason += "；没能自动回家"

    def _record(self, name: str, why: str) -> None:
        if why:
            self.skipped[name] = why
            self.log(f"「{name}」没浇完：{why}")
            return
        self.given.append(name)
        self.config.given_names.append(name)
        self._save_config()
        self.log(f"「{name}」家的花浇完了")

    def _already_there(self) -> str | None:
        """人已经在要浇的那位家里：看地图左上角「某某星」。"""
        if not open_map(self.runtime):
            return None
        title = "".join(t.text for t in self.screen.read(MAP_TITLE_ROI)).removesuffix("星")
        _close_map_safely(self.runtime)
        names = parse_names(self.config.names)
        return next((n for n in names if same_name(n, title) and not any(same_name(n, t) for t in self._tried)), None)

    # ------------------------------------------------------------ 地图

    def _drag_map(self, dx: int, dy: int) -> None:
        """把地图内容往 (dx, dy) 拖，按画面算出实际挪了多少。"""
        before = self.screen.grab()
        x, y = VIEW_CENTER
        self.screen.drag(x - dx // 2, y - dy // 2, x + dx - dx // 2, y + dy - dy // 2, 0.5, 0.5)
        moved = map_shift(before, self.screen.grab(), (dx, dy))
        self._offset = (self._offset[0] - moved[0], self._offset[1] - moved[1])

    def _view(self, x: float, y: float) -> None:
        """把地图上的这一点拖到画面中间附近。"""
        for _ in range(12):
            dx = round(self._offset[0] + VIEW_CENTER[0] - x)
            dy = round(self._offset[1] + VIEW_CENTER[1] - y)
            if abs(dx) < 120 and abs(dy) < 80:
                return
            before = self._offset
            self._drag_map(max(-DRAG[0], min(DRAG[0], dx)), max(-DRAG[1], min(DRAG[1], dy)))
            if math.dist(before, self._offset) < 5:
                return  # 拖到头了

    def _scan_view(self) -> bool:
        """记下这个画面里的花田和自己。看到自己了返回 True。"""
        frame = self.screen.grab()
        ox, oy = self._offset
        for f in find_fields(frame):
            field = f._replace(x=f.x + ox, y=f.y + oy)
            same = [i for i, old in enumerate(self.fields) if math.dist(old.center, field.center) < SAME_FIELD]
            if same:
                self.fields[same[0]] = field
            else:
                self.fields.append(field)
        player = find_player(frame)
        if player is None:
            return False
        self.player = Player(player.x + ox, player.y + oy, player.heading)
        return True

    def _locate(self, need_fields: bool = False) -> Player:
        """开地图看自己在哪，看完关掉。地图每次打开都从正中心开始。"""
        last = self.player
        if not open_map(self.runtime):
            raise CannotWater("打不开地图")
        try:
            self._offset = (0.0, 0.0)
            self.screen.wait(0.3)
            seen = self._scan_view()
            if not seen and last is not None:
                self._view(last.x, last.y)
                seen = self._scan_view()
            if not seen or (need_fields and not self._enough()):
                seen = self._search(seen, need_fields)
            if not seen or self.player is None:
                self.keep_frame("map-no-player", self.screen.grab())
                raise CannotWater("地图上没找到自己")
            if need_fields and not self.fields:
                self.keep_frame("map-no-field", self.screen.grab())
                raise CannotWater("地图上没找到方形的花田")
        finally:
            _close_map_safely(self.runtime)
        return self.player

    def _enough(self) -> bool:
        return sum(f.snowy for f in self.fields) >= self.config.fields

    def _search(self, seen: bool, need_fields: bool) -> bool:
        """一圈一圈拖着看。旁边露着自己的名字就先往那边看。"""
        ways = {"west": (-1, 0), "east": (1, 0), "north": (0, -1), "south": (0, 1)}

        def done() -> bool:
            return seen and (not need_fields or self._enough())

        for _ in range(MAX_RINGS):
            way = None if seen else detect_offscreen_player_dir(self.runtime, self.screen.grab())
            if way is None:
                break
            dx, dy = ways[way]
            self._drag_map(-dx * DRAG[0], -dy * DRAG[1])
            seen = self._scan_view() or seen
        for cx, cy in _rings():
            if done():
                break
            self._view(VIEW_CENTER[0] + cx * DRAG[0], VIEW_CENTER[1] + cy * DRAG[1])
            seen = self._scan_view() or seen
        return seen

    # ------------------------------------------------------------ 走路

    def _step(self, vk: int, seconds: float, jump: bool = False) -> float:
        """按住走一段再开地图看：记下视角朝向和走路速度，返回走了多远。"""
        before = self.player
        self.screen.grab()  # 游戏不在前台时等它回来
        if jump:
            self.screen.key(0x20, 0.0)
        self.io.hold_key(vk, seconds)
        self.screen.wait(0.3)
        now = self._locate()
        self.yaw = (now.heading - KEY_ANGLE[vk]) % 360  # 人总是朝着走的方向
        if before is None:
            return 0.0
        moved = math.dist(before[:2], now[:2])
        if moved >= 10 and seconds >= 0.5:
            self.speed = min(120.0, max(8.0, (self.speed + moved / seconds) / 2))
        return moved

    def _ahead(self, x: float, y: float) -> tuple[float, float]:
        """目标在视角的 (右边, 前面) 多远。"""
        assert self.player is not None and self.yaw is not None
        dx, dy = x - self.player.x, y - self.player.y
        turn = math.radians(self.yaw)
        return dx * math.cos(turn) + dy * math.sin(turn), dx * math.sin(turn) - dy * math.cos(turn)

    def _go(self, x: float, y: float, near: float = NEAR) -> bool:
        """走到地图上的这一点：每次走差得多的那个方向，走一段开一次地图核对。"""
        if self.player is None:
            self._locate()
        if self.yaw is None:
            self._step(W, 0.4)
        stuck, side = 0, 1
        for _ in range(MAX_MOVES):
            right, front = self._ahead(x, y)
            if math.hypot(right, front) <= near:
                return True
            keys = [(abs(front), W if front > 0 else S), (abs(right), D if right > 0 else A)]
            keys.sort(reverse=True)
            (far, vk), (rest, other) = keys
            if stuck:  # 走不动：换另一个方向绕，左右轮着试
                if rest <= near:
                    other = {W: (A, D), S: (A, D), A: (W, S), D: (W, S)}[vk][side > 0]
                side = -side
                if stuck % 2:
                    self.log("好像被挡住了，往旁边绕一下")
                    self._step(other, min(MAX_HOLD, 0.8 + 0.4 * stuck), jump=stuck > 1)
            moved = self._step(vk, max(0.12, min(MAX_HOLD, far / self.speed)), jump=stuck > 1)
            stuck = stuck + 1 if moved < min(MOVED, far / 2) else 0
            if stuck >= MAX_STUCK:
                return False
        return False

    def _face_north(self) -> None:
        """把视角转到跟地图一样的方向，花田的边才跟 W / S 平行。"""
        for _ in range(6):
            if self.yaw is None:
                self._step(W, 0.3)
            assert self.yaw is not None
            off = _angle(-self.yaw)
            if abs(off) <= ALIGNED:
                return
            old = self.yaw
            self._turn(round(off * self.turn_px))
            self._step(W, 0.3)
            turned = _angle(self.yaw - old)
            if abs(off) > 20 and turned * off > 0 and abs(turned) > 5:
                self.turn_px = min(60.0, max(3.0, self.turn_px * off / turned))
        self.log("视角没完全转正，照样浇")

    # ------------------------------------------------------------ 洒水桶

    def _precise(self, frame: np.ndarray | None = None) -> bool:
        return self.screen.first_text("精准种植", TITLE_ROI, frame=frame) is not None

    def _watering(self, frame: np.ndarray | None = None) -> bool:
        """现在按左键是不是浇水。"""
        frame = self.screen.grab() if frame is None else frame
        return self._precise(frame) and self.screen.first_text(ONLY_WATER, SELECTED_ROI, frame=frame) is not None

    def _take_bucket(self) -> None:
        """长按 Tab，往洒水桶那一格推鼠标，看到「洒水桶」三个字再松手。"""
        for _ in range(2):
            self.screen.grab()
            found = False
            at = (0, 0)
            self.io.key_down(VK_TAB)
            try:
                self.screen.wait(0.5)
                for angle in WHEEL_ANGLES:
                    turn = math.radians(angle)
                    to = round(WHEEL_RADIUS * math.sin(turn)), round(-WHEEL_RADIUS * math.cos(turn))
                    self.io.move_relative(to[0] - at[0], to[1] - at[1])
                    at = to
                    self.screen.wait(0.25)
                    if self.screen.first_text(BUCKET, WHEEL_ROI) is not None:
                        found = True
                        break
            finally:
                self.io.key_up(VK_TAB)
            self.screen.wait(0.6)
            if found:
                self.log("换成洒水桶了")
                return
        self.keep_frame("no-bucket", self.screen.grab())
        raise CannotWater("工具轮盘里没找到洒水桶")

    def _enter_precise(self) -> None:
        for _ in range(3):
            if not self._precise():
                self.screen.key(VK_T, 0.8)
            if not self._precise():
                continue
            if not self._watering():
                self.screen.key(VK_3, 0.6)
            for _ in range(4):  # 选着肥料就往回滚
                if self._watering():
                    return
                self.screen.scroll(640, 360, 1, 0.4)
        self.keep_frame("not-only-water", self.screen.grab())
        raise CannotWater("没能确认选中的是「只浇水」，不敢按左键")

    def _leave_precise(self) -> None:
        for vk in (VK_T, VK_ESCAPE):
            if not self._precise():
                return
            self.screen.key(vk, 0.7)
        if self._precise():
            raise CannotWater("退不出精准种植")

    def _pour(self, vk: int | None, seconds: float) -> None:
        """按住左键（同时按着方向键走），先确认是「只浇水」。"""
        if not self._watering():
            self._enter_precise()
        try:
            self.io.left_down()
            if vk is not None:
                self.io.key_down(vk)
            self.screen.wait(seconds)
        finally:
            if vk is not None:
                self.io.key_up(vk)
            self.io.left_up()
        self.screen.wait(0.4)

    def _pour_here(self) -> bool:
        """还有绿框的再点几下。点完没有绿框了返回 True。"""
        for _ in range(GREEN_CLICKS):
            if not green_frames(self.screen.grab()):
                return True
            self._pour(None, 0.1)
            self.screen.wait(0.8)
        return not green_frames(self.screen.grab())

    def _eat_if_tired(self) -> None:
        for _ in range(3):
            if not any(TIRED.search(t.text) for t in self.screen.read()):
                return
            self.log("没有力气了：按 Z 吃快捷栏里的食物")
            self.screen.key(VK_Z, 2.5)
        raise CannotWater("没有力气了，快捷栏里没东西吃")

    # ------------------------------------------------------------ 浇花

    def _water(self, route: list[tuple[int, float]]) -> str:
        """从码头走到花田，一块块浇完。成功返回空字符串，否则返回原因。"""
        self._forget()
        try:
            for vk, seconds in route:
                self.screen.check()
                self.log(f"下码头：按住 {chr(vk)} 走 {seconds:g} 秒")
                self.io.hold_key(vk, seconds)
            self.log("打开地图找花田")
            me = self._locate(need_fields=True)
            # 围着雪花的才是花田；一块都没围的星球就按大小挑
            snowy = [f for f in self.fields if f.snowy] or self.fields
            left = sorted(snowy, key=lambda f: -f.w * f.h)[: self.config.fields]
            short = self.config.fields - len(left)
            self.log(f"找到 {len(left)} 块花田，往最近的走")
            count = 0
            while left:
                left.sort(key=lambda f: math.dist(f.center, me[:2]))
                field = left.pop(0)
                count += 1
                if not self._go(*field.center, near=min(field.w, field.h) / 3):
                    self.keep_frame("lost", self.screen.grab())
                    return f"走不到第 {count} 块花田"
                self.log(f"走进第 {count} 块花田了")
                self._water_field(field)
                me = self.player or me
            return f"只找到 {count} 块花田，都浇了" if short > 0 else ""
        except CannotWater as e:
            return str(e)
        finally:
            if not self.screen.should_stop():
                self._tidy()

    def _tidy(self) -> None:
        if self._precise():
            self.screen.key(VK_ESCAPE, 0.7)
        if _is_map_open(self.runtime, self.screen.grab()):
            _close_map_safely(self.runtime)

    def _water_field(self, field: Field) -> None:
        self._face_north()
        self._take_bucket()
        edge = field.h / 16
        top, bottom = field.y + edge, field.y + field.h - edge
        todo = list(range(self.config.lanes))
        for turn in range(MAX_ROUNDS):
            if turn:
                self.log(f"还有 {len(todo)} 列没浇透，再走一遍")
            todo = [i for i in todo if not self._water_lane(field, i, top, bottom)]
            if not todo:
                return
        self.log(f"还有 {len(todo)} 列一直有绿框，不再浇了")

    def _water_lane(self, field: Field, i: int, top: float, bottom: float) -> bool:
        """浇一列，没有绿框留下返回 True。"""
        lanes = self.config.lanes
        x = field.x + (i + 0.5) * field.w / lanes
        assert self.player is not None
        up = self.player.y > field.center[1]  # 离哪头近就从哪头开始
        start, end, vk = (bottom, top, W) if up else (top, bottom, S)
        if not self._go(x, start, near=6.0):
            raise CannotWater(f"走不到第 {i + 1} 列")
        self.log(f"浇第 {i + 1}/{lanes} 列")
        return self._lane(end, vk)

    def _lane(self, end: float, vk: int) -> bool:
        """按住左键走完一列，没走到头就接着走。每次只走剩下的八成，免得冲出花田。"""
        clean = True
        sign = -1 if vk == W else 1
        for _ in range(LANE_BURSTS):
            assert self.player is not None
            left = (end - self.player.y) * sign
            if left <= NEAR:
                return clean
            self._enter_precise()
            self._pour(vk, min(8.0, max(0.3, 0.8 * left / self.speed)))
            clean = self._pour_here() and clean
            self._eat_if_tired()
            self._leave_precise()
            self._locate()
        raise CannotWater("浇着浇着走不动了")
