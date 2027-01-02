"""去好友家浇花：假的星球（一张大地图 + 人 + 视角），走一遍看有没有浇全、有没有走出花田。"""

from __future__ import annotations

import math
from datetime import date

import cv2
import numpy as np
import pytest

from betterpp import water_flowers as wf
from betterpp.config import AppConfig, WaterConfig
from betterpp.daily import TextLine
from betterpp.friend_gift import Friend

SIZE = 2400
CENTER = (1400, 1000)  # 地图打开时画面正中间对着的地方
FIELDS = ((500, 1100, 142, 130), (500, 1250, 142, 136))


def _planet() -> np.ndarray:
    rng = np.random.default_rng(3)
    noise = rng.integers(70, 150, (SIZE // 12, SIZE // 12), np.uint8)
    gray = cv2.resize(noise, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    img = cv2.merge([gray, gray, gray])
    soil = cv2.cvtColor(np.uint8([[[11, 160, 160]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    for x, y, w, h in FIELDS:
        cv2.rectangle(img, (x - 9, y - 9), (x + w + 9, y + h + 9), (70, 90, 90), -1)
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), soil, -1)
        for i in range(0, w, 5):
            img[[y - 6, y + h + 5], x + i : x + i + 2] = 235
        for i in range(0, h, 5):
            img[y + i : y + i + 2, [x - 6, x + w + 5]] = 235
    cv2.rectangle(img, (800, 1100), (940, 1230), soil, -1)  # 没有雪花边的棕色地，不该去
    return img


PLANET = _planet()


class Game:
    """scene：walk / map / precise。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, config: WaterConfig, yaw: float = 30.0) -> None:
        self.scene = "walk"
        self.x, self.y, self.yaw, self.heading = 1000.0, 900.0, yaw, yaw
        self.speed = 42.0
        self.turn_px = 11.0
        self.pan = CENTER
        self.tool = "空手"
        self.wheel: list[int] | None = None
        self.slots = {200: wf.BUCKET, 160: "铲子"}
        self.chosen = wf.ONLY_WATER
        self.locked = False  # True = 怎么按都选不到「只浇水」
        self.held: set[int] = set()
        self.pouring = False
        self.bad_pours = 0
        self.outside = 0
        self.wet: set[tuple[int, int]] = set()
        self.dry_wall: tuple[float, float, float, float] | None = None
        self.logs: list[str] = []
        self.now = 0.0
        self.job = wf.WaterFlowers(
            config, self, self, lambda: False, self.logs.append,  # type: ignore[arg-type]
            sleep=self.sleep, clock=lambda: self.now, today=lambda: date(2027, 1, 1),
        )  # fmt: skip
        monkeypatch.setattr(self.job.screen, "read", self.read)

    # 人
    def advance(self, vk: int, seconds: float) -> None:
        for _ in range(max(1, round(seconds / 0.05))):
            self.heading = (self.yaw + wf.KEY_ANGLE[vk]) % 360
            turn = math.radians(self.heading)
            x = self.x + math.sin(turn) * self.speed * 0.05
            y = self.y - math.cos(turn) * self.speed * 0.05
            wall = self.dry_wall
            if wall is None or not (wall[0] < x < wall[2] and wall[1] < y < wall[3]):
                self.x, self.y = x, y
            self.pour()

    def pour(self) -> None:
        if not self.pouring:
            return
        if not any(x <= self.x <= x + w and y <= self.y <= y + h for x, y, w, h in FIELDS):
            self.outside += 1
        for dx in range(-11, 12, 2):
            for dy in range(-7, 8, 2):
                self.wet.add((round((self.x + dx) / 4), round((self.y + dy) / 4)))

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        for vk in self.held & set(wf.KEY_ANGLE):
            self.advance(vk, seconds)

    # 画面
    def grab(self) -> np.ndarray:
        frame = np.zeros((720, 1280, 3), np.uint8)
        if self.scene != "map":
            return frame
        left, top = self.pan[0] - wf.VIEW_CENTER[0], self.pan[1] - wf.VIEW_CENTER[1]
        frame[:] = PLANET[top : top + 720, left : left + 1280]
        turn = math.radians(self.heading)
        ahead, side = np.array([math.sin(turn), -math.cos(turn)]), np.array([math.cos(turn), math.sin(turn)])
        at = np.array([self.x - left, self.y - top])
        tri = np.array([at + ahead * 11, at + side * 12, at - side * 12]).round().astype(np.int32)
        cv2.fillPoly(frame, [tri], (20, 125, 250))
        return frame

    def read(self, roi: tuple[int, int, int, int] = (0, 0, 1280, 720), frame: object = None) -> list[TextLine]:
        def t(text: str, x: int, y: int) -> TextLine:
            return TextLine(text, (x - 20, y - 10, 40, 20))

        out = []
        if self.wheel is not None:
            angle = math.degrees(math.atan2(self.wheel[0], -self.wheel[1])) % 360
            out = [t(name, 640, 300) for a, name in self.slots.items() if abs(a - angle) < 15]
        elif self.scene == "map":
            out = [t("甲星", 60, 40), t("区域负荷显示", 1000, 40)]
        elif self.scene == "precise":
            out = [t("精准种植", 130, 40), t(self.chosen, 520, 575)]
        else:
            out = [t("回家", 800, 73)]
        x, y, w, h = roi
        return [o for o in out if x <= o.center[0] < x + w and y <= o.center[1] < y + h]

    def lines(self, _frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        return []

    # 操作
    def press_key(self, vk: int) -> bool:
        if vk == 0x4D:
            self.scene, self.pan = ("walk", CENTER) if self.scene == "map" else ("map", CENTER)
        elif vk == wf.VK_T and self.tool == wf.BUCKET:
            self.scene = "walk" if self.scene == "precise" else "precise"
        elif vk == wf.VK_ESCAPE and self.scene != "walk":
            self.scene = "walk"
        elif vk == wf.VK_3 and not self.locked:
            self.chosen = wf.ONLY_WATER
        return True

    def hold_key(self, vk: int, seconds: float) -> bool:
        assert self.scene == "walk"
        self.advance(vk, seconds)
        return True

    def key_down(self, vk: int) -> bool:
        self.held.add(vk)
        if vk == wf.VK_TAB:
            self.wheel = [0, 0]
        return True

    def key_up(self, vk: int) -> None:
        self.held.discard(vk)
        if vk == wf.VK_TAB and self.wheel is not None:
            names = [o.text for o in self.read()]
            self.tool = names[0] if names else self.tool
            self.wheel = None

    def move_relative(self, dx: int, dy: int) -> bool:
        if self.wheel is not None:
            self.wheel = [self.wheel[0] + dx, self.wheel[1] + dy]
        else:
            self.yaw = (self.yaw + dx / self.turn_px) % 360
        return True

    def left_down(self) -> bool:
        self.pouring = True
        if self.scene != "precise" or self.chosen != wf.ONLY_WATER:
            self.bad_pours += 1
        return True

    def left_up(self) -> None:
        self.pouring = False

    def drag(self, x0: int, y0: int, x1: int, y1: int, seconds: float) -> bool:
        # 拖得比鼠标少一点，两边有尽头
        x = self.pan[0] - round((x1 - x0) * 0.93)
        y = self.pan[1] - round((y1 - y0) * 0.93)
        self.pan = min(SIZE - 700, max(660, x)), min(SIZE - 500, max(400, y))
        return True

    def scroll(self, *_args: object) -> bool:
        return True

    def click(self, x: int, y: int) -> bool:
        return True

    def watered(self, field: tuple[int, int, int, int]) -> float:
        x, y, w, h = field
        cells = [(i, j) for i in range(x // 4 + 3, (x + w) // 4 - 2) for j in range(y // 4 + 3, (y + h) // 4 - 2)]
        return sum(c in self.wet for c in cells) / len(cells)


@pytest.mark.parametrize("yaw", [30.0, 200.0])
def test_finds_both_fields_and_waters_all_of_them(monkeypatch: pytest.MonkeyPatch, yaw: float) -> None:
    g = Game(monkeypatch, WaterConfig(names="甲"), yaw)
    why = g.job._water([])
    assert why == "", g.logs
    assert min(g.watered(f) for f in FIELDS) > 0.97
    assert not g.bad_pours and not g.outside and g.scene == "walk" and not g.held and not g.pouring


def test_walks_around_an_obstacle(monkeypatch: pytest.MonkeyPatch) -> None:
    g = Game(monkeypatch, WaterConfig(names="甲", fields=1, lanes=2), 0.0)
    g.dry_wall = (700, 1000, 760, 1230)
    g.x, g.y = 1000.0, 1180.0
    assert g.job._water([]) == "" and not g.bad_pours


def test_never_clicks_when_something_else_is_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    """选着铲子或肥料、换不回来：一下左键都不按。"""
    g = Game(monkeypatch, WaterConfig(names="甲"))
    g.chosen, g.locked = "万能肥", True
    assert wf.ONLY_WATER in g.job._water([]) and not g.wet and not g.bad_pours


def test_looks_through_the_wheel_for_the_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    g = Game(monkeypatch, WaterConfig(names="甲"))
    g.slots = {200: "铲子", 80: wf.BUCKET}
    g.job._take_bucket()
    assert g.tool == wf.BUCKET
    g.slots = {200: "铲子"}
    with pytest.raises(wf.CannotWater, match="洒水桶"):
        g.job._take_bucket()


def test_says_when_there_are_fewer_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    g = Game(monkeypatch, WaterConfig(names="甲", fields=3, lanes=1))
    assert "只找到 2 块" in g.job._water([])


def test_remembers_who_was_watered_today(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = WaterConfig(names="甲，乙", return_home=False)
    g = Game(monkeypatch, cfg)
    visited: list[str] = []
    todo = [Friend("乙", 135)]
    monkeypatch.setattr(g.job, "_water", lambda _r: "")
    monkeypatch.setattr(g.job, "_next_friend", lambda: todo.pop() if todo else None)
    monkeypatch.setattr(g.job, "_visit", lambda f: visited.append(f.name) or "")
    monkeypatch.setattr(g.job, "_return_to_main_hud", lambda: True)
    g.job.run()
    # 人已经在甲家（地图上写着「甲星」），不用再拜访一次
    assert visited == ["乙"] and cfg.given_names == ["甲", "乙"] and g.job.stop_reason == "都浇完了"


def test_needs_a_name(monkeypatch: pytest.MonkeyPatch) -> None:
    g = Game(monkeypatch, WaterConfig())
    g.job.run()
    assert "给谁" in g.job.stop_reason


def test_map_shift_at_the_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    """拖到地图边上动不了：不能当成已经拖过去了。"""
    g = Game(monkeypatch, WaterConfig())
    g.scene = "map"
    frame = g.grab()
    assert wf.map_shift(frame, frame, (300, 0)) == (0.0, 0.0)


def test_green_frame() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert not wf.green_frames(frame)
    cv2.rectangle(frame, (600, 400), (660, 440), (60, 250, 90), 3)
    assert wf.green_frames(frame)


def test_engine_builds_the_job() -> None:
    from betterpp.engine import PATROL_LABELS, _make_patrol, _PatrolIO

    job = _make_patrol("water", AppConfig(), _PatrolIO(None, lambda: None), lambda: False, lambda _: None, None)  # type: ignore[arg-type]
    job.run()
    assert "OCR" in job.stop_reason and "water" in PATROL_LABELS
