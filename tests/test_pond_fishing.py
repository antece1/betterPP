"""鱼塘巡逻钓鱼：用一张俯视的假地图（白线、水面、鱼）跑整个流程，走路和转镜头都真的会动。"""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
import pytest

from betterpp import pond_fishing as pf
from betterpp import pond_vision as pv
from betterpp.fish_aim import MOVE_KEYS, AimResult, CastOutcome, FishShadow

LINE, WATER, PIER = 1, 2, 3
WALK_PX_S = 190.0
CAM_PX_PER_DEG = 9.0
SIZE = 2600
KEY_DIR = {
    MOVE_KEYS["forward"]: (0.0, -1.0),
    MOVE_KEYS["backward"]: (0.0, 1.0),
    MOVE_KEYS["left"]: (-1.0, 0.0),
    MOVE_KEYS["right"]: (1.0, 0.0),
}


def fish(cx: float, cy: float) -> FishShadow:
    return FishShadow(cx, cy, 600, 80.0, (int(cx) - 20, int(cy) - 10, 40, 20), math.hypot(cx - 640, cy - 420))


class World:
    """俯视的假鱼塘：角色固定在画面 (640,450)，世界跟着镜头转。水面走不进去。"""

    def __init__(self, line: list[tuple[int, int]], *, closed: bool = False, water: tuple[int, int, int, int]) -> None:
        self.cls = np.zeros((SIZE, SIZE), np.uint8)
        x0, y0, x1, y1 = water
        self.cls[y0:y1, x0:x1] = WATER
        cv2.polylines(self.cls, [np.array(line, np.int32)], closed, LINE, 26)
        rng = np.random.default_rng(1)
        noise = cv2.resize(rng.integers(40, 200, (SIZE // 8, SIZE // 8), np.uint8), (SIZE, SIZE))
        self.tex = cv2.merge([noise, noise, noise])
        self.x, self.y = map(float, line[0])
        self.heading = math.degrees(math.atan2(line[1][0] - line[0][0], line[0][1] - line[1][1]))
        self.fish: list[tuple[float, float]] = []
        self.keys: set[int] = set()
        self.t = 0.0
        self.track: list[tuple[float, float]] = []
        self.yaw_total = 0.0
        self.released = False

    def matrix(self) -> np.ndarray:
        """世界坐标 → 画面坐标。"""
        a = math.radians(-self.heading)
        c, s = math.cos(a), math.sin(a)
        return np.array(
            [
                [c, -s, 640 - c * self.x + s * self.y],
                [s, c, 450 - s * self.x - c * self.y],
            ]
        )

    def sleep(self, seconds: float) -> None:
        self.t += seconds
        vx = sum(KEY_DIR[k][0] for k in self.keys if k in KEY_DIR)
        vy = sum(KEY_DIR[k][1] for k in self.keys if k in KEY_DIR)
        n = math.hypot(vx, vy)
        if n:
            a = math.radians(self.heading)
            d = WALK_PX_S * seconds / n
            nx = self.x + (vx * math.cos(a) - vy * math.sin(a)) * d
            ny = self.y + (vx * math.sin(a) + vy * math.cos(a)) * d
            if self.cls[int(ny), int(nx)] not in (WATER, PIER):
                self.x, self.y = nx, ny
            self.track.append((self.x, self.y))

    # FishIO
    def grab(self) -> np.ndarray:
        self.sleep(0.03)
        return cv2.warpAffine(self.tex, self.matrix(), (1280, 720))

    def move_relative(self, dx: int, dy: int) -> bool:
        self.heading += dx / CAM_PX_PER_DEG
        self.yaw_total += abs(dx) / CAM_PX_PER_DEG
        return True

    def key_down(self, vk: int) -> bool:
        self.keys.add(vk)
        return True

    def key_up(self, vk: int) -> None:
        self.keys.discard(vk)

    def press_key(self, vk: int) -> bool:
        return True

    def hold_key(self, vk: int, seconds: float) -> bool:
        return True

    def left_down(self) -> bool:
        return True

    def left_up(self) -> None:
        pass

    def click(self, x: int, y: int) -> bool:
        return True

    def release_all(self) -> None:
        self.keys.clear()
        self.released = True

    # 识别
    def scene(self, _frame: np.ndarray, *, refine_white_line: bool = True) -> pv.PondScene:
        view = cv2.warpAffine(self.cls, self.matrix(), (1280, 720), flags=cv2.INTER_NEAREST)
        line = np.where(view == LINE, 255, 0).astype(np.uint8)
        water = np.where(view == WATER, 255, 0).astype(np.uint8)
        return pv.PondScene(line, water, int(np.count_nonzero(line)), int(np.count_nonzero(water)))

    def shadows(self, _frame: np.ndarray, **_kw: object) -> list[FishShadow]:
        m = self.matrix()
        out = []
        for wx, wy in self.fish:
            x, y = m @ np.array([wx, wy, 1.0])
            if 40 < x < 1240 and 70 < y < 590:
                out.append(fish(float(x), float(y)))
        return sorted(out, key=lambda f: f.dist_to_player)


Make = Callable[..., tuple[pf.PondFishing, list[str]]]


@pytest.fixture
def make(monkeypatch: pytest.MonkeyPatch) -> Make:
    def build(world: World, *, limit_s: float = 120.0, **options: object) -> tuple[pf.PondFishing, list[str]]:
        logs: list[str] = []
        bot = pf.PondFishing(
            pf.PondOptions(**options),  # type: ignore[arg-type]
            world,
            lambda: world.t > limit_s,
            logs.append,
            None,
            world.sleep,
            lambda: world.t,
        )
        monkeypatch.setattr(pf, "segment_pond", world.scene)
        monkeypatch.setattr(pf, "detect_inland_fish_shadows", world.shadows)
        monkeypatch.setattr(pf.fish_models, "models_ready", lambda _need: "")
        monkeypatch.setattr(pf.ReticleVision, "ready", property(lambda _s: True))
        ctx = bot.ctx
        ctx.ensure_rod_equipped = lambda *a, **k: True  # type: ignore[method-assign]
        ctx.is_idle_hud = lambda _b: True  # type: ignore[method-assign]
        ctx.catch_bubble = lambda _b: False  # type: ignore[method-assign]
        ctx.stamina_toast = lambda _b, ocr=False: False  # type: ignore[method-assign]
        return bot, logs

    return build


def caught(world: World, monkeypatch: pytest.MonkeyPatch, aims: list[AimResult] | None = None) -> list[FishShadow]:
    """瞄准直接成功（aims 给了就先按它来），钓到就把那条鱼从地图上拿走。返回每次瞄的鱼。"""
    targets: list[FishShadow] = []
    script = list(aims or [])

    def aim(ctx: object, _reticle: object, *, initial_target: FishShadow, **_kw: object) -> AimResult:
        targets.append(initial_target)
        world.sleep(1.0)
        if script:
            return script.pop(0)
        return AimResult("hit_cast", None, (round(initial_target.cx), round(initial_target.cy)))

    def reel(ctx: object, **_kw: object) -> CastOutcome:
        world.sleep(5.0)
        inv = cv2.invertAffineTransform(world.matrix())
        at = inv @ np.array([targets[-1].cx, targets[-1].cy, 1.0])
        world.fish.remove(min(world.fish, key=lambda f: math.dist(f, at)))
        return CastOutcome("caught")

    monkeypatch.setattr(pf, "aim_and_cast_reticle", aim)
    monkeypatch.setattr(pf, "finish_cast_and_reel", reel)
    return targets


SQUARE = [(1900, 2000), (1900, 900), (700, 900), (700, 2000)]
POND = (760, 960, 1840, 1940)


def off_line(world: World, line: list[tuple[int, int]], closed: bool) -> float:
    pts = np.array(line, np.int32).reshape(-1, 1, 2)
    track = world.track
    if closed:
        return max(abs(cv2.pointPolygonTest(pts, p, True)) for p in track)
    loop = np.concatenate([pts, pts[-2:0:-1]])  # 走过去再走回来 = 没有面积的闭合线
    return max(abs(cv2.pointPolygonTest(loop, p, True)) for p in track)


def test_walks_a_loop_around_the_pond(make: Make) -> None:
    """一圈四个直角弯：一直贴着白线走，一个角都不丢。"""
    world = World(SQUARE, closed=True, water=POND)
    bot, logs = make(world, limit_s=70.0)
    bot.run()
    assert bot.stop_reason == "", logs
    xs, ys = zip(*world.track, strict=True)
    assert min(xs) < 760 and max(xs) > 1840 and min(ys) < 960 and max(ys) > 1940
    assert off_line(world, SQUARE, True) < 75
    assert bot.turnarounds == 0 and world.released and not world.keys


def test_turns_around_at_the_end_or_stops(make: Make) -> None:
    line = [(1900, 2000), (1900, 1300)]
    world = World(line, water=(1200, 1200, 1850, 2100))
    bot, logs = make(world, limit_s=40.0)
    bot.run()
    assert bot.turnarounds >= 2, logs
    assert off_line(world, line, False) < 110

    world = World(line, water=(1200, 1200, 1850, 2100))
    bot, _ = make(world, limit_s=40.0, turn_at_end=False)
    bot.run()
    assert "尽头" in bot.stop_reason and bot.turnarounds == 0


def test_catches_fish_then_returns_to_line(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    """一群两条接着钓，钓完回到白线上再往前，钓够三条停下。"""
    world = World(SQUARE, closed=True, water=(760, 960, 1780, 1940))
    world.fish = [(1700.0, 1500.0), (1690.0, 1440.0), (1400.0, 1060.0)]
    targets = caught(world, monkeypatch)
    bot, logs = make(world, max_catches=3)
    bot.run()
    assert bot.catches == 3 and bot.casts == 3, logs
    assert "设定的条数" in bot.stop_reason
    assert len(targets) == 3 and all(t.dist_to_player < 400 for t in targets)
    assert off_line(world, SQUARE, True) < 130


def test_out_of_range_fish_is_retried_once_closer(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(SQUARE, closed=True, water=POND)
    world.fish = [(1640.0, 1500.0)]
    far = AimResult("cancelled", None, cancel_reason="out_of_range")
    targets = caught(world, monkeypatch, [far])
    bot, logs = make(world, max_catches=1)
    bot.run()
    assert bot.catches == 1 and len(targets) == 2, logs
    assert targets[1].dist_to_player < targets[0].dist_to_player
    assert any("走近了刚才够不着的" in m for m in logs)


def test_stops_when_nothing_bites_or_no_line(make: Make) -> None:
    world = World(SQUARE, closed=True, water=POND)
    bot, _ = make(world, no_catch_stop_min=1)
    bot.run()
    assert "1 分钟" in bot.stop_reason and world.t < 80

    world = World(SQUARE, closed=True, water=POND)
    world.cls[world.cls == LINE] = 0
    bot, _ = make(world)
    bot.run()
    assert "没找到白线" in bot.stop_reason


def test_fish_behind_grass_is_ignored(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    """隔着草地的另一个水塘里的鱼不抛。"""
    world = World(SQUARE, closed=True, water=(760, 960, 1000, 1940))
    world.cls[1300:1700, 2120:2500] = WATER
    world.fish = [(2160.0, 1500.0)]
    targets = caught(world, monkeypatch)
    bot, _ = make(world, limit_s=12.0)
    bot.run()
    assert not targets


def scripted(monkeypatch: pytest.MonkeyPatch, fish_dist: float | None, ripple: bool) -> float | None:
    """第几秒判断鱼游走了（一直没判断 = None）。"""
    water = np.full((720, 1280), 255, np.uint8)
    monkeypatch.setattr(pf, "segment_pond", lambda _f, **_k: pv.PondScene(water, water, 0, int(water.size)))
    monkeypatch.setattr(pf, "detect_inland_bobber", lambda *_a: None)
    monkeypatch.setattr(pf, "detect_inland_bobber_ripple", lambda _f, _w, _c: ripple and 2.0 < now[0] < 2.6)
    near = [] if fish_dist is None else [fish(600 + fish_dist, 300.0)]
    monkeypatch.setattr(pf, "detect_inland_fish_shadows", lambda *_a, **_k: near)
    now = [0.0]
    check = pf.make_escape_check((600, 300))
    rng = np.random.default_rng(0)
    while now[0] < 18.0:
        if check(rng.integers(0, 255, (720, 1280, 3), np.uint8), now[0]):
            return now[0]
        now[0] += 0.1
    return None


def test_escape_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """鱼在浮漂边上就等；游远了提前收竿；碰过钩（水波纹）以后不再提前收。"""
    assert scripted(monkeypatch, 40.0, False) is None
    gone = scripted(monkeypatch, 420.0, False)
    assert gone is not None and gone < 14.0
    assert scripted(monkeypatch, 420.0, True) is None
