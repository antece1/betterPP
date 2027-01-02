"""鱼塘巡逻钓鱼：用一张俯视的假地图（白线、水面、鱼）跑整个流程，走路和转镜头都真的会动。"""

from __future__ import annotations

import math
from collections.abc import Callable
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from betterpp import fish_aim
from betterpp import pond_fishing as pf
from betterpp import pond_vision as pv
from betterpp.fish_aim import MOVE_KEYS, AimResult, CastOutcome, FishShadow
from betterpp.maapetit.inland import lake
from betterpp.maapetit.inland.escape import _make_inland_escape_checker
from betterpp.maapetit.stamina.models import StaminaReady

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
        monkeypatch.setattr(pf, "_load_saved_yaw_px_per_deg", lambda: None)
        monkeypatch.setattr(pf, "_save_yaw_px_per_deg", lambda _v: None)
        monkeypatch.setattr(pf.fish_models, "models_ready", lambda _need: "")
        monkeypatch.setattr(pf.ReticleVision, "ready", property(lambda _s: True))
        ctx = bot.ctx
        ctx.ensure_rod_equipped = lambda *a, **k: True  # type: ignore[method-assign]
        ctx.is_idle_hud = lambda _b: True  # type: ignore[method-assign]
        ctx.catch_bubble = lambda _b: False  # type: ignore[method-assign]
        ctx.stamina_toast = lambda _b, ocr=False: False  # type: ignore[method-assign]
        # 杂点底图上的界面识别没有意义，测的是走路和钓鱼
        bot.watch.popup_cue = lambda _f: False  # type: ignore[method-assign]
        bot.watch.incoming_call = lambda _f: None  # type: ignore[method-assign]
        bot.watch.ensure_stamina = lambda _f, _r: StaminaReady(_f)  # type: ignore[method-assign]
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
    bot, logs = make(world, limit_s=40.0, cross_slopes=False)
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
    assert len(targets) == 3 and all(t.dist_to_player < 460 for t in targets)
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
    world.tex[:] = (60, 120, 60)  # 一片草地，没有像白线的东西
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
    scene = pv.PondScene(water, water, 0, int(water.size))
    monkeypatch.setattr(lake, "detect_inland_bobber", lambda *_a, **_k: None)
    monkeypatch.setattr(lake, "detect_inland_bobber_ripple", lambda *_a, **_k: ripple and 2.0 < now[0] < 2.6)
    near = [] if fish_dist is None else [fish(600 + fish_dist, 300.0)]
    now = [0.0]
    check, _ = _make_inland_escape_checker(
        lambda _f: near, (600, 300), segment_frame=lambda _f: scene, detect_fish_with_water=lambda _f, _w: near
    )
    rng = np.random.default_rng(0)
    while now[0] < 18.0:
        if check(rng.integers(0, 255, (720, 1280, 3), np.uint8), now[0], 0.0):
            return now[0]
        now[0] += 0.1
    return None


def test_escape_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """鱼在浮漂边上就等；游远了很快收竿；碰过钩（水波纹）以后多等很久，鱼一直没回来才收。"""
    assert scripted(monkeypatch, 40.0, False) is None
    gone = scripted(monkeypatch, 420.0, False)
    assert gone is not None and gone < 6.0
    touched = scripted(monkeypatch, 420.0, True)
    assert touched is None or touched > 10.0


# ------------------------------------------------------------ 白线被斜坡隔断


def sloped_loop(shift: int = 0, gap: int = 260) -> World:
    """一圈白线，左右两条长边中间各有一截斜坡没铺白线；shift = 接上的那截往旁边错开多少。"""
    world = World(SQUARE, closed=True, water=POND)
    cls = world.cls
    for x, up in ((1900, True), (700, False)):
        cls[1450 - gap // 2 : 1450 + gap // 2, x - 60 : x + 60] = 0
        if shift:
            rows = slice(950, 1450 - gap // 2) if up else slice(1450 + gap // 2, 1950)
            cls[rows, x - 60 : x + 60] = np.roll(cls[rows, x - 60 : x + 60], shift, axis=1)
    return world


@pytest.mark.parametrize(("shift", "gap"), [(40, 260), (-40, 260), (0, 420), (40, 420)])
def test_crosses_slopes_and_keeps_looping(make: Make, shift: int, gap: int) -> None:
    """两处斜坡都走得过去，一圈绕回来，中间不掉头。短的、直的断口沿线规划自己就跨过去了，长的才用到专门那段。"""
    world = sloped_loop(shift, gap)
    bot, logs = make(world, limit_s=75.0)
    bot.run()
    assert bot.stop_reason == "" and bot.turnarounds == 0, logs
    assert gap < 400 or bot.slopes >= 2, logs
    xs, ys = zip(*world.track, strict=True)
    assert min(xs) < 760 and max(xs) > 1840 and min(ys) < 960 and max(ys) > 1940
    assert off_line(world, SQUARE, True) < 130


def test_slope_line_hidden_until_close(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    """坡挡着，看不见对面的白线：顺着原方向再走一小段就看到了。"""
    world = sloped_loop()
    bot, logs = make(world, limit_s=75.0)
    full = world.scene

    def near_only(frame: np.ndarray, **kw: bool) -> pv.PondScene:
        scene = full(frame, **kw)
        line = scene.white_line_mask.copy()
        if abs(world.y - 1450) < 300:  # 只有站在坡前时才挡着
            line[:240] = 0
        return pv.PondScene(line, scene.water_mask, int(np.count_nonzero(line)), scene.water_px)

    monkeypatch.setattr(pf, "segment_pond", near_only)
    bot.run()
    assert bot.slopes >= 2 and bot.turnarounds == 0, logs


def test_real_end_goes_back_to_the_line(make: Make) -> None:
    """真的到头：往前探一小段没接上，退回来再掉头；每个线头只探一次。"""
    line = [(1900, 2000), (1900, 1300)]
    world = World(line, water=(1200, 1200, 1850, 2100))
    bot, logs = make(world, limit_s=60.0)
    bot.run()
    assert bot.slopes == 0 and bot.turnarounds >= 2, logs
    assert off_line(world, line, False) < 420
    assert sum("退回原来的线头" in m for m in logs) <= bot.turnarounds + 1

    # 关掉就和 MaaPetit 一样，到头直接掉头
    world = World(line, water=(1200, 1200, 1850, 2100))
    bot, logs = make(world, limit_s=40.0, cross_slopes=False)
    bot.run()
    assert bot.turnarounds >= 2 and not any("白线断了" in m for m in logs)


def test_blocked_slope_gives_up(make: Make) -> None:
    """对面看得到白线，中间却走不过去：试一下就退回来掉头，不会一直顶着。"""
    world = sloped_loop()
    world.cls[1400:1500, 1700:2100] = PIER
    bot, logs = make(world, limit_s=45.0)
    bot.run()
    assert any("走不过去" in m for m in logs), logs
    assert bot.turnarounds >= 1 and bot.stop_reason == "", logs
    assert max(y for _, y in world.track) > 1800  # 真的走开了


@pytest.mark.parametrize("gap", [260, 420])  # 短的沿线规划自己跨，长的走斜坡那段
def test_dashes_over_what_walking_cannot_pass(make: Make, monkeypatch: pytest.MonkeyPatch, gap: int) -> None:
    """斜坡上走着顶住了：冲刺半秒就过去，不掉头；过去以后冲刺是关着的。"""
    world = sloped_loop(gap=gap)
    world.cls[1440:1460, 1700:2100] = PIER
    running = [False]
    dashes: list[float] = []
    down, sleep = world.key_down, world.sleep

    def key_down(vk: int) -> bool:
        if vk == 0xA0:  # 左 Shift：按一下切换
            running[0] = not running[0]
            dashes.append(world.t)
        return down(vk)

    def move(seconds: float) -> None:
        if running[0] and world.keys & set(KEY_DIR):  # 冲刺时矮的坎能冲过去
            world.cls[1440:1460, 1700:2100] = 0
            sleep(seconds * 1.7)
            world.cls[1440:1460, 1700:2100] = PIER
            world.t -= seconds * 0.7
        else:
            sleep(seconds)

    monkeypatch.setattr(world, "key_down", key_down)
    monkeypatch.setattr(world, "sleep", move)
    monkeypatch.setattr(lake, "_safe_is_sprinting", lambda *_a, **_k: running[0])
    bot, logs = make(world, limit_s=14.0)
    bot.run()
    assert any("冲刺" in m for m in logs) and not any("挪一点" in m for m in logs), logs
    assert min(y for _, y in world.track) < 1200 and bot.turnarounds == 0, logs
    assert len(dashes) == 2 and 0.4 < dashes[1] - dashes[0] < 0.8 and not running[0]


# ------------------------------------------------------------ 听碰钩声


@pytest.mark.parametrize(
    ("heard_until", "available", "outcome", "cause"),
    [
        (None, True, "miss", "no_knock"),  # 一直没听到：8 秒就收
        (99.0, True, "miss", None),  # 一直在碰钩：画面说鱼游走了也不收，等满咬钩时间
        (None, False, "escaped", None),  # 声音用不了：只看画面
    ],
)
def test_knock_sound(
    monkeypatch: pytest.MonkeyPatch, heard_until: float | None, available: bool, outcome: str, cause: str | None
) -> None:
    clock = [0.0]

    def sleep(s: float) -> None:
        clock[0] += s

    frame = np.zeros((720, 1280, 3), np.uint8)
    io = SimpleNamespace(grab=lambda: frame, left_up=lambda: None, ready=lambda: True, key_up=lambda _v: None)
    ctx = fish_aim.FishCtx(io, lambda: False, lambda _m: None, None, sleep, lambda: clock[0])  # type: ignore[arg-type]
    monkeypatch.setattr(ctx.fish, "is_tool_visible", lambda _f: False)
    monkeypatch.setattr(ctx.fish, "detect_bite", lambda _f: None)
    for name in ("catch_bubble", "is_idle_hud", "stamina_toast", "retract_cast_and_wait"):
        monkeypatch.setattr(ctx, name, lambda *_a, **_k: False)
    monkeypatch.setattr(ctx, "is_cast_line_active", lambda _f: True)
    gate = SimpleNamespace(
        silence_seconds=8.0,
        available=available,
        knocks=lambda: 0 if heard_until is None else 3,
        silent_seconds=lambda: clock[0] if heard_until is None else 0.5,
    )
    res = fish_aim.finish_cast_and_reel(
        ctx,
        bite_timeout=18,
        reel_timeout=10,
        cast_idx=1,
        red_roi=(0, 0, 1280, 720),
        escape_check=lambda _f, t: t > (12.0 if available else 5.0) or (heard_until is not None),
        knock_gate=gate,  # type: ignore[arg-type]
    )
    assert (res.outcome, res.cause) == (outcome, cause)
    assert clock[0] > 17 if heard_until else clock[0] < 12


# ------------------------------------------------------------ 走一步看一眼


def test_looks_standing_still_and_never_reads_while_walking(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    """默认走法：每次截图 W 都是松开的，走路时不读字，两次看鱼隔不到半秒。"""
    world = World(SQUARE, closed=True, water=POND)
    bot, logs = make(world, limit_s=22.0)
    held: list[bool] = []
    reads: list[float] = []
    grab = world.grab

    def watched_grab() -> np.ndarray:
        held.append(ord("W") in world.keys)
        return grab()

    def slow_read(*_a: object) -> None:
        reads.append(world.t)
        world.sleep(2.6)

    monkeypatch.setattr(world, "grab", watched_grab)
    bot.ctx.find_text = slow_read
    bot.run()
    assert len(held) > 50 and not any(held)
    assert reads == []
    assert bot.look_max_s < 0.6, logs
    assert any("沿线看了" in m for m in logs)


@pytest.mark.parametrize("status", ["cancelled", "miss"])
def test_full_bag_is_checked_after_a_failed_cast(make: Make, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    world = World(SQUARE, closed=True, water=POND)
    world.fish = [(1700.0, 1500.0)]
    caught(world, monkeypatch)
    if status == "miss":
        monkeypatch.setattr(pf, "finish_cast_and_reel", lambda *_a, **_k: CastOutcome("miss"))
    else:
        monkeypatch.setattr(
            pf,
            "aim_and_cast_reticle",
            lambda *_a, **_k: AimResult("cancelled", None, cancel_reason="no_reticle"),
        )
    bot, logs = make(world, limit_s=40.0)
    bot.ctx.find_text = lambda _img, _box, text: (1, 1) if text in ("", "背包") else None
    bot.run()
    assert "背包" in bot.stop_reason, logs


# ------------------------------------------------------------ 星星拐角


def near_star(world: World, *stars: tuple[int, int]) -> Callable[[np.ndarray], bool]:
    return lambda _f: any(math.dist((world.x, world.y), s) < 260 for s in stars)


def test_scans_half_a_turn_and_back_at_a_star_corner(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    """走到贴了星星的拐角：朝水那边（拐弯的反方向）转 180 度再转回来，接着按原来的方向绕；没贴的拐角不停。"""
    world = World(SQUARE, closed=True, water=(200, 200, 560, 1200))
    headings: list[float] = []
    bot, logs = make(world, limit_s=40.0)  # 不到第二圈
    monkeypatch.setattr(pf, "_load_saved_yaw_px_per_deg", lambda: CAM_PX_PER_DEG)
    monkeypatch.setattr(pf, "star_nearby", near_star(world, (1800, 1000)))
    turn = bot._turn_view

    def watched(dx: int) -> None:
        turn(dx)
        headings.append(world.heading)

    monkeypatch.setattr(bot, "_turn_view", watched)
    bot.run()
    assert bot.star_scans == 1 and bot.turnarounds == 0, logs
    swing = [h - headings[0] for h in headings]
    assert 150 < max(swing) < 215 and abs(swing[-1]) < 3  # 左拐弯，朝右边转出去再转回来
    assert min(x for x, _ in world.track) < 760  # 转完接着往前绕
    assert off_line(world, SQUARE, True) < 130


def test_catches_fish_seen_only_while_turning(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    """鱼在拐角外侧，转身才看得到：钓上来，回到线上，朝向不乱。"""
    world = World(SQUARE, closed=True, water=(2010, 500, 2500, 1100))
    world.fish = [(2130.0, 930.0)]
    caught(world, monkeypatch)
    seen = world.shadows
    monkeypatch.setattr(world, "shadows", lambda f, **k: seen(f, **k) if bot.star_scans else [])
    monkeypatch.setattr(pf, "detect_inland_fish_shadows", lambda f, **k: world.shadows(f, **k))
    bot, logs = make(world, limit_s=40.0)  # 不到第二圈
    monkeypatch.setattr(pf, "detect_inland_fish_shadows", lambda f, **k: world.shadows(f, **k))
    monkeypatch.setattr(pf, "_load_saved_yaw_px_per_deg", lambda: CAM_PX_PER_DEG)
    monkeypatch.setattr(pf, "star_nearby", near_star(world, (1800, 1000)))
    bot.run()
    assert bot.catches == 1 and bot.star_scans == 1 and bot.turnarounds == 0, logs
    assert min(x for x, _ in world.track) < 760, logs


def test_star_scan_can_be_turned_off(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(SQUARE, closed=True, water=POND)
    bot, _ = make(world, limit_s=30.0, star_scan=False)
    monkeypatch.setattr(pf, "star_nearby", lambda _f: True)
    bot.run()
    assert bot.star_scans == 0
