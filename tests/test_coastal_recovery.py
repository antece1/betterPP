"""海岸巡逻走丢了怎么回来：平滑掉头、M 地图返岸、去别人家再回来的自动复位。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from coast_world import CoastWorld

from betterpp import coastal_fishing as cf
from betterpp import map_return
from betterpp import position_reset as pr
from betterpp.daily import TextLine
from betterpp.fish_aim import FishCtx
from betterpp.maa_runtime import MaaRuntime


class NoText:
    def lines(self, _frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        return []


def patrol(
    monkeypatch: pytest.MonkeyPatch, world: CoastWorld, seconds: float, **options: object
) -> tuple[cf.CoastalFishing, list[str]]:
    monkeypatch.setattr(cf, "segment_coastal_scene", lambda _f, **_k: world.masks())
    monkeypatch.setattr(cf, "detect_fish_shadows", lambda *_a, **_k: [])
    monkeypatch.setattr(cf.fish_models, "models_ready", lambda *_a: "")
    logs: list[str] = []
    end = world.t + seconds
    opts = cf.CoastalOptions(**options)  # type: ignore[arg-type]
    bot = cf.CoastalFishing(
        opts, world, lambda: world.t > end, logs.append, None, world.sleep, world.clock, reader=NoText()
    )
    ctx = bot.ctx
    ctx.ensure_rod_equipped = lambda *_a, **_k: True  # type: ignore[method-assign]
    ctx.is_idle_hud = lambda _b: True  # type: ignore[method-assign]
    ctx.catch_bubble = lambda _b: False  # type: ignore[method-assign]
    ctx.stamina_toast = lambda *_a, **_k: False  # type: ignore[method-assign]
    monkeypatch.setattr(bot, "_return_via_map", lambda: None)
    return bot, logs


def shore(x: float = 1100, y: float = 1500) -> CoastWorld:
    world = CoastWorld((3000, 3000), (x, y))
    world.sea[:, :1000] = 255
    return world


# ------------------------------------------------------------ 平滑掉头


def test_smooth_turn_flips_the_sea_side(monkeypatch: pytest.MonkeyPatch) -> None:
    world = shore()
    bot, _ = patrol(monkeypatch, world, 30)
    assert bot.smooth_turn_around("left", label="尽头") == ("right", True)
    assert abs(abs(np.degrees(world.yaw)) - 180) < 45  # 剩下的角度接着走时会修正


def test_smooth_turn_undoes_its_yaw_when_it_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    world = shore(2500)  # 周围都看不到海
    bot, _ = patrol(monkeypatch, world, 30)
    assert bot.smooth_turn_around("left", label="尽头") == ("left", False)
    assert abs(np.degrees(world.yaw)) < 0.5


def test_second_quick_stall_skips_the_smooth_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    bot, _ = patrol(monkeypatch, shore(), 30)
    calls: list[str] = []
    monkeypatch.setattr(bot, "smooth_turn_around", lambda *_a, **_k: calls.append("smooth") or ("right", True))
    monkeypatch.setattr(bot, "turn_around", lambda side, recovery_level: calls.append(f"hard{recovery_level}") or side)
    bot._turn_with_smooth_fallback("left")
    bot.walk_time += 2.0
    bot._turn_with_smooth_fallback("right")
    assert calls == ["smooth", "hard1"]


# ------------------------------------------------------------ 卡住判断


def test_progress_watch_sees_pinned_and_walking() -> None:
    world = shore(2000)
    dry = np.zeros((720, 1280), np.uint8)
    watch = cf.ProgressWatch()
    frame = world.grab()
    assert frame is not None
    assert any(watch.stuck(frame, dry, t) for t in (0.0, 0.7, 1.4, 2.1, 2.8))
    watch.clear()
    world.key_down(0x57)
    start = world.t
    for _ in range(6):
        world.sleep(0.2)
        frame = world.grab()
        assert frame is not None
        assert not watch.stuck(frame, dry, (world.t - start) * 3)


# ------------------------------------------------------------ 自动复位什么时候用


def test_reset_when_started_inland(monkeypatch: pytest.MonkeyPatch) -> None:
    world = shore(2600)
    bot, logs = patrol(monkeypatch, world, 30, auto_reset=True)
    calls: list[str | None] = []

    def recover(_rt: object, *, star_code: str | None, **_kw: object) -> bool:
        calls.append(star_code)
        world.x, world.y = 1100, 1500
        return True

    monkeypatch.setattr(cf, "recover_position", recover)
    bot.run()
    assert calls == [None] and bot.resets == 1, logs
    assert world.sea_distance() < 400 and not world.down


def test_reset_only_once_until_a_catch(monkeypatch: pytest.MonkeyPatch) -> None:
    """太久没钓到：复位一次、重新计时；再超时就停下。"""
    world = shore()
    bot, logs = patrol(monkeypatch, world, 600, auto_reset=True, no_catch_stop_min=1, reset_code="usa-abcd1234")
    monkeypatch.setattr(bot.limits, "no_catch_min", 0.1)
    calls: list[str | None] = []
    monkeypatch.setattr(cf, "recover_position", lambda _rt, *, star_code, **_kw: calls.append(star_code) or True)
    bot.run()
    assert calls == ["USA-ABCD1234"], logs
    assert "没钓到鱼" in bot.stop_reason


def test_failed_reset_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    bot, _ = patrol(monkeypatch, shore(2600), 30, auto_reset=True)
    monkeypatch.setattr(cf, "recover_position", lambda *_a, **_k: False)
    bot.run()
    assert "复位没成" in bot.stop_reason


def test_no_reset_unless_turned_on(monkeypatch: pytest.MonkeyPatch) -> None:
    bot, _ = patrol(monkeypatch, shore(2600), 30)
    monkeypatch.setattr(cf, "recover_position", lambda *_a, **_k: pytest.fail("没开就不该去别人家"))
    bot.run()
    assert "附近没找到海岸" in bot.stop_reason


def test_bad_star_code_is_reported_before_starting(monkeypatch: pytest.MonkeyPatch) -> None:
    bot, _ = patrol(monkeypatch, shore(), 30, auto_reset=True, reset_code="hello")
    bot.run()
    assert "星空码不对" in bot.stop_reason


# ------------------------------------------------------------ 复位流程：假的游戏界面

BLANK = np.zeros((720, 1280, 3), np.uint8)


def line(text: str, x: int, y: int) -> TextLine:
    return TextLine(text, (x - 20, y - 8, 40, 16))


class Game(MaaRuntime):
    """好友名单、拜访、回家的界面：点哪里、按什么键，界面就变成什么。"""

    def __init__(self, friends: int, accepts: int | None) -> None:
        self.t = 0.0
        self.events: list[str] = []
        super().__init__(self, NoText(), lambda: False, lambda m: self.events.append(f"log:{m}"))  # type: ignore[arg-type]
        self.friends, self.accepts = friends, accepts
        self.state = "world"
        self.offset = 60  # 名单记着上次翻到的地方
        self.selected = -1
        self.toast_until = 0.0
        self.visited: list[int] = []

    # 时间、画面
    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds

    def capture(self) -> np.ndarray:
        self.t += 0.05
        frame = BLANK.copy()
        y = 135 + self.selected * 94 - self.offset
        if self.state == "friends" and self.selected >= 0 and 110 <= y <= 620:
            cv2.rectangle(frame, (18, y - 9), (32, y + 9), (40, 200, 240), -1)
        return frame

    def is_main_hud(self, _frame: np.ndarray) -> bool:
        return self.state in ("world", "away", "home")

    def _lines(self) -> list[TextLine]:
        out: list[TextLine] = []
        if self.state == "phone":
            out += [line("星湾", 200, 300), line("问田", 300, 300), line("友呼", 400, 400)]
        if self.state == "friends":
            out += [line("星空好友", 330, 45), line("互动", 1140, 660)]
            for i in range(self.friends):
                y = 135 + i * 94 - self.offset
                if 100 <= y <= 640:
                    out += [line(f"好友{i}号", 200, y - 12), line("在线", 200, y + 14)]
        if self.state == "friends" and self.t < self.toast_until:
            out.append(line("对方已关闭访问权限", 640, 200))
        if self.state == "menu":
            out += [line("拜访星球", 1140, 400)]
        if self.state == "arriving":
            out += [line("Esc", 1100, 40), line("跳过", 1160, 40)]
        if self.state in ("away", "confirm"):
            out.append(line("回家", 815, 70))
        if self.state == "confirm":
            out += [line("确认回家吗？", 640, 300), line("确认", 750, 450)]
        return out

    def ocr(self, roi: tuple[int, int, int, int] = (0, 0, 1280, 720), frame: object = None) -> list[TextLine]:
        x, y, w, h = roi
        return [t for t in self._lines() if x <= t.center[0] < x + w and y <= t.center[1] < y + h]

    # 操作
    def click(self, x: float, y: float, post_delay: float = 0.45, hold_alt: bool = False) -> bool:
        self.t += post_delay
        if self.state == "phone" and (x, y) == (400, 352):
            self.state = "friends"
        elif self.state == "friends" and x == 200:
            self.selected = round((y + self.offset - 135) / 94)
        elif self.state == "friends" and x == 1140:
            self.state = "menu"
        elif self.state == "menu":
            self.visited.append(self.selected)
            self.state = "arriving" if self.selected == self.accepts else "friends"
            self.toast_until = self.t + 2.0
        elif self.state == "away" and (x, y) == (815, 40):
            assert hold_alt
            self.state = "confirm"
        elif self.state == "confirm" and (x, y) == (750, 450):
            self.state = "home"
        return True

    def press_key(self, vk: int, post_delay: float = 0.4) -> bool:
        self.t += post_delay
        self.state = {"world": "phone", "arriving": "away"}.get(self.state, self.state)
        return True

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int, post_delay: float) -> bool:
        self.t += duration_ms / 1000 + post_delay
        bottom = max(0, (self.friends - 6) * 94)
        self.offset = min(bottom, max(0, self.offset + y1 - y2))
        return True

    def hold_key(self, direction: str, seconds: float) -> bool:
        self.events.append(f"{direction}{seconds}")
        return True

    def camera(self, dx: int, dy: int) -> bool:
        self.events.append(f"yaw{dx}")
        return True


def test_reset_scrolls_to_a_friend_who_lets_us_in() -> None:
    """名单从头开始试，前面的都不让进就往下翻；到了就回家、走下码头、转向海岸。"""
    game = Game(friends=9, accepts=7)
    assert pr.recover_position(game, for_fishing=True), game.events
    assert game.visited == list(range(8)) and game.state == "home"
    moves = [e for e in game.events if not e.startswith("log:")]
    assert moves == ["backward2.0", "right0.7", "backward2.5", "right2.0", "forward1.0", "yaw240", "yaw240", "yaw240"]


def test_reset_gives_up_at_the_end_of_the_list() -> None:
    game = Game(friends=6, accepts=None)
    assert not pr.recover_position(game, for_fishing=True)
    assert game.visited == list(range(6))


def test_reset_stops_when_time_is_up() -> None:
    game = Game(friends=9, accepts=8)
    assert not pr.recover_position(game, expired=lambda: game.t > 20, for_fishing=True)
    assert game.state != "home"


# ------------------------------------------------------------ M 地图返岸


def planet_map() -> np.ndarray:
    """左边是海，人在陆地上、朝北。"""
    frame = np.full((720, 1280, 3), (90, 170, 120), np.uint8)
    frame[:, :450] = (200, 150, 40)
    arrow = np.array([[600, 288], [592, 312], [608, 312]], np.int32)
    cv2.fillPoly(frame, [arrow], (10, 120, 250))
    return frame


def test_map_finds_player_heading_and_nearest_sea() -> None:
    frame = planet_map()
    at = map_return.detect_map_player_arrow(frame)
    assert at is not None and abs(at[0] - 600) < 3
    heading = map_return.estimate_map_player_heading_deg(frame, at)
    assert heading is not None and min(heading, 360 - heading) < 12
    bearing = map_return.find_nearest_map_coast_bearing(frame, at)
    assert bearing is not None and bearing["direction"] == "west"


def test_map_return_walks_to_the_sea(monkeypatch: pytest.MonkeyPatch) -> None:
    world = shore(1700)

    class MapGame(MaaRuntime):
        map_open = False

        def capture(self) -> np.ndarray:
            if self.map_open:
                return planet_map()
            frame = world.grab()
            assert frame is not None
            return frame

        def ocr(self, roi: tuple[int, int, int, int] = (0, 0, 1280, 720), frame: object = None) -> list[TextLine]:
            return [line("区域负荷显示", 1000, 40)] if self.map_open and roi == map_return.MAP_HEADER_ROI else []

        def press_key(self, vk: int, post_delay: float = 0.4) -> bool:
            assert vk == map_return.VK_M
            self.map_open = not self.map_open
            return True

    game = MapGame(world, NoText(), lambda: False, lambda _m: None, world.sleep, world.clock)  # type: ignore[arg-type]
    ctx = FishCtx(world, lambda: False, lambda _m: None, None, world.sleep, world.clock)
    side, ok, _ = map_return.return_to_coast_via_map(
        game,
        ctx,
        player_name=None,
        segment_fn=lambda _f, **_k: world.masks()[0],
        surf_fn=lambda _f, oc: oc,
        side_fn=cf.detect_ocean_side,
    )
    assert ok and side in ("left", "right")
    assert world.sea_distance() < 400 and not world.down and not game.map_open
