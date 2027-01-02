"""去好友家放礼物：用假的游戏走一遍流程，画面上的字由状态决定。"""

from __future__ import annotations

from datetime import date, datetime

import cv2
import numpy as np
import pytest

from betterpp import friend_gift as fg
from betterpp.config import AppConfig, GiftConfig
from betterpp.daily import TextLine


class Game:
    """scene：world / phone / list / menu / flying / pier / panel / picked / confirm。"""

    def __init__(self, config: GiftConfig, monkeypatch: pytest.MonkeyPatch, friends: list[str]) -> None:
        self.scene = "world"
        self.away = False
        self.friends = friends
        self.selected = 0
        self.busy: set[str] = set()
        self.boxes = 9
        self.sent: list[str] = []
        self.sends = 0
        self.walked = 0.0
        self.stand_at = 2.0
        self.logs: list[str] = []
        self.now = 0.0
        self.saves = 0
        self.job = fg.FriendGift(
            config, self, self, lambda: False, self.logs.append, self.saved, self.sleep, lambda: self.now,
            today=lambda: date(2027, 1, 1),
        )  # fmt: skip
        monkeypatch.setattr(self.job.screen, "read", self.read)
        monkeypatch.setattr(self.job, "_is_main_hud", lambda _f: self.scene in ("world", "pier"))
        monkeypatch.setattr(self.job, "_is_phone_open", lambda _f: self.scene == "phone")
        monkeypatch.setattr(fg, "selected_y", lambda _f: 135 + 94 * self.selected)
        self.heading: int | None = None  # 赠礼台在视角右边多少（鼠标单位，负 = 左边）；None = 哪都没有
        self.turns: list[tuple[int, int]] = []
        self.keys: list[str] = []
        self.pages: list[list[str]] = []
        self.page = 0
        monkeypatch.setattr(fg, "match_table", self.see_table)
        monkeypatch.setattr(fg, "find_box", lambda _f: (900, 200) if self.boxes else None)

    def saved(self) -> None:
        self.saves += 1

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def texts(self) -> list[TextLine]:
        def t(text: str, x: int, y: int) -> TextLine:
            return TextLine(text, (x - 20, y - 10, 40, 20))

        out: list[TextLine] = []
        if self.scene == "phone":
            out = [t("友呼", 348, 381)]
        elif self.scene in ("list", "menu"):
            out = [t("星空好友", 340, 41), t("互动", 1162, 666)]
            for i, name in enumerate(self.friends):
                out += [t(name, 150, 114 + 94 * i), t("正在家", 155, 162 + 94 * i)]
            if self.scene == "menu":
                out.append(t("拜访星球", 1100, 450))
            if self.scene == "menu" and self.friends[self.selected] in self.busy and self.requested:
                out.append(t("目标星球主人正忙，没有回应拜访请求", 640, 200))
        elif self.scene == "flying":
            out = [t("Esc", 1145, 42), t("跳过", 1216, 41)]
        elif self.scene == "pier":
            out = [t("回家", 800, 73)]
            if self.walked >= self.stand_at:
                out.append(t("放置赠礼", 900, 400))
        elif self.scene in ("panel", "picked"):
            out = [t("·礼物", 900, 50)]
            if self.scene == "picked":
                out += [t("友情惊喜礼盒", 700, 200), t("赠送", 720, 500)]
        elif self.scene == "confirm":
            out = [t("确认回家吗？", 640, 300), t("确认", 750, 450)]
        return out

    requested = False

    def read(self, roi: tuple[int, int, int, int] = fg.PROMPT_ROI, frame: np.ndarray | None = None) -> list[TextLine]:
        x, y, w, h = roi
        return [t for t in self.texts() if x <= t.center[0] < x + w and y <= t.center[1] < y + h]

    def lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        return []

    def grab(self) -> np.ndarray:
        return np.zeros((720, 1280, 3), np.uint8)

    def click(self, x: int, y: int) -> bool:
        if self.scene == "phone" and (x, y) == (348, 333):
            self.scene = "list"
        elif self.scene in ("list", "menu") and x == fg.FRIEND_CLICK_X:
            self.scene, self.selected, self.requested = "list", round((y - 135) / 94), False
        elif self.scene == "list" and y == 666:
            self.scene = "menu"
        elif self.scene == "menu" and y == 450:
            self.requested = True
            if self.friends[self.selected] not in self.busy:
                self.scene = "flying"
        elif self.scene == "panel" and (x, y) == (900, 200):
            self.scene = "picked"
        elif self.scene == "picked" and y == 500:
            self.sends += 1
            self.boxes -= 1
            self.sent.append(self.friends[self.selected])
            self.scene, self.walked = "pier", 0.0
        elif self.scene == "pier" and (x, y) == (800, 73 - fg.HOME_ICON_UP):
            self.scene = "confirm"
        elif self.scene == "confirm" and y == 450:
            self.scene, self.away = "world", False
        return True

    def press_key(self, vk: int) -> bool:
        if vk == fg.VK_F and self.scene == "pier":
            self.scene = "panel"
        elif vk == fg.VK_ESCAPE:
            if self.scene == "flying":
                self.scene, self.away, self.walked = "pier", True, 0.0
            elif self.scene in ("world", "pier"):
                self.scene = "phone"
            else:
                self.scene = "pier" if self.away else "world"
        return True

    def hold_key(self, vk: int, seconds: float) -> bool:
        self.keys.append(chr(vk))
        if self.heading is None or abs(self.heading) < 150:  # 朝着赠礼台走才会走近
            self.walked += seconds
        self.now += seconds
        return True

    def move_relative(self, dx: int, dy: int) -> bool:
        self.turns.append((dx, dy))
        if self.heading is not None:
            self.heading = (self.heading - dx + 3375) % 6750 - 3375  # 转一圈约 6750
        return True

    def see_table(self, _frame: np.ndarray) -> tuple[int, int, int]:
        if self.heading is None or abs(self.heading) > 700:
            return (2, 0, 0)
        return (40, round(640 + self.heading / 1.25), 380)

    def key_down(self, vk: int) -> bool:
        return True

    def key_up(self, vk: int) -> None: ...

    def drag(self, x0: int, y0: int, x1: int, y1: int, seconds: float) -> bool:
        if self.pages:
            self.page = max(0, min(len(self.pages) - 1, self.page + (1 if y1 < y0 else -1)))
            self.friends = self.pages[self.page]
        return True

    def scroll(self, *_args: object) -> bool:
        return True

    def set_clipboard(self, text: str) -> bool:
        return True

    def type_text(self, text: str) -> bool:
        return True


def test_gives_to_several_friends_then_goes_home(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = GiftConfig(max_friends=2)
    g = Game(cfg, monkeypatch, ["甲", "乙", "丙"])
    g.busy = {"甲"}
    g.job.run()
    assert g.sent == ["乙", "丙"] and g.sends == 2 and g.saves == 2
    assert "甲" in g.job.skipped and g.scene == "world"
    assert cfg.given_day == "2027-01-01" and cfg.given_names == ["乙", "丙"]


def test_skips_those_given_today_and_follows_names(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = GiftConfig(max_friends=5, names="乙，丙", given_day="2027-01-01", given_names=["乙"])
    g = Game(cfg, monkeypatch, ["甲", "乙", "丙"])
    g.job.run()
    assert g.sent == ["丙"]
    cfg = GiftConfig(max_friends=1, given_day="2026-12-31", given_names=["甲"])
    g = Game(cfg, monkeypatch, ["甲"])
    g.job.run()
    assert g.sent == ["甲"]  # 换天了，可以再送


def test_stops_without_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    g = Game(GiftConfig(max_friends=3), monkeypatch, ["甲", "乙"])
    g.boxes = 0
    g.job.run()
    assert not g.sends and fg.BOX_NAME in g.job.stop_reason and g.scene == "world"


def test_stops_when_route_never_reaches_stand(monkeypatch: pytest.MonkeyPatch) -> None:
    g = Game(GiftConfig(max_friends=9), monkeypatch, ["甲", "乙", "丙", "丁"])
    g.stand_at = 999
    g.job.run()
    assert list(g.job.skipped) == ["甲", "乙"] and "路线" in g.job.stop_reason and not g.sends


@pytest.mark.parametrize("heading", [0, -1200, 1700, 3300])
def test_looks_around_when_the_route_misses_for_the_table(monkeypatch: pytest.MonkeyPatch, heading: int) -> None:
    """按路线没走到：赠礼台在哪个方向都转得到，再对准走过去，不用乱挪。"""
    g = Game(GiftConfig(), monkeypatch, ["甲"])
    g.heading, g.stand_at = heading, 4.0
    g.job.run()
    assert g.sent == ["甲"]
    assert "S" not in g.keys


def test_raises_camera_then_holds_w_and_a(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认走法：先拉高视角，W 按住 0.6 秒，A 一口气按住 2 秒。旧的默认路线自动换成这个。"""
    g = Game(GiftConfig(route="W0.8 A0.8 W1.5"), monkeypatch, ["甲"])
    g.stand_at = 2.6
    done: list[object] = []
    move, hold = g.move_relative, g.hold_key
    monkeypatch.setattr(g, "move_relative", lambda dx, dy: done.append(dy) or move(dx, dy))
    monkeypatch.setattr(g, "hold_key", lambda vk, s: done.append((chr(vk), s)) or hold(vk, s))
    g.job.run()
    assert g.sent == ["甲"] and done[-2:] == [("W", 0.6), ("A", 2.0)]
    assert sum(done[:-2]) == fg.LIFT  # type: ignore[arg-type]


def test_sweep_gives_up_after_one_circle(monkeypatch: pytest.MonkeyPatch) -> None:
    g = Game(GiftConfig(), monkeypatch, ["甲"])
    g.stand_at = 999
    assert g.job._approach_table() is None and sum(dx for dx, _ in g.turns) == -fg.SWEEP_TURN * fg.SWEEP_LOOKS


def _paste(name: str, scale: float, light: float) -> tuple[np.ndarray, tuple[int, int]]:
    ref = cv2.imdecode(np.fromfile(str(fg.ASSETS / name), np.uint8), cv2.IMREAD_COLOR)
    ref = cv2.resize(ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame = np.full((720, 1280, 3), 120, np.uint8)
    frame[200 : 200 + ref.shape[0], 260 : 260 + ref.shape[1]] = (ref * light).astype(np.uint8)
    x, y = fg.TABLE_REFS[name]
    return frame, (260 + round(x * scale), 200 + round(y * scale))


@pytest.mark.parametrize("name", list(fg.TABLE_REFS))
def test_table_is_recognised_at_other_size_and_light(name: str) -> None:
    frame, (x, y) = _paste(name, 0.8, 0.6)
    spot = fg.find_table(frame)
    assert spot is not None and abs(spot[0] - x) < 15 and abs(spot[1] - y) < 15
    noise = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), np.uint8)
    assert fg.find_table(noise) is None and fg.find_table(np.full((720, 1280, 3), 120, np.uint8)) is None


def test_only_the_numbered_friends_get_gifts(monkeypatch: pytest.MonkeyPatch) -> None:
    """写 1，2，3：按现在名单的顺序送这三位，不受「一次送几位」限制。"""
    cfg = GiftConfig(max_friends=1, names="1，2, 3")
    g = Game(cfg, monkeypatch, ["甲", "乙", "丙", "丁"])
    g.job.run()
    assert g.sent == ["甲", "乙", "丙"] and cfg.known == ["甲", "乙", "丙", "丁"]


def test_named_friend_on_a_later_page_and_a_missing_one(monkeypatch: pytest.MonkeyPatch) -> None:
    g = Game(GiftConfig(names="戊，没这人"), monkeypatch, [])
    g.pages = [["甲", "乙"], ["丙", "丁"], ["丁", "戊"]]
    g.friends = g.pages[0]
    g.job.run()
    assert g.sent == ["戊"] and g.job.skipped == {"没这人": "名单里没找到"}


def test_scan_only_reads_every_page_and_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = GiftConfig(known=["旧的"])
    g = Game(cfg, monkeypatch, [])
    g.pages = [["甲", "乙"], ["乙", "丙"], ["丙", "丁"]]
    g.page, g.friends = 2, g.pages[2]  # 打开时停在最下面也从头读
    g.job.scan_only = True
    g.job.run()
    assert cfg.known == ["甲", "乙", "丙", "丁"] and not g.sends and g.scene == "world"


def test_names() -> None:
    assert fg.same_name("星星Xingxing", "星星Xingxinq") and fg.same_name("Luna", "luna ")
    assert not fg.same_name("player1", "player2") and not fg.same_name("Luna", "Lina")
    assert fg.pick_targets("2，Luna，9", ["甲", "乙"]) == (["乙", "Luna"], ["9"])


def test_keeps_only_the_latest_frames(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fg.FrameKeeper, "KEEP", 3)
    keep = fg.FrameKeeper(tmp_path / "gift")
    for i in range(5):
        keep(f"n{i}", np.zeros((8, 8, 3), np.uint8))
    assert len(list((tmp_path / "gift").iterdir())) == 3


def test_route_and_game_day() -> None:
    assert fg.parse_route("w1.5，A2") == [(0x57, 1.5), (0x41, 2.0)]
    for bad in ("X1", "W", "W99", "W0"):
        with pytest.raises(ValueError, match="看不懂"):
            fg.parse_route(bad)
    assert fg.parse_route(GiftConfig().route) and fg.parse_route(fg.SEARCH_ROUTE)
    assert fg.game_day(datetime(2027, 1, 2, 5, 59)) == date(2027, 1, 1)


def test_half_shown_cards_are_ignored() -> None:
    def t(text: str, y: int) -> TextLine:
        return TextLine(text, (125, y - 10, 50, 20))

    lines = [
        t("正在家", 90),
        t("甲", 135),
        t("称号", 159),
        t("正在家", 183),
        t("乙", 229),
        t("正在家", 277),
        t("丙", 620),
    ]
    assert [f.name for f in fg.friends_on_page(lines)] == ["甲", "乙"]


def test_engine_builds_the_job() -> None:
    from betterpp.engine import PATROL_LABELS, _make_patrol, _PatrolIO

    job = _make_patrol("gift", AppConfig(), _PatrolIO(None, lambda: None), lambda: False, lambda _: None, None)  # type: ignore[arg-type]
    job.run()
    assert "OCR" in job.stop_reason and "gift" in PATROL_LABELS
