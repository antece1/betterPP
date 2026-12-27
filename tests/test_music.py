"""自动演奏：简谱、认音符键、按时间点按键（用假的游戏和假时钟）。"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import pytest

from betterpp import music, vision
from betterpp.music import NOTE_KEYS, SONGS, MusicPlayer, Note, Song, parse_score

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(FIXTURES / f"{name}.webp", dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None, name
    return img


# ---------------------------------------------------------------- 简谱


def test_twinkle_score() -> None:
    notes = parse_score(SONGS["小星星"].score)
    assert len(notes) == 42
    assert sum(n.beats for n in notes) == 48
    assert [n.keys for n in notes[:7]] == [(1,), (1,), (5,), (5,), (6,), (6,), (5,)]
    assert notes[6].beats == 2  # 「5 -」两拍


def test_score_marks() -> None:
    assert parse_score("5..")[0].beats == 1.75
    assert parse_score("1_ 2__ 3. 4_. 0 - | 5") == [
        Note((1,), 0.5),
        Note((2,), 0.25),
        Note((3,), 1.5),
        Note((4,), 0.75),
        Note((), 2.0),
        Note((5,), 1.0),
    ]


def test_chords() -> None:
    # 和弦里的音从低到高排（按的时候先按低的）
    assert parse_score("[35] [64]_ [57]. - [15]") == [
        Note((3, 5), 1.0),
        Note((4, 6), 0.5),
        Note((5, 7), 2.5),
        Note((1, 5), 1.0),
    ]


@pytest.mark.parametrize(
    "score", ["", "- 1", "8", "1'", "x", "1#", "| |", "[35", "[]", "[108]", "[113]", "[35]'", "[135]"]
)
def test_bad_score(score: str) -> None:
    with pytest.raises(ValueError):
        parse_score(score)


def test_all_songs_parse() -> None:
    for song in SONGS.values():
        assert parse_score(song.score)


# ---------------------------------------------------------------- 认音符键


def with_keys(at_y: int, width: int) -> np.ndarray:
    frame = cv2.resize(load("world_beach"), (2560, 1440))
    bar = load("music_keys")
    frame[at_y : at_y + bar.shape[0], 280 : 280 + bar.shape[1]] = bar
    return cv2.resize(frame, (width, width * 9 // 16), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("at_y", [100, 1100])
@pytest.mark.parametrize("width", [2560, 1920, 1280])
def test_music_keys_visible(at_y: int, width: int) -> None:
    assert vision.music_keys_visible(with_keys(at_y, width))


@pytest.mark.parametrize(("w", "h"), [(3440, 1440), (2560, 1080), (1920, 1200)])
def test_music_keys_visible_other_aspect(w: int, h: int) -> None:
    """带鱼屏 / 16:10：界面大小跟着高度（和宽度里小的那个）缩。"""
    ui = min(w / 2560, h / 1440)
    frame = cv2.resize(load("world_beach"), (w, h))
    bar = load("music_keys")
    bar = cv2.resize(bar, (round(bar.shape[1] * ui), round(bar.shape[0] * ui)), interpolation=cv2.INTER_AREA)
    y = h - bar.shape[0] - 20
    frame[y : y + bar.shape[0], 10 : 10 + bar.shape[1]] = bar
    assert vision.music_keys_visible(frame)


@pytest.mark.parametrize(
    "name",
    sorted(
        p.stem
        for p in FIXTURES.glob("*.webp")
        if p.stem not in ("music_keys", "guitar_keys", "maracas_keys", "drum_keys", "music_recorder_playing")
    ),
)
def test_no_music_keys(name: str) -> None:
    assert not vision.music_keys_visible(load(name))


# ---------------------------------------------------------------- 演奏（假游戏）


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


class Game:
    """音符键在不在、游戏在不在前台；记下按键的时间。"""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.keys_open = True
        self.foreground = True
        self.presses: list[tuple[float, int]] = []  # (时间, 键)；和弦的两个键各记一次
        self.on_press: list[tuple[int, Callable[[], None]]] = []  # 按到第几个音时做点什么
        self.downs: list[tuple[float, int]] = []  # 长音按下
        self.ups: list[tuple[float, int]] = []  # 长音松开

    def grab(self) -> np.ndarray | None:
        return np.zeros((4, 4, 3), np.uint8) if self.foreground else None

    def press_key(self, vk: int) -> bool:
        if not self.foreground:
            return False
        self.presses.append((self.clock.t, vk))
        for n, fn in self.on_press:
            if n == len(self.presses):
                fn()
        return True

    def key_down(self, vk: int) -> bool:
        if not self.foreground:
            return False
        self.downs.append((self.clock.t, vk))
        return True

    def key_up(self, vk: int) -> None:
        self.ups.append((self.clock.t, vk))


def make(
    song: Song | None = None, speed: float = 1.0, times: int = 1, stop_after: float | None = None
) -> tuple[MusicPlayer, Game, Clock, list[str]]:
    clock = Clock()
    game = Game(clock)
    logs: list[str] = []
    start = clock.t
    player = MusicPlayer(
        game,
        game.grab,
        song or SONGS["小星星"],
        should_stop=lambda: stop_after is not None and clock.t - start > stop_after,
        speed=speed,
        times=times,
        log=logs.append,
        clock=clock,
        sleep=clock.sleep,
        keys_visible=lambda _f: game.keys_open,
    )
    return player, game, clock, logs


def test_plays_twinkle_in_time() -> None:
    player, game, _, logs = make()
    player.run()
    notes = parse_score(SONGS["小星星"].score)
    assert [vk for _, vk in game.presses] == [NOTE_KEYS[k] for n in notes for k in n.keys]
    assert player.rounds == 1 and not player.stop_reason
    beat = 60 / 100
    times = [t for t, _ in game.presses]
    assert times[1] - times[0] == pytest.approx(beat, abs=0.02)
    assert times[7] - times[6] == pytest.approx(2 * beat, abs=0.02)  # 「5 -」两拍
    assert times[-1] - times[0] == pytest.approx(46 * beat, abs=0.05)
    assert any("开始演奏《小星星》" in line for line in logs)


def test_speed_and_repeat() -> None:
    player, game, _, _ = make(Song("测试", 120, "1 2 3"), speed=2.0, times=2)
    player.run()
    times = [t for t, _ in game.presses]
    assert len(times) == 6 and player.rounds == 2
    assert times[1] - times[0] == pytest.approx(0.25, abs=0.02)  # 120 拍两倍速：一拍 0.25 秒
    # 第二遍：上一遍最后一个音一拍 + 空两拍
    assert times[3] - times[2] == pytest.approx(0.75, abs=0.02)


def test_rest_presses_nothing() -> None:
    player, game, _, _ = make(Song("测试", 60, "1 0 2"))
    player.run()
    times = [t for t, _ in game.presses]
    assert len(times) == 2 and times[1] - times[0] == pytest.approx(2.0, abs=0.02)


def test_instrument_not_open_stops_without_pressing() -> None:
    player, game, _, _ = make()
    game.keys_open = False
    player.run()
    assert game.presses == [] and "先拿出乐器" in player.stop_reason


def test_instrument_closed_mid_song_stops() -> None:
    """演奏到一半把演奏界面关了：停下，不然 A / S / D 会让角色在大世界里走。"""
    player, game, _, _ = make()
    game.on_press.append((5, lambda: setattr(game, "keys_open", False)))
    player.run()
    assert "演奏界面关掉了" in player.stop_reason
    assert len(game.presses) <= 6


@pytest.mark.parametrize("speed", [1.0, 3.0])
def test_closed_mid_fast_song_stops_soon(speed: float) -> None:
    """音很密（半拍、三倍速）中间没空看：也最多再按 SEEN_MAX_AGE 秒就停。"""
    player, game, clock, _ = make(Song("测试", 150, " ".join(["1_ 2_ 3_ 5_"] * 40)), speed=speed, times=5)
    closed_at: list[float] = []

    def close() -> None:
        game.keys_open = False
        closed_at.append(clock.t)

    game.on_press.append((20, close))
    player.run()
    assert "演奏界面关掉了" in player.stop_reason
    after = [t for t, _ in game.presses if t > closed_at[0]]
    assert not after or after[-1] - closed_at[0] <= music.SEEN_MAX_AGE + 0.05


def test_back_from_background_with_instrument_closed_presses_nothing() -> None:
    """切到后台再回来，演奏界面已经关了：一个键都不按，直接停。"""
    player, game, clock, _ = make(Song("测试", 60, "1 2 3 4 5 6"))

    def leave() -> None:
        game.foreground = False
        resume = clock.t + 3

        def sleep(s: float) -> None:
            clock.sleep(s)
            if not game.foreground and clock.t >= resume:
                game.foreground = True
                game.keys_open = False

        player.sleep = sleep

    game.on_press.append((2, leave))
    player.run()
    assert len(game.presses) == 2 and "演奏界面关掉了" in player.stop_reason


def test_one_missed_look_does_not_stop() -> None:
    """看一次没看到（比如键刚按下样子变了）不停，再看一次看到了就接着弹。"""
    player, game, _, _ = make(Song("测试", 60, "1 2 3 4 5 6"))
    looks = iter([True, False])  # 开始前看到；演奏中第一次看没看到，之后都看到

    player.keys_visible = lambda _f: next(looks, True)
    player.run()
    assert len(game.presses) == 6 and not player.stop_reason


def test_closed_during_last_note_finishes_normally() -> None:
    player, game, _, _ = make(Song("测试", 60, "1 2 3 -"))
    game.on_press.append((3, lambda: setattr(game, "keys_open", False)))
    player.run()
    assert len(game.presses) == 3 and not player.stop_reason and player.rounds == 1


def test_game_in_background_pauses_and_resumes() -> None:
    """演奏中切到别的窗口：暂停，切回来接着弹，节奏不乱（后面的音整体往后挪）。"""
    player, game, clock, logs = make(Song("测试", 60, "1 2 3 4 5 6"))
    back_at: list[float] = []

    def leave() -> None:
        game.foreground = False
        resume = clock.t + 10

        def sleep(s: float) -> None:
            clock.sleep(s)
            if not game.foreground and clock.t >= resume:
                game.foreground = True
                back_at.append(clock.t)

        player.sleep = sleep

    game.on_press.append((2, leave))
    player.run()
    times = [t for t, _ in game.presses]
    assert len(times) == 6 and player.rounds == 1
    assert any("暂停演奏" in line for line in logs)
    assert times[2] >= back_at[0]  # 第三个音在回来以后才按
    for a, b in pairwise(times[2:]):
        assert b - a == pytest.approx(1.0, abs=0.02)  # 回来以后还是一拍一个


def test_stop_request() -> None:
    player, game, _, _ = make(stop_after=3.0)
    player.run()
    assert 3 <= len(game.presses) <= 7 and player.rounds == 0 and not player.stop_reason


def test_check_does_not_delay_notes() -> None:
    """看音符键要 0.1 秒左右：只在离下一个音还早的时候看，按键时间不受影响。"""
    player, game, clock, _ = make(Song("测试", 240, "1 1 1 1 1 1 1 1 1 1 1 1"))

    def slow_visible(_f: np.ndarray) -> bool:
        clock.t += 0.1
        return True

    player.keys_visible = slow_visible
    player.run()
    times = [t for t, _ in game.presses]
    for a, b in pairwise(times):
        assert b - a == pytest.approx(0.25, abs=0.02)


# ---------------------------------------------------------------- 引擎


def test_engine_music_request_without_window() -> None:
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine.toggle_music()
    engine._check_music()
    assert engine._music is None and not engine.status.playing
    assert logs[-1] == "没找到游戏窗口，没法演奏"


def test_engine_unknown_song() -> None:
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    logs: list[str] = []
    cfg = AppConfig()
    cfg.music.song = "没有这首"
    engine = Engine(cfg, logs.append)
    engine._hwnd = 1234
    engine.play_music()
    engine._check_music()
    assert engine._music is None and "没有这首曲子" in logs[-1]


def test_engine_music_exclusive_with_other_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp import win32
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    monkeypatch.setattr(win32, "is_foreground", lambda _hwnd: True)
    import threading

    started: list[str] = []
    release = threading.Event()

    def fake_run(self: MusicPlayer) -> None:
        started.append(self.song.name)
        release.wait(5)  # 演奏到测试让它结束

    monkeypatch.setattr(music.MusicPlayer, "run", fake_run)
    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine._hwnd = 1234
    engine.cook()
    engine._check_cook()
    assert engine._cook is not None
    engine.play_music()
    engine._check_music()
    assert engine._music is None and "正在半自动烹饪，先停下再自动演奏" in logs[-1]
    engine.cancel_cook()
    engine._check_cook()
    engine.play_music()
    engine._check_music()
    assert engine._music is not None and engine.status.playing
    engine.share_tea()
    engine._check_tea()
    assert engine._tea is None and "自动演奏" in logs[-1]
    engine.cook()
    engine._check_cook()
    assert engine._cook is None and "正在自动演奏，停下再烹饪" in logs[-1]
    assert engine._music_thread is not None
    release.set()
    engine._music_thread.join(1)
    engine._check_music()  # 线程跑完了：收尾
    assert engine._music is None and not engine.status.playing and started == ["小星星"]


def test_chord_low_key_first_then_high_key() -> None:
    """和弦先按低的、隔 CHORD_STAGGER 再按高的（同时按高音会盖掉低音）；后面的音不跟着往后挪。"""
    player, game, _, _ = make(SONGS["小星星（和弦）"])
    player.run()
    assert player.rounds == 1 and not player.stop_reason
    a, j = NOTE_KEYS[1], NOTE_KEYS[5]
    assert [vk for _, vk in game.presses[:5]] == [a, a, a, j, j]  # 1 1 [15] 5
    t = [t for t, _ in game.presses]
    assert t[3] - t[2] == pytest.approx(music.CHORD_STAGGER, abs=0.011)
    assert t[4] - t[2] == pytest.approx(0.6, abs=0.02)  # 下一个音还是按拍子来


# ---------------------------------------------------------------- 自己的曲子文件


def builtin(instrument: str) -> list[str]:
    """这种乐器的内置曲子名（按 SONGS 里的顺序）。"""
    return [name for name, song in SONGS.items() if song.instrument == instrument]


def test_song_files(tmp_path: Path) -> None:
    (tmp_path / "练习.txt").write_text("# 注释\n速度：72\n1 2 3 |\n[35] -\n", encoding="utf-8")
    (tmp_path / "没写速度.txt").write_text("\ufeff5 5 5\n", encoding="utf-8")  # 记事本存的带 BOM
    (tmp_path / "写错了.txt").write_text("1 2 9\n", encoding="utf-8")
    (tmp_path / "速度不对.txt").write_text("bpm 1000\n1\n", encoding="utf-8")
    (tmp_path / "小星星.txt").write_text("1\n", encoding="utf-8")
    (tmp_path / "不是曲子.md").write_text("说明", encoding="utf-8")
    songs, errors = music.all_songs(music.RECORDER, tmp_path)
    assert list(songs) == [*builtin(music.RECORDER), "没写速度", "练习"]
    assert songs["练习"].bpm == 72 and songs["没写速度"].bpm == music.DEFAULT_BPM
    assert parse_score(songs["练习"].score)[-1] == Note((3, 5), 2.0)
    assert len(errors) == 3
    assert any("写错了.txt" in e and "9" in e for e in errors)
    assert any("速度不对.txt" in e for e in errors)
    assert any("小星星.txt" in e and "重名" in e for e in errors)


def test_no_song_folder(tmp_path: Path) -> None:
    songs, errors = music.all_songs(music.RECORDER, tmp_path / "没有")
    assert list(songs) == builtin(music.RECORDER) and errors == []


@pytest.mark.parametrize("width", [2560, 1920, 1280])
def test_guitar_keys_visible(width: int) -> None:
    """吉他：一排和弦键（C Dm Em F G Am G7），认「C」键。"""
    frame = cv2.resize(load("world_beach"), (2560, 1440))
    bar = load("guitar_keys")[440:620]
    frame[1200 : 1200 + bar.shape[0], 100 : 100 + bar.shape[1]] = bar
    assert vision.music_keys_visible(cv2.resize(frame, (width, width * 9 // 16), interpolation=cv2.INTER_AREA))


def test_songs_split_by_instrument(tmp_path: Path) -> None:
    """竖笛和吉他的曲子分开放：吉他文件夹里的曲子只在选吉他时出现；直接放在 songs 里的算竖笛。"""
    (tmp_path / "竖笛").mkdir()
    (tmp_path / "吉他").mkdir()
    (tmp_path / "竖笛" / "旋律.txt").write_text("1 2 3\n", encoding="utf-8")
    (tmp_path / "旧的.txt").write_text("1\n", encoding="utf-8")
    (tmp_path / "吉他" / "扫弦.txt").write_text("速度 90\n1 6 4 5\n", encoding="utf-8")
    recorder, _ = music.all_songs(music.RECORDER, tmp_path)
    guitar, errors = music.all_songs(music.GUITAR, tmp_path)
    assert list(recorder) == [*builtin(music.RECORDER), "旧的", "旋律"]
    assert list(guitar) == [*builtin(music.GUITAR), "扫弦"] and errors == []
    assert guitar["扫弦"].instrument == music.GUITAR


def test_guitar_screen_only_matches_guitar_template() -> None:
    frame = cv2.resize(load("world_beach"), (2560, 1440))
    bar = load("guitar_keys")[440:620]
    frame[1200 : 1200 + bar.shape[0], 100 : 100 + bar.shape[1]] = bar
    assert vision.music_keys_visible(frame, music.INSTRUMENT_TEMPLATES[music.GUITAR])
    assert not vision.music_keys_visible(frame, music.INSTRUMENT_TEMPLATES[music.RECORDER])
    assert not vision.music_keys_visible(with_keys(1100, 2560), music.INSTRUMENT_TEMPLATES[music.GUITAR])


# ---------------------------------------------------------------- 自己拿出乐器（用真截图走一遍）


class BagGame:
    """按 E / 点分类 / 点竖笛 / 点「拿在手上」/ 按 T，画面跟着换（用真截图）。"""

    FRAMES: ClassVar[dict[str, str]] = {
        "world": "music_world_empty",
        "consumables": "music_bag_consumables",
        "misc": "music_bag_misc",
        "detail": "music_bag_recorder_detail",
        "holding": "music_world_holding_recorder",
        "playing": "music_recorder_playing",
    }

    def __init__(self, clock: Clock, misc_frame: str = "music_bag_misc") -> None:
        self.clock = clock
        self.state = "world"
        self.frames = {k: load(v) for k, v in self.FRAMES.items()}
        self.frames["misc"] = load(misc_frame)
        self.actions: list[str] = []
        self.played: list[int] = []

    def grab(self) -> np.ndarray:
        return self.frames[self.state]

    def press_key(self, vk: int) -> bool:
        if vk in NOTE_KEYS.values():
            assert self.state == "playing", "演奏界面没开就按了音符键"
            self.played.append(vk)
            return True
        self.actions.append(chr(vk) if vk != music.VK_ESCAPE else "Esc")
        if vk == music.VK_E and self.state == "world":
            self.state = "consumables"
        elif vk == music.VK_T and self.state == "holding":
            self.state = "playing"
        elif vk == music.VK_ESCAPE:
            self.state = "world"
        return True

    def click(self, x: int, y: int) -> bool:
        def near(p: tuple[int, int]) -> bool:
            return abs(x - p[0]) < 40 and abs(y - p[1]) < 40

        self.actions.append(f"click {x},{y}")
        if self.state == "consumables" and near(music.MISC_TAB):
            self.state = "misc"
        elif self.state == "misc" and near((2010, 202)):
            self.state = "detail"
        elif self.state == "detail" and near((1530, 952)):
            self.state = "holding"
        return True


class BagReader:
    def __init__(self, game: BagGame) -> None:
        self.game = game

    def find(self, frame: np.ndarray, box: tuple[int, int, int, int], text: str) -> tuple[int, int] | None:
        found = {
            ("misc", "其他"): (1904, 54),
            ("detail", "其他"): (1905, 54),
            ("detail", "竖笛"): (1465, 453),
            ("detail", "手上"): (1530, 952),
        }
        return found.get((self.game.state, text))


def bag_player(game: BagGame, clock: Clock, song: Song | None = None) -> tuple[MusicPlayer, list[str]]:
    logs: list[str] = []
    player = MusicPlayer(
        game,
        game.grab,
        song or Song("测试", 120, "1 2 [15]"),
        should_stop=lambda: False,
        log=logs.append,
        clock=clock,
        sleep=clock.sleep,
        keys_visible=lambda f: vision.music_keys_visible(f, music.INSTRUMENT_TEMPLATES[music.RECORDER]),
        reader=BagReader(game),
    )
    return player, logs


def test_takes_out_recorder_then_plays() -> None:
    clock = Clock()
    game = BagGame(clock)
    player, logs = bag_player(game, clock)
    player.run()
    assert not player.stop_reason, player.stop_reason
    assert game.actions[0] == "E" and game.actions[-1] == "T"
    assert [a for a in game.actions if a.startswith("click")] == [
        "click 2445,1011",  # 杂物
        "click 2010,202",  # 竖笛
        "click 1530,952",  # 拿在手上
    ]
    assert game.played == [0x41, 0x53, 0x41, 0x4A]
    assert any("自己拿出竖笛" in line for line in logs)


def test_no_recorder_in_bag_closes_bag_and_stops() -> None:
    clock = Clock()
    game = BagGame(clock, misc_frame="music_bag_consumables")  # 「杂物」里没有乐器
    player, _ = bag_player(game, clock)
    player.run()
    assert "没找到竖笛" in player.stop_reason
    assert game.actions[-1] == "Esc" and game.state == "world" and game.played == []


def test_already_playing_does_not_open_bag() -> None:
    clock = Clock()
    game = BagGame(clock)
    game.state = "playing"
    player, _ = bag_player(game, clock)
    player.run()
    assert game.actions == [] and len(game.played) == 4


def test_not_in_world_does_not_open_bag() -> None:
    """背包开着 / 别的界面：不乱按，等 5 秒停下。"""
    clock = Clock()
    game = BagGame(clock)
    game.state = "consumables"
    player, _ = bag_player(game, clock)
    player.run()
    assert game.actions == [] and "先拿出乐器" in player.stop_reason


def test_real_recorder_screen() -> None:
    """游戏里按 T 以后的整张截图：竖笛认得出，吉他认不出。"""
    frame = load("music_recorder_playing")
    assert vision.music_keys_visible(frame, music.INSTRUMENT_TEMPLATES[music.RECORDER])
    assert not vision.music_keys_visible(frame, music.INSTRUMENT_TEMPLATES[music.GUITAR])


def test_recorder_in_hand_just_presses_t() -> None:
    """右下角有「♫ T」：不开背包，直接按 T。"""
    clock = Clock()
    game = BagGame(clock)
    game.state = "holding"
    player, logs = bag_player(game, clock)
    player.run()
    assert game.actions == ["T"] and len(game.played) == 4
    assert any("已经拿在手上" in line for line in logs)


@pytest.mark.parametrize(("name", "expected"), [("music_world_holding_recorder", True), ("music_world_empty", False)])
def test_music_t_icon(name: str, expected: bool) -> None:
    assert vision.music_t_visible(load(name)) is expected


@pytest.mark.parametrize(
    ("name", "per_bar", "pickup"),
    [
        ("小星星", 4, 0),
        ("小星星（和弦）", 4, 0),
        ("欢乐颂（和弦长完全版）", 4, 0),
        ("欢乐颂（和弦长完全版·吉他伴奏）", 4, 0),
        ("欢乐颂（和弦长完全版·沙锤伴奏）", 4, 0),
        ("欢乐颂（和弦长完全版·架子鼓伴奏）", 4, 0),
        ("致爱丽丝（简化）", 3, 1),
        ("铃儿响叮当", 4, 0),
        ("铃儿响叮当（完全版）", 4, 0),
        ("铃儿响叮当（完全版·吉他伴奏）", 4, 0),
        ("铃儿响叮当（完全版·沙锤伴奏）", 4, 0),
        ("铃儿响叮当（完全版·架子鼓伴奏）", 4, 0),
        # 吉他伴奏不在这里：扫弦跨小节线延长（「c - - c | - - c -」），单独一小节算不了；总长度见 test_shape_of_you_only_accompaniments
        ("Shape of You（和弦长音·沙锤伴奏）", 4, 0),
        ("Wonderwall（吉他伴奏）", 4, 0),
        ("Wonderwall（沙锤伴奏）", 4, 0),
        ("Wonderwall（架子鼓伴奏）", 4, 0),
        ("Shape of You（和弦长音·架子鼓伴奏）", 4, 0),
        ("圣诞快乐（We Wish You a Merry Christmas）", 3, 1),
        ("圣诞快乐（完全版）", 3, 1),
        ("圣诞快乐（完全版·吉他伴奏）", 3, 1),
        ("圣诞快乐（完全版·沙锤伴奏）", 3, 1),
        ("圣诞快乐（完全版·架子鼓伴奏）", 3, 1),
        ("装饰大厅（Deck the Halls）", 4, 0),
        ("新年好", 3, 0),
        ("卡农（和弦长完全版）", 4, 0),
        ("卡农（和弦长完全版·吉他伴奏）", 4, 0),
        ("卡农（和弦长完全版·沙锤伴奏）", 4, 0),
        ("卡农（和弦长完全版·架子鼓伴奏）", 4, 0),
        ("We Will Rock You（完全版·吉他伴奏）", 4, 0),
        ("We Will Rock You（完全版·沙锤伴奏）", 4, 0),
        ("We Will Rock You（完全版·架子鼓伴奏）", 4, 0),
        ("千与千寻（永远同在·完全版·吉他伴奏）", 3, 0),
        ("千与千寻（永远同在·完全版·沙锤伴奏）", 3, 0),
        ("千与千寻（永远同在·完全版·架子鼓伴奏）", 3, 0),
        ("龙猫（完全版·吉他伴奏）", 4, 0),
        ("龙猫（完全版·沙锤伴奏）", 4, 0),
        ("龙猫（完全版·架子鼓伴奏）", 4, 0),
    ],
)
def test_builtin_songs_fill_whole_bars(name: str, per_bar: int, pickup: float) -> None:
    """内置曲子每小节拍数对得上（写错一个「_」「-」就会对不上）。"""
    bars = [bar for bar in SONGS[name].score.split("|") if bar.strip()]
    lengths = [sum(n.beats for n in parse_score(bar)) for bar in bars]
    if pickup:
        assert lengths[0] == pickup
        lengths = lengths[1:]
    assert all(x == per_bar for x in lengths[:-1]), lengths
    assert 0 < lengths[-1] <= per_bar


def test_every_builtin_song_has_a_test() -> None:
    assert set(SONGS) == {
        "小星星",
        "小星星（和弦）",
        "欢乐颂（和弦长完全版）",
        "欢乐颂（和弦长完全版·吉他伴奏）",
        "欢乐颂（和弦长完全版·沙锤伴奏）",
        "欢乐颂（和弦长完全版·架子鼓伴奏）",
        "致爱丽丝（简化）",
        "铃儿响叮当",
        "铃儿响叮当（完全版）",
        "铃儿响叮当（完全版·吉他伴奏）",
        "铃儿响叮当（完全版·沙锤伴奏）",
        "铃儿响叮当（完全版·架子鼓伴奏）",
        "Shape of You（和弦长音·吉他伴奏）",
        "Shape of You（和弦长音·沙锤伴奏）",
        "Shape of You（和弦长音·架子鼓伴奏）",
        "Wonderwall（吉他伴奏）",
        "Wonderwall（沙锤伴奏）",
        "Wonderwall（架子鼓伴奏）",
        "雨爱（吉他伴奏）",
        "雨爱（沙锤伴奏）",
        "雨爱（架子鼓伴奏）",
        "圣诞快乐（We Wish You a Merry Christmas）",
        "圣诞快乐（完全版）",
        "圣诞快乐（完全版·吉他伴奏）",
        "圣诞快乐（完全版·沙锤伴奏）",
        "圣诞快乐（完全版·架子鼓伴奏）",
        "装饰大厅（Deck the Halls）",
        "新年好",
        "卡农（和弦长完全版）",
        "卡农（和弦长完全版·吉他伴奏）",
        "卡农（和弦长完全版·沙锤伴奏）",
        "卡农（和弦长完全版·架子鼓伴奏）",
        "We Will Rock You（完全版·吉他伴奏）",
        "We Will Rock You（完全版·沙锤伴奏）",
        "We Will Rock You（完全版·架子鼓伴奏）",
        "We Will Rock You（慢速测试·吉他伴奏）",
        "We Will Rock You（慢速测试·沙锤伴奏）",
        "We Will Rock You（慢速测试·架子鼓伴奏）",
        "千与千寻（永远同在·完全版·吉他伴奏）",
        "千与千寻（永远同在·完全版·沙锤伴奏）",
        "千与千寻（永远同在·完全版·架子鼓伴奏）",
        "龙猫（完全版·吉他伴奏）",
        "龙猫（完全版·沙锤伴奏）",
        "龙猫（完全版·架子鼓伴奏）",
        "圣诞快乐，劳伦斯先生（吉他伴奏）",
        "圣诞快乐，劳伦斯先生（沙锤伴奏）",
        "圣诞快乐，劳伦斯先生（架子鼓伴奏）",
        "Time Machine（吉他伴奏）",
        "Time Machine（沙锤伴奏）",
        "Time Machine（架子鼓伴奏）",
        "哈尔的移动城堡（完全版·吉他伴奏）",
        "哈尔的移动城堡（完全版·沙锤伴奏）",
        "哈尔的移动城堡（完全版·架子鼓伴奏）",
        "One Last Kiss（吉他伴奏）",
        "One Last Kiss（沙锤伴奏）",
        "One Last Kiss（架子鼓伴奏）",
        "Moon River（吉他伴奏）",
        "Moon River（沙锤伴奏）",
        "Moon River（架子鼓伴奏）",
        "Perfect（完全版·吉他伴奏）",
        "Perfect（完全版·沙锤伴奏）",
        "Perfect（完全版·架子鼓伴奏）",
        "不得不爱（吉他伴奏）",
        "不得不爱（沙锤伴奏）",
        "不得不爱（架子鼓伴奏）",
        "For River（吉他伴奏）",
        "For River（沙锤伴奏）",
        "For River（架子鼓伴奏）",
        "Peaches（吉他伴奏）",
        "Peaches（沙锤伴奏）",
        "Peaches（架子鼓伴奏）",
        "We Are the World（吉他伴奏）",
        "We Are the World（沙锤伴奏）",
        "We Are the World（架子鼓伴奏）",
        "兰亭序（吉他伴奏）",
        "兰亭序（沙锤伴奏）",
        "兰亭序（架子鼓伴奏）",
        "月亮代表我的心（吉他伴奏）",
        "月亮代表我的心（沙锤伴奏）",
        "月亮代表我的心（架子鼓伴奏）",
        "雪落下的声音（吉他伴奏）",
        "雪落下的声音（沙锤伴奏）",
        "雪落下的声音（架子鼓伴奏）",
        "明月几时有（吉他伴奏）",
        "明月几时有（沙锤伴奏）",
        "明月几时有（架子鼓伴奏）",
        "恋爱的条件（吉他伴奏）",
        "恋爱的条件（沙锤伴奏）",
        "恋爱的条件（架子鼓伴奏）",
        "I Really Want to Stay at Your House（完全版·吉他伴奏）",
        "I Really Want to Stay at Your House（完全版·沙锤伴奏）",
        "I Really Want to Stay at Your House（完全版·架子鼓伴奏）",
    }


def test_shape_of_you_only_accompaniments() -> None:
    """Shape of You 还在版权期内：只内置三个伴奏（一样长、一样快），没有竖笛旋律。"""
    parts = [SONGS[f"Shape of You（和弦长音·{i}伴奏）"] for i in (music.GUITAR, music.MARACAS, music.DRUM)]
    assert {p.bpm for p in parts} == {192}
    assert {sum(n.beats for n in parse_score(p.score)) for p in parts} == {740}
    assert not [n for n, s in SONGS.items() if "Shape of You" in n and s.instrument == music.RECORDER]


def test_yu_ai_only_accompaniments() -> None:
    """雨爱还在版权期内：只内置三个伴奏，小节一一对齐竖笛谱（第 30 小节只有 2 拍），没有竖笛旋律。"""
    parts = [SONGS[f"雨爱（{i}伴奏）"] for i in (music.GUITAR, music.MARACAS, music.DRUM)]
    assert [p.instrument for p in parts] == [music.GUITAR, music.MARACAS, music.DRUM]
    assert {p.bpm for p in parts} == {76}
    for p in parts:
        bars = [sum(n.beats for n in parse_score(b)) for b in p.score.split("|") if b.strip()]
        assert bars == [4] * 29 + [2] + [4] * 37, p.name
    assert not [n for n, s in SONGS.items() if "雨爱" in n and s.instrument == music.RECORDER]


@pytest.mark.parametrize("song", ["圣诞快乐", "铃儿响叮当"])
def test_full_version_accompaniments_line_up(song: str) -> None:
    """完全版的三个伴奏和竖笛旋律一样长、一样快，乐队一起开始就能合上。"""
    melody = SONGS[f"{song}（完全版）"]
    total = sum(n.beats for n in parse_score(melody.score))
    for instrument in (music.GUITAR, music.MARACAS, music.DRUM):
        part = SONGS[f"{song}（完全版·{instrument}伴奏）"]
        assert part.instrument == instrument and music.is_accompaniment(part.name)
        assert part.bpm == melody.bpm
        assert sum(n.beats for n in parse_score(part.score)) == total


def _ode_pass(i: int) -> str:
    """欢乐颂完全版的第 i 遍主题（每遍 16 小节，从 0 数）。"""
    bars = [b for b in SONGS["欢乐颂（和弦长完全版）"].score.split("|") if b.strip()]
    return " ".join(bars[16 * i : 16 * (i + 1)])


@pytest.mark.parametrize(
    ("melody", "harmony"),
    [
        (lambda: SONGS["小星星"].score, lambda: SONGS["小星星（和弦）"].score),
        (lambda: _ode_pass(0), lambda: _ode_pass(1)),
        (lambda: _ode_pass(0), lambda: _ode_pass(3)),
    ],
    ids=["小星星", "欢乐颂第二遍", "欢乐颂第四遍"],
)
def test_harmony_keeps_melody_on_top(melody: Callable[[], str], harmony: Callable[[], str]) -> None:
    """带和弦的版本：节奏和旋律版一样，每个音最高的那个键就是旋律音（和声音在下面）。"""
    m = parse_score(melody())
    h = parse_score(harmony())
    assert [n.beats for n in m] == [n.beats for n in h]
    assert [n.keys[-1] for n in m] == [n.keys[-1] for n in h]


def test_fur_elise_motif() -> None:
    """弱起 + 第一小节：la so la so la mi so fa，落到 re。"""
    notes = parse_score(SONGS["致爱丽丝（简化）"].score)
    assert [n.keys for n in notes[:9]] == [(6,), (5,), (6,), (5,), (6,), (3,), (5,), (4,), (2,)]
    assert all(n.beats == 0.5 for n in notes[:8])


def test_hold_long_notes() -> None:
    """写了「长音」：长的音按住、下一个音前 HOLD_RELEASE_EARLY 秒松开；短的照常点一下。"""
    song = Song("长音", 120, "1_ 2_ [35] - 0 3", hold=True)  # 一拍 0.5 秒：半拍的不按住
    player, game, _, _ = make(song)
    player.run()
    assert not player.stop_reason
    assert [vk for _, vk in game.presses] == [NOTE_KEYS[1], NOTE_KEYS[2]]
    assert [vk for _, vk in game.downs] == [NOTE_KEYS[3], NOTE_KEYS[5], NOTE_KEYS[3]]
    (d3, _), (d5, _), (d3b, _) = game.downs
    assert d5 - d3 == pytest.approx(music.CHORD_STAGGER, abs=0.011)
    ups = [t for t, _ in game.ups]
    assert sorted(vk for _, vk in game.ups) == sorted([NOTE_KEYS[3], NOTE_KEYS[5], NOTE_KEYS[3]])
    assert ups[0] - d3 == pytest.approx(1 - music.HOLD_RELEASE_EARLY, abs=0.02)  # 和弦按两拍
    assert d3b - d3 == pytest.approx(1.5, abs=0.02)  # 后面的音不往后挪


def test_no_hold_without_mark() -> None:
    player, game, _, _ = make(Song("普通", 60, "1 - - - 2"))
    player.run()
    assert not game.downs and len(game.presses) == 2


def test_stop_while_holding_releases() -> None:
    player, game, _, _ = make(Song("长音", 60, "1 - - - - - - -", hold=True), stop_after=2)
    player.run()
    assert [vk for _, vk in game.downs] == [NOTE_KEYS[1]]
    assert [vk for _, vk in game.ups] == [NOTE_KEYS[1]]


def test_hold_mark_in_song_file(tmp_path: Path) -> None:
    f = tmp_path / "长.txt"
    f.write_text("速度 80\n长音\n1 - 2\n", encoding="utf-8")
    assert music.load_song_file(f).hold
    (tmp_path / "竖笛").mkdir()
    f.rename(tmp_path / "竖笛" / "长.txt")
    assert music.all_songs(folder=tmp_path)[0]["长"].hold


def test_holding_do_does_not_stop() -> None:
    """按住 do 键时认不出音符键（键的样子变了）：不能当成演奏界面关了，后面的音照常按。"""
    song = Song("长 do", 60, "1 - - 2 1 - - 3", hold=True)
    player, game, clock, _ = make(song)
    down: set[int] = set()
    game.key_down = lambda vk: down.add(vk) or game.downs.append((clock.t, vk)) or True  # type: ignore[method-assign]
    game.key_up = lambda vk: down.discard(vk) or game.ups.append((clock.t, vk))  # type: ignore[method-assign]
    player.keys_visible = lambda _f: NOTE_KEYS[1] not in down
    player.run()
    assert not player.stop_reason
    assert player.rounds == 1 and player.played == 4


def test_screen_closed_during_hold_still_stops() -> None:
    """全是长音、界面在按着别的键时关了：照样发现、停下（只有按着 do 时没看到才不算）。"""
    song = Song("长音", 60, "2 3 4 5 6 7 2 3 4 5", hold=True)
    player, game, clock, _ = make(song)

    def key_down(vk: int) -> bool:
        game.downs.append((clock.t, vk))
        if len(game.downs) == 2:
            game.keys_open = False
        return True

    game.key_down = key_down  # type: ignore[method-assign]
    player.run()
    assert "演奏界面关掉了" in player.stop_reason
    assert len(game.downs) <= 4


def test_band_first_note_on_agreed_time() -> None:
    clock = Clock()
    game = Game(clock)
    logs: list[str] = []
    wall = lambda: clock.t + 1_000_000.25
    player = MusicPlayer(
        game,
        game.grab,
        Song("测试", 60, "1 2"),
        should_stop=lambda: False,
        log=logs.append,
        clock=clock,
        sleep=clock.sleep,
        keys_visible=lambda _f: game.keys_open,
        start_at=1_000_130.0,  # 约好的时间：还有 29.75 秒
        wall=wall,
    )
    player.run()
    times = [t for t, _ in game.presses]
    assert wall() - clock.t + times[0] == pytest.approx(1_000_130.0, abs=0.02)  # 第一个音正好在约好的时间
    assert times[1] - times[0] == pytest.approx(1.0, abs=0.02)
    assert any("准时开始" in line for line in logs) and not player.stop_reason


def test_band_too_late_plays_nothing() -> None:
    clock = Clock()
    game = Game(clock)
    player = MusicPlayer(
        game,
        game.grab,
        Song("测试", 60, "1 2"),
        should_stop=lambda: False,
        log=lambda _s: None,
        clock=clock,
        sleep=clock.sleep,
        keys_visible=lambda _f: game.keys_open,
        start_at=50.0,
        wall=lambda: clock.t,
    )
    player.run()
    assert game.presses == [] and "已经过了约好的" in player.stop_reason


# ---------------------------------------------------------------- 沙锤 / 架子鼓（两个键：F J）

KEY_BARS = {
    music.GUITAR: ("guitar_keys", slice(440, 620)),
    music.MARACAS: ("maracas_keys", slice(0, 220)),  # 按实际演奏界面（2560 宽）截的 F J 键那一排
    music.DRUM: ("drum_keys", slice(0, 220)),  # 按实际演奏界面（2560 宽）截的 F J 键那一排
}


def keys_frame(instrument: str) -> np.ndarray:
    name, rows = KEY_BARS[instrument]
    frame = cv2.resize(load("world_beach"), (2560, 1440))
    bar = load(name)[rows]
    frame[1200 : 1200 + bar.shape[0], 100 : 100 + bar.shape[1]] = bar
    return frame


@pytest.mark.parametrize("width", [2560, 1920, 1280])
@pytest.mark.parametrize("instrument", list(KEY_BARS))
def test_each_instrument_screen_only_matches_its_own_template(instrument: str, width: int) -> None:
    frame = cv2.resize(keys_frame(instrument), (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
    seen = {name: vision.music_keys_visible(frame, t) for name, t in music.INSTRUMENT_TEMPLATES.items()}
    assert seen == {name: name == instrument for name in music.INSTRUMENTS}


def test_two_key_instruments_press_f_and_j() -> None:
    for instrument in (music.MARACAS, music.DRUM):
        player, game, _, _ = make(Song("测试", 120, "1 2 0 [12]", instrument))
        player.run()
        assert [vk for _, vk in game.presses] == [0x46, 0x4A, 0x46, 0x4A]  # F J，和弦先 F 再 J


def test_two_key_instruments_reject_other_numbers(tmp_path: Path) -> None:
    for instrument in (music.MARACAS, music.DRUM):
        (tmp_path / instrument).mkdir()
        (tmp_path / instrument / "好的.txt").write_text("1 2 1_ 1_ 2\n", encoding="utf-8")
        (tmp_path / instrument / "写错了.txt").write_text("1 3 2\n", encoding="utf-8")
        songs, errors = music.all_songs(instrument, tmp_path)
        assert list(songs) == [*builtin(instrument), "好的"] and songs["好的"].instrument == instrument
        assert len(errors) == 1 and "写错了.txt" in errors[0] and "3" in errors[0]


def test_find_maracas_in_bag() -> None:
    frame = cv2.resize(load("world_beach"), (2560, 1440))
    bag = load("music_bag_maracas")
    frame[100 : 100 + bag.shape[0], 1150 : 1150 + bag.shape[1]] = bag
    assert vision.find_bag_item(frame, music.BAG_ICONS[music.MARACAS]) == pytest.approx((1150 + 782, 100 + 194), abs=4)
    assert vision.find_bag_item(frame, music.BAG_ICONS[music.GUITAR]) == pytest.approx((1150 + 644, 100 + 190), abs=4)
    assert vision.find_bag_item(frame, music.BAG_ICONS[music.DRUM]) is None  # 这一页没有架子鼓



def test_find_drum_in_bag() -> None:
    """2000 宽的整屏截图，架子鼓（聆音小军鼓）右上角带「正在用」的绿色小标，也要认出来，别的乐器也照样在。"""
    frame = load("music_bag_drum")
    assert vision.find_bag_item(frame, music.BAG_ICONS[music.DRUM]) == pytest.approx((1686, 160), abs=8)
    assert vision.find_bag_item(frame, music.BAG_ICONS[music.RECORDER]) == pytest.approx((1575, 158), abs=4)
    assert vision.find_bag_item(frame, music.BAG_ICONS[music.MARACAS]) == pytest.approx((1782, 273), abs=4)

def test_songs_sorted_by_letter_with_pinyin() -> None:
    names = ["小星星", "Shape of You", "稻香", "Baby", "圣诞快乐", "欢乐颂", "wonderwall", "财神到", "龙猫"]
    assert music.sorted_songs(names) == [
        "Baby",
        "财神到",
        "稻香",
        "欢乐颂",
        "龙猫",
        "Shape of You",
        "圣诞快乐",
        "wonderwall",
        "小星星",
    ]


def test_band_first_note_not_late_when_screenshots_are_slow() -> None:
    """截一张图要 80 毫秒：到点前已经看过，第一个音不用再截图，照样准时。"""
    clock = Clock()
    game = Game(clock)

    def slow_grab() -> np.ndarray | None:
        clock.t += 0.08
        return game.grab()

    player = MusicPlayer(
        game,
        slow_grab,
        Song("测试", 60, "1 2"),
        should_stop=lambda: False,
        log=lambda _s: None,
        clock=clock,
        sleep=clock.sleep,
        keys_visible=lambda _f: game.keys_open,
        start_at=160.0,
        wall=lambda: clock.t,
    )
    player.run()
    times = [t for t, _ in game.presses]
    assert times[0] == pytest.approx(160.0, abs=0.012)


def test_nettime_offset_from_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    """服务器比本机快 2 秒、来回 0.1 秒：算出 offset +2、rtt 0.1。"""
    import struct

    from betterpp import nettime

    now = [1_000.0]
    monkeypatch.setattr(nettime.time, "time", lambda: now[0])

    def stamp(t: float) -> bytes:
        t += nettime.NTP_EPOCH
        return struct.pack("!II", int(t), int((t % 1) * 2**32))

    class Sock:
        def __init__(self, *_a: object) -> None: ...
        def __enter__(self) -> Sock:  # noqa: PYI034
            return self

        def __exit__(self, *_a: object) -> None: ...
        def settimeout(self, _t: float) -> None: ...
        def sendto(self, _d: bytes, _addr: object) -> None: ...
        def recvfrom(self, _n: int) -> tuple[bytes, object]:
            reply = b"\0" * 32 + stamp(1_002.05) + stamp(1_002.05)  # 服务器在本机 1000.05 时收到并回答
            now[0] += 0.1
            return reply, None

    monkeypatch.setattr(nettime.socket, "socket", Sock)
    result = nettime.check(("测试",), samples=2)
    assert result is not None
    assert result.offset == pytest.approx(2.0, abs=1e-3) and result.rtt == pytest.approx(0.1, abs=1e-3)


def test_canon_parts_line_up() -> None:
    """卡农和弦长完全版和三个伴奏一样快、一样长（41 小节），乐队一起弹能合上。"""
    parts = [SONGS[n] for n in ['卡农（和弦长完全版）', '卡农（和弦长完全版·吉他伴奏）', '卡农（和弦长完全版·沙锤伴奏）', '卡农（和弦长完全版·架子鼓伴奏）']]
    assert [p.instrument for p in parts] == [music.RECORDER, music.GUITAR, music.MARACAS, music.DRUM]
    assert {p.bpm for p in parts} == {72}
    assert {sum(n.beats for n in parse_score(p.score)) for p in parts} == {164}


def test_ode_to_joy_parts_line_up() -> None:
    """欢乐颂和弦长完全版和三个伴奏一样快、一样长（65 小节）；第三遍是跳音：同样的音，每个都只按一半就停。"""
    parts = [SONGS[n] for n in ['欢乐颂（和弦长完全版）', '欢乐颂（和弦长完全版·吉他伴奏）', '欢乐颂（和弦长完全版·沙锤伴奏）', '欢乐颂（和弦长完全版·架子鼓伴奏）']]
    assert [p.instrument for p in parts] == [music.RECORDER, music.GUITAR, music.MARACAS, music.DRUM]
    assert {p.bpm for p in parts} == {110}
    assert {sum(n.beats for n in parse_score(p.score)) for p in parts} == {260}
    plain = [n for n in parse_score(_ode_pass(1))]
    short = [n for n in parse_score(_ode_pass(2)) if n.keys]
    assert [n.keys for n in short] == [n.keys for n in plain]
    assert all(s.beats == min(0.5, p.beats / 2) for s, p in zip(short, plain, strict=True))


def test_wonderwall_only_accompaniments() -> None:
    """Wonderwall 还在版权期内：只内置三个伴奏（速度 89、26 小节、104 拍），没有竖笛旋律。"""
    parts = [SONGS[n] for n in ['Wonderwall（吉他伴奏）', 'Wonderwall（沙锤伴奏）', 'Wonderwall（架子鼓伴奏）']]
    assert [p.instrument for p in parts] == [music.GUITAR, music.MARACAS, music.DRUM]
    assert {p.bpm for p in parts} == {89}
    assert {sum(n.beats for n in parse_score(p.score)) for p in parts} == {104}
    assert not [n for n, s in SONGS.items() if "Wonderwall" in n and s.instrument == music.RECORDER]


@pytest.mark.parametrize(
    ("song", "bpm", "beats"),
    [
        ("We Will Rock You（完全版）", 96, 188),
        ("We Will Rock You（慢速测试）", 288, 580),
        ("千与千寻（永远同在·完全版）", 120, 441),
        ("龙猫（完全版）", 96, 344),
        ("哈尔的移动城堡（完全版）", 120, 219),
        ("I Really Want to Stay at Your House（完全版）", 128, 524),
        ("Perfect（完全版）", 95, 459),
    ],
)
def test_copyrighted_full_versions_only_accompaniments(song: str, bpm: int, beats: float) -> None:
    """还在版权期内的完全版：只内置三个伴奏（一样快、一样长，配本机的竖笛谱），没有竖笛旋律。"""
    parts = [SONGS[f"{song[:-1]}·{i}伴奏）"] for i in (music.GUITAR, music.MARACAS, music.DRUM)]
    assert [p.instrument for p in parts] == [music.GUITAR, music.MARACAS, music.DRUM]
    assert all(music.is_accompaniment(p.name) for p in parts)
    assert {p.bpm for p in parts} == {bpm}
    assert {sum(n.beats for n in parse_score(p.score)) for p in parts} == {beats}
    assert song not in SONGS


@pytest.mark.parametrize(
    ("song", "bpm", "bar_beats"),
    [
        # 前奏 16 小节是 6/8（十六分音符写成半拍，一小节 6 拍），之后 82 小节 4/4
        ("圣诞快乐，劳伦斯先生", 96, [6.0] * 16 + [4.0] * 82),
        # 6/8 拍，一拍 = 八分音符，74 小节
        ("Time Machine", 120, [6.0] * 74),
        ("One Last Kiss", 110, [4.0] * 119),
        ("Moon River", 96, [3.0] * 48),
        ("不得不爱", 80, [4.0] * 71),
        ("Peaches", 90, [4.0] * 69),
        # 第 43 小节 2/4
        ("We Are the World", 72, [4.0] * 42 + [2.0] + [4.0] * 3),
        # 反复展开后第 65 小节 2/4
        ("兰亭序", 76, [4.0] * 64 + [2.0] + [4.0] * 14),
        ("月亮代表我的心", 72, [4.0] * 66),
        # 反复展开后第 67 小节 2/4
        ("雪落下的声音", 88, [4.0] * 66 + [2.0] + [4.0] * 12),
        ("明月几时有", 60, [4.0] * 24),
        ("恋爱的条件", 122, [4.0] * 97),
        # 第 30 小节 5/4，第 37 小节 3/4
        ("For River", 120, [4.0] * 29 + [5.0] + [4.0] * 6 + [3.0] + [4.0] * 31),
    ],
)
def test_copyrighted_songs_only_accompaniments_line_up(song: str, bpm: int, bar_beats: list[float]) -> None:
    """还在版权期内：只内置三个伴奏，小节一一对齐本机的竖笛谱（混合拍子也对得上），没有竖笛旋律。"""
    parts = [SONGS[f"{song}（{i}伴奏）"] for i in (music.GUITAR, music.MARACAS, music.DRUM)]
    assert [p.instrument for p in parts] == [music.GUITAR, music.MARACAS, music.DRUM]
    assert all(music.is_accompaniment(p.name) for p in parts)
    assert {p.bpm for p in parts} == {bpm}
    for p in parts:
        bars = [b for b in p.score.split("|") if b.strip()]
        # 「- - - -」一整小节延长上一个音：单独算不了，按 4 拍记
        lengths = [4.0 if b.split()[0] == "-" else sum(n.beats for n in parse_score(b)) for b in bars]
        assert lengths == bar_beats, p.name
    assert song not in SONGS
