"""自动演奏：简谱、认音符键、按时间点按键（用假的游戏和假时钟）。"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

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
    assert parse_score("[135] [146]_ [257]. - [15]") == [
        Note((1, 3, 5), 1.0),
        Note((1, 4, 6), 0.5),
        Note((2, 5, 7), 2.5),
        Note((1, 5), 1.0),
    ]


@pytest.mark.parametrize("score", ["", "- 1", "8", "1'", "x", "1#", "| |", "[135", "[]", "[108]", "[113]", "[135]'"])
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


@pytest.mark.parametrize("name", sorted(p.stem for p in FIXTURES.glob("*.webp") if p.stem != "music_keys"))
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
        self.presses: list[tuple[float, int]] = []  # 和弦记第一个键
        self.chords: list[tuple[int, ...]] = []  # 每次一起按了哪些键
        self.on_press: list[tuple[int, Callable[[], None]]] = []  # 按到第几个音时做点什么

    def grab(self) -> np.ndarray | None:
        return np.zeros((4, 4, 3), np.uint8) if self.foreground else None

    def press_keys(self, vks: list[int]) -> bool:
        if not self.foreground:
            return False
        self.presses.append((self.clock.t, vks[0]))
        self.chords.append(tuple(vks))
        for n, fn in self.on_press:
            if n == len(self.presses):
                fn()
        return True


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
    assert game.chords == [tuple(NOTE_KEYS[k] for k in n.keys) for n in notes]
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


def test_plays_chords_together() -> None:
    player, game, _, _ = make(SONGS["小星星（和弦）"])
    player.run()
    assert player.rounds == 1 and not player.stop_reason
    a, d, j = NOTE_KEYS[1], NOTE_KEYS[3], NOTE_KEYS[5]
    assert game.chords[:4] == [(a, d, j), (a,), (j,), (j,)]
    assert len(game.chords) == 42


# ---------------------------------------------------------------- 自己的曲子文件


def test_song_files(tmp_path: Path) -> None:
    (tmp_path / "练习.txt").write_text("# 注释\n速度：72\n1 2 3 |\n[135] -\n", encoding="utf-8")
    (tmp_path / "没写速度.txt").write_text("\ufeff5 5 5\n", encoding="utf-8")  # 记事本存的带 BOM
    (tmp_path / "写错了.txt").write_text("1 2 9\n", encoding="utf-8")
    (tmp_path / "速度不对.txt").write_text("bpm 1000\n1\n", encoding="utf-8")
    (tmp_path / "小星星.txt").write_text("1\n", encoding="utf-8")
    (tmp_path / "不是曲子.md").write_text("说明", encoding="utf-8")
    songs, errors = music.all_songs(tmp_path)
    assert list(songs) == ["小星星", "小星星（和弦）", "没写速度", "练习"]
    assert songs["练习"].bpm == 72 and songs["没写速度"].bpm == music.DEFAULT_BPM
    assert parse_score(songs["练习"].score)[-1] == Note((1, 3, 5), 2.0)
    assert len(errors) == 3
    assert any("写错了.txt" in e and "9" in e for e in errors)
    assert any("速度不对.txt" in e for e in errors)
    assert any("小星星.txt" in e and "重名" in e for e in errors)


def test_no_song_folder(tmp_path: Path) -> None:
    songs, errors = music.all_songs(tmp_path / "没有")
    assert list(songs) == list(SONGS) and errors == []
