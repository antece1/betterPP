"""自动演奏：拿起乐器、打开演奏界面后，按简谱一个个按音符键。

乐器的 7 个音符键：1 do = A、2 re = S、3 mi = D、4 fa = F、5 so = J、6 la = K、7 ti = L（只有一个八度）。

曲子用简谱写（空格隔开，「|」小节线可写可不写）：
- 1~7：一个音，一拍；0：休止一拍
- 「-」单独一个：前一个音（或休止）再延长一拍
- 后面加「_」：半拍（「5_」）；加「__」：四分之一拍
- 后面加「.」：附点，长度乘 1.5（「5.」= 一拍半，「5_.」= 3/4 拍）；「..」双附点乘 1.75
- 和弦：几个音写在方括号里一起按（「[135]」= 1 3 5 同时按），后面一样可以加「_」「.」，也可以跟「-」

除了内置的曲子，user/songs 文件夹里的 .txt 也会读进来（文件名就是曲子名，不上传 GitHub）：
- 「#」开头的行是注释
- 「速度 72」（或「bpm 72」）一行：每分钟几拍，不写就是 90
- 其余的行都是简谱

在单独的后台线程里跑（按时间点按键，截图线程那几十毫秒的间隔会让节奏不稳）。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from betterpp import vision
from betterpp.config import user_dir

# 7 个音符键：1 do … 7 ti
NOTE_KEYS = {1: 0x41, 2: 0x53, 3: 0x44, 4: 0x46, 5: 0x4A, 6: 0x4B, 7: 0x4C}  # A S D F J K L
NOTE_KEY_NAMES = {1: "A", 2: "S", 3: "D", 4: "F", 5: "J", 6: "K", 7: "L"}

OPEN_TIMEOUT = 5.0  # 开始时这么久都没看到音符键就停
COUNT_IN = 0.5  # 看到音符键以后等一下再开始
CHECK_INTERVAL = 0.3  # 两个音之间有空时，隔多久看一次音符键还在不在
CHECK_MARGIN = 0.03  # 离下一个音还有「看一次要的时间 + 这么多」才在中间看，不耽误节奏
CHECK_COST_START = 0.08  # 看一次（截图 + 找）要多久：先这么估，之后按实际量的算
SEEN_MAX_AGE = (
    0.8  # 按每个音之前，音符键要在这么久以内看到过；太久没看（音很密、中间没空）就按之前先看一眼，这个音会晚一点点
)
GONE_CHECKS = 2  # 连续这么多次没看到音符键：演奏界面关了，停下（不然 A / S / D 会让角色走动）
RECHECK_DELAY = 0.1  # 没看到时隔一下再看一次（刚按下的键样子会变，别一次没看到就停）
REPEAT_GAP_BEATS = 2  # 重复演奏时，两遍之间空几拍
SONGS_DIR = user_dir() / "songs"  # 自己加的曲子（.txt）
DEFAULT_BPM = 90  # 曲子文件里没写速度时


class Stopped(Exception):
    """按了停止。"""


@dataclass(frozen=True)
class Note:
    """一个音或和弦：keys 是要一起按的音（1~7），空的是休止；beats 是几拍。"""

    keys: tuple[int, ...]
    beats: float


@dataclass(frozen=True)
class Song:
    name: str
    bpm: int  # 每分钟几拍（原速）
    score: str  # 简谱


SONGS: dict[str, Song] = {
    "小星星": Song(
        "小星星",
        100,
        """
        1 1 5 5 | 6 6 5 - | 4 4 3 3 | 2 2 1 - |
        5 5 4 4 | 3 3 2 - | 5 5 4 4 | 3 3 2 - |
        1 1 5 5 | 6 6 5 - | 4 4 3 3 | 2 2 1 - |
        """,
    ),
    # 同一首，每小节的第一拍换成和弦（C / F / G），试和弦用
    "小星星（和弦）": Song(
        "小星星（和弦）",
        100,
        """
        [135] 1 5 5 | [146] 6 [135] - | [146] 4 [135] 3 | [257] 2 [135] - |
        [135] 5 [146] 4 | [135] 3 [257] - | [135] 5 [146] 4 | [135] 3 [257] - |
        [135] 1 5 5 | [146] 6 [135] - | [146] 4 [135] 3 | [257] 2 [135] - |
        """,
    ),
}


def parse_score(score: str) -> list[Note]:
    """简谱 → 音符列表。写错了抛 ValueError（说哪个地方不对）。"""
    notes: list[Note] = []
    for raw in score.split():
        token = raw.strip()
        if not token or token == "|":
            continue
        if token == "-":
            if not notes:
                raise ValueError("「-」前面要有一个音")
            last = notes[-1]
            notes[-1] = Note(last.keys, last.beats + 1)
            continue
        if token.startswith("["):
            end = token.find("]")
            if end < 0:
                raise ValueError(f"和弦少了「]」：{token}")
            inside, rest = token[1:end], token[end + 1 :]
            if not inside or not all(c in "1234567" for c in inside):
                raise ValueError(f"和弦里只能写 1~7：{token}")
            if len(set(inside)) != len(inside):
                raise ValueError(f"和弦里有重复的音：{token}")
            keys = tuple(int(c) for c in inside)
        else:
            head, rest = token[0], token[1:]
            if not head.isdigit() or int(head) > 7:
                raise ValueError(f"不认识的音：{token}（只能写 0~7）")
            keys = (int(head),) if head != "0" else ()
        if any(c in rest for c in "'’,，"):
            raise ValueError(f"{token}：这个乐器只有一个八度，不能写高音 / 低音")
        beats = 1.0
        underlines = rest.count("_")
        dots = rest.count(".")
        if rest.replace("_", "").replace(".", ""):
            raise ValueError(f"不认识的写法：{token}")
        beats /= 2**underlines
        beats *= 2 - 0.5**dots  # 附点 1.5 倍，双附点 1.75 倍
        notes.append(Note(keys, beats))
    if not notes:
        raise ValueError("曲子是空的")
    return notes


def load_song_file(path: Path) -> Song:
    """读一个曲子文件（格式见文件开头）。写错了抛 ValueError。"""
    bpm = DEFAULT_BPM
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        head = text.replace("：", " ").replace(":", " ").split()
        if head[0].lower() in ("速度", "bpm"):
            if len(head) != 2 or not head[1].isdigit() or not 20 <= int(head[1]) <= 300:
                raise ValueError(f"速度要写 20~300 的数字：{text}")
            bpm = int(head[1])
            continue
        lines.append(text)
    song = Song(path.stem, bpm, "\n".join(lines))
    parse_score(song.score)
    return song


def all_songs(folder: Path | None = None) -> tuple[dict[str, Song], list[str]]:
    """内置的曲子 + 曲子文件夹里的 .txt。返回 (曲子, 读不了的文件说明)。和内置重名的文件不读。"""
    folder = SONGS_DIR if folder is None else folder
    songs = dict(SONGS)
    errors: list[str] = []
    if folder.is_dir():
        for path in sorted(folder.glob("*.txt")):
            if path.stem in songs:
                errors.append(f"{path.name}：和内置的曲子重名，没读")
                continue
            try:
                songs[path.stem] = load_song_file(path)
            except (OSError, UnicodeDecodeError, ValueError) as e:
                errors.append(f"{path.name}：{e}")
    return songs, errors


class KeySink(Protocol):
    def press_keys(self, vks: list[int]) -> bool: ...


class MusicPlayer:
    """演奏一首曲子 times 遍。run() 阻塞到演奏完或被停下；stop_reason 是没演奏完时停下的原因。"""

    def __init__(
        self,
        sink: KeySink,
        grab: Callable[[], np.ndarray | None],
        song: Song,
        should_stop: Callable[[], bool],
        speed: float = 1.0,
        times: int = 1,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        keys_visible: Callable[[np.ndarray], bool] = vision.music_keys_visible,
    ) -> None:
        self.sink = sink
        self.grab = grab
        self.song = song
        self.notes = parse_score(song.score)
        self.should_stop = should_stop
        self.beat = 60.0 / (song.bpm * max(0.1, speed))  # 一拍几秒
        self.times = max(1, times)
        self.log = log
        self.clock = clock
        self.sleep = sleep
        self.keys_visible = keys_visible
        self.played = 0  # 按了几个音（和弦算一个）
        self.rounds = 0  # 演奏完了几遍
        self.stop_reason = ""
        self._last_check = -float("inf")  # 上次看音符键的时间
        self._seen_at = -float("inf")  # 上次看到音符键的时间
        self._gone = 0  # 连续几次没看到
        self._cost = CHECK_COST_START  # 看一次大约要多久

    def summary(self) -> str:
        return f"《{self.song.name}》演奏完 {self.rounds} 遍，按了 {self.played} 个音"

    # ------------------------------------------------------------ 内部

    def _check(self) -> None:
        if self.should_stop():
            raise Stopped()

    def _look(self) -> bool | None:
        """看一眼音符键在不在（顺便量这一次花了多久）；游戏不在前台（截不到图）返回 None。
        连续 GONE_CHECKS 次没看到就停下。"""
        start = self.clock()
        self._last_check = start
        frame = self.grab()
        if frame is None:
            return None
        seen = self.keys_visible(frame)
        now = self.clock()
        self._cost = 0.7 * self._cost + 0.3 * (now - start)
        if seen:
            self._seen_at = now
            self._gone = 0
            return True
        self._gone += 1
        if self._gone >= GONE_CHECKS:
            self.stop_reason = "演奏界面关掉了（看不到音符键），停下了，免得按键让角色走动"
            raise Stopped()
        return False

    def _wait_until(self, t: float, look: bool = True) -> float:
        """等到时间 t（按了停止马上抛 Stopped）。look 时中途有空就看一眼音符键还在不在。
        游戏切到后台时暂停，t 往后挪暂停的时间；返回一共挪了几秒。"""
        shift = 0.0
        while True:
            self._check()
            now = self.clock()
            left = t + shift - now
            if left <= 0:
                return shift
            if look and left > self._cost + CHECK_MARGIN and now - self._last_check >= CHECK_INTERVAL:
                if self._look() is None:
                    shift += self._wait_for_game()
                continue
            self.sleep(min(0.01, left))

    def _wait_for_game(self) -> float:
        """游戏不在前台：暂停，等它回来。返回等了几秒（后面的音整体往后挪）。"""
        start = self.clock()
        self.log("游戏不在前台，暂停演奏，切回游戏接着弹")
        while self.grab() is None:
            self._check()
            self.sleep(0.2)
        self._seen_at = -float("inf")  # 回来以后先看到音符键才接着按（演奏界面可能关了）
        return self.clock() - start

    def _make_sure_open(self) -> float:
        """按音之前：音符键最近没看到过（或者上次没看到）就先看一眼，确认演奏界面还开着。
        返回因为游戏不在前台暂停了几秒。"""
        paused = 0.0
        while self._gone or self.clock() - self._seen_at > SEEN_MAX_AGE:
            seen = self._look()
            if seen is None:
                paused += self._wait_for_game()
            elif not seen:
                self._check()
                self.sleep(RECHECK_DELAY)
        return paused

    def _press(self, keys: tuple[int, ...]) -> float:
        """按一个音或和弦（演奏界面确认开着才按）。游戏不在前台按不下去时暂停等它回来再按；返回暂停了几秒。"""
        paused = 0.0
        while True:
            paused += self._make_sure_open()
            if self.sink.press_keys([NOTE_KEYS[k] for k in keys]):
                break
            self._check()
            paused += self._wait_for_game()
        self.played += 1
        return paused

    # ------------------------------------------------------------ 演奏

    def run(self) -> None:
        try:
            self._run()
        except Stopped:
            pass

    def _run(self) -> None:
        deadline = self.clock() + OPEN_TIMEOUT
        while True:
            self._check()
            frame = self.grab()
            if frame is not None and self.keys_visible(frame):
                break
            if frame is not None and self.clock() > deadline:
                self.stop_reason = "没看到乐器的音符键（1 do 到 7 ti）：先拿出乐器、打开演奏界面再开始"
                return
            self.sleep(0.2)
        self._seen_at = self._last_check = self.clock()
        times = f"，{self.times} 遍" if self.times > 1 else ""
        self.log(f"开始演奏《{self.song.name}》（每分钟 {round(60 / self.beat)} 拍{times}）")
        t = self.clock() + COUNT_IN
        for round_no in range(self.times):
            if round_no:
                t += REPEAT_GAP_BEATS * self.beat
            for note in self.notes:
                t += self._wait_until(t)
                if note.keys:
                    t += self._press(note.keys)
                t += note.beats * self.beat
            self.rounds += 1
        self._wait_until(t, look=False)  # 最后一个音的长度也等完（不再按键，不用看）
