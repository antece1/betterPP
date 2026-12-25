"""手动调音：把简谱变成能一个个改的音，改完再写回简谱。界面在 tune_gui。

改音有一条规矩：别的音什么时候响不会跟着变，整首的长度也不变——不然改一个音，后面全错位，和乐队就对不上了。

调过的曲子存在 user/songs/<乐器>/调音/<曲子名>.txt，读曲子时盖过原来的（music.all_songs）；
原来的（内置的、自己放的文件）不动，删掉调音文件就恢复。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from betterpp.music import CHORD_MAX, RECORDER, TUNED_DIR, Song, load_song_file, parse_score, songs_dir

STEP = 0.25  # 改一下动多少拍
EPS = 1e-6


@dataclass(frozen=True)
class Event:
    """一个音（或和弦）：从第几拍开始（整首从 0 算）、几拍长、按哪几个键（从低到高）。"""

    start: float
    beats: float
    keys: tuple[int, ...]

    @property
    def end(self) -> float:
        return self.start + self.beats


Events = tuple[Event, ...]


def to_events(score: str) -> tuple[Events, float]:
    """简谱 → (所有的音, 整首几拍)。休止就是音和音之间的空。"""
    out: list[Event] = []
    at = 0.0
    for note in parse_score(score):
        if note.keys:
            out.append(Event(at, note.beats, note.keys))
        at += note.beats
    return tuple(out), at


def bar_lines(score: str) -> list[float]:
    """每条小节线在第几拍（最后一条是整首的末尾）。没写小节线的按 4 拍一小节。

    跨小节的连音整个写在前一小节里，那条线会晚一点、下一小节短一点：能看出来的挪回原位。
    """
    total = to_events(score)[1]
    lines: list[float] = []
    at = 0.0
    done = ""
    for piece in score.split("|")[:-1]:
        done += piece + " "
        at = sum(n.beats for n in parse_score(done)) if done.strip() else 0.0
        if at > EPS:
            lines.append(at)
    if not lines:
        return [float(b) for b in range(4, int(total) + 1, 4) if total - b > EPS] + [total]
    if total - lines[-1] > EPS:
        lines.append(total)
    # 一小节几拍：出现过的长度和平均长度都试，取挪完以后最整齐的
    tries = {*_sizes(lines), round(total / len(lines))}
    return max((_straighten(lines, size) for size in sorted(tries) if size), key=lambda ls: max(_sizes(ls).values()))


def _sizes(lines: list[float]) -> Counter[float]:
    return Counter(round(b - a, 6) for a, b in zip([0.0, *lines], lines, strict=False) if b - a > EPS)


def _straighten(lines: list[float], size: float) -> list[float]:
    """按一小节 size 拍，把被跨小节的连音推晚的线挪回去；几小节以内对不回来的（中间真有一小节不一样长）不动。"""
    lines = list(lines)
    start = 0.0
    for i, line in enumerate(lines):
        if line - start > size + EPS:
            for j in range(i + 1, min(i + 5, len(lines))):
                if abs(lines[j] - (start + (j - i + 1) * size)) < EPS:
                    lines[i] = start + size
                    break
        start = lines[i]
    return lines


# 一拍以内能用一个记号写出来的长度
_TOKENS = {
    1 / 8: "___",
    3 / 16: "___.",
    1 / 4: "__",
    3 / 8: "__.",
    7 / 16: "__..",
    1 / 2: "_",
    3 / 4: "_.",
    7 / 8: "_..",
}
_TOKENS[1 / 16] = "____"


def _write(keys: tuple[int, ...], beats: float) -> list[str]:
    """一个音写成简谱记号。凑不成一个记号的长度（比如 5/8 拍）：写能写的最长的，剩下的补休止。"""
    head = "0" if not keys else str(keys[0]) if len(keys) == 1 else f"[{''.join(map(str, keys))}]"
    whole = int(beats + EPS)
    part = beats - whole
    if part < EPS:
        return [head] + ["-"] * (whole - 1)
    size = max((s for s in _TOKENS if s <= part + EPS), default=0.0)
    if not size:
        raise ValueError(f"写不出这么短的音：{beats} 拍")
    out = [head + _TOKENS[size]] + ["-"] * whole
    return out + _write((), part - size) if part - size > EPS else out


def to_score(events: Sequence[Event], total: float, lines: Sequence[float]) -> str:
    """写回简谱：四小节一行。跨小节的音整个写在前一小节里，休止在小节线上断开。"""
    words: list[str] = []
    at = 0.0
    bar = 0

    def close_bars() -> None:
        nonlocal bar
        while bar < len(lines) and lines[bar] <= at + EPS:
            bar += 1
            words.append("|\n" if bar % 4 == 0 else "|")

    def rest_until(t: float) -> None:
        nonlocal at
        while t - at > EPS:
            stop = min(t, lines[bar]) if bar < len(lines) else t
            words.extend(_write((), stop - at))
            at = stop
            close_bars()

    for e in events:
        rest_until(e.start)
        words.extend(_write(e.keys, e.beats))
        at = e.end
        close_bars()
    rest_until(total)
    return "\n".join(line.strip() for line in " ".join(words).split("\n") if line.strip())


# ------------------------------------------------------------ 改音（都返回新的，不动原来的）


def _swap(events: Events, i: int, *new: Event) -> Events:
    return events[:i] + new + events[i + 1 :]


def set_key(events: Events, i: int, old: int, new: int) -> Events:
    """第 i 个音里的 old 换成 new。和弦里已经有 new 就不动。"""
    e = events[i]
    if new in e.keys or old not in e.keys:
        return events
    return _swap(events, i, replace(e, keys=tuple(sorted((set(e.keys) - {old}) | {new}))))


def move_start(events: Events, i: int, by: float) -> Events:
    """第 i 个音早一点（负）/ 晚一点（正）响；它在哪结束不变。前一个音原来紧挨着的话，跟着变长 / 变短。"""
    e = events[i]
    prev = events[i - 1] if i else None
    low = min(e.start, prev.start + min(STEP, prev.beats)) if prev else 0.0
    high = max(e.start, e.end - STEP)
    start = min(max(e.start + by, low), high)
    out = _swap(events, i, Event(start, e.end - start, e.keys))
    if prev and (prev.end > start or abs(prev.end - e.start) < EPS):
        out = _swap(out, i - 1, replace(prev, beats=start - prev.start))
    return out


def resize(events: Events, i: int, by: float, total: float) -> Events:
    """第 i 个音长一点 / 短一点。最长到下一个音响为止，短出来的是休止。"""
    e = events[i]
    limit = (events[i + 1].start if i + 1 < len(events) else total) - e.start
    return _swap(events, i, replace(e, beats=min(max(e.beats + by, min(STEP, e.beats)), limit)))


def remove(events: Events, i: int, key: int) -> Events:
    """删掉第 i 个音里的 key；和弦删完一个还剩一个。前后的音不动。"""
    e = events[i]
    keys = tuple(k for k in e.keys if k != key)
    return _swap(events, i, replace(e, keys=keys)) if keys else _swap(events, i)


def add(events: Events, at: float, key: int, total: float, chords: bool) -> tuple[Events, int]:
    """在第 at 拍加一个音，返回 (新的, 它是第几个)。

    空的地方：新加一个，最长一拍，不盖住后面的音。点在一个音的开头：竖笛加成和弦（满了就换掉离得最近的），
    别的乐器换成这个键。点在一个长音的中间：从这里断开，后半换成新的。
    """
    at = min(max(0.0, int((at + EPS) / STEP) * STEP), max(0.0, total - STEP))
    for i, e in enumerate(events):
        if e.start - EPS <= at < e.end - EPS or e.start - EPS < at + STEP - EPS and at < e.start:
            if at < e.start + STEP - EPS:  # 音的开头（音不在格子上时，格子里有它的开头也算）
                if key in e.keys:
                    return events, i
                if chords and len(e.keys) < CHORD_MAX:
                    return _swap(events, i, replace(e, keys=tuple(sorted((*e.keys, key))))), i
                near = min(e.keys, key=lambda k: abs(k - key))
                return set_key(events, i, near, key), i
            return _swap(events, i, replace(e, beats=at - e.start), Event(at, e.end - at, (key,))), i + 1
    i = sum(e.start < at for e in events)
    limit = events[i].start if i < len(events) else total
    return (*events[:i], Event(at, min(1.0, limit - at), (key,)), *events[i:]), i


# ------------------------------------------------------------ 存 / 恢复


def tuned_path(instrument: str, name: str, folder: Path | None = None) -> Path:
    return songs_dir(instrument, folder) / TUNED_DIR / f"{name}.txt"


def save_tuned(song: Song, folder: Path | None = None) -> Path:
    """存一份调过音的，先写临时文件再换，写到一半断了也不会弄坏上一次存的。"""
    path = tuned_path(song.instrument, song.name, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = ["# BetterPP 手动调过音的版本，盖过原来的；删掉这个文件就恢复原版", f"速度 {song.bpm}"]
    if song.hold:
        head.append("长音")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join([*head, song.score]) + "\n", encoding="utf-8")
    load_song_file(tmp)  # 确认读得回来
    tmp.replace(path)
    return path


def restore_original(instrument: str, name: str, folder: Path | None = None) -> bool:
    """删掉调音文件（改名留一份 .bak，点错了还能找回来）。返回原来有没有调过。"""
    path = tuned_path(instrument, name, folder)
    if not path.exists():
        return False
    path.replace(path.with_suffix(".bak"))
    return True


def can_chord(instrument: str) -> bool:
    return instrument == RECORDER
