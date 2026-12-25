"""试听：不开游戏，在电脑里把曲子合成出来放给人听。

音高、节奏、和弦先后、长音按不按住，都和 MusicPlayer 在游戏里按的一样；音色是合成的，只求听得出对错。
游戏里点一下音能响多久没有量过，这里按听感估（TAP_SECONDS）。
"""

from __future__ import annotations

import ctypes
import io
import time
import wave
from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np

from betterpp.music import (
    CHORD_STAGGER,
    DRUM,
    GUITAR,
    HOLD_MIN,
    HOLD_RELEASE_EARLY,
    INSTRUMENTS,
    MARACAS,
    RECORDER,
    Note,
    Song,
    all_songs,
    parse_score,
)

RATE = 22050
LEAD = 0.15  # 开头留一点空白：声卡刚打开时会吞掉最前面一小段
TAIL = 1.2  # 最后一个音留多久的余音
TAP_SECONDS = {RECORDER: 0.45, GUITAR: 1.2, MARACAS: 0.12, DRUM: 0.3}
VOLUMES = {RECORDER: 0.34, GUITAR: 0.24, MARACAS: 0.16, DRUM: 0.4}

_SCALE = (0, 2, 4, 5, 7, 9, 11)  # 1 do … 7 ti 比 do 高几个半音
# 吉他 7 个键：C Dm Em F G Am G7（MIDI 音高，从低到高扫）
_CHORDS = {
    1: (48, 52, 55, 60, 64),
    2: (50, 57, 62, 65),
    3: (40, 47, 52, 55, 59, 64),
    4: (41, 48, 53, 57, 60, 65),
    5: (43, 47, 50, 55, 59, 67),
    6: (45, 52, 57, 60, 64),
    7: (43, 47, 50, 55, 59, 65),
}


def _hz(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _fade(sound: np.ndarray, attack: float, release: float) -> np.ndarray:
    """头尾各淡一小段，免得「啪」一声。"""
    a, r = min(len(sound), int(attack * RATE)), min(len(sound), int(release * RATE))
    sound[:a] *= np.linspace(0, 1, a)
    sound[len(sound) - r :] *= np.linspace(1, 0, r)
    return sound


@lru_cache(maxsize=512)
def tone(instrument: str, key: int, held_ms: int = 0) -> np.ndarray:
    """按一下这个键的声音；held_ms 不是 0 就是按住这么久（长音）。返回的数组是共用的，别改。"""
    seconds = held_ms / 1000 if held_ms else TAP_SECONDS[instrument]
    if instrument == GUITAR and held_ms:
        seconds += 0.1
    t = np.arange(int(seconds * RATE)) / RATE
    if instrument == RECORDER:
        phase = 2 * np.pi * _hz(72 + _SCALE[key - 1]) * t
        sound = np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase)
        if not held_ms:
            sound *= np.exp(-4 * t)
        sound = _fade(sound, 0.012, 0.05)
    elif instrument == GUITAR:
        sound = np.zeros_like(t)
        decay = 1.4 if held_ms else 3.0
        for i, midi in enumerate(_CHORDS[key]):
            late = t - i * 0.012  # 扫弦：一根一根响
            string = sum(
                np.sin(2 * np.pi * _hz(midi) * n * late) / n**1.6 * np.exp(-n * 0.8 * late) for n in range(1, 6)
            )
            sound += np.where(late >= 0, string * np.exp(-decay * np.maximum(late, 0)), 0) / 2.2
        sound = _fade(sound, 0.003, 0.08)
    elif instrument == MARACAS:
        noise = np.random.default_rng(key).standard_normal(len(t))
        noise = np.diff(noise, prepend=0.0)  # 去掉低频，剩「沙沙」
        sound = _fade(noise * np.exp(-(45 if key == 1 else 28) * t), 0.004, 0.02) * (0.5 if key == 1 else 1.0)
    else:
        noise = np.random.default_rng(key).standard_normal(len(t))
        if key == 1:  # 咚：往下滑的低音
            sound = np.sin(2 * np.pi * (70 * t + 2.5 * (1 - np.exp(-30 * t)))) * np.exp(-12 * t) * 1.5
        else:  # 哒：短噪声 + 一点高音
            sound = (0.5 * noise + 0.6 * np.sin(2 * np.pi * 420 * t)) * np.exp(-38 * t)
        sound = _fade(sound, 0.002, 0.03)
    return (sound * VOLUMES[instrument]).astype(np.float32)


def render_part(song: Song, speed: float = 1.0) -> np.ndarray:
    """一种乐器从头到尾一遍（浮点，还没压到 16 位）。"""
    notes: Sequence[Note] = parse_score(song.score)
    beat = 60.0 / (song.bpm * max(0.1, speed))
    total = sum(n.beats for n in notes) * beat
    out = np.zeros(int((LEAD + total + TAIL) * RATE) + RATE // 2, dtype=np.float32)
    at = LEAD
    for note in notes:
        length = note.beats * beat
        held = song.hold and length >= HOLD_MIN
        for i, key in enumerate(note.keys):
            late = i * CHORD_STAGGER  # 和弦和游戏里一样先低后高
            ms = max(1, round((length - HOLD_RELEASE_EARLY - late) * 1000)) if held else 0
            sound = tone(song.instrument, key, ms)
            start = int((at + late) * RATE)
            out[start : start + len(sound)] += sound
        at += length
    return out


def mix(parts: Sequence[np.ndarray]) -> np.ndarray:
    """几个声部叠在一起，压成 16 位。声音大的地方轻轻压住，不爆音。"""
    out = np.zeros(max(len(p) for p in parts), dtype=np.float32)
    for part in parts:
        out[: len(part)] += part
    return (np.tanh(out) * 32000).astype(np.int16)


def base_name(name: str) -> str:
    """伴奏的名字 → 它配的曲子：「A（吉他伴奏）」→「A」，「A（完全版·吉他伴奏）」→「A（完全版）」。"""
    for instrument in INSTRUMENTS:
        if name.endswith(f"（{instrument}伴奏）"):
            return name.removesuffix(f"（{instrument}伴奏）")
        if name.endswith(f"·{instrument}伴奏）"):
            return name.removesuffix(f"·{instrument}伴奏）") + "）"
    return name


def band_parts(name: str) -> dict[str, Song]:
    """和这首曲子（或伴奏）配成一套的每种乐器：{乐器: 曲子}，没有的乐器不在里面。"""
    base = base_name(name)
    parts: dict[str, Song] = {}
    for instrument in INSTRUMENTS:
        songs = all_songs(instrument)[0]
        # 名字就叫这个的只认竖笛（主旋律）；别的乐器只认伴奏
        found = [s for n, s in songs.items() if base_name(n) == base and (n == base) == (instrument == RECORDER)]
        if found:
            parts[instrument] = found[0]
    return parts


def _wav(pcm: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm.tobytes())
    return buf.getvalue()


_SND_ASYNC, _SND_NODEFAULT, _SND_MEMORY = 0x1, 0x2, 0x4


def _play_memory(wav: bytes | None) -> bool:
    """放一段内存里的 wav（马上返回）；None = 停下。放的时候 wav 不能被回收，由 PreviewPlayer 拿着。"""
    play = ctypes.windll.winmm.PlaySoundW
    play.argtypes = (ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint)
    if wav is None:
        return bool(play(None, None, 0))
    return bool(play(wav, None, _SND_MEMORY | _SND_ASYNC | _SND_NODEFAULT))


class PreviewPlayer:
    """放声音，一次只放一段（放新的会停掉旧的）。"""

    def __init__(
        self,
        play: Callable[[bytes | None], bool] = _play_memory,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._play = play
        self._clock = clock
        self._wav: bytes | None = None
        self._started = 0.0
        self._offset = 0.0
        self._length = 0.0
        self.owner = ""  # 谁在放（界面上哪个按钮要变成「停止」）

    def start(self, pcm: np.ndarray, owner: str = "", offset: float = 0.0) -> bool:
        """从第 offset 秒放起。电脑没有能用的声音输出时返回 False。"""
        self.stop()
        pcm = pcm[int(offset * RATE) :]
        if not len(pcm):
            return False
        self._wav = _wav(pcm)
        if not self._play(self._wav):
            self._wav = None
            return False
        self.owner, self._offset, self._length = owner, offset, len(pcm) / RATE
        self._started = self._clock()
        return True

    def stop(self) -> None:
        if self._wav is not None:
            self._play(None)  # 先停下，再放掉内存
        self._wav = None
        self.owner = ""

    def position(self) -> float | None:
        """放到第几秒了（从整段的开头算）；没在放返回 None。"""
        if self._wav is None:
            return None
        passed = self._clock() - self._started
        if passed >= self._length:
            self.stop()
            return None
        return self._offset + passed
