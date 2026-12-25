"""试听：合成的声音时间点对、配套的乐器找得全、播放器的状态对。不真的放出声音。"""

from pathlib import Path

import numpy as np
import pytest

from betterpp import music, preview
from betterpp.music import DRUM, GUITAR, INSTRUMENTS, RECORDER, Song


def level(pcm: np.ndarray, at: float) -> float:
    i = int((preview.LEAD + at) * preview.RATE)
    return float(np.abs(pcm[i : i + int(0.03 * preview.RATE)]).max())


def test_notes_sound_on_time_and_rests_are_silent() -> None:
    pcm = preview.render_part(Song("x", 60, "1 0 1 0", DRUM))
    assert level(pcm, 0.0) > 0.05 and level(pcm, 2.0) > 0.05
    assert level(pcm, 0.9) == level(pcm, 1.9) == 0
    fast = preview.render_part(Song("x", 60, "1 0 1 0", DRUM), speed=2.0)
    assert level(fast, 1.0) > 0.05


def test_long_notes_ring_only_when_held() -> None:
    tap = preview.render_part(Song("x", 60, "5 - - -"))
    held = preview.render_part(Song("x", 60, "5 - - -", hold=True))
    assert level(tap, 2.0) == 0
    assert level(held, 3.5) > 0.1


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_every_key_has_a_sound(instrument: str) -> None:
    for key in music.INSTRUMENT_KEYS.get(instrument, music.NOTE_KEYS):
        sound = preview.tone(instrument, key)
        assert np.isfinite(sound).all() and np.abs(sound).max() > 0.05
    assert np.abs(preview.mix([np.full(10, 9.0, np.float32), np.ones(4, np.float32)])).max() <= 32000


def test_every_builtin_accompaniment_belongs_to_a_full_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(music, "SONGS_DIR", tmp_path)
    assert preview.base_name("A（吉他伴奏）") == "A"
    assert preview.base_name("A（完全版·架子鼓伴奏）") == "A（完全版）"
    for name in music.SONGS:
        if music.is_accompaniment(name):
            assert set(preview.band_parts(name)) >= set(INSTRUMENTS) - {RECORDER}
    assert set(preview.band_parts("铃儿响叮当（完全版）")) == set(INSTRUMENTS)
    assert set(preview.band_parts("小星星")) == {RECORDER}
    assert preview.band_parts("铃儿响叮当（完全版）")[GUITAR].instrument == GUITAR


def test_player_position_and_stop() -> None:
    played: list[bytes | None] = []
    now = [100.0]
    player = preview.PreviewPlayer(lambda w: played.append(w) or True, lambda: now[0])
    assert player.position() is None
    assert player.start(np.zeros(preview.RATE * 4, np.int16), "song", offset=1.0)
    assert played[0] is not None and played[0][:4] == b"RIFF"
    now[0] += 2.0
    assert player.position() == pytest.approx(3.0) and player.owner == "song"
    now[0] += 1.5  # 放完了
    assert player.position() is None and player.owner == "" and played[-1] is None


def test_no_sound_device() -> None:
    player = preview.PreviewPlayer(lambda _w: False)
    assert not player.start(np.zeros(100, np.int16), "song")
    assert player.position() is None and player.owner == ""
