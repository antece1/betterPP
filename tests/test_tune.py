"""手动调音：简谱 ↔ 一个个音，改音的规矩，存 / 恢复。"""

from itertools import pairwise
from pathlib import Path

import pytest

from betterpp import music, tune
from betterpp.music import DRUM, GUITAR, RECORDER, Song


@pytest.mark.parametrize("name", list(music.SONGS))
def test_builtin_songs_survive_round_trip(name: str) -> None:
    """不改直接存：每个音的时间、长短、键都不变，小节线也不变。"""
    score = music.SONGS[name].score
    events, total = tune.to_events(score)
    lines = tune.bar_lines(score)
    again = tune.to_score(events, total, lines)
    events2, total2 = tune.to_events(again)
    assert total2 == pytest.approx(total)
    assert [e.keys for e in events2] == [e.keys for e in events]
    assert [e.start for e in events2] == pytest.approx([e.start for e in events])
    assert [e.beats for e in events2] == pytest.approx([e.beats for e in events])
    assert tune.bar_lines(again) == pytest.approx(lines)


def test_bar_lines_undo_ties_and_keep_odd_bars() -> None:
    assert tune.bar_lines("1 2 3 4. | 5_ 6 7 1 | 1 2 | 3 - - - |") == [4, 8, 10, 14]  # 连音挪回来，真的 2/4 留着
    assert tune.bar_lines("1 - - - - -") == [4, 6]  # 没写小节线：4 拍一小节


def test_lengths_without_one_token_are_padded_with_rest() -> None:
    events = (tune.Event(0.0, 0.625, (1,)), tune.Event(0.625, 0.375, (2,)))
    out, total = tune.to_events(tune.to_score(events, 1.0, [1.0]))
    assert [(e.start, e.keys) for e in out] == [(0.0, (1,)), (0.625, (2,))]
    assert total == 1.0


EVENTS, TOTAL = tune.to_events("1 2 [35] 0 | 4 - 5 6 |")


def others(events: tune.Events, i: int) -> list[float]:
    return [e.start for n, e in enumerate(events) if n != i]


def test_edits_never_move_other_notes() -> None:
    for i in range(len(EVENTS)):
        for by in (-9.0, -0.25, 0.25, 9.0):
            moved = tune.move_start(EVENTS, i, by)
            sized = tune.resize(EVENTS, i, by, TOTAL)
            for new in (moved, sized):
                assert others(new, i) == others(EVENTS, i)
                assert all(a.end <= b.start + 1e-9 for a, b in pairwise(new))
                assert all(e.beats > 0 for e in new) and new[-1].end <= TOTAL
                assert tune.to_events(tune.to_score(new, TOTAL, [4, 8]))[1] == TOTAL


def test_change_and_remove_keys() -> None:
    assert tune.set_key(EVENTS, 0, 1, 7)[0].keys == (7,)
    assert tune.set_key(EVENTS, 2, 3, 6)[2].keys == (5, 6)
    assert tune.set_key(EVENTS, 2, 3, 5) == EVENTS  # 和弦里已经有了
    assert tune.remove(EVENTS, 2, 3)[2].keys == (5,)
    assert others(tune.remove(EVENTS, 1, 2), -1) == others(EVENTS, 1)


def test_add() -> None:
    new, i = tune.add(EVENTS, 3.3, 7, TOTAL, True)  # 休止里：加到下一个音为止
    assert new[i] == tune.Event(3.25, 0.75, (7,))
    new, i = tune.add(EVENTS, 0.1, 3, TOTAL, True)  # 音的开头：竖笛加成和弦，别的乐器换掉
    assert new[i].keys == (1, 3)
    assert tune.add(EVENTS, 0.1, 3, TOTAL, False)[0][0].keys == (3,)
    assert tune.add(EVENTS, 2.0, 6, TOTAL, True)[0][2].keys == (3, 6)  # 和弦满了：换离得最近的
    new, i = tune.add(EVENTS, 5.0, 1, TOTAL, True)  # 长音中间：断开
    assert (new[i - 1].beats, new[i]) == (1.0, tune.Event(5.0, 1.0, (1,)))


def test_saved_version_overrides_and_restores(tmp_path: Path) -> None:
    song = Song("小星星", 90, "7 7 7 7 |", RECORDER, True)
    path = tune.save_tuned(song, tmp_path)
    songs, errors = music.all_songs(RECORDER, tmp_path)
    assert not errors and songs["小星星"] == song
    assert tune.restore_original(RECORDER, "小星星", tmp_path) and not path.exists()
    assert music.all_songs(RECORDER, tmp_path)[0]["小星星"] == music.SONGS["小星星"]
    assert not tune.restore_original(RECORDER, "小星星", tmp_path)


def test_overrides_own_files_and_keeps_instruments_apart(tmp_path: Path) -> None:
    (tmp_path / GUITAR).mkdir()
    own = tmp_path / GUITAR / "扫弦.txt"
    own.write_text("1 2 3 4\n", encoding="utf-8")
    tune.save_tuned(Song("扫弦", 90, "5 5 5 5", GUITAR), tmp_path)
    assert music.all_songs(GUITAR, tmp_path)[0]["扫弦"].score == "5 5 5 5"
    assert own.read_text(encoding="utf-8") == "1 2 3 4\n"
    assert "扫弦" not in music.all_songs(DRUM, tmp_path)[0]
