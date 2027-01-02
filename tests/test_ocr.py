"""文字识别的结果怎么读：新旧两种 RapidOCR 的返回值都要认。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from betterpp.ocr import RapidOcrReader

BOX = [[10, 20], [50, 20], [50, 36], [10, 36]]


@pytest.mark.parametrize(
    "result",
    [
        ([(BOX, "开始烹饪", 0.98)], 0.1),
        SimpleNamespace(boxes=np.array([BOX]), txts=("开始烹饪",), scores=(0.98,)),
    ],
)
def test_lines_with_scores(result: object) -> None:
    reader = RapidOcrReader()
    reader._engine = lambda _frame: result
    assert reader.scored_lines(np.zeros((40, 60, 3), np.uint8)) == [("开始烹饪", (10, 20, 40, 16), 0.98)]


@pytest.mark.parametrize("result", [(None, None), SimpleNamespace(boxes=None, txts=None, scores=None)])
def test_nothing_read(result: object) -> None:
    reader = RapidOcrReader()
    reader._engine = lambda _frame: result
    assert reader.scored_lines(np.zeros((40, 60, 3), np.uint8)) == []
    assert reader.scored_lines(np.zeros((0, 60, 3), np.uint8)) == []


def test_find_reads_the_same_area_only_once() -> None:
    """同一块画面连着找好几个词只认一次；画面变了（哪怕原地改的）就重新认。"""
    calls: list[int] = []
    reader = RapidOcrReader()
    reader._engine = lambda _f: calls.append(1) or ([(BOX, "背包已满", 0.9)], 0.1)
    frame = np.zeros((40, 60, 3), np.uint8)
    assert reader.find(frame, (0, 0, 60, 40), "鱼饵") is None
    assert reader.find(frame, (0, 0, 60, 40), "背包") == (30, 28)
    assert len(calls) == 1
    frame[5, 5] = 9
    assert reader.find(frame, (0, 0, 60, 40), "背包") == (30, 28)
    assert len(calls) == 2
