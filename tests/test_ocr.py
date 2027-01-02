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
