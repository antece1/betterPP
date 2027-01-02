# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的测试，改动见 tests/petit/conftest.py。
"""Pictures of one colour, for the screens that the tests draw. A scan takes thousands of them, and laying one out takes seven times as
long as copying one that is there."""

from functools import cache

import numpy as np


@cache
def _laid_out(height: int, width: int, colour: tuple[int, int, int]) -> np.ndarray:
    return np.full((height, width, 3), colour, np.uint8)


def blank(height: int, width: int, colour) -> np.ndarray:
    """One that the caller may draw on."""
    return _laid_out(height, width, tuple(colour)).copy()
