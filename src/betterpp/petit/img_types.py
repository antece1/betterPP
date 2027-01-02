# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only），改动见 petit/__init__.py。
"""Shared image array types and OCR observations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

# OpenCV 4.10 MatLike-compatible numeric array (BGR/HSV/gray frames, uint8 masks, float32 maps).
Frame = NDArray[np.integer[Any] | np.floating[Any]]
MaskBool = NDArray[np.bool_]
F32Array = NDArray[np.float32]
I16Array = NDArray[np.int16]
U8Array = NDArray[np.uint8]


@dataclass(frozen=True)
class OCRHit:
    text: str
    box: tuple[int, int, int, int]
    score: float = 1.0
    # Raw framework fallbacks can omit a score. Preserve the action's historical
    # default without showing a made-up 1.000 in the video.
    video_score: float | None = field(default=None, compare=False, repr=False)

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)
