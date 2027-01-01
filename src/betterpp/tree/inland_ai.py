# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）的 agent/inland_ai.py
# （原作者 architect9331 及贡献者，AGPL-3.0-only）。
"""路中间的白线和两边的土路：和鱼塘钓鱼用的是同一个模型，补线的步骤也是 pond_vision 里那一套。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from betterpp import fish_models, pond_vision
from betterpp.tree.host import Frame


@dataclass(frozen=True)
class InlandSegResult:
    white_line_mask: Frame
    water_mask: Frame
    white_line_px: int
    water_px: int
    soil_mask: Frame
    soil_px: int


class InlandSegmenterAI:
    @property
    def ready(self) -> bool:
        return fish_models.get_route_segmenter().ready

    def segment(
        self, bgr: Frame, *, white_line_thr: float = 0.42, water_thr: float = 0.50, soil_thr: float = 0.45
    ) -> InlandSegResult | None:
        if bgr.size == 0:
            return None
        probs = fish_models.get_route_segmenter().probs(bgr)
        if probs is None:
            return None
        h, w = bgr.shape[:2]
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        def full(channel: int, thr: float, opened: bool) -> Frame:
            small = (probs[channel] >= thr).astype(np.uint8) * 255
            if opened:
                small = cv2.morphologyEx(small, cv2.MORPH_OPEN, k3)
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

        line = full(1, white_line_thr, False)
        water = full(2, water_thr, True)
        soil = full(3, soil_thr, True)
        soil[water > 0] = 0
        soil_px = int(np.count_nonzero(soil))
        # 模型一点白线都没认出来时，要有更大一片土路才去补线（木桥、棕色家具不算）
        if soil_px >= (1200 if int(np.count_nonzero(line)) >= 200 else 3500):
            extra = pond_vision.extract_soil_guided_white_line(bgr, soil, water_mask=water, seed_line_mask=line)
            extra = pond_vision._gate_cv_components_by_neural_seed(extra, line)
            if np.any(extra):
                line = cv2.bitwise_or(line, extra)
                line[water > 0] = 0
        return InlandSegResult(line, water, int(np.count_nonzero(line)), int(np.count_nonzero(water)), soil, soil_px)


_segmenter = InlandSegmenterAI()


def get_inland_segmenter() -> InlandSegmenterAI | None:
    return _segmenter if _segmenter.ready else None
