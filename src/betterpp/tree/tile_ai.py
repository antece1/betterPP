# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）的 agent/tree_chopping/tile_ai.py
# （原作者 architect9331 及贡献者，AGPL-3.0-only）。
"""Registration-free ONNX chop-point semantic segmenter for 《星布谷地》(Petit Planet) auto tree chopping.

`ChopTileSegmenterAI` (`resource/model/tree/chop_tile_seg.onnx`, MobileNetV2 + /2-FPN, 480x288):
  - class 0: background (grass, tree canopies, stone paths, lit plazas, wooden cliffs, yellow grass)
  - class 1: chop_tile (原始沙土路 chop spots beside the white-line route across day, dusk, night,
             deep tree shade, and partial canopy occlusion — without relying on game clock / sun hours)
  - class 2: tilled_soil (耕种土路 roadbed auxiliary class)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from betterpp.fish_models import RouteSegmenter
from betterpp.tree.host import MODELS, Frame
from betterpp.tree.vision import build_chop_hud_mask, build_player_sprite_mask

CHOP_TILE_SEG_MODEL_PATH = MODELS / "chop_tile_seg.onnx"
DEFAULT_CHOP_TILE_THR = 0.50
DEFAULT_CHOP_TILE_GROW_THR = 0.25


def _hysteresis_tile_mask(prob: np.ndarray[Any, Any], seed_thr: float, grow_thr: float) -> Frame:
    """Keep connected components of `prob >= grow_thr` that contain at least one `prob >= seed_thr` pixel."""
    h, w = prob.shape[:2]
    s_thr = float(seed_thr)
    g_thr = min(s_thr, float(grow_thr))
    seed = prob >= s_thr
    if g_thr >= s_thr or not np.any(seed):
        return seed.astype(np.uint8) * 255
    low = (prob >= g_thr).astype(np.uint8)
    n, labels = cv2.connectedComponents(low, connectivity=8)
    if n <= 1:
        return np.zeros((h, w), dtype=np.uint8)
    hit = np.unique(labels[seed])
    hit = hit[hit > 0]
    if hit.size == 0:
        return np.zeros((h, w), dtype=np.uint8)
    lut = np.zeros(n, dtype=np.uint8)
    lut[hit] = 255
    return lut[labels]


@dataclass(frozen=True)
class ChopTileSegResult:
    tile_mask: Frame
    tile_px: int
    soil_mask: Frame | None = None
    soil_px: int = 0


class ChopTileSegmenterAI:
    """Thread-safe MobileNetV2-FPN chop-point segmenter (`bg / chop_tile / tilled_soil`)."""

    def __init__(self, model_path: Path = CHOP_TILE_SEG_MODEL_PATH) -> None:
        # 输入大小（480x288）、归一化都和鱼塘那个模型一样，直接用它的那一套
        self._net = RouteSegmenter(model_path)

    @property
    def ready(self) -> bool:
        return self._net.ready

    def segment(
        self,
        bgr: Frame,
        *,
        tile_thr: float = DEFAULT_CHOP_TILE_THR,
        grow_thr: float = DEFAULT_CHOP_TILE_GROW_THR,
        soil_thr: float = 0.45,
        mask_hud_and_player: bool = True,
    ) -> ChopTileSegResult | None:
        if bgr.size == 0:
            return None
        h, w = bgr.shape[:2]
        probs = self._net.probs(bgr)
        if probs is None or probs.shape[0] < 2:
            return None

        prob_tile = probs[1].astype(np.float32)
        if prob_tile.shape != (h, w):
            prob_tile = cv2.resize(prob_tile, (w, h), interpolation=cv2.INTER_LINEAR)
        if mask_hud_and_player:
            prob_tile[build_chop_hud_mask(h, w) > 0] = 0.0
            prob_tile[build_player_sprite_mask(h, w) > 0] = 0.0
        tile_full = _hysteresis_tile_mask(prob_tile, tile_thr, grow_thr)

        soil_full: Frame | None = None
        soil_px = 0
        if probs.shape[0] >= 3:
            so_s = (probs[2] >= float(soil_thr)).astype(np.uint8) * 255
            soil_full = cv2.resize(so_s, (w, h), interpolation=cv2.INTER_NEAREST)
            soil_px = int(np.count_nonzero(soil_full))

        return ChopTileSegResult(
            tile_mask=tile_full,
            tile_px=int(np.count_nonzero(tile_full)),
            soil_mask=soil_full,
            soil_px=soil_px,
        )


_segmenter = ChopTileSegmenterAI()


def get_chop_tile_segmenter() -> ChopTileSegmenterAI | None:
    return _segmenter if _segmenter.ready else None
