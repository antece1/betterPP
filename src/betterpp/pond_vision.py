# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）：
#   agent/inland_ai.py（白线 / 水面分割后处理）、agent/tree_chopping_vision.py 的 build_player_sprite_mask。
# 改动：只用 v7 分割模型，去掉按颜色找白线的老办法和旧模型；白线蒙版由调用方传进来，每帧只分割一次。
"""鱼塘巡逻钓鱼的画面分割：白线（耕种土路 + 印花「绿茵场」）和鱼塘水面。鱼影、浮漂、怎么走在 maapetit/inland。

画面都是 1280x720 的 BGR 图，镜头压到最俯视，角色脚下大约在 (640, 450)。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from betterpp import fish_models
from betterpp.coastal_vision import fish_hud_mask
from betterpp.pond_stripe import find_white_stripe

PLAYER_TILE_CENTER_XY: tuple[int, int] = (640, 450)  # 角色脚下那一格


def build_player_sprite_mask(h: int, w: int) -> np.ndarray:
    """角色身体那一块（头、身子、鞋）的蒙版，衣服颜色再像白线 / 浮漂也不算。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    sy = h / 720.0
    sx = w / 1280.0
    mask[
        max(0, round(306 * sy)) : min(h, round(395 * sy)),
        max(0, round(609 * sx)) : min(w, round(679 * sx)),
    ] = 255
    mask[
        max(0, round(395 * sy)) : min(h, round(459 * sy)),
        max(0, round(607 * sx)) : min(w, round(664 * sx)),
    ] = 255
    return mask


# ====================================================================== 白线 / 水面分割

_SOIL_CV_W = 480
_SOIL_CV_H = 270


@dataclass(frozen=True)
class PondScene:
    """一帧鱼塘画面的分割结果（255 = 是）。"""

    white_line_mask: np.ndarray
    water_mask: np.ndarray
    white_line_px: int
    water_px: int


def _valid_land_mask(
    h: int,
    w: int,
    water_mask: np.ndarray | None = None,
) -> np.ndarray:
    water_excl = np.zeros((h, w), dtype=bool)
    if water_mask is not None and water_mask.ndim >= 2 and water_mask.size > 0:
        wm = (
            water_mask
            if water_mask.shape[:2] == (h, w)
            else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        )
        water_excl = cv2.dilate(wm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0

    hud = np.zeros((h, w), dtype=bool)
    hud[: int(h * 0.12), int(w * 0.56) :] = True
    hud[: int(h * 0.14), : int(w * 0.16)] = True
    hud[int(h * 0.12) : int(h * 0.34), : int(w * 0.24)] = True
    hud[int(h * 0.84) :, : int(w * 0.16)] = True
    hud[int(h * 0.74) :, int(w * 0.86) :] = True
    hud[int(h * 0.94) :, int(w * 0.82) :] = True
    player_m = build_player_sprite_mask(h, w) > 0
    return (~water_excl) & (~hud) & (~player_m)


def _extract_thin_ribbons_in_corridor(
    im_bgr: np.ndarray,
    corridor: np.ndarray,
    valid_land: np.ndarray,
    soil_b: np.ndarray,
    *,
    sat_max: int,
    tophat_min: int,
    lum_delta: float,
    lum_floor: float,
    min_area: int,
    min_span: int,
    min_halo_soil_ratio: float,
) -> np.ndarray:
    """只在耕种土路的范围里找又细又亮的白线。"""
    h, w = im_bgr.shape[:2]
    lab = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0]
    S = hsv[:, :, 1]

    soil_pixels = L[soil_b]
    if soil_pixels.size < 120:
        return np.zeros((h, w), dtype=np.uint8)
    # Use lower-middle soil median (45th pct) so embedded white-line pixels don't lift the baseline.
    soil_L_ref = float(np.percentile(soil_pixels, 45))

    # Separable rectangular morphological opening (~3x faster than elliptical on CPU).
    k_th = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    L_open = cv2.morphologyEx(L, cv2.MORPH_OPEN, k_th)
    L_tophat = cv2.subtract(L, L_open)

    cand = (
        corridor
        & valid_land
        & (L_tophat >= tophat_min)
        & (L >= max(lum_floor, soil_L_ref + lum_delta))
        & (S <= sat_max)
    ).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    dist = cv2.distanceTransform(cand, cv2.DIST_L2, 5)
    fat = (dist > 6.5).astype(np.uint8) * 255
    if int(np.count_nonzero(fat)) > 0:
        cand[cv2.dilate(fat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0] = 0

    num_w, lbl_w, stats_w, _ = cv2.connectedComponentsWithStats(cand)
    wl = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_w):
        area = int(stats_w[i, cv2.CC_STAT_AREA])
        bw = int(stats_w[i, cv2.CC_STAT_WIDTH])
        bh = int(stats_w[i, cv2.CC_STAT_HEIGHT])
        if area < min_area or max(bw, bh) < min_span:
            continue
        if (area / max(1.0, float(bw * bh))) > 0.68 and min(bw, bh) > 14:
            continue
        comp = (lbl_w == i).astype(np.uint8) * 255
        halo = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) & (~comp)
        hp = int(np.count_nonzero(halo))
        if hp > 0 and (int(np.count_nonzero((halo > 0) & soil_b)) / hp) < min_halo_soil_ratio:
            continue
        wl[lbl_w == i] = 255
    return wl


def extract_soil_guided_white_line(
    bgr: np.ndarray,
    soil_mask: np.ndarray,
    water_mask: np.ndarray | None = None,
    seed_line_mask: np.ndarray | None = None,
) -> np.ndarray:
    """顺着模型认出来的土路找中间那条亮线：直角弯、Z 字弯、夜里发蓝的线都能补全。"""
    if bgr.ndim != 3 or bgr.size == 0 or soil_mask.ndim < 2 or soil_mask.size == 0:
        return np.zeros(bgr.shape[:2], dtype=np.uint8)
    oh, ow = bgr.shape[:2]
    w, h = _SOIL_CV_W, _SOIL_CV_H
    im = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA) if (oh, ow) != (h, w) else bgr
    sm = soil_mask if soil_mask.shape[:2] == (h, w) else cv2.resize(soil_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    valid_land = _valid_land_mask(h, w, water_mask)
    soil_u8 = ((sm > 0) & valid_land).astype(np.uint8) * 255
    if int(np.count_nonzero(soil_u8)) < 260:
        return np.zeros((oh, ow), dtype=np.uint8)

    # Close across the embedded white ribbon (including any neural white-line pixels) so the
    # corridor spans wide 90-degree corner apexes and oblique bends seamlessly.
    road_seed = soil_u8.copy()
    if seed_line_mask is not None and seed_line_mask.ndim >= 2 and seed_line_mask.size > 0:
        lm = (
            seed_line_mask
            if seed_line_mask.shape[:2] == (h, w)
            else cv2.resize(seed_line_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        )
        road_seed[(lm > 0) & valid_land] = 255
    soil_closed = cv2.morphologyEx(road_seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    soil_b = soil_u8 > 0
    corridor = (soil_closed > 0) & valid_land

    wl = _extract_thin_ribbons_in_corridor(
        im,
        corridor,
        valid_land,
        soil_b,
        sat_max=134,
        tophat_min=22,
        lum_delta=24.0,
        lum_floor=80.0,
        min_area=42,
        min_span=15,
        min_halo_soil_ratio=0.30,
    )
    return cv2.resize(wl, (ow, oh), interpolation=cv2.INTER_NEAREST) if (oh, ow) != (h, w) else wl


def _gate_cv_components_by_neural_seed(wl_cv: np.ndarray, wl_nn: np.ndarray) -> np.ndarray:
    """补出来的线必须挨着模型认出来的白线，免得在木桥、楼梯、家具上凭空多出一段。"""
    if int(np.count_nonzero(wl_cv)) == 0:
        return wl_cv
    if int(np.count_nonzero(wl_nn)) < 200:
        return wl_cv
    h, w = wl_cv.shape[:2]
    sw, sh = _SOIL_CV_W, _SOIL_CV_H
    cv_s = wl_cv if (h, w) == (sh, sw) else cv2.resize(wl_cv, (sw, sh), interpolation=cv2.INTER_NEAREST)
    nn_s = wl_nn if wl_nn.shape[:2] == (sh, sw) else cv2.resize(wl_nn, (sw, sh), interpolation=cv2.INTER_NEAREST)
    halo = cv2.dilate((nn_s > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0
    num, lbl, _, _ = cv2.connectedComponentsWithStats((cv_s > 0).astype(np.uint8), connectivity=8)
    kept = np.zeros((sh, sw), dtype=np.uint8)
    for i in range(1, num):
        comp = lbl == i
        if np.any(comp & halo):
            kept[comp] = 255
    return cv2.resize(kept, (w, h), interpolation=cv2.INTER_NEAREST) if (h, w) != (sh, sw) else kept


def segment_pond(
    bgr: np.ndarray,
    *,
    refine_white_line: bool = True,
    white_line_thr: float = 0.42,
    water_thr: float = 0.50,
    soil_thr: float = 0.45,
) -> PondScene | None:
    """分割白线和鱼塘水面。只要水面时 refine_white_line=False，省掉补线那几毫秒。模型用不了返回 None。"""
    if bgr is None or bgr.size == 0:
        return None
    probs = fish_models.get_route_segmenter().probs(bgr)
    if probs is None:
        return None
    h, w = bgr.shape[:2]
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def full(channel: int, thr: float, opened: bool) -> np.ndarray:
        small = (probs[channel] >= thr).astype(np.uint8) * 255
        if opened:
            small = cv2.morphologyEx(small, cv2.MORPH_OPEN, k3)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    line = full(1, white_line_thr, False)
    water = full(2, water_thr, True)
    if refine_white_line:
        soil = full(3, soil_thr, True)
        soil[water > 0] = 0
        # 模型一点白线都没认出来时，要有更大一片土路才去补线（木桥、棕色家具不算）
        min_soil = 1200 if int(np.count_nonzero(line)) >= 200 else 3500
        if int(np.count_nonzero(soil)) >= min_soil:
            extra = extract_soil_guided_white_line(bgr, soil, water_mask=water, seed_line_mask=line)
            extra = _gate_cv_components_by_neural_seed(extra, line)
            if np.any(extra):
                line = cv2.bitwise_or(line, extra)
                line[water > 0] = 0
        if (h, w) == (720, 1280):
            # 白线铺在石板这类别的地板上时模型认不出来，按「又亮又窄又长」补
            line = cv2.bitwise_or(line, find_white_stripe(bgr, line, water | fish_hud_mask(bgr)))
    return PondScene(line, water, int(np.count_nonzero(line)), int(np.count_nonzero(water)))
