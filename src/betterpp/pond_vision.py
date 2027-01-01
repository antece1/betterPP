# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）：
#   agent/inland_ai.py（白线 / 水面分割后处理）、agent/inland_fishing_vision.py（鱼塘鱼影、浮漂、水波纹）、
#   agent/navigation/line_contour.py（沿白线走的前瞻规划）、agent/tree_chopping_vision.py 的 build_player_sprite_mask。
# 改动：只用 v7 分割模型，去掉按颜色找白线的老办法和旧模型；白线蒙版由调用方传进来，每帧只分割一次。
"""鱼塘巡逻钓鱼的识别：白线（耕种土路 + 印花「绿茵场」）、鱼塘水面、鱼影、浮漂和水波纹，以及沿白线怎么走。

画面都是 1280x720 的 BGR 图，镜头压到最俯视，角色脚下大约在 (640, 450)。
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from betterpp import fish_models
from betterpp.coastal_fishing import fish_hud_mask, has_nearby_bullseye_beacon
from betterpp.fish_aim import PLAYER_SCREEN_CENTER, FishShadow, fish_from_detections, select_fish_shadows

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
    return PondScene(line, water, int(np.count_nonzero(line)), int(np.count_nonzero(water)))


# ====================================================================== 鱼影 / 浮漂

INLAND_FISH_MIN_Y: float = 115.0

INLAND_FISH_MAX_DIST_PX: float = 560.0

INLAND_READY_MIN_Y: float = 255.0

INLAND_READY_MAX_DIST_PX: float = 355.0

INLAND_SIDE_READY_MIN_Y: float = 275.0

INLAND_SIDE_READY_MAX_DIST_PX: float = 395.0

INLAND_LOWER_READY_MIN_Y: float = 430.0

INLAND_LOWER_READY_MAX_DIST_PX: float = 520.0

INLAND_BOTTOM_FIRST_Y_WEIGHT: float = 1.5

INLAND_AI_CONF_FISH: float = 0.35

INLAND_AI_CONF_GOLD: float = 0.36

INLAND_AI_ESCAPE_CONF_FISH: float = 0.22

INLAND_WATER_MAX_DIST_PX: float = 28.0

INLAND_LAND_BARRIER_MAX_SPAN_PX: float = 180.0

_BARRIER_RAY_SAMPLES: int = 32

SKIP_ZONE_RADIUS_PX: float = 110.0

SKIP_ZONE_TTL_S: float = 14.0

SKIP_ZONE_OUT_OF_RANGE_TTL_S: float = 8.0

AHEAD_CANCEL_HALF_W_PX: float = 90.0

AHEAD_CANCEL_MAX_Y_PX: float = 380.0

_RIPPLE_INNER_RADIUS_PX: float = 14.0

_RIPPLE_OUTER_RADIUS_PX: float = 45.0

_RIPPLE_WHITE_S_MAX: int = 120

_RIPPLE_WHITE_V_MIN: int = 140

_RIPPLE_MIN_RATIO: float = 0.11

SkipZone = tuple[float, float, float]  # (cx, cy, expire_at_monotonic)


def _build_inland_exclusion_mask(
    bgr: np.ndarray,
    *,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    line_mask: np.ndarray | None = None,
    water_mask: np.ndarray | None = None,
) -> np.ndarray:
    """不找鱼的地方：界面、角色自己和头顶名字、白线两边的土路（水面上的不挖）。"""
    h, w = bgr.shape[:2]
    mask = fish_hud_mask(bgr).copy()
    mask[build_player_sprite_mask(h, w) > 0] = 255

    px_i, py_i = round(player_xy[0]), round(player_xy[1])
    cv2.circle(mask, (px_i, py_i), 52, (255,), -1)
    # Own-nickname bar directly above the character's head.
    mask[max(0, py_i - 128) : max(0, py_i - 88), max(0, px_i - 72) : min(w, px_i + 72)] = 255

    if line_mask is not None:
        line = line_mask
        wm: np.ndarray | None = None
        if water_mask is not None and water_mask.ndim >= 2 and water_mask.size > 0:
            wm = (
                water_mask
                if water_mask.shape[:2] == (h, w)
                else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            )
            line = line.copy()
            line[wm > 0] = 0
        if int(np.count_nonzero(line)) > 0:
            # Dilate ~24 px around the white line (stays inside the ~90 px soil road, rejecting dirt-bank edges).
            road_strip = cv2.dilate(line, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)))
            if wm is not None:
                road_strip[wm > 0] = 0
            mask[road_strip > 0] = 255
    return mask


def _classify_water_lighting(bgr: np.ndarray, water_mask: np.ndarray | None) -> tuple[bool, bool]:
    """水面的光线：（金黄的黄昏，很暗的夜里）。"""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0 or bgr.ndim != 3:
        return (False, False)
    h, w = bgr.shape[:2]
    wm = (
        water_mask
        if water_mask.shape[:2] == (h, w)
        else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    )
    # Subsample by 4x for <0.1 ms latency
    sub_mask = wm[::4, ::4] > 0
    if int(np.count_nonzero(sub_mask)) < 120:
        return (False, False)
    pix = bgr[::4, ::4][sub_mask]
    mean_b = float(pix[:, 0].mean())
    mean_g = float(pix[:, 1].mean())
    mean_r = float(pix[:, 2].mean())
    is_warm_sunset = mean_b < mean_g * 0.78 and mean_b < 72.0 and mean_g >= 30.0
    is_dim_night = max(mean_b, mean_g, mean_r) < 88.0
    return (is_warm_sunset, is_dim_night)


def _normalize_water_for_fish_det(bgr: np.ndarray, *, is_warm_sunset: bool) -> np.ndarray:
    """黄昏 / 夜里的水面调成接近白天的颜色，再给鱼影模型看一遍。"""
    f = bgr.astype(np.float32)
    if is_warm_sunset:
        b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        out = np.stack(
            (
                np.clip(g * 1.45 + b * 0.25, 0.0, 255.0),
                np.clip(g * 1.25 + b * 0.15, 0.0, 255.0),
                np.clip(r * 0.72 + b * 0.15, 0.0, 255.0),
            ),
            axis=-1,
        )
        return out.astype(np.uint8)
    return np.clip(f * 1.42 + 14.0, 0.0, 255.0).astype(np.uint8)


def detect_inland_fish_shadows(
    bgr: np.ndarray,
    *,
    conf_fish: float = INLAND_AI_CONF_FISH,
    conf_gold: float = INLAND_AI_CONF_GOLD,
    max_y: int | None = None,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    exclude_xy: tuple[float, float] | None = None,
    line_mask: np.ndarray | None = None,
    water_mask: np.ndarray | None = None,
) -> list[FishShadow]:
    """找鱼塘里的鱼影和金边鱼。line_mask 给了就把白线那条路挖掉。"""
    fish_ai = fish_models.get_fish_detector()
    if bgr.size == 0:
        return []
    eff_water = water_mask
    hud_and_land = _build_inland_exclusion_mask(
        bgr,
        player_xy=player_xy,
        line_mask=line_mask,
        water_mask=eff_water,
    )
    eff_max_y = int(bgr.shape[0]) if max_y is None else int(max_y)
    ai_hits = list(
        fish_ai.detect(
            bgr,
            conf_fish=conf_fish,
            conf_gold=conf_gold,
            min_y=65,
            max_y=eff_max_y,
            hud_mask=hud_and_land,
            exclude_xy=exclude_xy,
            water_mask=eff_water,
            max_water_dist_px=INLAND_WATER_MAX_DIST_PX if eff_water is not None else None,
            pier_mask=None,
            player_xy=player_xy,
        )
    )

    is_warm_sunset, is_dim_night = _classify_water_lighting(bgr, eff_water)
    if eff_water is not None and (is_warm_sunset or is_dim_night):
        norm_bgr = _normalize_water_for_fish_det(bgr, is_warm_sunset=is_warm_sunset)
        extra_hits = fish_ai.detect(
            norm_bgr,
            conf_fish=conf_fish,
            conf_gold=conf_gold,
            min_y=65,
            max_y=eff_max_y,
            hud_mask=hud_and_land,
            exclude_xy=exclude_xy,
            water_mask=eff_water,
            max_water_dist_px=INLAND_WATER_MAX_DIST_PX,
            pier_mask=None,
            player_xy=player_xy,
        )
        for eh in extra_hits:
            dup_idx = next(
                (i for i, h0 in enumerate(ai_hits) if math.hypot(eh.cx - h0.cx, eh.cy - h0.cy) <= 38.0),
                None,
            )
            if dup_idx is None:
                ai_hits.append(eh)
            elif eh.confidence > ai_hits[dup_idx].confidence:
                ai_hits[dup_idx] = eh

    if not ai_hits:
        return []

    hsv_ai = (
        cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if any(d.is_gold and max(d.box[2], d.box[3]) <= 45 for d in ai_hits)
        else None
    )
    kept = [
        d
        for d in ai_hits
        if not (
            d.is_gold
            and hsv_ai is not None
            and max(d.box[2], d.box[3]) <= 45
            and has_nearby_bullseye_beacon(hsv_ai[:, :, 0], hsv_ai[:, :, 1], hsv_ai[:, :, 2], d.cx, d.cy)
        )
    ]
    return fish_from_detections(kept)


def _inland_cast_priority_key(fish: FishShadow, *, prioritize_gold: bool) -> tuple[int, float, float]:
    """同一档里先钓画面下面的：往前走一步它们就先出画面了。"""
    tier = 0 if (prioritize_gold and fish.is_gold) else 1
    score = float(fish.dist_to_player) - float(fish.cy) * INLAND_BOTTOM_FIRST_Y_WEIGHT
    return (tier, score, float(fish.dist_to_player))


def filter_castable_inland_fishes(
    fishes: Sequence[FishShadow],
    *,
    target_quality: str = "all",
    skip_zones: Iterable[SkipZone] = (),
    now: float = 0.0,
) -> list[FishShadow]:
    """按要钓的种类、距离、刚放弃过的位置筛一遍，排好先后。"""
    active_zones = [(zx, zy) for zx, zy, exp in skip_zones if exp > now]
    ranked = select_fish_shadows(list(fishes), target_quality=target_quality)
    out: list[FishShadow] = []
    for fish in ranked:
        if not (fish.cy >= INLAND_FISH_MIN_Y and fish.dist_to_player <= INLAND_FISH_MAX_DIST_PX):
            continue
        if any(math.hypot(fish.cx - zx, fish.cy - zy) <= SKIP_ZONE_RADIUS_PX for zx, zy in active_zones):
            continue
        out.append(fish)
    prioritize_gold = str(target_quality or "all").strip().lower() == "gold_priority"
    out.sort(key=lambda f: _inland_cast_priority_key(f, prioritize_gold=prioritize_gold))
    return out


def is_fish_separated_by_land_barrier(
    fish: FishShadow,
    water_mask: np.ndarray | None,
    *,
    player_xy: tuple[float, float] = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1])),
) -> bool:
    """人和鱼之间隔着草地（隔壁水塘 / 宽半岛）就返回 True，不隔着草地乱抛。"""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return False
    h, w = water_mask.shape[:2]
    px, py = float(player_xy[0]), float(player_xy[1])
    fx, fy = float(fish.cx), float(fish.cy)
    total_dist = math.hypot(fx - px, fy - py)
    if total_dist < 60.0:
        return False

    samples: list[bool] = []
    for i in range(_BARRIER_RAY_SAMPLES):
        t = 0.06 + (0.90 * i / max(1, _BARRIER_RAY_SAMPLES - 1))
        sx = round((px + (fx - px) * t) * w / 1280.0)
        sy = round((py + (fy - py) * t) * h / 720.0)
        x0, x1 = max(0, sx - 2), min(w, sx + 3)
        y0, y1 = max(0, sy - 2), min(h, sy + 3)
        if x1 <= x0 or y1 <= y0:
            samples.append(False)
            continue
        samples.append(bool(np.any(water_mask[y0:y1, x0:x1] > 0)))

    # 1. Detect water -> land (>=3) -> water crossing (land bridge separating two ponds).
    state = 0  # 0=init_land, 1=first_water, 2=mid_land
    w1_run = 0
    land_run = 0
    w2_run = 0
    for in_w in samples:
        if state == 0:
            if in_w:
                w1_run += 1
                if w1_run >= 2:
                    state = 1
            else:
                w1_run = 0
        elif state == 1:
            if not in_w:
                land_run += 1
                if land_run >= 3:
                    state = 2
            else:
                land_run = 0
        else:
            if in_w:
                w2_run += 1
                if w2_run >= 2:
                    return True
            else:
                w2_run = 0

    # 2. Detect wide land peninsula separating player from the next pond ahead.
    first_w_idx = next((idx for idx, v in enumerate(samples) if v), None)
    if first_w_idx is None:
        return True
    first_t = 0.06 + (0.90 * first_w_idx / max(1, _BARRIER_RAY_SAMPLES - 1))
    land_span_px = first_t * total_dist
    return land_span_px > INLAND_LAND_BARRIER_MAX_SPAN_PX


def is_ready_to_cast_inland(fish: FishShadow, *, water_mask: np.ndarray | None = None) -> bool:
    """鱼进了抛得到的范围（上面收紧、下面放宽）。"""
    if is_fish_separated_by_land_barrier(fish, water_mask):
        return False
    if fish.cy >= INLAND_READY_MIN_Y and fish.dist_to_player <= INLAND_READY_MAX_DIST_PX:
        return True
    if fish.cy >= INLAND_SIDE_READY_MIN_Y and fish.dist_to_player <= INLAND_SIDE_READY_MAX_DIST_PX:
        return True
    return fish.cy >= INLAND_LOWER_READY_MIN_Y and fish.dist_to_player <= INLAND_LOWER_READY_MAX_DIST_PX


def inland_cancel_cooldown_s(cancel_reason: str | None) -> float:
    """瞄准取消以后往前走多久再找鱼，免得原地反复试。"""
    if cancel_reason in ("out_of_range", "on_target_miss"):
        return 2.2
    if cancel_reason in ("no_reticle", "target_lost"):
        return 1.4
    return 1.8


def infer_cancel_hint(target: FishShadow) -> tuple[str | None, str | None]:
    """取消瞄准时往哪边拖回岸上：（海在哪边，方向）。"""
    px = float(PLAYER_SCREEN_CENTER[0])
    if abs(target.cx - px) < AHEAD_CANCEL_HALF_W_PX and target.cy < AHEAD_CANCEL_MAX_Y_PX:
        return (None, "down")
    return ("left" if target.cx < px else "right", None)


def detect_inland_bobber(
    bgr: np.ndarray,
    water_mask: np.ndarray | None,
) -> tuple[int, int] | None:
    """找水面上红白相间的浮漂，返回中心。"""
    if bgr.ndim != 3 or bgr.size == 0 or water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return None
    h, w = bgr.shape[:2]
    wm = (
        water_mask
        if water_mask.shape[:2] == (h, w)
        else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    )
    wm_roi = wm.copy()
    wm_roi[: round(h * 110.0 / 720.0), :] = 0
    wm_roi[round(h * 635.0 / 720.0) :, :] = 0
    wm_roi[:, : round(w * 160.0 / 1280.0)] = 0
    wm_roi[:, round(w * 1160.0 / 1280.0) :] = 0
    # Exclude bottom-right [Z] food & [Tab] tool HUD slots so food icons never match as a bobber.
    wm_roi[round(h * 525.0 / 720.0) :, round(w * 1005.0 / 1280.0) :] = 0
    # Exclude the character sprite & hands/cuffs so pinkish sleeves near the bank never match as a bobber.
    player_excl = build_player_sprite_mask(h, w).copy()
    pcx = round(float(PLAYER_TILE_CENTER_XY[0]) * w / 1280.0)
    pcy = round(float(PLAYER_TILE_CENTER_XY[1]) * h / 720.0)
    cv2.circle(player_excl, (pcx, pcy), round(78.0 * min(w / 1280.0, h / 720.0)), (255,), -1)
    wm_roi[player_excl > 0] = 0
    if int(np.count_nonzero(wm_roi)) < 1500:
        return None

    # Dilate moderately so a small non-water cutout right on the bobber stays included, without reaching shore/player.
    wm_dilated = cv2.dilate(wm_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    wm_dilated[player_excl > 0] = 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red = (((h_ch <= 15) | (h_ch >= 166)) & (s_ch >= 75) & (v_ch >= 85) & (wm_dilated > 0)).astype(np.uint8) * 255
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(red)

    best_xy: tuple[int, int] | None = None
    best_score = 0.0
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if not (35 <= area <= 380 and 6 <= bw <= 30 and 6 <= bh <= 30):
            continue
        if max(bw, bh) / max(1.0, float(min(bw, bh))) > 2.2:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        ix, iy = round(cx), round(cy)
        x0, x1 = max(0, ix - 56), min(w, ix + 57)
        y0, y1 = max(0, iy - 56), min(h, iy + 57)
        water_ring = float(np.mean(wm_roi[y0:y1, x0:x1] > 0))
        if water_ring < 0.52:
            continue
        # Require open water on all 4 cardinal sides so a character sleeve/hand at the bank edge never matches.
        sides_in_water = 0
        for sx0, sx1, sy0, sy1 in (
            (max(0, ix - 56), max(0, ix - 14), max(0, iy - 18), min(h, iy + 19)),
            (min(w, ix + 14), min(w, ix + 56), max(0, iy - 18), min(h, iy + 19)),
            (max(0, ix - 18), min(w, ix + 19), max(0, iy - 56), max(0, iy - 14)),
            (max(0, ix - 18), min(w, ix + 19), min(h, iy + 14), min(h, iy + 56)),
        ):
            if sx1 > sx0 and sy1 > sy0 and float(np.mean(wm_roi[sy0:sy1, sx0:sx1] > 0)) >= 0.22:
                sides_in_water += 1
        if sides_in_water < 4:
            continue
        lx0, lx1 = max(0, int(cx) - 24), min(w, int(cx) + 25)
        ly0, ly1 = max(0, int(cy) - 24), min(h, int(cy) + 25)
        white_px = int(np.count_nonzero((s_ch[ly0:ly1, lx0:lx1] <= 70) & (v_ch[ly0:ly1, lx0:lx1] >= 155)))
        if white_px < 40:
            continue
        score = min(float(area), 180.0) + min(float(white_px), 240.0) + water_ring * 120.0
        if score > best_score:
            best_score = score
            best_xy = (round(cx), round(cy))
    return best_xy


def detect_inland_bobber_ripple(
    bgr: np.ndarray,
    water_mask: np.ndarray | None,
    bobber_xy: tuple[int, int],
) -> bool:
    """浮漂周围有没有一圈水波纹（鱼碰钩了）。"""
    if bgr.ndim != 3 or bgr.size == 0 or water_mask is None or water_mask.ndim != 2 or water_mask.size == 0:
        return False
    h, w = bgr.shape[:2]
    wm = (
        water_mask
        if water_mask.shape[:2] == (h, w)
        else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    )
    scale = float(h) / 720.0
    rin = _RIPPLE_INNER_RADIUS_PX * scale
    rout = _RIPPLE_OUTER_RADIUS_PX * scale
    cx, cy = bobber_xy
    x0 = max(0, math.floor(cx - rout))
    x1 = min(w, math.ceil(cx + rout) + 1)
    y0 = max(0, math.floor(cy - rout))
    y1 = min(h, math.ceil(cy + rout) + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    roi = bgr[y0:y1, x0:x1]
    wm_roi = wm[y0:y1, x0:x1] > 0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    annulus = (dist2 >= rin * rin) & (dist2 <= rout * rout) & wm_roi
    total = int(np.count_nonzero(annulus))
    # A sliver of water or uniform glare is not evidence of a ripple.
    if total < max(64, 0.4 * math.pi * (rout * rout - rin * rin)):
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    white = (s <= _RIPPLE_WHITE_S_MAX) & (v >= _RIPPLE_WHITE_V_MIN) & annulus
    count = int(np.count_nonzero(white))
    ratio = count / total
    if ratio >= 0.75:
        return False
    if ratio >= _RIPPLE_MIN_RATIO:
        return True

    # Contact produces narrow cyan arcs, often above the red cap. Count angular
    # coverage rather than fill, so a bright fishing line cannot qualify alone.
    blue = (hsv[:, :, 0] >= 86) & (hsv[:, :, 0] <= 116) & (s >= 42) & (v >= 145)
    if np.count_nonzero(blue & wm_roi) < 12:
        return False
    local = cv2.blur(v, (9, 9))
    bright = blue & wm_roi & (cv2.subtract(v, local) >= 18)
    row, col = np.nonzero(bright)
    if len(row) < max(14, round(30 * scale)):
        return False
    dx = (col + x0 - cx) / scale
    for offset in (0, 7, 14, 21):
        dy = (row + y0 - cy) / scale + offset
        # Foreshortened rings project as ellipses on the water plane.
        radius = np.hypot(dx, dy * 1.35)
        sectors = np.floor(np.arctan2(dy * 1.35, dx) * (6 / math.pi)).astype(int) % 12
        for inner in (7, 12, 17, 22, 27, 32):
            band = (radius >= inner) & (radius < inner + 10)
            bins = np.bincount(sectors[band], minlength=12)
            if np.count_nonzero(bins >= max(2, round(3 * scale))) >= 7:
                return True
    return False


def shift_skip_zones(
    zones: list[SkipZone],
    *,
    shift_dx: float = 0.0,
    shift_dy: float = 0.0,
    now: float = 0.0,
) -> list[SkipZone]:
    """人走动以后，把放弃过的位置跟着画面挪，过期 / 出画面的丢掉。"""
    kept: list[SkipZone] = []
    for zx, zy, exp in zones:
        if exp <= now:
            continue
        nx = zx + float(shift_dx)
        ny = zy + float(shift_dy)
        if -80.0 <= nx <= 1360.0 and -40.0 <= ny <= 740.0:
            kept.append((nx, ny, exp))
    return kept


# ====================================================================== 沿白线走：前瞻点和转弯

DEFAULT_LOOKAHEAD_PX: float = 185.0

DEFAULT_PREVIEW_PX: float = 285.0

_DOWNSCALE: int = 4

_FORESHORTENING_Y: float = 0.75

_REAR_DEAD_END_MIN_PX: int = 900

_MIN_FORWARD_REACH_PX: float = 52.0

_MAX_ATTACH_DIST_PX: float = 380.0

_PIVOT_BEARING_DEG: float = 58.0

_PIVOT_GAIN_PX_PER_DEG: float = 5.0

_PIVOT_MAX_DX: int = 300

_PIVOT_MIN_DX: int = 40

_STEER_DEADBAND_DEG: float = 4.5

_ENDS_AHEAD_MAX_JUMP_DIST_PX: float = 130.0

# Untrusted zone around the character (1280x720 px offsets from the player tile center), down to the
# feet row. Hats, hair, wings, held items and shoes stick out of the tight sprite rectangle and the CV
# line detector reads them as pale ribbon (issues #554, #598, #619: x -62..+59, up to 163 px above the
# tile center in the reported screenshots). The sprite rectangle also cuts a line that runs beside the
# body into a short fragment ending at the feet. Ribbon in here is never a target.
_OUTFIT_ZONE_HALF_W_PX: float = 66.0

_OUTFIT_ZONE_TOP_PX: float = 168.0

# A forward component within this many quarter-res cells of the zone is the line passing the player.
_OUTFIT_ZONE_ATTACH_CELLS: int = 6

# Such a component must reach this far past the side of the zone, or past its top, to count as the
# route rather than an outfit part poking out of it. Past the top it is the old dead-end reach: a route
# ending closer than that straight ahead was already a dead end.
_OUTFIT_ZONE_MIN_SIDE_EXTENT_PX: float = 16.0

_OUTFIT_ZONE_MIN_TOP_EXTENT_PX: float = 52.0

_OUTFIT_ZONE_MIN_SPAN_PX: float = 24.0

# A line passing the player that reaches less far than this from the anchor ends here.
_MIN_THROUGH_PLAYER_REACH_PX: float = 110.0

# The first stretch past the zone gives the player's lateral offset only when it is this elongated.
_LATERAL_FIT_MIN_ELONGATION: float = 6.0

# A frontier farther round than this lies behind the player, on the leg already walked.
_MAX_FRONTIER_BEARING_DEG: float = 100.0

# A side arm level with the feet runs at least this far sideways; less is a staircase step just walked.
_SIDE_ARM_MIN_RUN_PX: float = 100.0

_SIDE_PREF_MIN_BEARING_DEG: float = 12.0

_SIDE_PREF_PENALTY_DEG: float = 95.0

# A sharp corner ahead: both look-ahead points lie on the next leg, at least this far apart across the screen,
# and that leg slopes at most this much on screen (turns of ~60-120 deg).
_CORNER_MIN_RUN_PX: float = 60.0

_CORNER_MAX_SLOPE: float = 0.45


@dataclass(frozen=True)
class LinePlan:
    """一帧画面里沿白线往前走的方案。bearing 是目标点的夹角（> 0 在右边）。"""

    found: bool
    at_dead_end: bool
    bearing_deg: float = 0.0
    preview_bearing_deg: float = 0.0
    seed_xy: tuple[float, float] = (0.0, 0.0)
    target_xy: tuple[float, float] = (0.0, 0.0)
    preview_xy: tuple[float, float] = (0.0, 0.0)
    dist_to_line_px: float = 0.0
    reach_px: float = 0.0
    rear_px: int = 0
    mask_px: int = 0


def _mask_hud_and_player(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    clean = mask.copy()
    clean[0 : round(h * 115.0 / 720.0), 0 : round(w * 190.0 / 1280.0)] = 0
    clean[0 : round(h * 110.0 / 720.0), round(w * 0.58) : w] = 0
    clean[round(h * 0.72) : h, round(w * 0.86) : w] = 0
    clean[round(h * 0.85) : h, 0 : round(w * 0.17)] = 0
    clean[build_player_sprite_mask(h, w) > 0] = 0
    return clean


def _geodesic_bfs(comp_mask: np.ndarray, sx: int, sy: int) -> tuple[np.ndarray, float]:
    sh, sw = comp_mask.shape
    dist_map = np.full((sh, sw), -1.0, dtype=np.float32)
    dist_map[sy, sx] = 0.0
    queue: deque[tuple[int, int]] = deque([(sx, sy)])
    nbrs = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, 1, 1.4142),
    )
    max_d = 0.0
    while queue:
        cx, cy = queue.popleft()
        cd = float(dist_map[cy, cx])
        max_d = max(max_d, cd)
        for dx, dy, wgt in nbrs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < sw and 0 <= ny < sh and comp_mask[ny, nx]:
                nd = cd + wgt
                prev = float(dist_map[ny, nx])
                if prev < 0.0 or nd < prev:
                    dist_map[ny, nx] = nd
                    queue.append((nx, ny))
    return dist_map, max_d


def _geodesic_multi_source(walkable: np.ndarray, sources: list[tuple[int, int, float]]) -> np.ndarray:
    """从几个起点沿白线量距离，走不到的是 -1。"""
    sh, sw = walkable.shape
    dist_map = np.full((sh, sw), -1.0, dtype=np.float32)
    ys, xs = np.nonzero(walkable)
    if ys.size == 0:
        return dist_map
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    walk = walkable[y0:y1, x0:x1].ravel().tolist()
    dist = [-1.0] * (bw * bh)
    best = [math.inf] * (bw * bh)
    heap: list[tuple[float, int]] = []
    for sx, sy, cost in sources:
        if not (x0 <= sx < x1 and y0 <= sy < y1):
            continue
        i = (sy - y0) * bw + (sx - x0)
        if walk[i] and cost < best[i]:
            best[i] = float(cost)
            heap.append((float(cost), i))
    heapq.heapify(heap)
    nbrs = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, 1, 1.4142),
    )
    while heap:
        cd, i = heapq.heappop(heap)
        if dist[i] >= 0.0:
            continue
        dist[i] = cd
        cy, cx = divmod(i, bw)
        for dx, dy, wgt in nbrs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < bw and 0 <= ny < bh:
                j = ny * bw + nx
                if walk[j] and dist[j] < 0.0:
                    nd = cd + wgt
                    if nd < best[j]:
                        best[j] = nd
                        heapq.heappush(heap, (nd, j))
    dist_map[y0:y1, x0:x1] = np.asarray(dist, dtype=np.float32).reshape(bh, bw)
    return dist_map


def _ground_bearing_deg(tx: float, ty: float, player_xy: tuple[float, float]) -> float:
    """画面上一点相对角色的地面夹角：0 正前方，±90 和脚平齐，再大就是身后。"""
    px, py = player_xy
    return math.degrees(math.atan2(tx - px, (py - ty) / _FORESHORTENING_Y))


@dataclass(frozen=True)
class _Frontier:
    x: float
    y: float
    bearing: float
    score: float


def _frontier_points(
    dist_map: np.ndarray,
    region: np.ndarray,
    arc_cells: float,
    *,
    player_xy: tuple[float, float],
    scale: int,
    preferred_side_sign: int = 0,
) -> list[_Frontier]:
    """白线上距离约 arc_cells 的那些点（岔开的每条各一个），身后的不要。"""
    reached = region & (dist_map >= 0.0)
    if not np.any(reached):
        return []
    max_d = float(dist_map[reached].max())
    target = min(max_d, max(0.0, arc_cells))
    band = reached & (dist_map >= target - 2.5) & (dist_map <= target + 2.5)
    if not np.any(band):
        band = reached & (dist_map >= max_d - 1.5)
    n_lbl, _, _, centroids = cv2.connectedComponentsWithStats(band.astype(np.uint8) * 255, connectivity=8)
    out: list[_Frontier] = []
    for lbl in range(1, n_lbl):
        tx = float(centroids[lbl][0]) * scale
        ty = float(centroids[lbl][1]) * scale
        bearing = _ground_bearing_deg(tx, ty, player_xy)
        if abs(bearing) > _MAX_FRONTIER_BEARING_DEG:
            continue
        score = abs(bearing)
        if (
            preferred_side_sign != 0
            and bearing * preferred_side_sign < 0.0
            and abs(bearing) >= _SIDE_PREF_MIN_BEARING_DEG
        ):
            score += _SIDE_PREF_PENALTY_DEG
        out.append(_Frontier(tx, ty, bearing, score))
    return out


def _best_frontier(points: list[_Frontier]) -> _Frontier | None:
    return min(points, key=lambda f: f.score) if points else None


@dataclass(frozen=True)
class _Trace:
    near: _Frontier
    far: _Frontier
    seed_xy: tuple[float, float]
    dist_to_line: float
    reach_px: float
    dead_end: bool


def _lateral_offset_px(
    dist_map: np.ndarray,
    region: np.ndarray,
    min_d: float,
    *,
    player_xy: tuple[float, float],
    scale: int,
) -> float:
    """人离白线横着差多少。"""
    ys, xs = np.where(region & (dist_map >= 0.0) & (dist_map <= min_d + 12.0))
    px, py = player_xy
    entry = int(np.argmin(dist_map[ys, xs]))
    ex, ey = float(xs[entry] * scale), float(ys[entry] * scale)
    fallback = (
        abs(ex - px) if (ey <= py - 40.0 and abs(ex - px) <= 95.0) else math.hypot(ex - px, max(0.0, ey - (py - 80.0)))
    )
    if xs.size < 6:
        return fallback
    gx = (xs.astype(np.float64) + 0.5) * scale
    gy = (ys.astype(np.float64) + 0.5) * scale / _FORESHORTENING_Y
    cx, cy = float(gx.mean()), float(gy.mean())
    evals, evecs = np.linalg.eigh(np.cov(np.stack([gx - cx, gy - cy])))
    if evals[1] < _LATERAL_FIT_MIN_ELONGATION * max(float(evals[0]), 1.0):
        return fallback
    vx, vy = float(evecs[0, 1]), float(evecs[1, 1])
    return abs((px - cx) * vy - (py / _FORESHORTENING_Y - cy) * vx)


def _check_overshot_side_arm(
    ribbon: np.ndarray,
    *,
    px_s: int,
    py_s: int,
    scale: int,
    player_xy: tuple[float, float],
    rear_px: int,
    mask_px: int,
    preferred_side_sign: int = 0,
    include_feet_row: bool = False,
) -> LinePlan | None:
    """稍微走过头了：脚边 / 脚后有一条横着的线，往那边转。"""
    sh, sw = ribbon.shape[:2]
    y0 = max(0, py_s - 10) if include_feet_row else min(sh, py_s + 3)
    y1 = min(sh, py_s + 26)
    if y1 <= y0:
        return None
    left_arm = ribbon[y0:y1, max(0, px_s - 65) : max(0, px_s - 22)]
    right_arm = ribbon[y0:y1, min(sw, px_s + 22) : min(sw, px_s + 65)]

    def _arm_px(arm: np.ndarray) -> int:
        # An arm runs sideways across the box; a short piece of the zigzag already walked (a staircase
        # step behind the feet) only clips a corner of it and must not turn the player back onto it.
        cols = np.flatnonzero(np.any(arm > 0, axis=0))
        if cols.size == 0 or (int(cols[-1]) - int(cols[0]) + 1) * scale < _SIDE_ARM_MIN_RUN_PX:
            return 0
        return int(np.count_nonzero(arm)) * (scale * scale)

    left_px = _arm_px(left_arm)
    right_px = _arm_px(right_arm)
    if max(left_px, right_px) < 420:
        return None
    if preferred_side_sign < 0 and left_px >= 420:
        sign = -1.0
    elif preferred_side_sign > 0 and right_px >= 420:
        sign = 1.0
    else:
        sign = -1.0 if left_px >= right_px else 1.0
    px, py = player_xy
    tx = px + sign * 180.0
    return LinePlan(
        found=True,
        at_dead_end=False,
        bearing_deg=sign * 92.0,
        preview_bearing_deg=sign * 92.0,
        seed_xy=(px + sign * 95.0, py + 24.0),
        target_xy=(tx, py + 12.0),
        preview_xy=(tx, py + 12.0),
        dist_to_line_px=95.0,
        reach_px=180.0,
        rear_px=rear_px,
        mask_px=mask_px,
    )


def _check_offtrack_reacquire(
    ribbon: np.ndarray,
    *,
    px_s: int,
    py_s: int,
    scale: int,
    player_xy: tuple[float, float],
    rear_px: int,
    mask_px: int,
    preferred_side_sign: int = 0,
) -> LinePlan | None:
    """走到草地上、整条线都在身后或旁边时，转回去找线。"""
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(ribbon, connectivity=8)
    best_cand: tuple[float, float, float, float, float, float] | None = None
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw_px = float(stats[lbl, cv2.CC_STAT_WIDTH]) * scale
        bh_px = float(stats[lbl, cv2.CC_STAT_HEIGHT]) * scale
        span_px = math.hypot(bw_px, bh_px)
        if area < 18 or span_px < 100.0:
            continue
        ys, xs = np.where(labels == lbl)
        dists = np.hypot((xs - px_s) * scale, (ys - py_s) * scale)
        idx = int(np.argmin(dists))
        dmin = float(dists[idx])
        if dmin > 280.0:
            continue
        # Reject a narrow vertical rear tail or brief forward blink on-track — only reacquire when
        # genuinely off-track onto grass with a clear lateral/corner track span in view.
        if dmin < 85.0 or bw_px < 180.0:
            continue
        # Pick the arm direction extending further sideways from the nearest point so the camera turns
        # cleanly toward the continuing corner leg rather than oscillating.
        sx_px = float(xs[idx]) * scale
        sy_px = float(ys[idx]) * scale
        left_count = int(np.count_nonzero(xs < px_s - 4))
        right_count = int(np.count_nonzero(xs > px_s + 4))
        if preferred_side_sign < 0 and left_count >= 6:
            sign = -1.0
        elif preferred_side_sign > 0 and right_count >= 6:
            sign = 1.0
        elif abs(right_count - left_count) >= 4:
            sign = 1.0 if right_count > left_count else -1.0
        else:
            sign = 1.0 if sx_px >= player_xy[0] else -1.0
        if best_cand is None or dmin < best_cand[0]:
            best_cand = (dmin, sx_px, sy_px, sign, span_px, bw_px)

    if best_cand is None:
        return None
    dmin, sx_px, sy_px, sign, span_px, _ = best_cand
    px, _py = player_xy
    # Pivot strongly toward the continuing track arm so subsequent frames re-center the line ahead.
    bearing = sign * 95.0
    tx = px + sign * 180.0
    return LinePlan(
        found=True,
        at_dead_end=False,
        bearing_deg=bearing,
        preview_bearing_deg=bearing,
        seed_xy=(sx_px, sy_px),
        target_xy=(tx, sy_px),
        preview_xy=(tx, sy_px),
        dist_to_line_px=dmin,
        reach_px=min(span_px, 200.0),
        rear_px=rear_px,
        mask_px=mask_px,
    )


def plan_white_line(
    line_mask: np.ndarray,
    *,
    lookahead_px: float = DEFAULT_LOOKAHEAD_PX,
    preview_px: float = DEFAULT_PREVIEW_PX,
    player_xy: tuple[float, float] | None = None,
    preferred_side_sign: int = 0,
) -> LinePlan:
    """从白线蒙版算出往哪走：前瞻点、预览点、离线多远、是不是到头了。"""
    if line_mask.ndim < 2 or line_mask.size == 0:
        return LinePlan(found=False, at_dead_end=False)
    h, w = line_mask.shape[:2]
    px, py = (
        (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
        if player_xy is None
        else (float(player_xy[0]), float(player_xy[1]))
    )

    clean = _mask_hud_and_player(line_mask)
    mask_px = int(np.count_nonzero(clean))
    if mask_px < 120:
        return LinePlan(found=False, at_dead_end=False, mask_px=mask_px)

    scale = _DOWNSCALE
    sh, sw = max(1, h // scale), max(1, w // scale)
    small = (cv2.resize(clean, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ribbon = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k5)

    px_s = round(px / scale)
    py_s = round(py / scale)
    rear_y = min(sh, py_s + 6)  # ~24 px behind player feet

    rear_strip = ribbon[min(sh, py_s + 4) : min(sh, py_s + 60), max(0, px_s - 50) : min(sw, px_s + 50)]
    rear_px = int(np.count_nonzero(rear_strip)) * (scale * scale)

    oz_x0 = max(0, math.floor((px - _OUTFIT_ZONE_HALF_W_PX) / scale))
    oz_x1 = min(sw, math.ceil((px + _OUTFIT_ZONE_HALF_W_PX) / scale))
    oz_y0 = max(0, math.floor((py - _OUTFIT_ZONE_TOP_PX) / scale))
    oz_y1 = rear_y
    trusted = ribbon.copy()
    trusted[oz_y0:oz_y1, oz_x0:oz_x1] = 0

    fwd = trusted.copy()
    fwd[rear_y:, :] = 0
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fwd, connectivity=8)

    attach = _OUTFIT_ZONE_ATTACH_CELLS
    ring = np.zeros((sh, sw), dtype=bool)
    ring[max(0, oz_y0 - attach) : oz_y1, max(0, oz_x0 - attach) : min(sw, oz_x1 + attach)] = True
    ring[oz_y0:oz_y1, oz_x0:oz_x1] = False

    attached: list[int] = []
    # The line ahead ends just past the top of the zone: a dead end even right at the start of a route.
    ends_ahead = False
    best_comp: int | None = None
    best_score = 1e9
    best_seed: tuple[int, int] | None = None
    best_seed_dist = 1e9
    anchor_y_s = py_s - 6
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        span = math.hypot(bw, bh) * scale
        if area < 4 or span < _OUTFIT_ZONE_MIN_SPAN_PX:
            continue
        ys, xs = np.where(labels == lbl)
        if np.any(ring[ys, xs]):
            # The line passes through the player: keep it unless it barely sticks out (an outfit part).
            side_px = float(np.max(np.maximum(np.maximum(oz_x0 - xs, xs - (oz_x1 - 1)), 0))) * scale
            top_px = float(np.max(np.maximum(oz_y0 - ys, 0))) * scale
            if side_px >= _OUTFIT_ZONE_MIN_SIDE_EXTENT_PX or top_px >= _OUTFIT_ZONE_MIN_TOP_EXTENT_PX:
                attached.append(lbl)
            elif top_px >= _OUTFIT_ZONE_MIN_SIDE_EXTENT_PX:
                ends_ahead = True
            continue
        if area < 8 or span < 44.0:
            continue
        dists = np.hypot((xs - px_s) * scale, (ys - anchor_y_s) * scale)
        idx = int(np.argmin(dists))
        dmin = float(dists[idx])
        if dmin > _MAX_ATTACH_DIST_PX:
            continue
        score = dmin + (120.0 if span < 100.0 else 0.0)
        if preferred_side_sign != 0:
            seed_dx = (float(xs[idx]) - px_s) * scale
            comp_dx = (float(np.mean(xs)) - px_s) * scale
            if seed_dx * preferred_side_sign < -18.0 and comp_dx * preferred_side_sign < -35.0:
                score += 95.0
        if score < best_score:
            best_score = score
            best_comp = lbl
            best_seed = (int(xs[idx]), int(ys[idx]))
            best_seed_dist = dmin

    traced: _Trace | None = None
    if attached:
        # Line passing through the player: seed it all around the zone at the straight-line cost from the
        # anchor, so the pieces the zone cuts it into join up and the arm most straight ahead wins.
        walk_cells = np.isin(labels, attached)
        src_y, src_x = np.where(walk_cells & ring)
        src_cost = np.hypot(src_x - px_s, src_y - anchor_y_s)
        dist_map = _geodesic_multi_source(
            walk_cells, [(int(x), int(y), float(c)) for x, y, c in zip(src_x, src_y, src_cost)]
        )
        near_pts: list[_Frontier] = []
        regions: list[np.ndarray] = []
        for lbl in attached:
            region = labels == lbl
            pts = _frontier_points(
                dist_map,
                region,
                float(lookahead_px) / scale,
                player_xy=(px, py),
                scale=scale,
                preferred_side_sign=preferred_side_sign,
            )
            near_pts.extend(pts)
            regions.extend([region] * len(pts))
        if near_pts:
            pick = min(range(len(near_pts)), key=lambda i: near_pts[i].score)
            near = near_pts[pick]
            region = regions[pick]
            far = _best_frontier(
                _frontier_points(
                    dist_map,
                    region,
                    float(preview_px) / scale,
                    player_xy=(px, py),
                    scale=scale,
                    preferred_side_sign=preferred_side_sign,
                )
            )
            d_reg = np.where(region & (dist_map >= 0.0), dist_map, np.inf)
            entry = np.unravel_index(int(np.argmin(d_reg)), d_reg.shape)
            min_d = float(d_reg[entry])
            max_d = float(dist_map[region].max())
            traced = _Trace(
                near=near,
                far=near if far is None else far,
                seed_xy=(float(entry[1] * scale), float(entry[0] * scale)),
                dist_to_line=_lateral_offset_px(dist_map, region, min_d, player_xy=(px, py), scale=scale),
                reach_px=max_d * scale,
                # The zone hides the line's first stretch, so measure what is left from the player.
                dead_end=max_d * scale < _MIN_THROUGH_PLAYER_REACH_PX,
            )

    no_near_part = best_comp is None or best_seed_dist > _ENDS_AHEAD_MAX_JUMP_DIST_PX
    if traced is None and ends_ahead and rear_px >= _REAR_DEAD_END_MIN_PX and no_near_part:
        # 线在前面直直地到头了：别被窄鱼塘对岸、U 形弯那边的另一条线带过去来回打转，只接同一条线上的小缺口
        return LinePlan(found=False, at_dead_end=True, rear_px=rear_px, mask_px=mask_px)

    if traced is None and best_comp is not None and best_seed is not None:
        comp_mask = labels == best_comp
        sx, sy = best_seed
        dist_map, max_d_cells = _geodesic_bfs(comp_mask, sx, sy)
        seed_x = float(sx * scale)
        seed_y = float(sy * scale)
        # Discount vertical torso-occlusion gap when the line runs straight through the player.
        torso_inline = seed_y <= py - 40.0 and abs(seed_x - px) <= 95.0
        gap_credit = min(best_seed_dist, 140.0 if torso_inline else 90.0)
        near_cells = max(28.0, float(lookahead_px) - gap_credit) / scale
        far_cells = max(48.0, float(preview_px) - gap_credit) / scale
        near_d = _best_frontier(
            _frontier_points(
                dist_map,
                comp_mask,
                near_cells,
                player_xy=(px, py),
                scale=scale,
                preferred_side_sign=preferred_side_sign,
            )
        )
        if near_d is not None:
            far_d = _best_frontier(
                _frontier_points(
                    dist_map,
                    comp_mask,
                    far_cells,
                    player_xy=(px, py),
                    scale=scale,
                    preferred_side_sign=preferred_side_sign,
                )
            )
            raw = max_d_cells * scale
            traced = _Trace(
                near=near_d,
                far=near_d if far_d is None else far_d,
                seed_xy=(seed_x, seed_y),
                dist_to_line=(
                    abs(seed_x - px) if torso_inline else math.hypot(seed_x - px, max(0.0, seed_y - (py - 80.0)))
                ),
                # Total forward reach from the player's feet (counting the player-body occluded straight span).
                reach_px=raw + (gap_credit if raw >= 40.0 else 0.0),
                dead_end=raw < _MIN_FORWARD_REACH_PX,
            )

    if traced is None and ends_ahead and rear_px >= _REAR_DEAD_END_MIN_PX:
        # The line runs on straight ahead and ends there: the character is on the route, not past a corner, so a
        # leg crossing just behind is the one it came along (walking on along a short last leg after a corner).
        # With no line under the feet the stub may be something pale (an outfit part): look beside and behind first.
        return LinePlan(found=False, at_dead_end=True, rear_px=rear_px, mask_px=mask_px)
    if traced is None:
        overshot = _check_overshot_side_arm(
            ribbon,
            px_s=px_s,
            py_s=py_s,
            scale=scale,
            player_xy=(px, py),
            rear_px=rear_px,
            mask_px=mask_px,
            preferred_side_sign=preferred_side_sign,
        )
        if overshot is not None:
            return overshot
        reacquire = _check_offtrack_reacquire(
            trusted,
            px_s=px_s,
            py_s=py_s,
            scale=scale,
            player_xy=(px, py),
            rear_px=rear_px,
            mask_px=mask_px,
            preferred_side_sign=preferred_side_sign,
        )
        if reacquire is not None:
            return reacquire
        return LinePlan(
            found=False,
            at_dead_end=(rear_px >= _REAR_DEAD_END_MIN_PX or ends_ahead),
            rear_px=rear_px,
            mask_px=mask_px,
        )

    at_dead_end = traced.dead_end and rear_px >= _REAR_DEAD_END_MIN_PX
    if at_dead_end:
        # Even when a tiny (<52 px) corner stub remains ahead of the feet (e.g. after returning from
        # shore-approach fishing right at a 90° bend), check for a continuing lateral side arm before
        # declaring a dead-end and triggering a false 180° turnaround.
        side_arm = _check_overshot_side_arm(
            ribbon,
            px_s=px_s,
            py_s=py_s,
            scale=scale,
            player_xy=(px, py),
            rear_px=rear_px,
            mask_px=mask_px,
            preferred_side_sign=preferred_side_sign,
            include_feet_row=True,
        )
        if side_arm is not None:
            return side_arm
    return LinePlan(
        found=True,
        at_dead_end=at_dead_end,
        bearing_deg=traced.near.bearing,
        preview_bearing_deg=traced.far.bearing,
        seed_xy=traced.seed_xy,
        target_xy=(traced.near.x, traced.near.y),
        preview_xy=(traced.far.x, traced.far.y),
        dist_to_line_px=traced.dist_to_line,
        reach_px=traced.reach_px,
        rear_px=rear_px,
        mask_px=mask_px,
    )


def white_line_pivot_dx(bearing_deg: float) -> int:
    """原地转向一步挪多少，转不过头。"""
    b = float(bearing_deg)
    dx = int(max(-_PIVOT_MAX_DX, min(_PIVOT_MAX_DX, round(b * _PIVOT_GAIN_PX_PER_DEG))))
    if 0 < abs(dx) < _PIVOT_MIN_DX:
        dx = _PIVOT_MIN_DX if dx > 0 else -_PIVOT_MIN_DX
    return dx


def white_line_steer_step(bearing_deg: float, last_bearing_deg: float, *, scale: float = 1.0) -> tuple[bool, int]:
    """边走边转：返回（要不要停下原地转，这一步挪多少）。"""
    b = float(bearing_deg)
    prev = float(last_bearing_deg)
    if abs(b) > _PIVOT_BEARING_DEG:
        return (True, white_line_pivot_dx(b))
    if abs(b) <= _STEER_DEADBAND_DEG:
        return (False, 0)
    if prev * b < 0.0 and abs(prev) < 35.0:
        gain, cap = 2.0, 150
    elif abs(b) >= 16.0 and prev * b > 0.0:
        gain, cap = 3.5, 195
    else:
        gain, cap = 2.5, 150
    s = max(1.0, float(scale))
    dx = int(max(-cap * s, min(cap * s, round(b * gain * s))))
    return (False, dx if abs(dx) >= 12 else 0)


def white_line_corner_leg_slope(plan: LinePlan, player_xy: tuple[float, float] | None = None) -> float | None:
    """前面是急弯时下一段线在画面上的斜率，不是急弯返回 None。"""
    if not plan.found or plan.at_dead_end:
        return None
    px = float(PLAYER_TILE_CENTER_XY[0]) if player_xy is None else float(player_xy[0])
    tx, ty = plan.target_xy
    qx, qy = plan.preview_xy
    run = qx - tx
    # The far point lies farther out along the leg, on the side the near one is on (or the near one straight ahead).
    if abs(run) < _CORNER_MIN_RUN_PX or (tx - px) * run < 0.0:
        return None
    slope = (qy - ty) / run
    return None if abs(slope) > _CORNER_MAX_SLOPE else slope


def white_line_corner_ahead_px(
    plan: LinePlan, player_xy: tuple[float, float] | None = None, *, leg_slope: float | None = None
) -> float | None:
    """离急弯拐点还有多少像素（负数 = 走过了），没有急弯返回 None。"""
    slope = white_line_corner_leg_slope(plan, player_xy)
    if slope is None:
        return None
    px, py = (
        (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
        if player_xy is None
        else (float(player_xy[0]), float(player_xy[1]))
    )
    tx, ty = plan.target_xy
    return py - (ty + (px - tx) * (slope if leg_slope is None else leg_slope))


def should_white_line_sprint(
    *,
    walking: bool,
    plan: LinePlan | None,
    has_fish_candidate: bool = False,
    fish_confirm_streak: int = 0,
    turn_in_place: bool = False,
    stall_ticks: int = 0,
    currently_sprinting: bool = False,
    straight_ticks: int = 3,
) -> bool:
    """直道够长、没有鱼、不转弯时才跑。"""
    if (
        (not walking)
        or plan is None
        or (not plan.found)
        or plan.at_dead_end
        or has_fish_candidate
        or fish_confirm_streak > 0
        or turn_in_place
        or stall_ticks > 0
    ):
        return False
    min_reach = 195.0 if currently_sprinting else 235.0
    if float(plan.reach_px) < min_reach:
        return False
    max_dist = 110.0 if currently_sprinting else 75.0
    if float(plan.dist_to_line_px) > max_dist:
        return False
    max_bearing = 15.0 if currently_sprinting else 10.0
    max_preview = 22.0 if currently_sprinting else 16.0
    if abs(float(plan.bearing_deg)) > max_bearing or abs(float(plan.preview_bearing_deg)) > max_preview:
        return False
    return not (not currently_sprinting and int(straight_ticks) < 3)
