# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# - agent/coastal_vision.py：segment_coastal_scene、detect_ocean_side、extend_ocean_with_surf、_row_shoreline_edge、
#   analyze_coastline、plan_coastal_contour_2d、_has_nearby_bullseye_beacon、detect_fish_shadows（模型那一支）、
#   coastal_scene_motion、build_hud_mask / _fish_hud_mask
# - agent/action/coastal_fishing.py：CoastalFishingAction.run（只留默认的 contour_2d 巡逻方案）、_walk_guarded、
#   _scan_360_in_place、_reacquire_lost_coast、_verify_fish_multi_angle、_finish_cast_and_reel、_turn_around、
#   _try_inland_edge_nudge、_return_seaward_after_bypass，以及
#   _contour_2d_steer_step、_should_contour_2d_sprint、_ensure_patrol_sprint、_curved_forward_progress_px 等小函数，
#   _smooth_turn_around、_try_smooth_turn_with_streak（伺服见 smooth_turn.py）、_recover_from_pier（见 position_reset.py）
# - agent/coastal_vision.py：extract_shore_features、match_shore_progress（岸上地标判断有没有在往前走）
# 识鱼灵敏度自适应和颜色识别兜底见 coastal_vision.py，码头 3-DOF 位姿见 pier_pose.py / pier_bypass.py，
# 弹窗 / 来电 / 饥饿条 / 渔获统计 / 足迹见 coastal_watch.py。没搬的：旧的巡逻方案、21:9 换算、测试模式、存样本。
"""海边巡逻钓鱼：镜头压到最俯视，沿海岸线走，看到鱼影就停下、换个角度确认、按住左键瞄准抛竿、等咬钩拉线，
钓完接着沿岸走；走到尽头 / 卡住就掉头沿反方向走，木码头挡路就从内陆绕过去。
看不到海了先原地找，再用 M 地图走回海边（map_return）；开了「自动复位」还不行就去一趟别人家再回来（position_reset）。

画面坐标都按 1280x720。海面 / 码头靠海边分割模型（coastal_seg.onnx），鱼影靠鱼影检测模型（fish_det.onnx），
抛竿落点（准星）的实线 / 虚线 / 红圈见 fish_aim。

沿岸转向（2D 等高线）：把海面和码头当障碍算距离场，取「离海 desired_offset 像素」那条等高线，
按海在哪一边定好前进方向，沿线往前量 165 像素当目标点，目标点相对角色的夹角就是要转的角度。
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from betterpp import daily, fish_models
from betterpp.cast_aim import (
    DEFAULT_CAST_STRATEGY,
    RouteRecast,
    aim_and_cast_reticle,
    resolve_cast_strategy,
)
from betterpp.coastal_vision import (
    CoastalAdaptiveTracker,
    build_hud_mask,
    detect_fish_shadows_cv,
    fish_hud_mask,
    has_nearby_bullseye_beacon,
    segment_open_ocean_cv,
)
from betterpp.coastal_watch import CoastalWatch, StaminaExhausted
from betterpp.fish_aim import (
    BAG_FULL_TEXTS,
    CENTER_TOAST_ROI,
    MOVE_KEYS,
    PLAYER_SCREEN_CENTER,
    RECAST_SEARCH_RADIUS_PX,
    VK_LSHIFT,
    VK_S,
    VK_SPACE,
    VK_W,
    CastOutcome,
    FindText,
    FishCtx,
    FishIO,
    FishShadow,
    PatrolLimits,
    ReticleVision,
    Stopped,
    finish_cast_and_reel,
    is_sprinting,
    match_fish_shadow,
    normalize_fish_target_quality,
    reacquire_nearby_fish,
    select_fish_shadows,
)
from betterpp.maa_runtime import MaaRuntime
from betterpp.map_return import return_to_coast_via_map
from betterpp.position_reset import recover_position
from betterpp.smooth_turn import SmoothTurnConfig, SmoothTurnServo
from betterpp.visit import find_code

_log = logging.getLogger(__name__)

COAST_RED_LINE_ROI = (80, 100, 1120, 480)
COASTAL_FISH_MAX_Y = 665


_SMOOTH_TURN_BACKOFF_S = 0.48
_INLAND_NUDGE_COOLDOWN_S = 20.0
_INLAND_NUDGE_MIN_OCEAN_RATIO = 0.12
_CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO = 0.14
_CONTOUR_2D_LAND_DEADEND_DIST_PX = 95.0
_PIER_RETURN_CLEAR_FOOT_MARGIN_PX = 40.0


@dataclass
class CoastalOptions:
    max_catches: int = 0  # 钓到这么多条就停（0 = 不限）
    target_quality: str = "all"  # all 全钓 | gold_priority 优先金边 | gold_only 只钓金边
    bite_timeout_s: int = 18
    reel_timeout_s: int = 45
    auto_eat: bool = True
    coast_offset_px: int = 45  # 离水边多远走（1280x720 像素）
    cast_strategy: str = DEFAULT_CAST_STRATEGY  # center_recheck 落点复核微调 | flick_cast 甩狙
    no_catch_stop_min: int = 0  # 连续这么多分钟没钓到就停（0 = 不限）
    max_minutes: int = 0  # 最多钓这么多分钟（0 = 不限）
    auto_reset: bool = False  # 找不到海 / 太久没钓到时去一趟别人的星球再回家，从码头重新开始
    pier_mode: str = "contour"  # contour 贴着码头外圈绕 | pose 认出码头的位置，照固定路线从内陆绕（经典 3-DOF）
    record_harvest: bool = True  # 认鱼名和稀有度，记进 user/config/fishing_stats
    claim_footprints: bool = False  # 开始时、每钓到一条后，右上角络米足迹有礼物就顺手领
    footprints_time: str = ""  # 填了 HH:MM 就改成每天到点领一次
    track_friend: bool = False  # 走丢了地图上又看不到海时，追踪 track_friend_name 走回海边
    track_friend_name: str = "艾莎莎尼"
    always_sprint: bool = False  # 全程按着冲刺走，弯道、码头边也不减速
    reset_code: str = ""  # 复位去哪个星球（星空码）；空着 = 从好友名单最上面往下试


# ====================================================================== 海面 / 海岸线


@dataclass(frozen=True)
class CoastlineState:
    ocean_side: str
    ocean_ratio: float  # 画面中间一大片（y 110~600）里海面的占比
    ahead_x: float | None  # 前方（y ≤ 330）水边的 x
    side_x: float | None  # 脚边（y ≥ 360）水边的 x
    steer_err_x: float | None  # > 0 往右转，< 0 往左转
    ahead_rows: int
    side_rows: int
    has_ahead_coast: bool
    front_ocean_ratio: float  # 正前方上半部分的海面占比
    inland_ocean_ratio: float  # 陆地那一侧的海面占比


@dataclass(frozen=True)
class Contour2DPlan:
    ocean_side: str
    bearing_deg: float  # 往前 165 像素的目标点的夹角（> 0 在右边）
    preview_bearing_deg: float  # 往前 280 像素的夹角（看前面有没有弯）
    dist_to_lane_px: float  # 角色离那条等高线多远
    player_ocean_dist_px: float  # 角色离海 / 码头多远
    target_xy: tuple[float, float]
    nearest_xy: tuple[float, float]
    preview_xy: tuple[float, float]
    arc_ahead_px: float


def segment_coastal_scene(
    bgr: np.ndarray, *, tracker: CoastalAdaptiveTracker | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """返回 (海面, 木码头)，都是 0/255。用海边分割模型；模型用不了就按颜色认海面，这时没有码头（None）。"""
    seg = fish_models.get_coastal_segmenter()
    res = seg.segment(bgr, ocean_thr=0.50, pier_thr=0.50)
    if res is not None:
        if tracker is not None:
            tracker.observe_ai_ocean(has_ocean=int(np.count_nonzero(res.ocean_mask)) >= 15000)
        return res.ocean_mask, res.pier_mask
    return segment_open_ocean_cv(bgr, tracker=tracker), None


def detect_ocean_side(ocean_mask: np.ndarray) -> str | None:
    """海在画面左半边还是右半边（看 y 110~600 那一段）；两边都不到 4% 返回 None。"""
    band = ocean_mask[110:600, :]
    mid = band.shape[1] // 2
    left_ratio = float(np.mean(band[:, :mid] > 0))
    right_ratio = float(np.mean(band[:, mid:] > 0))
    if max(left_ratio, right_ratio) < 0.04:
        return None
    if abs(left_ratio - right_ratio) < 0.02:
        return "left" if left_ratio >= right_ratio else "right"
    return "left" if left_ratio > right_ratio else "right"


def extend_ocean_with_surf(
    bgr: np.ndarray, ocean_mask: np.ndarray, *, pier_mask: np.ndarray | None = None
) -> np.ndarray:
    """把和海面连着的白色浪花也算成海（只给转向用）。

    晴天浪花能有 180~260 像素宽，夹在看不见的水边空气墙和深海之间；不算进去的话会一直往浪里走、顶着空气墙。
    只要亮的、偏冷 / 中性的白色（暖色干沙、黄绿草地都不算），去掉码头和角色自己，再要求和海面连在一起。
    """
    if bgr is None or ocean_mask is None or bgr.size == 0 or ocean_mask.size == 0:
        return ocean_mask
    if int(np.count_nonzero(ocean_mask)) < 15000:
        return ocean_mask
    h, w = ocean_mask.shape[:2]
    sw, sh = max(16, w // 2), max(16, h // 2)
    bgr_s = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    oc_s = cv2.resize(ocean_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    b = bgr_s[:, :, 0].astype(np.int16)
    g = bgr_s[:, :, 1].astype(np.int16)
    r = bgr_s[:, :, 2].astype(np.int16)
    v = np.maximum(np.maximum(b, g), r)
    cool_surf = ((v >= 175) & (r >= 120) & ((b - r) >= -10) & ((g - r) >= -5) & ((b - g) >= -18)).astype(np.uint8) * 255
    if pier_mask is not None and pier_mask.size > 0:
        pr_s = cv2.resize(pier_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        cool_surf[pr_s > 0] = 0
    # 去掉角色自己（白色 / 青色衣服别把浪花接到内陆）
    cv2.circle(cool_surf, (sw // 2, int(sh * 0.58)), max(12, int(sw * 0.038)), 0, -1)
    near_oc = cv2.dilate(oc_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)), iterations=5)
    cand = cv2.bitwise_and(cool_surf, near_oc)
    if int(np.count_nonzero(cand)) < 400:
        return ocean_mask
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    union = cv2.bitwise_or(oc_s, cand)
    num, lbl, _, _ = cv2.connectedComponentsWithStats(union)
    out_s = oc_s.copy()
    for comp in range(1, num):
        if np.any(oc_s[lbl == comp] > 0):
            out_s[lbl == comp] = 255
    return cv2.resize(out_s, (w, h), interpolation=cv2.INTER_NEAREST)


def _row_shoreline_edge(
    row: np.ndarray, ocean_side: str, *, center_x: int, bridge_px: int = 48, min_run_px: int = 25
) -> float | None:
    """一行里属于这一侧的水边 x。

    在细长半岛尖上，海会从上面绕到角色左右两边；直接取整行最左 / 最右会把对岸的海当成这边的水边，镜头左右来回抖。
    这里先把小于 bridge_px 的浪花空隙连起来，再以角色所在的陆地中心 center_x 为准只取这一侧的水边。
    """
    xs = np.nonzero(row)[0]
    if xs.size < min_run_px:
        return None
    gaps = np.nonzero(np.diff(xs) >= bridge_px)[0]
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps, [xs.size - 1]))
    runs = [
        (int(xs[s]), int(xs[e]))
        for s, e in zip(starts, ends, strict=True)
        if (int(xs[e]) - int(xs[s]) + 1) >= min_run_px
    ]
    if not runs:
        return None
    w = int(row.size)
    if ocean_side == "right":
        for idx, (r0, r1) in enumerate(runs):
            if r0 <= center_x <= r1:
                if idx + 1 < len(runs) and (runs[idx + 1][0] - r1) >= 100 and r0 <= 120:
                    return float(runs[idx + 1][0])
                return float(r0)
        right_runs = [r for r in runs if r[0] > center_x]
        return float(right_runs[0][0]) if right_runs else None
    for idx, (r0, r1) in enumerate(runs):
        if r0 <= center_x <= r1:
            if idx - 1 >= 0 and (r0 - runs[idx - 1][1]) >= 100 and r1 >= (w - 120):
                return float(runs[idx - 1][1])
            return float(r1)
    left_runs = [r for r in runs if r[1] < center_x]
    return float(left_runs[-1][1]) if left_runs else None


def analyze_coastline(ocean_mask: np.ndarray, ocean_side: str, *, desired_offset_px: float = 140.0) -> CoastlineState:
    """量水边位置，算转向误差（老的一维扫描线做法；现在主要用它的海面占比和「水边在不在」）。

    海在左：每行取这一侧海面的最右点，希望它在 x = 640 - desired_offset；海在右反过来。
    steer_err_x > 0 往右转，< 0 往左转。
    """
    ocean = ocean_mask
    fw = ocean.shape[1]
    ocean_ratio = float(np.mean(ocean[110:600, :] > 0))
    front_band = ocean[110:260, 480:800]
    front_ocean_ratio = float(np.mean(front_band > 0)) if front_band.size else 0.0
    inland_band = ocean[140:560, 680:] if ocean_side == "left" else ocean[140:560, :600]
    inland_ocean_ratio = float(np.mean(inland_band > 0)) if inland_band.size else 0.0

    num, labels, stats, _ = cv2.connectedComponentsWithStats(ocean)
    side_ocean = np.zeros_like(ocean)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] < 8000:
            continue
        x0 = stats[lbl, cv2.CC_STAT_LEFT]
        x1 = x0 + stats[lbl, cv2.CC_STAT_WIDTH]
        if (ocean_side == "left" and x0 < fw // 2) or (ocean_side == "right" and x1 > fw // 2):
            side_ocean[labels == lbl] = 255

    ahead_xs: list[float] = []
    side_xs: list[float] = []
    center_x = fw // 2
    for y in range(140, 500, 10):
        edge_x = _row_shoreline_edge(side_ocean[y, :], ocean_side, center_x=center_x)
        if edge_x is None:
            continue
        if y <= 330:
            ahead_xs.append(edge_x)
        elif y >= 360:
            side_xs.append(edge_x)
    ahead_x = float(np.median(ahead_xs)) if len(ahead_xs) >= 3 else None
    side_x = float(np.median(side_xs)) if len(side_xs) >= 3 else None
    side_sign = 1.0 if ocean_side == "left" else -1.0
    target_edge_x = 640.0 - side_sign * desired_offset_px
    steer_err_x: float | None = None
    if ahead_x is not None and side_x is not None:
        steer_err_x = 0.72 * ahead_x + 0.28 * side_x - target_edge_x
    elif ahead_x is not None:
        steer_err_x = ahead_x - target_edge_x
    elif side_x is not None:
        steer_err_x = side_x - target_edge_x
    return CoastlineState(
        ocean_side=ocean_side,
        ocean_ratio=ocean_ratio,
        ahead_x=ahead_x,
        side_x=side_x,
        steer_err_x=steer_err_x,
        ahead_rows=len(ahead_xs),
        side_rows=len(side_xs),
        has_ahead_coast=len(ahead_xs) >= 4,
        front_ocean_ratio=front_ocean_ratio,
        inland_ocean_ratio=inland_ocean_ratio,
    )


def plan_coastal_contour_2d(
    ocean_mask: np.ndarray | None,
    ocean_side: str,
    *,
    pier_mask: np.ndarray | None = None,
    desired_offset_px: float = 55.0,
    pier_extra_pad_px: float = 16.0,
    allow_pier_only: bool = False,
    lookahead_px: float = 165.0,
    preview_px: float = 280.0,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
) -> Contour2DPlan | None:
    """2D 等高线沿岸转向：取离海 / 码头 desired_offset_px 的等高线，沿线往前量 lookahead_px 当目标点。

    码头再往外胀 pier_extra_pad_px（木台阶、柱子会绊住人）。allow_pier_only：绕码头时画面里只剩码头没有海也能算。
    比一行行扫水边好在：尖岬、半岛、90° 内凹的湾、岸边的木码头都能统一处理。
    """
    if ocean_mask is None or getattr(ocean_mask, "ndim", 0) < 2 or ocean_mask.size == 0:
        return None
    h, w = ocean_mask.shape[:2]
    scale = 0.25
    sw = max(32, round(w * scale))
    sh = max(24, round(h * scale))

    # 1. 只留碰到画面边、够大的海面（内陆的小水洼、发蓝的石头不算），免得等高线在陆地里绕成圈
    oc_s = cv2.resize((ocean_mask > 0).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
    num_o, lbl_o, stats_o, _ = cv2.connectedComponentsWithStats(oc_s)
    min_oc_s = max(20, round(4000.0 * scale * scale))
    border_s = np.zeros((sh, sw), dtype=np.uint8)
    fallback_s = np.zeros((sh, sw), dtype=np.uint8)
    for lbl in range(1, num_o):
        if int(stats_o[lbl, cv2.CC_STAT_AREA]) < min_oc_s:
            continue
        x0 = int(stats_o[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats_o[lbl, cv2.CC_STAT_TOP])
        bw = int(stats_o[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats_o[lbl, cv2.CC_STAT_HEIGHT])
        fallback_s[lbl_o == lbl] = 255
        if x0 <= 1 or y0 <= 1 or (x0 + bw) >= (sw - 1) or (y0 + bh) >= (sh - 1):
            border_s[lbl_o == lbl] = 255
    blocked_s = border_s if int(np.count_nonzero(border_s)) >= min_oc_s else fallback_s
    has_ocean = int(np.count_nonzero(blocked_s)) >= min_oc_s
    if not has_ocean and not allow_pier_only:
        return None
    has_pier = False

    # 2. 码头也当障碍，往外胀大 pier_extra_pad_px，等高线就会从码头内陆那一侧绕过去
    if pier_mask is not None and getattr(pier_mask, "ndim", 0) >= 2 and pier_mask.size > 0:
        pr_s = cv2.resize((pier_mask > 0).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
        num_p, lbl_p, stats_p, _ = cv2.connectedComponentsWithStats(pr_s)
        min_pr_s = max(12, round(1200.0 * scale * scale))
        clean_pr = np.zeros((sh, sw), dtype=np.uint8)
        for lbl in range(1, num_p):
            if int(stats_p[lbl, cv2.CC_STAT_AREA]) >= min_pr_s:
                clean_pr[lbl_p == lbl] = 255
        if np.any(clean_pr):
            has_pier = True
            if pier_extra_pad_px > 0:
                size = max(1, round(pier_extra_pad_px * scale)) * 2 + 1
                clean_pr = cv2.dilate(clean_pr, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
            blocked_s = cv2.bitwise_or(blocked_s, clean_pr)
    if not has_ocean and not has_pier:
        return None

    # 3. 距离场：每个陆地点离最近的海 / 码头多远（1/4 尺寸）
    dist = cv2.distanceTransform((blocked_s == 0).astype(np.uint8), cv2.DIST_L2, 5)
    px_s = float(player_xy[0]) * scale
    py_s = float(player_xy[1]) * scale
    p_ix = int(np.clip(round(px_s), 0, sw - 1))
    p_iy = int(np.clip(round(py_s), 0, sh - 1))
    player_ocean_dist_px = float(dist[p_iy, p_ix]) / scale
    d_target = max(6.0, float(desired_offset_px) * scale)

    def extract_shore_chains(d_thr: float) -> list[tuple[np.ndarray, bool]]:
        safe = (dist >= d_thr).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(safe, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        chains: list[tuple[np.ndarray, bool]] = []
        margin = 3
        for cnt in cnts:
            pts = cnt[:, 0, :]
            if len(pts) < 12:
                continue
            is_shore = (
                (pts[:, 0] >= margin)
                & (pts[:, 0] <= sw - 1 - margin)
                & (pts[:, 1] >= margin)
                & (pts[:, 1] <= sh - 1 - margin)
            )
            if not np.any(is_shore):
                continue
            if np.all(is_shore):
                chains.append((pts.astype(np.float32), True))
                continue
            first_off = int(np.nonzero(~is_shore)[0][0])
            pts_r = np.roll(pts, -first_off, axis=0)
            sh_r = np.roll(is_shore, -first_off)
            idx = np.nonzero(sh_r)[0]
            splits = np.nonzero(np.diff(idx) > 1)[0]
            starts = np.concatenate(([0], splits + 1))
            ends = np.concatenate((splits, [len(idx) - 1]))
            for s, e in zip(starts, ends, strict=True):
                seg = pts_r[idx[s] : idx[e] + 1]
                if len(seg) >= 10:
                    chains.append((seg.astype(np.float32), False))
        return chains

    chains = extract_shore_chains(d_target)
    if not chains:
        chains = extract_shore_chains(max(4.0, d_target * 0.55))
    if not chains:
        return None
    long_chains = [ch for ch in chains if len(ch[0]) >= 16]
    if long_chains:
        chains = long_chains

    # 4. 按距离场的方向给每条等高线定前进方向：走的时候海一直在 ocean_side 那一边
    oriented: list[tuple[np.ndarray, bool]] = []
    for pts, is_closed in chains:
        n = len(pts)
        step = max(2, min(6, n // 4))
        votes = 0.0
        for i in range(0, n, max(1, n // 12)):
            p0 = pts[(i - step) % n] if is_closed else pts[max(0, i - step)]
            p1 = pts[(i + step) % n] if is_closed else pts[min(n - 1, i + step)]
            tx, ty = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            norm = math.hypot(tx, ty)
            if norm < 1e-3:
                continue
            tx /= norm
            ty /= norm
            rx, ry = -ty, tx  # 画面坐标（x 右、y 下）里切线右手边的法向
            cx, cy = float(pts[i, 0]), float(pts[i, 1])
            probe = 3.0
            rx_p = int(np.clip(round(cx + rx * probe), 0, sw - 1))
            ry_p = int(np.clip(round(cy + ry * probe), 0, sh - 1))
            lx_p = int(np.clip(round(cx - rx * probe), 0, sw - 1))
            ly_p = int(np.clip(round(cy - ry * probe), 0, sh - 1))
            diff = float(dist[ly_p, lx_p] - dist[ry_p, rx_p])
            votes += diff if ocean_side == "right" else -diff
        if votes < 0.0:
            pts = pts[::-1].copy()
        oriented.append((pts, is_closed))

    # 5. 离角色最近的那条线和最近点
    best: tuple[float, int, np.ndarray, bool] | None = None
    for pts, is_closed in oriented:
        d2 = (pts[:, 0] - px_s) ** 2 + (pts[:, 1] - py_s) ** 2
        i0 = int(np.argmin(d2))
        min_d = math.sqrt(float(d2[i0]))
        if best is None or min_d < best[0]:
            best = (min_d, i0, pts, is_closed)
    assert best is not None
    min_d_s, i0, pts, is_closed = best
    dist_to_lane_px = min_d_s / scale
    # 离线远的时候前瞻短一点，先拉回线上；在线上用完整前瞻平滑过弯
    eff_look_px = max(95.0, float(lookahead_px) - 0.35 * max(0.0, dist_to_lane_px - 100.0))

    def march_arc(arc_px: float) -> tuple[float, float, float]:
        n = len(pts)
        target_s = max(8.0, arc_px * scale)
        acc = 0.0
        cur = i0
        steps = 0
        while acc < target_s and steps < n - 1:
            nxt = (cur + 1) % n if is_closed else cur + 1
            if nxt >= n:
                break
            acc += math.hypot(float(pts[nxt, 0] - pts[cur, 0]), float(pts[nxt, 1] - pts[cur, 1]))
            cur = nxt
            steps += 1
        end_x, end_y = float(pts[cur, 0]), float(pts[cur, 1])
        # 快到线的尽头（画面边）了：沿末端方向往外推，免得夹角塌掉或反过来
        if (not is_closed) and acc < 7.5 and n >= 4:
            back = max(0, cur - min(8, n - 1))
            tx = float(pts[cur, 0] - pts[back, 0])
            ty = float(pts[cur, 1] - pts[back, 1])
            norm = math.hypot(tx, ty)
            if norm > 1e-3:
                rem = max(0.0, 28.0 - acc)
                end_x += (tx / norm) * rem
                end_y += (ty / norm) * rem
        return end_x / scale, end_y / scale, acc / scale

    tx_full, ty_full, arc_ahead_px = march_arc(eff_look_px)
    px_far, py_far, _ = march_arc(max(eff_look_px, float(preview_px)))
    nx_full = float(pts[i0, 0]) / scale
    ny_full = float(pts[i0, 1]) / scale
    bearing_deg = math.degrees(math.atan2(tx_full - float(player_xy[0]), float(player_xy[1]) - ty_full))
    preview_bearing_deg = math.degrees(math.atan2(px_far - float(player_xy[0]), float(player_xy[1]) - py_far))
    return Contour2DPlan(
        ocean_side=ocean_side,
        bearing_deg=bearing_deg,
        preview_bearing_deg=preview_bearing_deg,
        dist_to_lane_px=dist_to_lane_px,
        player_ocean_dist_px=player_ocean_dist_px,
        target_xy=(tx_full, ty_full),
        nearest_xy=(nx_full, ny_full),
        preview_xy=(px_far, py_far),
        arc_ahead_px=arc_ahead_px,
    )


def detect_fish_shadows(
    bgr: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
    pier_mask: np.ndarray | None = None,
    max_y: int = 575,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    exclude_xy: tuple[float, float] | None = None,
    tracker: CoastalAdaptiveTracker | None = None,
) -> list[FishShadow]:
    """找海里的鱼影（含金边鱼），按离角色由近到远排。只认海面 22 像素以内的（沙滩上的海胆、海星不算）。"""
    tracker = tracker or CoastalAdaptiveTracker()
    h, w = bgr.shape[:2]
    if ocean_mask is not None:
        ocean = ocean_mask
    else:
        ocean, seg_pier = segment_coastal_scene(bgr, tracker=tracker)
        if pier_mask is None:
            pier_mask = seg_pier
    detector = fish_models.get_fish_detector()
    hud = fish_hud_mask(bgr)
    if not detector.ready:
        return detect_fish_shadows_cv(
            bgr, ocean=ocean, hud=hud, max_y=max_y, player_xy=player_xy, tracker=tracker, exclude_xy=exclude_xy
        )
    ocean_gate = ocean if int(np.count_nonzero(ocean)) >= 8000 else np.zeros((h, w), dtype=np.uint8)
    hits = detector.detect(
        bgr,
        conf_fish=max(0.16, min(0.45, 0.20 * tracker.branch_scale("ai_fish"))),
        conf_gold=max(0.20, min(0.55, 0.26 * tracker.branch_scale("ai_gold"))),
        min_y=65,
        max_y=max_y,
        hud_mask=hud,
        exclude_xy=exclude_xy,
        water_mask=ocean_gate,
        max_water_dist_px=22.0,
        pier_mask=pier_mask,
        player_xy=player_xy,
    )
    hsv = (
        cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV) if any(d.is_gold and max(d.box[2], d.box[3]) <= 45 for d in hits) else None
    )
    out: list[FishShadow] = []
    for d in hits:
        if (
            d.is_gold
            and hsv is not None
            and max(d.box[2], d.box[3]) <= 45
            and has_nearby_bullseye_beacon(hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2], d.cx, d.cy)
        ):
            continue
        out.append(
            FishShadow(
                cx=d.cx,
                cy=d.cy,
                area_px=d.area_px,
                peak_contrast=round(d.confidence * 100.0, 1),
                box=d.box,
                dist_to_player=d.dist_to_player,
                is_gold=d.is_gold,
                source="ai_gold" if d.is_gold else "ai_fish",
            )
        )
    return out


def coastal_scene_motion(
    prev: np.ndarray | None, curr: np.ndarray, *, ocean_side: str | None = None, ocean_mask: np.ndarray | None = None
) -> float:
    """俯视画面里岸上景物滚动有多快（越小越像卡住了）。只看陆地那一半的干燥景物，浪花闪烁不算。"""
    if prev is None or prev.shape != curr.shape:
        return 99.0
    if ocean_side == "left":
        sl = (slice(130, 580), slice(700, 1180))
    elif ocean_side == "right":
        sl = (slice(130, 580), slice(100, 580))
    else:
        sl = (slice(130, 580), slice(180, 1100))
    p_roi = prev[sl]
    c_roi = curr[sl]
    hsv = cv2.cvtColor(c_roi, cv2.COLOR_BGR2HSV)
    solid = (hsv[:, :, 1] <= 105) & (hsv[:, :, 2] >= 20) & (hsv[:, :, 2] <= 238)
    if ocean_side is None:
        solid[200:380, 380:540] = False
    diff = cv2.absdiff(p_roi, c_roi).mean(axis=2)
    if int(np.count_nonzero(solid)) >= 3000:
        return float(np.mean(diff[solid]))
    # 水下珊瑚浅滩：用相位相关看整体有没有平移
    pg = cv2.cvtColor(p_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cg = cv2.cvtColor(c_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hann = cv2.createHanningWindow((pg.shape[1], pg.shape[0]), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(pg, cg, hann)
    if resp >= 0.22 and math.hypot(sx, sy) <= 2.5:
        return 0.0
    ocean = segment_coastal_scene(curr)[0] if ocean_mask is None else ocean_mask
    non_ocean = ocean[sl] == 0
    if int(np.count_nonzero(non_ocean)) >= 3000:
        return float(np.mean(diff[non_ocean]))
    return float(np.mean(diff))


# ====================================================================== 巡逻里的小规则


def cancel_fish_cooldown_s(cancel_reason: str | None) -> float:
    """取消抛竿以后多久不再找鱼：准星 / 鱼临时丢了马上再找；不是真鱼 / 够不着就先走过去。"""
    if cancel_reason in ("no_reticle", "target_lost"):
        return 0.35
    if cancel_reason == "on_target_miss":
        return 1.5
    return 2.4


def next_quick_stall_streak(walk_time: float, last_turnaround_walk: float, quick_stall_streak: int) -> int:
    """掉头后 9 秒步行内又卡住：卡阻级别 +1（最多 3），超过 9 秒归零。"""
    if (float(walk_time) - float(last_turnaround_walk)) <= 9.0:
        return min(3, int(quick_stall_streak) + 1)
    return 0


def ahead_corridor_water_ratio(ocean_mask: np.ndarray | None) -> float:
    """角色正前方走道（1280x720 的 x 540~740、y 230~410）里海面的占比。"""
    if ocean_mask is None or getattr(ocean_mask, "ndim", 0) < 2 or ocean_mask.size == 0:
        return 0.0
    h, w = ocean_mask.shape[:2]
    y0, y1 = round(h * 230.0 / 720.0), round(h * 410.0 / 720.0)
    x0, x1 = round(w * 540.0 / 1280.0), round(w * 740.0 / 1280.0)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(np.mean(ocean_mask[y0:y1, x0:x1] > 0))


def ahead_horizon_ocean_ratio(ocean_mask: np.ndarray | None) -> float:
    """画面顶上那条（y 前 30%、x 12%~88%）的海面占比：宽沙滩上脚边看不到海，但远处还看得到。"""
    if ocean_mask is None or getattr(ocean_mask, "ndim", 0) < 2 or ocean_mask.size == 0:
        return 0.0
    h, w = ocean_mask.shape[:2]
    y1 = round(h * 0.30)
    x0, x1 = round(w * 0.12), round(w * 0.88)
    if y1 <= 0 or x1 <= x0:
        return 0.0
    return float(np.mean(ocean_mask[:y1, x0:x1] > 0))


def contour_2d_steer_step(ocean_side: str, bearing_deg: float, last_bearing_deg: float) -> tuple[bool, bool, int]:
    """2D 等高线的转向规则，返回 (要不要原地转, 是不是往海那边转, 横向转多少)。

    夹角超过 55°（内凹湾、急弯、刚贴回岸边）原地转；55° 以内边走边转，一直同向弯就加大转向，左右来回摆就减小。
    """
    b = float(bearing_deg)
    prev = float(last_bearing_deg)
    turning_seaward = (ocean_side == "left" and b < -55.0) or (ocean_side == "right" and b > 55.0)
    if abs(b) > 55.0:
        return (True, turning_seaward, int(max(-260, min(260, round(b * 4.5)))))
    if abs(b) <= 5.5:
        return (False, False, 0)
    if prev * b < 0.0 and abs(prev) < 35.0:
        gain, cap = 2.0, 155
    elif abs(b) >= 16.0 and prev * b > 0.0:
        gain, cap = 3.6, 195
    else:
        gain, cap = 2.6, 155
    dx = int(max(-cap, min(cap, round(b * gain))))
    return (False, False, dx if abs(dx) >= 12 else 0)


def should_contour_2d_sprint(
    *,
    walking: bool,
    plan: Contour2DPlan | None,
    ocean_ratio: float,
    ahead_corridor_ratio: float = 0.0,
    has_fish_candidate: bool = False,
    fish_confirm_streak: int = 0,
    turn_in_place: bool = False,
    stall_ticks: int = 0,
    currently_sprinting: bool = False,
    straight_patrol_ticks: int = 5,
) -> bool:
    """要不要跑起来：只在确认拉直、开阔的岸边跑；前面 280 像素有弯、脚前有深水、看到鱼就停跑。

    已经在跑的时候门槛放宽一点（来回切换太频繁会一顿一顿的）。
    """
    if (
        (not walking)
        or plan is None
        or has_fish_candidate
        or fish_confirm_streak > 0
        or turn_in_place
        or stall_ticks > 0
    ):
        return False
    min_ocean = 0.14 if currently_sprinting else 0.18
    max_corridor = 0.28 if currently_sprinting else 0.18
    if float(ocean_ratio) < min_ocean or float(ahead_corridor_ratio) >= max_corridor:
        return False
    max_dist = 150.0 if currently_sprinting else 110.0
    if float(plan.dist_to_lane_px) > max_dist:
        return False
    max_bearing = 18.0 if currently_sprinting else 12.0
    max_preview = 25.0 if currently_sprinting else 18.0
    if abs(float(plan.bearing_deg)) > max_bearing or abs(float(plan.preview_bearing_deg)) > max_preview:
        return False
    return not ((not currently_sprinting) and int(straight_patrol_ticks) < 5)


def feet_on_pier_ratio(pier_mask: np.ndarray | None) -> float:
    """角色脚下那一小块（1280x720 下 x 590~690、y 390~460）有多少是码头木板。"""
    if pier_mask is None or pier_mask.shape[0] < 460 or pier_mask.shape[1] < 690:
        return 0.0
    return float(np.mean(pier_mask[390:460, 590:690] > 0))


def is_pier_in_side_front(pier_state: fish_models.PierObstacleState | None, *, player_feet_y: float = 420.0) -> bool:
    """码头还在角色侧前方（还没完全甩到身后，不能往海那边收）。"""
    if pier_state is None or int(pier_state.total_px) < 3500:
        return False
    if pier_state.blocking_center:
        return True
    if int(pier_state.ahead_px) >= 4000:
        return True
    if pier_state.side_front_px is not None and int(pier_state.side_front_px) < 2000:
        return False
    top_y = pier_state.pier_top_y
    return top_y is not None and float(top_y) < float(player_feet_y) + _PIER_RETURN_CLEAR_FOOT_MARGIN_PX


def ocean_scan_ratio(
    frame: np.ndarray | None, ocean_mask: np.ndarray | None, *, exclude_top_frac: float = 0.0, filter_sky: bool = False
) -> float:
    """原地扫海时的海面占比（抬头远望时去掉顶上一截和很亮的浅天蓝，免得把天空当成海）。"""
    if ocean_mask is None or getattr(ocean_mask, "size", 0) == 0 or getattr(ocean_mask, "ndim", 0) < 2:
        return 0.0
    oh, ow = int(ocean_mask.shape[0]), int(ocean_mask.shape[1])
    frac = max(0.0, min(0.95, float(exclude_top_frac)))
    y0 = round(oh * frac) if frac > 0.0 else 0
    band = ocean_mask[y0:, :] > 0
    if band.size == 0:
        return 0.0
    if filter_sky and frame is not None and getattr(frame, "ndim", 0) == 3 and frame.shape[2] >= 3:
        fy0 = round(int(frame.shape[0]) * frac) if frac > 0.0 else 0
        bgr_band = frame[fy0:, :]
        if bgr_band.size > 0:
            if bgr_band.shape[:2] != band.shape:
                bgr_band = cv2.resize(bgr_band, (ow, band.shape[0]), interpolation=cv2.INTER_NEAREST)
            hsv_band = cv2.cvtColor(bgr_band, cv2.COLOR_BGR2HSV)
            sky_like = (
                (hsv_band[:, :, 0] >= 92)
                & (hsv_band[:, :, 0] <= 122)
                & (hsv_band[:, :, 1] <= 115)
                & (hsv_band[:, :, 2] >= 210)
            )
            band = band & (~sky_like)
    return float(np.mean(band))


def rewind_scan_steps(best_step: int, total_steps: int) -> int:
    """转满一圈后要往回转几步才能回到最好的那一步。"""
    n = max(1, int(total_steps))
    return n - max(1, min(n, int(best_step)))


def pier_return_shoreline_reacquired(
    coast: CoastlineState,
    ocean_side: str,
    *,
    pier_in_side_front: bool,
    pier_total_px: int,
    lane_tol_px: float = 65.0,
) -> bool:
    """绕码头往回收时，是不是已经回到岸边可以交回正常巡逻了。"""
    if pier_in_side_front:
        return False
    if float(coast.front_ocean_ratio) >= 0.28:
        return True
    on_lane = coast.steer_err_x is not None and (
        (ocean_side == "left" and float(coast.steer_err_x) >= -float(lane_tol_px))
        or (ocean_side == "right" and float(coast.steer_err_x) <= float(lane_tol_px))
    )
    if float(coast.ocean_ratio) >= 0.14 and on_lane:
        return True
    return int(pier_total_px) < 3500 and float(coast.ocean_ratio) >= 0.18


def select_inland_nudge_budget(
    *,
    quick_stall_streak: int,
    ocean_ratio: float,
    walk_time: float,
    last_inland_nudge_walk: float,
    ahead_corridor_ratio: float,
    player_ocean_dist_px: float | None = None,
    cooldown_s: float = _INLAND_NUDGE_COOLDOWN_S,
) -> tuple[int, float]:
    """卡住以后允不允许先往内陆轻绕一步（2D 等高线方案最多 1 级），返回 (最多几级, 绕的时候海面至少要占多少)。

    0 级 = 直接掉头：刚掉过头又卡、20 秒内绕过一次、海太少、或者前面是一大块陆地（不是浅滩尖角）。
    """
    if quick_stall_streak != 0 or (float(walk_time) - float(last_inland_nudge_walk)) < float(cooldown_s):
        return (0, _INLAND_NUDGE_MIN_OCEAN_RATIO)
    if float(ocean_ratio) < _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO:
        return (0, _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO)
    solid_land_barrier = (
        float(ahead_corridor_ratio) < 0.15
        and player_ocean_dist_px is not None
        and float(player_ocean_dist_px) >= _CONTOUR_2D_LAND_DEADEND_DIST_PX
    )
    if solid_land_barrier:
        return (0, _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO)
    return (1, _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO)


def is_reachable_fish(fish: FishShadow) -> bool:
    return 115.0 <= fish.cy <= COASTAL_FISH_MAX_Y and fish.dist_to_player <= 535.0


class PatrolSprint:
    """按右下角奔跑按钮的金色光晕切换跑 / 走（按一下左 Shift）。

    开跑距上次切换至少 1.8 秒（全程冲刺时 0.6 秒）；停跑只防抖 0.4 秒（遇到鱼、码头、急弯要马上停）。
    同一帧画面只按一次，免得拿旧图又按一次把状态反过来。
    """

    def __init__(self, ctx: FishCtx, min_interval_s: float = 1.8) -> None:
        self.ctx = ctx
        self.min_interval_s = min_interval_s
        self.last_toggle_at = -999.0
        self.last_stop_at = -999.0
        self.last_toggled_frame: np.ndarray | None = None

    def sync(self, frame: np.ndarray | None, now: float, *, want: bool) -> bool:
        if frame is None or frame is self.last_toggled_frame:
            return False
        if want:
            if (now - self.last_toggle_at) < self.min_interval_s:
                return False
        elif (now - self.last_stop_at) < 0.40:
            return False
        if is_sprinting(frame) == bool(want):
            return False
        self.ctx.tap_key(VK_LSHIFT, 0.04)
        self.ctx.log_every("sprint", "直道开阔，跑起来" if want else "要转弯 / 看到鱼了，停跑", 6.0)
        self.last_toggle_at = now
        self.last_toggled_frame = frame
        if not want:
            self.last_stop_at = now
        return True

    def brake_live(self) -> bool:
        """拿最新的画面，在跑就停（别用绕路 / 钓鱼之前的旧图）。"""
        return self.sync(self.ctx.capture(), self.ctx.clock(), want=False)


# ------------------------------------------------------------ 岸上地标：有没有在往前走

_SHORE_ORB = cv2.ORB.create(nfeatures=500)
_SHORE_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


@dataclass(frozen=True)
class ShoreFeatures:
    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray | None


def extract_shore_features(frame: np.ndarray, *, ocean_mask: np.ndarray) -> ShoreFeatures:
    """岸上不动的景物的 ORB 特征：去掉界面、海和浪花、角色；每 32x32 格最多留 3 个，免得一个飘着的图标占满。"""
    gray = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ocean_s = cv2.resize(ocean_mask, (640, 360), interpolation=cv2.INTER_NEAREST)
    if np.any(ocean_s > 0):
        ocean_s = cv2.dilate(ocean_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    hud_s = cv2.resize(build_hud_mask(*frame.shape[:2]), (640, 360), interpolation=cv2.INTER_NEAREST)
    mask = np.full((360, 640), 255, dtype=np.uint8)
    mask[ocean_s > 0] = 0
    mask[hud_s > 0] = 0
    mask[:65, :] = 0
    mask[300:, :] = 0
    mask[:165, :185] = 0
    mask[235:, 555:] = 0
    cv2.circle(mask, (320, 205), 75, (0,), -1)
    kps, desc = _SHORE_ORB.detectAndCompute(gray, mask)
    if not kps or desc is None:
        return ShoreFeatures((), None)
    buckets: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for idx, kp in enumerate(kps):
        buckets.setdefault((int(kp.pt[0] // 32), int(kp.pt[1] // 32)), []).append((float(kp.response), idx))
    keep = sorted(i for items in buckets.values() for _, i in sorted(items, key=lambda it: it[0], reverse=True)[:3])
    return ShoreFeatures(tuple(kps[i] for i in keep), np.ascontiguousarray(desc[keep]))


def match_shore_progress(old: ShoreFeatures, curr: ShoreFeatures) -> tuple[bool, int, float, float, float]:
    """两帧之间角色脚下的地面移了多少：(对上了没, 对上几处, 往前 dy, 横着 dx, 转了几度)，像素按 1280x720。

    转镜头、沿墙斜着滑也量得准。对上的点要分散，免得一个飘着的图标让人以为没动。
    """
    none = (False, 0, 0.0, 0.0, 0.0)
    if old.descriptors is None or curr.descriptors is None or min(len(old.keypoints), len(curr.keypoints)) < 12:
        return none
    pairs = _SHORE_BF.knnMatch(old.descriptors, curr.descriptors, k=2)
    good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
    if len(good) < 10:
        return none
    pts1 = np.asarray([old.keypoints[m.queryIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
    pts2 = np.asarray([curr.keypoints[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
    m, inliers = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=500)
    if m is None or inliers is None:
        return none
    in_mask = inliers.ravel() > 0
    n_in = int(np.sum(in_mask))
    angle_deg = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    if n_in < 14 or not 0.85 <= float(np.hypot(m[0, 0], m[0, 1])) <= 1.18:
        return (False, n_in, 0.0, 0.0, angle_deg)
    in_pts = pts1[in_mask].reshape(-1, 2)
    n_cells = len({(int(x // 48), int(y // 48)) for x, y in in_pts})
    if n_cells < 4 or math.hypot(*(float(v) for v in np.ptp(in_pts, axis=0))) < 120.0:
        return (False, n_in, 0.0, 0.0, angle_deg)
    px, py = (float(row[0] * 320.0 + row[1] * 210.0 + row[2]) for row in m)
    return (True, n_in, (py - 210.0) * 2.0, (px - 320.0) * 2.0, angle_deg)


def curved_forward_progress_px(dy_px: float, dx_px: float, angle_deg: float) -> float:
    """边走边转时按转角的一半还原往前走了多少，免得沿弯岸走被当成没动。"""
    half = math.radians(float(angle_deg)) * 0.5
    return float(dy_px) * math.cos(half) - float(dx_px) * math.sin(half)


class ProgressWatch:
    """边走边记岸上地标：走了 1.8 秒以上，地面却几乎没往后退 = 卡住了（顶着栏杆斜滑、来回摆也认得）。"""

    def __init__(self) -> None:
        self.history: list[tuple[float, ShoreFeatures]] = []
        self.last_walk = 0.0
        self.warned = False

    def clear(self, walk_time: float = 0.0) -> None:
        self.history.clear()
        self.last_walk = walk_time
        self.warned = False

    def stuck(self, frame: np.ndarray, ocean_mask: np.ndarray, walk_time: float) -> bool:
        if self.history and walk_time - self.last_walk < 0.65:
            return False
        feat = extract_shore_features(frame, ocean_mask=ocean_mask)
        pinned: bool | None = None  # None = 在往前走（或认不出来）
        for old_walk, old in self.history:
            dt = walk_time - old_walk
            if dt < 1.8:
                continue
            matched, n_in, dy, dx, angle = match_shore_progress(old, feat)
            if matched and curved_forward_progress_px(dy, dx, angle) / dt <= 20.0:
                pinned = n_in >= 20 and dy <= 12.0 and abs(dx) <= 18.0
                break
        result = pinned is not None and (self.warned or pinned)
        self.warned = pinned is not None
        self.history.append((walk_time, feat))
        self.history = [it for it in self.history if walk_time - it[0] <= 7.5]
        self.last_walk = walk_time
        return result


# ====================================================================== 主流程


class CoastalFishing:
    """海边巡逻钓鱼。run() 一直跑到停下（用户停止 / 钓够了 / 背包满 / 找不到海），结束时松开所有键。"""

    def __init__(
        self,
        options: CoastalOptions,
        io: FishIO,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        find_text: FindText | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        reader: daily.TextReader | None = None,
        stats_root: Path | None = None,
    ) -> None:
        self.options = options
        # 开地图、复位要认字；没装文字识别就没有这两样
        self.maa = MaaRuntime(io, reader, should_stop, log, sleep, clock) if reader is not None else None  # type: ignore[arg-type]
        self.player_name: str | None = None  # 地图上认自己用，认到一次就记住
        self.reset_used = False  # 每钓到一条鱼之前只复位一次
        self.resets = 0
        self.progress = ProgressWatch()
        self.io = io
        self.ctx = FishCtx(io, should_stop, log, find_text, sleep, clock)
        self.reticle = ReticleVision()
        self.tracker = CoastalAdaptiveTracker()
        self.strategy = resolve_cast_strategy(options.cast_strategy)
        self.limits = PatrolLimits(options.no_catch_stop_min, options.max_minutes)
        self.range_retry: RouteRecast | None = None  # 够不着的那条鱼：沿岸走近一点再补抛一次
        self.unified_pier = options.pier_mode != "pose"
        from betterpp.pier_bypass import PierBypass  # 它也 import 本模块

        self.pier_bypass = PierBypass(self)
        self.watch = CoastalWatch(
            self.ctx,
            reader,
            auto_eat=options.auto_eat,
            record_harvest=options.record_harvest,
            footprints=options.claim_footprints,
            footprints_time=options.footprints_time,
            stats_root=stats_root,
        )
        self.escaped = 0
        self.misses = 0
        self.contour_pier_active = False  # 正在贴着码头外圈绕
        self.contour_pier_seen_beside = False
        self.last_pier_mask: np.ndarray | None = None
        self.pier_mask_hold_ticks = 0
        self.sprint = PatrolSprint(self.ctx, 0.6 if options.always_sprint else 1.8)
        self.stop_reason = ""
        self.casts = 0
        self.catches = 0
        self.gold_catches = 0
        self.eats = 0
        self.turnarounds = 0
        self.pier_bypasses = 0
        self.target_quality = normalize_fish_target_quality(options.target_quality)
        self.desired_offset_px = max(-40.0, min(260.0, float(options.coast_offset_px)))
        self.bite_timeout = max(8.0, min(40.0, float(options.bite_timeout_s)))
        self.reel_timeout = max(15.0, min(60.0, float(options.reel_timeout_s)))
        self.last_turnaround_found_coast = True
        self.walking = False
        self.eat_attempts = 0  # 这条鱼已经为它吃过几次
        # 巡逻状态（_run 开头重置）
        self.walk_time = 0.0
        self.stall_ticks = 0
        self.lost_coast_ticks = 0
        self.turn_in_place_ticks = 0
        self.turn_in_place_yaw_accum = 0
        self.last_turnaround_walk = -999.0
        self.quick_stall_streak = 0
        self.skip_fish_until = 0.0
        self.prev_motion_frame: np.ndarray | None = None
        self.stall_grace_until = 0.0
        self.last_bag_check_at = 0.0
        self.last_fish_seen_at = 0.0
        self.last_no_fish_hint_at = 0.0

    # ------------------------------------------------------------ 对外

    def summary(self) -> str:
        gold = f"（金边 {self.gold_catches}）" if self.gold_catches else ""
        extra = ""
        if self.turnarounds:
            extra += f"，掉头 {self.turnarounds} 次"
        if self.pier_bypasses:
            extra += f"，绕过码头 {self.pier_bypasses} 次"
        if self.resets:
            extra += f"，复位 {self.resets} 次"
        if self.eats:
            extra += f"，吃了 {self.eats} 次东西"
        more = self.watch.summary(self.catches)
        if more:
            extra += f"；{more}"
        return f"钓到 {self.catches} 条{gold}，抛了 {self.casts} 竿{extra}"

    def run(self) -> None:
        stopped = False
        try:
            self._run()
        except (Stopped, daily.Stopped):
            self.stop_reason = ""
            stopped = True
        finally:
            self.walking = False
            self.watch.finish_stats(stopped=stopped, reason=self.stop_reason, **self._counts())
            try:
                self.ctx.release_keys()
                self.io.left_up()
            finally:
                self.io.release_all()

    # ------------------------------------------------------------ 小工具

    def _counts(self) -> dict[str, int]:
        return {
            "casts": self.casts,
            "catches": self.catches,
            "gold_catches": self.gold_catches,
            "eats": self.eats,
            "escaped": self.escaped,
            "timeouts": self.misses,
        }

    def _release_all(self) -> None:
        self._stop_walking()
        self.ctx.release_keys()

    def _claim_footprints(self) -> bool:
        if not self.watch.claim_footprints(self._release_all):
            return False
        self.ctx.pitch_to_top_down(steps=3, dy_step=160)
        self.prev_motion_frame = None
        self.stall_grace_until = self.ctx.clock() + 2.5
        return True

    def _after_popup(self, grace_s: float = 2.5) -> None:
        """弹窗关掉以后：镜头压回去，卡住计数清掉。"""
        self.ctx.pitch_to_top_down(steps=2, dy_step=160)
        self._reset_patrol_state()
        self.stall_grace_until = self.ctx.clock() + grace_s

    def _stop(self, reason: str) -> None:
        self.stop_reason = reason
        self.ctx.log(reason)

    def _stop_walking(self) -> None:
        if self.walking:
            self.ctx.key_up(VK_W)
            self.walking = False

    def _target_reached(self) -> bool:
        n = int(self.options.max_catches)
        if n > 0 and self.catches >= n:
            self._stop_walking()
            self._stop(f"已经钓到 {self.catches} 条，到了设定的条数，停下")
            return True
        now = self.ctx.clock()
        reason = self.limits.reached(now)
        if reason and not (
            self.auto_reset and not self.reset_used and self.limits.only_no_catch(now)
        ):  # 太久没钓到：先复位再说（主循环里做）
            self._stop_walking()
            self._stop(reason)
            return True
        return False

    def _segment(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        return segment_coastal_scene(frame, tracker=self.tracker)

    def _retry_candidates(self, frame: np.ndarray) -> list[FishShadow]:
        return [
            f
            for f in detect_fish_shadows(frame, max_y=COASTAL_FISH_MAX_Y, tracker=self.tracker)
            if is_reachable_fish(f)
        ]

    def walk_guarded(
        self,
        key_names: tuple[str, ...],
        max_duration_s: float,
        *,
        ocean_side: str | None = None,
        stop_on_ocean: bool = False,
        stop_on_front_ocean: bool = False,
        stop_on_shore_lane: bool = False,
        stop_on_pier: bool = False,
        stop_if_ocean_lost: bool = False,
        min_ocean_ratio: float = 0.06,
        stall_confirm_ticks: int = 4,
        step_s: float = 0.12,
    ) -> str:
        """按住移动键最多 max_duration_s 秒，撞墙 / 走到海边 / 看不到海就提前停。

        返回 ocean（到海边了）/ ocean_lost（海看不到了）/ stalled（卡住）/ done（走满了）。
        """
        ctx = self.ctx
        vks = [MOVE_KEYS[n] for n in key_names]
        if not vks:
            return "done"
        max_steps = max(1, round(max_duration_s / max(0.05, step_s)))
        prev_f = ctx.capture()
        stall_ticks = 0
        t0 = ctx.clock()
        try:
            for vk in vks:
                ctx.key_down(vk)
            for step_i in range(max_steps):
                ctx.wait(step_s)
                cur_f = ctx.capture()
                oc: np.ndarray | None = None
                if stop_on_ocean or stop_on_front_ocean or stop_on_shore_lane or stop_on_pier:
                    oc, pier_m = self._segment(cur_f)
                    oh, ow = oc.shape[:2]
                    front_corridor = oc[: int(oh * 0.58), int(ow * 0.25) : int(ow * 0.75)]
                    if stop_on_pier and pier_m is not None:
                        p_guard = fish_models.analyze_pier_obstacle(pier_m)
                        if p_guard.near_feet_px >= 2500 or p_guard.blocking_center:
                            return "stalled"
                    if stop_on_front_ocean and ahead_corridor_water_ratio(oc) >= 0.22:
                        return "ocean"
                    if stop_on_shore_lane and ocean_side in ("left", "right"):
                        assert ocean_side is not None
                        coast_g = analyze_coastline(
                            extend_ocean_with_surf(cur_f, oc, pier_mask=pier_m),
                            ocean_side,
                            desired_offset_px=self.desired_offset_px,
                        )
                        on_lane = coast_g.steer_err_x is not None and (
                            (ocean_side == "left" and coast_g.steer_err_x >= -85.0)
                            or (ocean_side == "right" and coast_g.steer_err_x <= 85.0)
                        )
                        if coast_g.ocean_ratio >= 0.14 and on_lane:
                            return "ocean"
                    if stop_on_ocean:
                        if ocean_side in ("left", "right"):
                            side_half = oc[:, : ow // 2] if ocean_side == "left" else oc[:, ow // 2 :]
                            if float(np.mean(side_half > 0)) >= 0.06 or float(np.mean(front_corridor > 0)) >= 0.06:
                                return "ocean"
                        elif float(np.mean(oc > 0)) >= 0.05:
                            return "ocean"
                if stop_if_ocean_lost:
                    if oc is None:
                        oc = self._segment(cur_f)[0]
                    if float(np.mean(oc > 0)) < min_ocean_ratio:
                        return "ocean_lost"
                mot = coastal_scene_motion(prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc)
                prev_f = cur_f
                # 前 0.25 秒是转身动画（按后退 / 横移时），不算卡住
                if step_i >= 2 and mot < 1.25:
                    stall_ticks += 1
                    if stall_ticks >= stall_confirm_ticks:
                        return "stalled"
                else:
                    stall_ticks = 0
                if (ctx.clock() - t0) >= max_duration_s:
                    break
        finally:
            for vk in reversed(vks):
                ctx.key_up(vk)
        return "done"

    # ------------------------------------------------------------ 找海

    def _align_side_on_ocean(
        self, frame: np.ndarray, ocean_mask: np.ndarray, *, scan_sign: int, fallback_side: str, step_dx: int
    ) -> tuple[str, np.ndarray]:
        side = detect_ocean_side(ocean_mask)
        if side is not None:
            return side, frame
        # 海在正前 / 正后：转 90° 左右，让海在身边
        for _ in range(3):
            self.ctx.camera(-scan_sign * step_dx, 0)
            self.ctx.wait(0.08)
        chk_f = self.ctx.capture()
        chk_oc, chk_pr = self._segment(chk_f)
        return detect_ocean_side(extend_ocean_with_surf(chk_f, chk_oc, pier_mask=chk_pr)) or fallback_side, chk_f

    def scan_360_in_place(
        self, *, scan_sign: int, fallback_side: str, raised: bool = False
    ) -> tuple[str | None, bool, np.ndarray | None]:
        """原地转一圈找海（18 步 x 280，鼠标灵敏度低也能转满一圈）。raised=True 时分 3 级抬头远望（去掉天空）。"""
        ctx = self.ctx
        total_steps = 18
        step_dx = 280
        immediate_min = 0.08 if raised else 0.05
        sliver_min = 0.015
        total_up_dy = 0
        restored_pitch = False

        def restore_top_down_pitch() -> None:
            nonlocal restored_pitch
            if total_up_dy <= 0 or restored_pitch or ctx.stopped:
                return
            restore_steps = max(8, math.ceil((total_up_dy + 600) / 200.0))
            ctx.pitch_to_top_down(steps=restore_steps, dy_step=200)
            restored_pitch = True

        best_step = 0
        best_ratio = 0.0
        best_frame: np.ndarray | None = None
        best_oc: np.ndarray | None = None
        locked_early = False
        try:
            # TODO(MaaPetit CoastalAdaptiveTracker.px_per_deg)：没有标定每度多少像素，抬头幅度按默认 560 一级
            stage_specs = ((560, 0.32), (560, 0.40), (560, 0.45)) if raised else ((0, 0.0),)
            found_direction = False
            for up_dy, exclude_top in stage_specs:
                rem_up = int(up_dy)
                while rem_up > 0:
                    chunk = min(280, rem_up)
                    ctx.camera(0, -chunk)
                    total_up_dy += chunk
                    rem_up -= chunk
                    ctx.wait(0.05)
                best_step = 0
                best_ratio = 0.0
                best_frame = None
                best_oc = None
                locked_early = False
                for step_idx in range(1, total_steps + 1):
                    ctx.camera(scan_sign * step_dx, 0)
                    ctx.wait(0.07)
                    f = ctx.capture()
                    oc, pr = self._segment(f)
                    eff_oc = extend_ocean_with_surf(f, oc, pier_mask=pr)
                    oc_r = ocean_scan_ratio(f, eff_oc, exclude_top_frac=exclude_top, filter_sky=raised)
                    if oc_r > best_ratio:
                        best_ratio, best_step, best_frame, best_oc = oc_r, step_idx, f, eff_oc
                    if oc_r >= immediate_min:
                        locked_early = True
                        break
                if locked_early or (best_ratio >= sliver_min and best_frame is not None and best_oc is not None):
                    found_direction = True
                    break
            if not found_direction or best_frame is None or best_oc is None:
                return (None, False, None)
            if not locked_early:
                for _ in range(rewind_scan_steps(best_step, total_steps)):
                    ctx.camera(-scan_sign * step_dx, 0)
                    ctx.wait(0.04)
            if raised:
                restore_top_down_pitch()
                self.walk_guarded(("forward",), 4.5, stop_on_ocean=True, stop_on_front_ocean=True)
                f2 = ctx.capture()
                oc2, pr2 = self._segment(f2)
                eff2 = extend_ocean_with_surf(f2, oc2, pier_mask=pr2)
                if ocean_scan_ratio(f2, eff2) >= 0.05:
                    side, af = self._align_side_on_ocean(
                        f2, eff2, scan_sign=scan_sign, fallback_side=fallback_side, step_dx=step_dx
                    )
                    return (side, True, af)
                return (None, False, None)
            if locked_early and best_ratio >= 0.14:
                side, af = self._align_side_on_ocean(
                    best_frame, best_oc, scan_sign=scan_sign, fallback_side=fallback_side, step_dx=step_dx
                )
                return (side, True, af)
            # 远处只看到一条海（或 5%~14% 的边）：先直走过去，别在内陆接着巡逻
            self.walk_guarded(
                ("forward",), 2.2 if locked_early else 2.8, stop_on_ocean=not locked_early, stop_on_front_ocean=True
            )
            f2 = ctx.capture()
            oc2, pr2 = self._segment(f2)
            eff2 = extend_ocean_with_surf(f2, oc2, pier_mask=pr2)
            if ocean_scan_ratio(f2, eff2) >= 0.05:
                side, af = self._align_side_on_ocean(
                    f2, eff2, scan_sign=scan_sign, fallback_side=fallback_side, step_dx=step_dx
                )
                return (side, True, af)
            if locked_early:
                side, af = self._align_side_on_ocean(
                    best_frame, best_oc, scan_sign=scan_sign, fallback_side=fallback_side, step_dx=step_dx
                )
                return (side, True, af)
            return (None, False, None)
        finally:
            if not ctx.stopped:
                restore_top_down_pitch()

    def reacquire_lost_coast(self, last_ocean_side: str) -> tuple[str | None, bool]:
        """海完全看不到了（宽浅滩 / 走进内陆）：原地俯视转一圈 → 抬头远望转一圈 → 往外试 4 个方向。"""
        ctx = self.ctx
        self._stop_walking()
        ctx.release_keys()
        scan_sign = -1 if last_ocean_side == "left" else 1

        def align(frame: np.ndarray, ocean_mask: np.ndarray) -> str:
            side = detect_ocean_side(ocean_mask)
            if side is not None:
                return side
            for _ in range(3):
                ctx.camera(-scan_sign * 240, 0)
                ctx.wait(0.08)
            chk_f = ctx.capture()
            return detect_ocean_side(self._segment(chk_f)[0]) or last_ocean_side

        found_side, ok, _ = self.scan_360_in_place(scan_sign=scan_sign, fallback_side=last_ocean_side, raised=False)
        if ok:
            return (found_side, ok)
        found_side, ok, _ = self.scan_360_in_place(scan_sign=scan_sign, fallback_side=last_ocean_side, raised=True)
        if ok:
            return (found_side, ok)
        map_side = self._return_via_map()
        if map_side is not None:
            return (map_side, True)
        if self.auto_reset:
            side = self._recover_from_pier()
            return (side, side is not None)
        for probe_idx in range(4):
            for _ in range(3):
                ctx.camera(scan_sign * 240, 0)
                ctx.wait(0.08)
                f_turn = ctx.capture()
                oc_turn = self._segment(f_turn)[0]
                if float(np.mean(oc_turn > 0)) >= 0.05:
                    ctx.pitch_to_top_down(steps=6, dy_step=220)
                    return (align(f_turn, oc_turn), True)
            walk_res = self.walk_guarded(("forward",), 2.2, stop_on_ocean=True)
            if walk_res == "ocean":
                f_hit = ctx.capture()
                oc_hit = self._segment(f_hit)[0]
                ctx.pitch_to_top_down(steps=6, dy_step=220)
                return (align(f_hit, oc_hit), True)
            if walk_res == "stalled":
                # 被石头 / 树 / 栅栏挡住：退一步，横着绕
                self.walk_guarded(("backward",), 0.55)
                strafe_key = "right" if probe_idx % 2 == 0 else "left"
                strafe_res = self.walk_guarded((strafe_key,), 0.85, stop_on_ocean=True)
                if strafe_res == "ocean":
                    f_hit = ctx.capture()
                    oc_hit = self._segment(f_hit)[0]
                    ctx.pitch_to_top_down(steps=6, dy_step=220)
                    return (align(f_hit, oc_hit), True)
        return (None, False)

    # ------------------------------------------------------------ 掉头 / 绕路

    def turn_around(self, old_ocean_side: str, *, recovery_level: int = 0) -> str:
        """从尽头 / 障碍退出来，原地转大约 180° 对准反方向的海岸。返回新的海在哪一边。

        recovery_level：刚掉过头又卡住就逐级加大往内陆的退让（0 → 1 → 2+）。
        """
        ctx = self.ctx
        self._stop_walking()
        ctx.release_keys()
        new_side = "right" if old_ocean_side == "left" else "left"
        inland_key = "right" if old_ocean_side == "left" else "left"
        turn_sign = -1 if old_ocean_side == "left" else 1  # 往原来海的那一边转，扫过海面
        step_dx = 175
        if recovery_level <= 0:
            self.walk_guarded(("backward",), 0.95, ocean_side=old_ocean_side)
            self.walk_guarded(
                (inland_key,), 0.30, ocean_side=old_ocean_side, stop_if_ocean_lost=True, min_ocean_ratio=0.12
            )
            min_steps = 4
        elif recovery_level == 1:
            self.walk_guarded(("backward",), 1.10, ocean_side=old_ocean_side)
            self.walk_guarded(("backward", inland_key), 0.55, ocean_side=old_ocean_side, stop_if_ocean_lost=True)
            self.walk_guarded((inland_key,), 0.35, ocean_side=old_ocean_side, stop_if_ocean_lost=True)
            min_steps = 4
        else:
            back_res = self.walk_guarded(
                ("backward", inland_key), 0.95, ocean_side=old_ocean_side, stop_if_ocean_lost=True
            )
            if back_res == "stalled":
                self.walk_guarded(("backward",), 0.75, ocean_side=old_ocean_side)
            for _ in range(4):
                ctx.camera(-turn_sign * step_dx, 0)
                ctx.wait(0.075)
            self.walk_guarded(("forward",), 1.05, stop_if_ocean_lost=True)
            for _ in range(3):
                ctx.camera(-turn_sign * step_dx, 0)
                ctx.wait(0.075)
            min_steps = 1

        best_step: int | None = None
        best_score = float("inf")
        total_steps = 0
        locked = False
        for step in range(1, 19):
            ctx.camera(turn_sign * step_dx, 0)
            total_steps = step
            ctx.wait(0.085)
            if step < min_steps:
                continue
            frame = ctx.capture()
            ocean = self._segment(frame)[0]
            coast = analyze_coastline(
                extend_ocean_with_surf(frame, ocean), new_side, desired_offset_px=self.desired_offset_px
            )
            if not (coast.has_ahead_coast and coast.steer_err_x is not None):
                continue
            score = (
                abs(coast.steer_err_x)
                + 320.0 * max(0.0, coast.inland_ocean_ratio - 0.10)
                + 260.0 * max(0.0, coast.front_ocean_ratio - 0.50)
            )
            if score < best_score:
                best_score = score
                best_step = step
            if abs(coast.steer_err_x) <= 165.0 and coast.front_ocean_ratio < 0.55 and coast.inland_ocean_ratio < 0.14:
                # 不再转，换一帧再确认一次
                ctx.wait(0.06)
                frame2 = ctx.capture()
                ocean2 = self._segment(frame2)[0]
                coast2 = analyze_coastline(
                    extend_ocean_with_surf(frame2, ocean2), new_side, desired_offset_px=self.desired_offset_px
                )
                if (
                    coast2.has_ahead_coast
                    and coast2.steer_err_x is not None
                    and abs(coast2.steer_err_x) <= 185.0
                    and coast2.front_ocean_ratio < 0.58
                    and coast2.inland_ocean_ratio < 0.18
                ):
                    locked = True
                    break
        if not locked and best_step is not None and best_step < total_steps:
            for _ in range(total_steps - best_step):
                ctx.camera(-turn_sign * step_dx, 0)
                ctx.wait(0.06)
        self.last_turnaround_found_coast = bool(locked or best_step is not None)
        ctx.pitch_to_top_down(steps=3, dy_step=160)
        side_cn = "右侧" if new_side == "right" else "左侧"
        if not self.last_turnaround_found_coast:
            ctx.log("掉头转了一圈没看到海，准备绕障找海")
        elif recovery_level > 0:
            ctx.log(f"同一处反复卡住，加大退让后掉头，沿反方向接着走（海在{side_cn}）")
        else:
            ctx.log(f"走到海岸尽头或被挡住了，掉头沿反方向接着走（海在{side_cn}）")
        return new_side

    def return_seaward_after_bypass(self, ocean_side: str, *, max_duration_s: float = 2.8) -> None:
        """绕过内凹湾 / 宽障碍以后，不转镜头、斜着（前进 + 海那边）回到岸边。"""
        ctx = self.ctx
        fwd_vk = MOVE_KEYS["forward"]
        seaward_vk = MOVE_KEYS["left" if ocean_side == "left" else "right"]
        held: set[int] = set()

        def set_keys(want: set[int]) -> None:
            for vk in list(held - want):
                ctx.key_up(vk)
                held.discard(vk)
            for vk in list(want - held):
                ctx.key_down(vk)
                held.add(vk)

        prev_f = ctx.capture()
        stall_ticks = 0
        grazed_lip = False
        t0 = ctx.clock()
        try:
            set_keys({fwd_vk, seaward_vk})
            while True:
                ctx.wait(0.10)
                cur_f = ctx.capture()
                oc_c, pr_c = self._segment(cur_f)
                coast_c = analyze_coastline(
                    extend_ocean_with_surf(cur_f, oc_c, pier_mask=pr_c),
                    ocean_side,
                    desired_offset_px=self.desired_offset_px,
                )
                mot = coastal_scene_motion(prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc_c)
                prev_f = cur_f
                pier_px = int(np.count_nonzero(pr_c)) if pr_c is not None else 0
                if pier_return_shoreline_reacquired(
                    coast_c, ocean_side, pier_in_side_front=False, pier_total_px=pier_px, lane_tol_px=85.0
                ):
                    break
                set_keys({seaward_vk} if coast_c.ocean_ratio < 0.05 else {fwd_vk, seaward_vk})
                elapsed = ctx.clock() - t0
                if elapsed >= 0.25 and mot < 1.25:
                    stall_ticks += 1
                    if stall_ticks >= 3:
                        grazed_lip = True
                        break
                else:
                    stall_ticks = 0
                if elapsed >= max_duration_s:
                    break
        finally:
            for vk in list(held):
                ctx.key_up(vk)
            held.clear()
        if grazed_lip:
            # 蹭到湾口那边的边了：直走一小段过去
            self.walk_guarded(
                ("forward",),
                0.60,
                ocean_side=ocean_side,
                stop_on_front_ocean=True,
                stop_if_ocean_lost=True,
                min_ocean_ratio=0.035,
                step_s=0.10,
                stall_confirm_ticks=3,
            )

    def try_inland_edge_nudge(self, ocean_side: str, *, max_stages: int = 3, min_ocean_ratio: float = 0.12) -> int:
        """贴着海走被小障碍挡住：先往内陆让一步，再往前走；走通了返回第几级（1~3），不通返回 0（调用方改成掉头）。"""
        ctx = self.ctx
        self._stop_walking()
        ctx.release_keys()
        inland_key = "right" if ocean_side == "left" else "left"
        seaward_key = "left" if ocean_side == "left" else "right"
        inland_yaw = 55 if ocean_side == "left" else -55
        applied_yaw = 0
        inland_walked_s = 0.0

        def abort_and_recover() -> int:
            if applied_yaw != 0:
                ctx.unwind_yaw(applied_yaw)
            if inland_walked_s > 0.0:
                self.walk_guarded(
                    (seaward_key,),
                    min(1.6, max(0.35, inland_walked_s)),
                    ocean_side=ocean_side,
                    stop_on_front_ocean=True,
                    stop_on_shore_lane=True,
                    step_s=0.10,
                    stall_confirm_ticks=3,
                )
            return 0

        t_init0 = ctx.clock()
        res = self.walk_guarded(
            ("backward", inland_key),
            0.30,
            ocean_side=ocean_side,
            stop_if_ocean_lost=True,
            min_ocean_ratio=min_ocean_ratio,
            step_s=0.10,
            stall_confirm_ticks=3,
        )
        if res == "ocean_lost":
            inland_walked_s += min(0.30, max(0.15, ctx.clock() - t_init0))
            return abort_and_recover()
        if res != "done":
            return 0
        inland_walked_s += 0.30
        stage_specs = ((0.35, 0.90), (0.65, 1.40), (0.75, 1.70))[: max(1, int(max_stages))]
        for stage_idx, (inland_dur, fwd_dur) in enumerate(stage_specs):
            if stage_idx > 0:
                t_back0 = ctx.clock()
                res_back = self.walk_guarded(
                    ("backward", inland_key),
                    0.25,
                    ocean_side=ocean_side,
                    stop_if_ocean_lost=True,
                    min_ocean_ratio=min_ocean_ratio,
                    step_s=0.10,
                    stall_confirm_ticks=3,
                )
                if res_back == "done":
                    inland_walked_s += 0.25
                elif res_back == "ocean_lost":
                    inland_walked_s += min(0.25, max(0.10, ctx.clock() - t_back0))
                elif res_back == "stalled":
                    inland_walked_s += min(0.25, max(0.0, ctx.clock() - t_back0))
                if res_back == "ocean_lost":
                    return abort_and_recover()
            t_in0 = ctx.clock()
            res_in = self.walk_guarded(
                (inland_key,),
                inland_dur,
                ocean_side=ocean_side,
                stop_if_ocean_lost=True,
                min_ocean_ratio=min_ocean_ratio,
                step_s=0.10,
                stall_confirm_ticks=3,
            )
            if res_in == "ocean_lost":
                inland_walked_s += min(inland_dur, max(0.35 * inland_dur, ctx.clock() - t_in0))
                return abort_and_recover()
            inland_blocked_deep = False
            if res_in != "done":
                inland_walked_s += min(inland_dur, max(0.0, ctx.clock() - t_in0))
                if stage_idx == 0:
                    return abort_and_recover()
                inland_blocked_deep = True
            else:
                inland_walked_s += inland_dur
            if stage_idx <= 1:
                ctx.camera(inland_yaw, 0)
                applied_yaw += inland_yaw
                ctx.wait(0.06)
            res_fwd = self.walk_guarded(
                ("forward",),
                fwd_dur,
                ocean_side=ocean_side,
                stop_on_front_ocean=True,
                stop_if_ocean_lost=True,
                min_ocean_ratio=min_ocean_ratio,
                step_s=0.10,
                stall_confirm_ticks=3,
            )
            if res_fwd == "ocean_lost":
                return abort_and_recover()
            if res_fwd == "done":
                if applied_yaw != 0:
                    ctx.unwind_yaw(applied_yaw)
                    applied_yaw = 0
                need_seaward_return = stage_idx >= 1
                if not need_seaward_return:
                    chk_f = ctx.capture()
                    oc_chk, pr_chk = self._segment(chk_f)
                    coast_chk = analyze_coastline(
                        extend_ocean_with_surf(chk_f, oc_chk, pier_mask=pr_chk),
                        ocean_side,
                        desired_offset_px=self.desired_offset_px,
                    )
                    need_seaward_return = (
                        coast_chk.ocean_ratio < 0.14
                        or coast_chk.steer_err_x is None
                        or (ocean_side == "left" and coast_chk.steer_err_x < -85.0)
                        or (ocean_side == "right" and coast_chk.steer_err_x > 85.0)
                    )
                if need_seaward_return:
                    self.return_seaward_after_bypass(ocean_side, max_duration_s=2.8 if stage_idx >= 1 else 1.2)
                return stage_idx + 1
            if inland_blocked_deep:
                return abort_and_recover()
        return abort_and_recover()

    # ------------------------------------------------------------ 钓鱼

    def verify_fish_multi_angle(self, ocean_side: str, candidate: FishShadow) -> tuple[FishShadow | None, int]:
        """停下后换个角度再看一次（往海那边转 65）：反光、浪影换角度会变，真鱼不会。返回 (确认的鱼, 转了多少)。"""
        ctx = self.ctx
        ctx.wait(0.15)
        frame1 = ctx.capture()
        f1 = select_fish_shadows(
            [
                f
                for f in detect_fish_shadows(frame1, max_y=COASTAL_FISH_MAX_Y, tracker=self.tracker)
                if 125.0 <= f.cy <= COASTAL_FISH_MAX_Y and f.dist_to_player <= 520.0
            ],
            self.target_quality,
        )
        first = match_fish_shadow(f1, (candidate.cx, candidate.cy), max_distance=95.0, is_gold=candidate.is_gold)
        if first is None:
            return (None, 0)
        yaw_dx = -65 if ocean_side == "left" else 65
        ctx.camera(yaw_dx, 0)
        for attempt in range(2):
            ctx.wait(0.12 if attempt == 0 else 0.10)
            frame2 = ctx.capture()
            f2 = select_fish_shadows(
                [
                    f
                    for f in detect_fish_shadows(frame2, max_y=COASTAL_FISH_MAX_Y, tracker=self.tracker)
                    if is_reachable_fish(f)
                ],
                self.target_quality,
            )
            verified = match_fish_shadow(f2, (first.cx, first.cy), max_distance=150.0, is_gold=first.is_gold)
            if verified is not None:
                return (verified, yaw_dx)
        ctx.camera(-yaw_dx, 0)
        ctx.wait(0.08)
        return (None, 0)

    def _note_tuning(self, note: str | None) -> None:
        if note:
            _log.info("%s", note)

    def _escape_check(self, drop_xy: tuple[int, int] | None) -> Callable[[np.ndarray, float], bool]:
        """等咬钩 7.5 秒以后，每 0.45 秒看一次落点 185 像素内还有没有鱼影，连续 3 次没有 = 鱼游走了。"""
        state = {"last": -1e9, "streak": 0}

        def check(frame: np.ndarray, elapsed: float) -> bool:
            if drop_xy is None or elapsed < 7.5:
                return False
            now = self.ctx.clock()
            if now - state["last"] < 0.45:
                return False
            state["last"] = now
            ocean = self._segment(frame)[0]
            dx0, dy0 = drop_xy
            nearby = [
                f
                for f in detect_fish_shadows(frame, ocean_mask=ocean, max_y=COASTAL_FISH_MAX_Y, tracker=self.tracker)
                if math.hypot(f.cx - dx0, f.cy - dy0) <= 185.0
            ]
            if nearby:
                state["streak"] = 0
                return False
            state["streak"] += 1
            return state["streak"] >= 3

        return check

    def _aim_detector(self) -> Callable[[np.ndarray, tuple[float, float] | None], list[FishShadow]]:
        """瞄准时的鱼影检测：锁住的瞄准镜头下海面只分割一次（快 3 倍），准星光圈挖掉。"""
        cache: dict[str, np.ndarray] = {}

        def detect(frame: np.ndarray, exclude: tuple[float, float] | None) -> list[FishShadow]:
            if "ocean" not in cache:
                cache["ocean"] = self._segment(frame)[0]
            return detect_fish_shadows(
                frame, ocean_mask=cache["ocean"], max_y=COASTAL_FISH_MAX_Y, exclude_xy=exclude, tracker=self.tracker
            )

        return detect

    def _recover_stamina(self, frame: np.ndarray | None) -> bool:
        """抛竿时没力气了：开了自动吃东西就吃，吃完返回 True；不能吃 / 吃了也没用返回 False（并写好停止原因）。"""
        res = self.watch.eat_now(
            frame if frame is not None else self.ctx.capture(), self.eat_attempts, self._release_all
        )
        self.eat_attempts += 1
        self.ctx.check()
        if isinstance(res, StaminaExhausted):
            self._stop(f"没有力气了，{res.stop_reason}，停下")
            return False
        self.eats += max(1, res.eats_added)
        return True

    def _fish_at(self, ocean_side: str, best_fish: FishShadow) -> str:
        """确认 → 瞄准 → 抛竿 → 拉线（一条鱼最多原地补抛一次）。返回 stop / target_lost / cancelled:原因 / caught / escaped / miss。"""
        ctx = self.ctx
        verified, verify_yaw = self.verify_fish_multi_angle(ocean_side, best_fish)
        self._note_tuning(
            self.tracker.record_verify_result(verified=verified is not None, candidate=best_fish, now=ctx.clock())
        )
        if verified is None:
            ctx.log_every("verify-miss", "换个角度没再看到那条鱼（可能是水面反光或游走了），接着沿岸走", 10.0)
            self.skip_fish_until = ctx.clock() + 0.55
            return "rejected"
        patrol_target = best_fish
        retrying_range, self.range_retry = self.range_retry is not None, None
        if retrying_range:
            ctx.log("沿岸走近了刚才够不着的那条鱼，再抛一次")
        best_fish = verified
        self.last_fish_seen_at = ctx.clock()
        self.last_no_fish_hint_at = self.last_fish_seen_at
        gold_tag = "金边" if best_fish.is_gold else ""
        ctx.log(
            f"确认了{gold_tag}鱼影（{int(best_fish.cx)},{int(best_fish.cy)}，面积 {best_fish.area_px}），开始瞄准抛竿"
        )
        recast_used = retrying_range
        self.eat_attempts = 0
        outcome = "miss"
        caught = CastOutcome("miss")
        aim_cancel_reason: str | None = None
        cast_was_gold = best_fish.is_gold
        flick = self.strategy.direct_first_move
        while True:
            if flick:
                self.tracker.begin_flick(ctx, "coastal")
            aim_res = aim_and_cast_reticle(
                ctx,
                self.reticle,
                initial_target=best_fish,
                fish_detector=self._aim_detector(),
                exclude_in_detector=True,
                ocean_side=ocean_side,
                target_quality=self.target_quality,
                tracker=self.tracker,
                verify_fish_before_release=self.strategy.verify_fish_before_release,
                predictive_lead=self.strategy.predictive_lead,
                direct_first_move=flick,
            )
            if flick:
                self.tracker.finish_flick(ctx, aim_res)
            self._note_tuning(self.tracker.record_aim_outcome(aim_res, candidate=best_fish, now=ctx.clock()))
            recovery_frame: np.ndarray | None = aim_res.frame
            if aim_res.status == "hit_cast":
                cast_was_gold = aim_res.target_is_gold
                res = finish_cast_and_reel(
                    ctx,
                    bite_timeout=self.bite_timeout,
                    reel_timeout=self.reel_timeout,
                    cast_idx=self.casts + 1,
                    red_roi=COAST_RED_LINE_ROI,
                    escape_check=self._escape_check(aim_res.drop_xy),
                    watch=self.watch,
                )
                caught = res
                outcome, recovery_frame = res.outcome, res.frame
            else:
                outcome = aim_res.status
                aim_cancel_reason = aim_res.cancel_reason
            if outcome == "stamina":
                if not self._recover_stamina(recovery_frame):
                    outcome = "stop"
                    break
                ctx.log("体力恢复了，原地再找刚才那条鱼")
                refreshed = reacquire_nearby_fish(ctx, best_fish, self._retry_candidates)
                if refreshed is None:
                    outcome = "target_lost"
                    break
                best_fish = refreshed[0]
                continue
            if outcome != "cancelled":
                self.casts += 1
            if recast_used or outcome not in ("escaped", "miss") or recovery_frame is None:
                break
            refreshed = reacquire_nearby_fish(
                ctx,
                best_fish,
                self._retry_candidates,
                first_frame=recovery_frame,
                search_radius_px=RECAST_SEARCH_RADIUS_PX,
            )
            if refreshed is None:
                break
            recast_used = True
            if outcome == "escaped":
                self.escaped += 1
            else:
                self.misses += 1
            self.watch.note_cast(CastOutcome(outcome), **self._counts())
            ctx.log(f"第 {self.casts} 竿收竿后附近还有鱼影，原地补抛")
            best_fish = refreshed[0]

        self.prev_motion_frame = None
        self.stall_ticks = 0
        self.lost_coast_ticks = 0
        self.last_bag_check_at = 0.0
        if outcome in ("stop", "target_lost"):
            if verify_yaw:
                ctx.camera(-verify_yaw, 0)
                ctx.wait(0.08)
            if outcome == "target_lost":
                ctx.log("吃完东西附近找不到那条鱼了，接着沿岸找")
                self.stall_grace_until = ctx.clock() + 2.5
            return outcome
        if outcome == "cancelled":
            if verify_yaw:
                ctx.camera(-verify_yaw, 0)
                ctx.wait(0.08)
            if aim_cancel_reason == "out_of_range" and not recast_used:
                self.range_retry = RouteRecast(patrol_target, self.walk_time, ctx.clock())
                ctx.log("这条鱼够不着，接着沿岸走，走近了再抛")
                return "cancelled:out_of_range"
            self.skip_fish_until = ctx.clock() + cancel_fish_cooldown_s(aim_cancel_reason)
            return f"cancelled:{aim_cancel_reason or 'timeout'}"
        if outcome == "caught":
            self.catches += 1
            self.reset_used = False
            self.limits.note_catch(ctx.clock())
            if cast_was_gold:
                self.gold_catches += 1
        elif outcome == "escaped":
            self.escaped += 1
            self.skip_fish_until = ctx.clock() + 0.45  # 鱼游走了：还在附近的话很快再瞄
        else:
            self.misses += 1
            self.skip_fish_until = ctx.clock() + 1.8
        self.watch.note_cast(caught, **self._counts())
        if self._target_reached():
            return "stop"
        ctx.wait(0.45)
        if verify_yaw:
            ctx.camera(-verify_yaw, 0)
            ctx.wait(0.08)
        ctx.pitch_to_top_down(steps=3, dy_step=160)
        if outcome == "caught":
            self._claim_footprints()
        self.stall_grace_until = ctx.clock() + 2.5
        return outcome

    # ------------------------------------------------------------ 主循环

    def _do_turnaround(self, ocean_side: str, *, streak_updated: bool = False) -> str | None:
        """掉头；掉头后看不到海就原地找海。返回新的海在哪一边，找不到海返回 None（并写好停止原因）。"""
        ctx = self.ctx
        self._reset_contour_pier()
        self.sprint.brake_live()
        self._stop_walking()
        if not streak_updated:
            self.quick_stall_streak = next_quick_stall_streak(
                self.walk_time, self.last_turnaround_walk, self.quick_stall_streak
            )
            self.last_turnaround_walk = self.walk_time
        ocean_side = self.turn_around(ocean_side, recovery_level=self.quick_stall_streak)
        self.turnarounds += 1
        self._reset_patrol_state()
        self.stall_grace_until = ctx.clock() + 1.8
        if not self.last_turnaround_found_coast:
            rec_side, rec_ok = self.reacquire_lost_coast(ocean_side)
            if rec_ok and rec_side is not None:
                self.quick_stall_streak = 0
                self.stall_grace_until = ctx.clock() + 2.0
                return rec_side
            if self._time_up():
                return ocean_side  # 到时间了：回主循环停下
            if not self.stop_reason:
                self._stop("掉头后还是看不到海，为了不卡在障碍物那里，停下")
            return None
        return ocean_side

    # ------------------------------------------------------------ 复位

    @property
    def auto_reset(self) -> bool:
        return self.options.auto_reset and self.maa is not None

    def _time_up(self) -> bool:
        return bool(self.limits.reached(self.ctx.clock()))

    def _out_of_time(self) -> bool:
        """总时长到了（没钓到鱼那个上限不算：复位就是为它做的）。"""
        now = self.ctx.clock()
        return bool(self.limits.reached(now)) and not self.limits.only_no_catch(now)

    def _return_via_map(self) -> str | None:
        """用 M 地图走回海边，返回海在哪一边；没走到返回 None。"""
        if self.maa is None:
            return None
        side, ok, name = return_to_coast_via_map(
            self.maa,
            self.ctx,
            player_name=self.player_name,
            segment_fn=lambda f: self._segment(f)[0],
            surf_fn=extend_ocean_with_surf,
            side_fn=detect_ocean_side,
            nav=self.watch.runtime if self.options.track_friend else None,
            target_npc=self.options.track_friend_name.strip() or "艾莎莎尼",
        )
        self.player_name = name or self.player_name
        return side if ok else None

    def _recover_from_pier(self, trigger: str = "没能找到海岸") -> str | None:
        """码头自动脱离：拜访一次再回家，走下码头重新找海。返回海在哪一边，不成返回 None（并写好停止原因）。"""
        ctx = self.ctx
        assert self.maa is not None
        if self._out_of_time():
            return None
        if self.reset_used:
            self._stop("钓到鱼之前已经复位过一次，又找不到海岸了，停下")
            return None
        self.reset_used = True
        self.sprint.brake_live()
        self._stop_walking()
        ctx.release_keys()
        self._reset_contour_pier()
        code = find_code(self.options.reset_code)
        ctx.log(f"{trigger}，开始自动复位：{'用星空码拜访' if code else '拜访好友'}后回家")
        recovered = recover_position(self.maa, expired=self._out_of_time, for_fishing=True, star_code=code)
        ctx.check()
        if self._out_of_time():
            return None
        if not recovered:
            self._stop("自动复位没成，停下")
            return None
        ctx.log("已经走出码头，重新找海岸")
        self.player_name = None
        self._reset_patrol_state()
        self.range_retry = None
        self.last_turnaround_walk = -999.0
        self.quick_stall_streak = 0
        if not self._ready_to_walk():
            self._stop("复位以后没能拿出鱼竿，停下")
            return None
        side = self._find_coast(after_pier=True)
        if self._out_of_time():
            return None
        if side is None:
            self._stop("复位以后环视和地图返岸都没找到海，停下")
            return None
        now = ctx.clock()
        self.last_fish_seen_at = self.last_no_fish_hint_at = now
        if self.limits.only_no_catch(now):
            self.limits.note_catch(now)
            ctx.log("重新到岸了，没钓到鱼的时间从头算；再超时还没钓到就停")
        self.resets += 1
        self.stall_grace_until = now + 2.0
        ctx.log(f"复位好了（海在{'左侧' if side == 'left' else '右侧'}），接着沿海岸走")
        return side

    # ------------------------------------------------------------ 平滑掉头

    def smooth_turn_around(
        self, old_ocean_side: str, *, label: str, config: SmoothTurnConfig | None = None, step_sleep_s: float = 0.035
    ) -> tuple[str, bool]:
        """基于 SmoothTurnServo 的 S 形平滑 180° 掉头，返回（新的海在哪一边，成没成）。没成时先把转出去的角度转回来。"""
        ctx = self.ctx
        cfg = config or SmoothTurnConfig()
        servo = SmoothTurnServo(old_ocean_side, config=cfg)
        new_side = servo.new_side
        offset = self.desired_offset_px
        t0 = ctx.clock()
        sent = 0
        reason = ""
        locked = succeeded = False
        ctx.release_keys()

        def send_yaw(dx: int) -> None:
            nonlocal sent
            if dx:
                ctx.camera(dx, 0)
                sent += dx

        def look() -> tuple[np.ndarray, int]:
            frame = ctx.capture()
            raw, pier = self._segment(frame)
            oc = extend_ocean_with_surf(frame, raw, pier_mask=pier)
            return oc, int(np.count_nonzero(oc))

        try:
            for _ in range(64):
                if servo.stage == "rollback":
                    rb = servo.step(now=ctx.clock())
                    reason = rb.reason
                    if rb.action == "rollback" and rb.yaw_dx != 0:
                        send_yaw(rb.yaw_dx)
                        ctx.wait(step_sleep_s)
                        continue
                    locked = rb.action == "locked"
                    break
                obs_side: str | None = None
                oc_px = 0
                ahead_w = inland_r = 0.0
                has_ahead = False
                err_x: float | None = None
                any_ahead: bool | None = None
                any_err: float | None = None
                if servo.progress_yaw_dx >= min(cfg.converge_start_dx, cfg.min_turn_dx):
                    oc, oc_px = look()
                    ahead_w = ahead_corridor_water_ratio(oc)
                    if oc_px >= cfg.min_ocean_px:
                        obs_side = detect_ocean_side(oc)
                    target = analyze_coastline(oc, new_side, desired_offset_px=offset)
                    has_ahead = bool(target.has_ahead_coast)
                    err_x = target.steer_err_x
                    inland_r = float(target.inland_ocean_ratio)
                    if obs_side is not None and obs_side != new_side:
                        other = analyze_coastline(oc, obs_side, desired_offset_px=offset)
                        any_ahead = bool(other.has_ahead_coast)
                        any_err = other.steer_err_x
                st = servo.step(
                    now=ctx.clock(),
                    obs_side=obs_side,
                    oc_px=oc_px,
                    has_ahead_coast=has_ahead,
                    steer_err_x=err_x,
                    ahead_w=ahead_w,
                    inland_ocean_ratio=inland_r,
                    any_has_ahead_coast=any_ahead,
                    any_steer_err_x=any_err,
                )
                reason = st.reason
                if st.action in ("yaw", "rollback"):
                    send_yaw(st.yaw_dx)
                    ctx.wait(step_sleep_s)
                    continue
                locked = st.action == "locked"
                break
            if not locked:
                return (old_ocean_side, False)

            # 压回最俯视再严格复核一次，免得面朝深海或湾口也算成功；偏一点的最多微调 3 下
            ctx.pitch_to_top_down(steps=2, dy_step=150)
            inland_trim = 120 if new_side == "left" else -120
            for trim_try in range(4):
                oc, oc_px = look()
                if oc_px < cfg.min_ocean_px or oc_px / float(max(1, oc.size)) < cfg.min_verify_ocean_ratio:
                    break
                if detect_ocean_side(oc) != new_side:
                    break
                ahead_w = ahead_corridor_water_ratio(oc)
                post = analyze_coastline(oc, new_side, desired_offset_px=offset)
                err = post.steer_err_x
                seaward = ahead_w > cfg.max_ahead_water or post.inland_ocean_ratio >= cfg.max_inland_ocean_ratio
                if (
                    post.has_ahead_coast
                    and err is not None
                    and abs(err) <= 215.0
                    and post.ocean_ratio >= 0.06
                    and not seaward
                ):
                    succeeded = True
                    break
                off_lane = err is not None and abs(err) > 215.0
                if trim_try >= 3 or post.ocean_ratio < 0.06 or not (seaward or off_lane or not post.has_ahead_coast):
                    break
                if not seaward and err is not None and abs(err) > 80.0:
                    send_yaw(120 if err > 0.0 else -120)
                else:
                    send_yaw(inland_trim)
                ctx.wait(0.06)
            if not succeeded:
                return (old_ocean_side, False)
        finally:
            if not succeeded and not ctx.stopped and sent:
                ctx.unwind_yaw(sent)
            ctx.release_keys()
        side_cn = "右侧" if new_side == "right" else "左侧"
        ctx.log(f"{label}：平滑掉头沿反方向接着走（{reason}，海在{side_cn}，用了 {ctx.clock() - t0:.1f} 秒）")
        return (new_side, True)

    def _turn_with_smooth_fallback(self, ocean_side: str, label: str = "海岸尽头障碍") -> str | None:
        """先退一步平滑掉头；9 秒内连续卡住、或平滑掉头没成，就用老的原地掉头。"""
        ctx = self.ctx
        self._reset_contour_pier()
        if self._time_up():
            return ocean_side
        self.sprint.brake_live()
        self._stop_walking()
        self.turn_in_place_ticks = 0
        self.turn_in_place_yaw_accum = 0
        self.quick_stall_streak = next_quick_stall_streak(
            self.walk_time, self.last_turnaround_walk, self.quick_stall_streak
        )
        self.last_turnaround_walk = self.walk_time
        if self.quick_stall_streak == 0:
            self.walk_guarded(("backward",), _SMOOTH_TURN_BACKOFF_S, ocean_side=ocean_side)
            new_side, ok = self.smooth_turn_around(ocean_side, label=label)
            if ok:
                self.turnarounds += 1
                self._reset_patrol_state()
                self.stall_grace_until = ctx.clock() + 2.0
                return new_side
        return self._do_turnaround(ocean_side, streak_updated=True)

    def _bypass_inland(self, ocean_side: str, near_feet_px: int, frame: np.ndarray, ocean: np.ndarray) -> bool:
        """不贴码头外圈，从内陆绕过去；绕过去了就清掉卡住计数接着走。"""
        self._stop_walking()
        if not self.pier_bypass.run(ocean_side, near_feet_px=near_feet_px, init_frame=frame, init_ocean=ocean):
            return False
        self.pier_bypasses += 1
        self._reset_patrol_state()
        self.stall_grace_until = self.ctx.clock() + 2.2
        self.ctx.log("绕过码头回到岸边了，接着同方向走")
        return True

    def _reset_contour_pier(self) -> None:
        self.contour_pier_active = False
        self.contour_pier_seen_beside = False
        self.last_pier_mask = None
        self.pier_mask_hold_ticks = 0

    def _back_off_pier_deck(self) -> None:
        """直着往后退，脚下不是码头木板了就停（最多 1.2 秒）。"""
        ctx = self.ctx
        until = ctx.clock() + 1.2
        ctx.key_down(VK_S)
        try:
            while ctx.clock() < until:
                ctx.wait(0.12)
                if feet_on_pier_ratio(self._segment(ctx.capture())[1]) < 0.20:
                    break
        finally:
            ctx.key_up(VK_S)

    def _reset_patrol_state(self) -> None:
        self.lost_coast_ticks = 0
        self.stall_ticks = 0
        self.turn_in_place_ticks = 0
        self.turn_in_place_yaw_accum = 0
        self.prev_motion_frame = None
        self.progress.clear(self.walk_time)

    def _start(self) -> str | None:
        """拿出鱼竿、压到最俯视、找海在哪一边。找不到返回 None（并写好停止原因）。"""
        ctx = self.ctx
        problem = fish_models.models_ready()
        if problem:
            ctx.log(f"{problem}；先用颜色识别找海和鱼影，没有 AI 模型准，也认不出码头")
        if not ctx.fish.ready:
            self._stop("缺少咬钩图标模板（assets/fishing/bite_icon.png），没法开始")
            return None
        if not self.reticle.ready:
            self._stop("缺少抛竿落点模板（assets/fishing/cast_bobber_*.png），没法开始")
            return None
        if self.options.auto_reset:
            if self.maa is None:
                ctx.log("自动复位要用文字识别（OCR），这个版本没有，走丢了只能停下")
            elif self.options.reset_code.strip() and find_code(self.options.reset_code) is None:
                self._stop("自动复位的星空码不对（要像 USA-ABCD1234 这样，空着就是去好友家），没法开始")
                return None
        quality = {"gold_only": "，只钓金边鱼", "gold_priority": "，优先钓金边鱼"}.get(self.target_quality, "")
        target = f"钓 {self.options.max_catches} 条" if self.options.max_catches > 0 else "不限条数"
        ctx.log(f"开始海边巡逻钓鱼（{target}{quality}{'，没力气自动吃东西' if self.options.auto_eat else ''}）")
        if not self._ready_to_walk(first=True):
            self.stop_reason = "手上不是鱼竿，切换失败"
            return None
        ocean_side = self._find_coast()
        if ocean_side is None and self.auto_reset:
            ocean_side = self._recover_from_pier()
            if ocean_side is None:
                if not self.stop_reason:
                    self._target_reached()
                return None
        if ocean_side is None:
            self._stop(
                "附近没找到海岸：在城里或淡水钓点的话先走到海边再开始（河塘用定点钓鱼，星空街市用星空街市绕桥钓鱼）"
            )
            return None
        ctx.log(f"镜头压到最俯视了，海在画面{'左侧' if ocean_side == 'left' else '右侧'}，开始沿海岸走")
        return ocean_side

    def _ready_to_walk(self, *, first: bool = False) -> bool:
        """拿好鱼竿、镜头压到最俯视。first = 刚开始：先把挡着的弹窗关掉、顺手领足迹。"""
        if first:
            frame = self.ctx.capture()
            if not self.ctx.is_idle_hud(frame) or self.watch.popup_cue(frame):
                self.watch.dismiss_popup(frame)
        if not self.ctx.ensure_rod_equipped():
            return False
        if first:
            self.watch.claim_footprints(self._release_all)
        self.ctx.pitch_to_top_down(steps=12, dy_step=240)
        return True

    def _find_coast(self, *, after_pier: bool = False) -> str | None:
        """海在画面哪一边；看不到就原地转一圈找（刚复位完再加上用地图找），找不到返回 None。"""
        ctx = self.ctx
        init_frame = ctx.capture()
        ocean_side = detect_ocean_side(self._segment(init_frame)[0])
        if after_pier and ocean_side is not None:
            ctx.wait(0.18)  # 刚走完最后一步可能只晃到一眼海，再确认一次
            ocean_side = detect_ocean_side(self._segment(ctx.capture())[0])
        if ocean_side is None:
            ctx.log("画面里没看到海：原地转一圈找海")
            for raised in (False, True):
                scan_side, scan_ok, _ = self.scan_360_in_place(scan_sign=1, fallback_side="right", raised=raised)
                if scan_ok and scan_side is not None:
                    ocean_side = scan_side
                    break
        if ocean_side is None and after_pier:
            ocean_side = self._return_via_map()
        return ocean_side

    def _run(self) -> None:
        ctx = self.ctx
        self.limits.start(ctx.clock())
        ocean_side = self._start()
        if ocean_side is None:
            return
        now0 = ctx.clock()
        self.range_retry = None
        self._reset_contour_pier()
        self.walk_time = 0.0
        last_loop_at = now0
        self.stall_ticks = 0
        self.lost_coast_ticks = 0
        self.turn_in_place_ticks = 0
        self.turn_in_place_yaw_accum = 0
        straight_patrol_ticks = 0
        self.last_turnaround_walk = -999.0
        last_inland_nudge_walk = -999.0
        self.quick_stall_streak = 0
        fish_confirm_streak = 0
        fish_miss_grace = 0
        self.skip_fish_until = 0.0
        self.prev_motion_frame = None
        prev_motion_at = 0.0
        self.stall_grace_until = now0 + 2.0
        self.last_bag_check_at = 0.0
        last_pitch_keep_at = now0
        self.last_fish_seen_at = now0
        self.last_no_fish_hint_at = now0
        last_err_x = 0.0
        contour_bump_boost_until = 0.0
        retract_attempts = 0
        bubble_streak = 0
        hidden_streak = 0
        pier_seen_ticks = 0
        pier_bypass_cooldown_until = 0.0
        contour_pier_started_at = 0.0
        deck_backoff_streak = 0

        while True:
            if self._target_reached():
                break
            if self.auto_reset and not self.reset_used and self.limits.only_no_catch(ctx.clock()):
                new_side = self._recover_from_pier(f"连续 {self.limits.no_catch_min} 分钟没钓到鱼")
                if new_side is None:
                    if not self.stop_reason:
                        self._target_reached()
                    break
                ocean_side = new_side
                last_loop_at = ctx.clock()
                continue
            frame = ctx.capture()
            now = ctx.clock()
            dt_loop = max(0.0, min(0.5, now - last_loop_at))
            last_loop_at = now
            if self.walking:
                self.walk_time += dt_loop

            # 1. 每 3 秒看一次中间有没有「背包满了 / 鱼竿坏了 / 没鱼饵」提示（只 OCR 提示那一块）
            if now - self.last_bag_check_at >= 3.0:
                self.last_bag_check_at = now
                hit = ctx.find_any(frame, CENTER_TOAST_ROI, BAG_FULL_TEXTS)
                if hit is not None:
                    self._stop_walking()
                    self._stop(f"看到「{hit}」相关提示（背包满了、钓具出问题了或联机生机值用完了），停下")
                    break

            # 2. 「钓到了！」之类的气泡还在：按空格关掉
            if ctx.catch_bubble(frame):
                self._stop_walking()
                if self.watch.dismiss_overeat(frame):
                    bubble_streak = 0
                    self.prev_motion_frame = None
                    self.stall_grace_until = ctx.clock() + 2.0
                    continue
                bubble_streak += 1
                if bubble_streak >= 3 and self.watch.dismiss_popup(frame)[0]:
                    bubble_streak = 0
                    self._after_popup()
                    continue
                ctx.io.press_key(VK_SPACE)
                ctx.wait(0.45)
                self.prev_motion_frame = None
                continue

            bubble_streak = 0

            call_xy = self.watch.incoming_call(frame)
            if call_xy is not None:
                self._stop_walking()
                self.watch.hang_up(call_xy)
                self._after_popup(2.0)
                continue

            # 3. 没力气了
            if ctx.stamina_toast(frame):
                self._stop_walking()
                self.eat_attempts = 0
                if not self._recover_stamina(frame):
                    break
                self.prev_motion_frame = None
                self.stall_ticks = 0
                self.stall_grace_until = ctx.clock() + 3.2
                settle_until = ctx.clock() + 1.8
                chk = ctx.capture()
                while ctx.clock() < settle_until and not ctx.is_idle_hud(chk):
                    ctx.wait(0.15)
                    chk = ctx.capture()
                continue

            # 4. 右下角不是空闲的鱼竿：可能线还在水里，确认后收竿
            popup_hint = self.watch.popup_cue(frame)
            if popup_hint or not ctx.is_idle_hud(frame):
                self.sprint.sync(frame, now, want=False)
                self._stop_walking()
                ctx.wait(0.22)
                rechk = ctx.capture()
                if self.watch.close_stuck_map(rechk):
                    hidden_streak = 0
                    self._reset_patrol_state()
                    fish_confirm_streak = 0
                    self.stall_grace_until = ctx.clock() + 2.0
                    continue
                if ctx.catch_bubble(rechk):
                    continue
                idle = ctx.is_idle_hud(rechk)
                popup_hint = popup_hint or self.watch.popup_cue(rechk)
                if not idle or popup_hint:
                    cleared, rechk = self.watch.dismiss_popup(rechk, defer_card=True)
                    if cleared:
                        hidden_streak = retract_attempts = fish_confirm_streak = 0
                        self._after_popup()
                        continue
                    if popup_hint:
                        self.watch.popup_missed()
                    idle = ctx.is_idle_hud(rechk)
                if idle:
                    hidden_streak = 0
                    continue
                if not ctx.is_cast_line_active(rechk):
                    hidden_streak += 1
                    if hidden_streak == 12 and self.watch.can_read:
                        if not self.watch.recover_unknown(rechk):
                            self._stop("画面一直被不认识的界面挡着，没法接着走，停下")
                            break
                        hidden_streak = 0
                        self.prev_motion_frame = None
                        self.stall_grace_until = ctx.clock() + 2.5
                        ctx.log("界面恢复了，接着走")
                        continue
                    ctx.log_every("hud-busy", "右下角工具栏暂时认不出来（可能在播动画或被界面挡住），等一下")
                    ctx.wait(0.25)
                    continue
                hidden_streak = 0
                retract_attempts += 1
                ctx.log("鱼线还在水里，先收竿再接着走")
                if ctx.retract_cast_and_wait(timeout_s=2.6, retries=1):
                    retract_attempts = 0
                elif retract_attempts >= 2:
                    ctx.wait(1.2)
                    retract_attempts = 0
                self.prev_motion_frame = None
                self.stall_ticks = 0
                fish_confirm_streak = 0
                continue
            retract_attempts = 0
            hidden_streak = 0

            # 4.2 右下角饥饿条到 0 了：不等抛竿失败，先吃
            hunger = self.watch.ensure_stamina(frame, self._release_all)
            ctx.check()  # 吃到一半按了停止
            if isinstance(hunger, StaminaExhausted):
                self._stop_walking()
                self._stop(f"饿到 0 了，{hunger.stop_reason}，停下")
                break
            if hunger.eats_added > 0:
                self.eats += hunger.eats_added
                self._reset_patrol_state()
                self.stall_grace_until = ctx.clock() + 3.2
                settle_until = ctx.clock() + 1.8
                while ctx.clock() < settle_until and not ctx.is_idle_hud(ctx.capture()):
                    ctx.wait(0.15)
                continue
            if hunger.released:
                self.walking = False

            # 4.5 定时领足迹到点了（不打断绕码头）
            if not self.contour_pier_active and self.watch.footprints_due():
                self.sprint.sync(frame, now, want=False)
                self._stop_walking()
                if self._claim_footprints():
                    last_loop_at = last_pitch_keep_at = ctx.clock()
                    continue

            # 5. 每 6 秒把镜头往下压一点（不停步）
            if now - last_pitch_keep_at >= 6.0:
                ctx.camera(0, 120)
                last_pitch_keep_at = now

            ocean, pier_mask = self._segment(frame)

            # 6. 找能抛到的鱼影
            raw_fishes = (
                detect_fish_shadows(
                    frame, ocean_mask=ocean, pier_mask=pier_mask, max_y=COASTAL_FISH_MAX_Y, tracker=self.tracker
                )
                if now >= self.skip_fish_until
                else []
            )
            fishes = select_fish_shadows(raw_fishes, self.target_quality)
            castable = [f for f in fishes if 130.0 <= f.cy <= COASTAL_FISH_MAX_Y and f.dist_to_player <= 515.0]
            if self.range_retry is not None:
                if self.range_retry.expired(self.walk_time, now):
                    self.range_retry = None
                    self.skip_fish_until = now + cancel_fish_cooldown_s("out_of_range")
                    fish_confirm_streak = 0
                    fish_miss_grace = 0
                    castable = []
                else:
                    closer = self.range_retry.observe(castable, self.walk_time)
                    castable = [closer] if closer is not None else []
            if castable:
                self.sprint.sync(frame, now, want=False)
                best_fish = castable[0]
                # 鱼还在画面上方很远：先接着走近
                if best_fish.cy >= 180.0 or best_fish.dist_to_player <= 400.0:
                    fish_miss_grace = 0
                    fish_confirm_streak += 1
                    if (
                        fish_confirm_streak == 1
                        and self.walking
                        and (best_fish.cy >= 230.0 or best_fish.dist_to_player <= 400.0)
                    ):
                        # 第一次看到就先停步，免得惯性和转向带过头
                        self._stop_walking()
                        ctx.wait(0.08)
                        continue
                    if fish_confirm_streak >= 2:
                        fish_confirm_streak = 0
                        fish_miss_grace = 0
                        self._stop_walking()
                        result = self._fish_at(ocean_side, best_fish)
                        if result == "stop":
                            break
                        continue
            elif fish_confirm_streak > 0 and fish_miss_grace < 1:
                fish_miss_grace += 1
            else:
                fish_confirm_streak = 0
                fish_miss_grace = 0

            # 7. 沿岸转向：浪花也算海（只给转向用，识鱼还是用严格的深海）
            steer_ocean = extend_ocean_with_surf(frame, ocean, pier_mask=pier_mask)
            coast = analyze_coastline(steer_ocean, ocean_side, desired_offset_px=self.desired_offset_px)
            self._note_tuning(
                self.tracker.record_patrol_tick(
                    now,
                    ocean_ratio=coast.ocean_ratio,
                    had_candidates=bool(raw_fishes) or now < self.skip_fish_until,
                )
            )
            if (now - self.last_fish_seen_at) >= 45.0 and (now - self.last_no_fish_hint_at) >= 60.0:
                self.last_no_fish_hint_at = now
                tag = self.tracker.diagnostic_tag()
                ctx.log(
                    f"沿海岸走了 {int(now - self.last_fish_seen_at)} 秒还没确认到能钓的鱼影"
                    f"（现在海面占 {coast.ocean_ratio * 100:.0f}%）；附近明明有鱼却走过的话，"
                    "确认关了 HDR / 画面滤镜、视角拉远、人在海边沙滩上" + (f"（{tag}）" if tag else "")
                )

            # 7.5 前面有木码头：把胀大一圈的码头并进等高线，和沿岸一样贴着它的外圈绕过去
            pier_state = fish_models.analyze_pier_obstacle(pier_mask)
            pier_visible = pier_state.pier_top_y is not None
            if self.unified_pier and feet_on_pier_ratio(pier_mask) >= 0.55:
                # 已经踩上码头的木板了：先直着退下来
                self.sprint.sync(frame, now, want=False)
                self._stop_walking()
                deck_backoff_streak += 1
                if deck_backoff_streak >= 3:
                    deck_backoff_streak = 0
                    ctx.log("退了几次脚下还是码头木板，改成掉头")
                    new_side = self._turn_with_smooth_fallback(ocean_side, "码头桥面脱困")
                    if new_side is None:
                        break
                    ocean_side = new_side
                    continue
                ctx.log("踩上码头木板了，先退下来再绕")
                self._back_off_pier_deck()
                self.prev_motion_frame = None
                self.stall_grace_until = ctx.clock() + 1.2
                continue
            deck_backoff_streak = 0
            if not self.unified_pier and pier_state.detected and now >= pier_bypass_cooldown_until:
                self.sprint.sync(frame, now, want=False)
                pier_seen_ticks += 1
                if pier_seen_ticks >= 2:
                    pier_seen_ticks = 0
                    ctx.log("前面有木码头，从内陆绕过去")
                    bypassed = self._bypass_inland(ocean_side, pier_state.near_feet_px, frame, ocean)
                    pier_bypass_cooldown_until = ctx.clock() + 10.0
                    if not bypassed:
                        ctx.log("从内陆没绕过去，掉头")
                        new_side = self._do_turnaround(ocean_side)
                        if new_side is None:
                            break
                        ocean_side = new_side
                    continue
            elif not self.contour_pier_active and pier_state.detected and now >= pier_bypass_cooldown_until:
                pier_seen_ticks += 1
                if pier_seen_ticks >= 2:
                    pier_seen_ticks = 0
                    self.contour_pier_active = True
                    self.contour_pier_seen_beside = False
                    contour_pier_started_at = now
                    ctx.log("前面有木码头，贴着它外圈绕过去")
            elif not pier_state.detected:
                pier_seen_ticks = 0
            if self.contour_pier_active and (pier_state.pier_bottom_y or 0.0) >= 260.0:
                self.contour_pier_seen_beside = True
            steer_pier = pier_mask if pier_visible else None
            if pier_visible:
                self.last_pier_mask = pier_mask
                self.pier_mask_hold_ticks = 2
            elif self.contour_pier_active and self.pier_mask_hold_ticks > 0:
                self.pier_mask_hold_ticks -= 1  # 偶尔一两帧没认出码头：先用上一帧的，免得切进台阶里
                steer_pier = self.last_pier_mask
            has_pier = self.unified_pier and steer_pier is not None

            contour_offset_px = max(55.0, self.desired_offset_px) + (65.0 if now < contour_bump_boost_until else 0.0)
            plan = (
                plan_coastal_contour_2d(
                    steer_ocean,
                    ocean_side,
                    pier_mask=steer_pier if self.unified_pier else pier_mask,
                    desired_offset_px=contour_offset_px,
                    pier_extra_pad_px=52.0 if self.unified_pier else 16.0,
                    allow_pier_only=self.unified_pier,
                    lookahead_px=135.0 if has_pier else 165.0,
                )
                if coast.ocean_ratio >= 0.03 or has_pier
                else None
            )
            if (
                self.contour_pier_active
                and now - contour_pier_started_at >= 1.5
                and not is_pier_in_side_front(pier_state)
                and (not has_pier or (pier_state.pier_top_y or 0.0) >= 430.0)
                and (self.contour_pier_seen_beside or not has_pier)
                and coast.ocean_ratio >= 0.14
                and plan is not None
                and abs(plan.bearing_deg) <= 45.0
            ):
                self._reset_contour_pier()
                self.pier_bypasses += 1
                pier_bypass_cooldown_until = now + 10.0
                ctx.log("绕过码头回到岸边了，接着同方向走")
            if (coast.ocean_ratio < 0.03 and not has_pier) or plan is None:
                # 看不到海岸了
                self.sprint.sync(frame, now, want=False)
                self._stop_walking()
                if self.turn_in_place_ticks >= 3 and self.lost_coast_ticks == 0:
                    # 急弯处已经往海那边转了 60~80°：最多再转一下就探路
                    self.lost_coast_ticks = 4
                    self.turn_in_place_ticks = 0
                    self.turn_in_place_yaw_accum = 0
                else:
                    self.lost_coast_ticks += 1
                # 宽沙滩：脚边没海但画面顶上还看得到海，直接往前走过去，别先大角度乱转
                if self.lost_coast_ticks == 1 and ahead_horizon_ocean_ratio(steer_ocean) >= 0.08:
                    horizon_res = self.walk_guarded(
                        ("forward",), 2.2, ocean_side=ocean_side, stop_on_ocean=True, stop_on_front_ocean=True
                    )
                    if horizon_res == "ocean":
                        self._reset_patrol_state()
                        self.stall_grace_until = ctx.clock() + 1.4
                        ctx.log("前方远处有海，直走贴回岸边接着走")
                        continue
                # 先往海那边原地转 4 下（约 80°），外凸的 90° 拐角转完海岸线就回来了；还看不到再往前探
                if self.lost_coast_ticks == 5:
                    probe_res = self.walk_guarded(("forward",), 2.0, ocean_side=ocean_side, stop_on_ocean=True)
                    if probe_res == "ocean":
                        self._reset_patrol_state()
                        self.stall_grace_until = ctx.clock() + 1.4
                        ctx.camera(160 if ocean_side == "left" else -160, 0)
                        ctx.wait(0.08)
                        continue
                    if probe_res == "stalled":
                        self.lost_coast_ticks = 7
                if self.lost_coast_ticks >= 7:
                    self.lost_coast_ticks = 0
                    ctx.log("视野里暂时看不到海，原地环顾找海岸")
                    rec_side, rec_ok = self.reacquire_lost_coast(ocean_side)
                    if rec_ok and rec_side is not None:
                        ocean_side = rec_side
                        self._reset_patrol_state()
                        self._reset_contour_pier()
                        self.quick_stall_streak = 0
                        self.stall_grace_until = ctx.clock() + 2.0
                        ctx.log(f"重新找到海岸了（海在{'左侧' if ocean_side == 'left' else '右侧'}），接着走")
                        continue
                    if self._time_up() and not self.stop_reason:
                        continue
                    if not self.stop_reason:
                        self._stop("离海岸太远，周围也没找到海，为了不卡在障碍物那里，停下")
                    break
                ctx.camera(-165 if ocean_side == "left" else 165, 0)
                ctx.wait(0.10)
                continue
            self.lost_coast_ticks = 0

            corridor = ahead_corridor_water_ratio(steer_ocean)
            err_x = float(plan.bearing_deg)
            need_pivot, turning_seaward, steer_dx = contour_2d_steer_step(ocean_side, err_x, last_err_x)
            if need_pivot:
                # 急弯（外凸拐角 / 岬角 / 湾）：先原地转，再走
                self.sprint.sync(frame, now, want=False)
                straight_patrol_ticks = 0
                self._stop_walking()
                ctx.camera(steer_dx, 0)
                last_err_x = err_x
                self.prev_motion_frame = None
                self.turn_in_place_ticks += 1
                self.turn_in_place_yaw_accum += steer_dx
                if (
                    self.turn_in_place_ticks == 5
                    and turning_seaward
                    and coast.ocean_ratio >= 0.03
                    and coast.front_ocean_ratio < 0.25
                    and not has_pier
                ):
                    step_res = self.walk_guarded(("forward",), 1.25, ocean_side=ocean_side, stop_on_front_ocean=True)
                    if step_res == "ocean":
                        self.turn_in_place_ticks = 0
                        self.turn_in_place_yaw_accum = 0
                        self.prev_motion_frame = None
                    elif step_res == "stalled":
                        # 往海那边转进了走不过去的内凹浅湾 / 礁石：转回原来的方向，试试从内陆绕
                        stages, min_ocean = select_inland_nudge_budget(
                            quick_stall_streak=self.quick_stall_streak,
                            ocean_ratio=coast.ocean_ratio,
                            walk_time=self.walk_time,
                            last_inland_nudge_walk=last_inland_nudge_walk,
                            ahead_corridor_ratio=corridor,
                            player_ocean_dist_px=plan.player_ocean_dist_px,
                        )
                        if stages > 0:
                            ctx.unwind_yaw(self.turn_in_place_yaw_accum)
                            self.turn_in_place_ticks = 0
                            self.turn_in_place_yaw_accum = 0
                            last_inland_nudge_walk = self.walk_time
                            stage = self.try_inland_edge_nudge(ocean_side, max_stages=stages, min_ocean_ratio=min_ocean)
                            if stage:
                                self._reset_patrol_state()
                                self.stall_grace_until = ctx.clock() + 1.8
                                ctx.log(f"往海那边探路被内凹浅湾或障碍挡住，转回来从内陆绕过去了（第 {stage} 级）")
                                continue
                        new_side = self._turn_with_smooth_fallback(ocean_side, "内凹湾或礁石")
                        if new_side is None:
                            break
                        ocean_side = new_side
                    continue
                if self.turn_in_place_ticks >= 10:
                    new_side = self._turn_with_smooth_fallback(ocean_side, "急弯死角")
                    if new_side is None:
                        break
                    ocean_side = new_side
                    continue
                ctx.wait(0.10)
                continue
            self.turn_in_place_ticks = 0
            self.turn_in_place_yaw_accum = 0
            if steer_dx != 0:
                ctx.camera(steer_dx, 0)
            last_err_x = err_x

            # 8. 按住前进沿岸走，直道开阔就跑
            if not self.walking:
                ctx.key_down(VK_W)
                self.walking = True
                self.prev_motion_frame = frame
                prev_motion_at = now
                self.stall_ticks = 0
                straight_patrol_ticks = 0
            if (
                abs(plan.bearing_deg) <= 12.0
                and abs(plan.preview_bearing_deg) <= 18.0
                and plan.dist_to_lane_px <= 110.0
                and coast.ocean_ratio >= 0.18
                and corridor < 0.18
                and pier_seen_ticks == 0
                and self.stall_ticks == 0
                and not castable
                and fish_confirm_streak == 0
            ):
                straight_patrol_ticks = min(10, straight_patrol_ticks + 1)
            else:
                straight_patrol_ticks = 0
            calm = pier_seen_ticks == 0 and not has_pier and not self.contour_pier_active and self.range_retry is None
            want_sprint = calm and should_contour_2d_sprint(
                walking=self.walking,
                plan=plan,
                ocean_ratio=coast.ocean_ratio,
                ahead_corridor_ratio=corridor,
                has_fish_candidate=bool(castable),
                fish_confirm_streak=fish_confirm_streak,
                stall_ticks=self.stall_ticks,
                currently_sprinting=is_sprinting(frame),
                straight_patrol_ticks=straight_patrol_ticks,
            )
            if self.options.always_sprint:
                want_sprint = not castable and fish_confirm_streak == 0 and self.stall_ticks == 0
            self.sprint.sync(frame, now, want=want_sprint and self.range_retry is None)

            # 9. 卡住判断：岸上景物 0.4 秒一比，连续 5 次几乎没动 = 卡住
            # 另外每走 0.65 秒记一次岸上地标，走了 1.8 秒以上地标却没往后退也算卡住（沿栏杆斜滑、左右来回摆）
            trigger_turnaround = False
            if now < self.stall_grace_until:
                self.prev_motion_frame = frame
                prev_motion_at = now
                self.stall_ticks = 0
                self.progress.clear(self.walk_time)
            elif self.progress.stuck(frame, steer_ocean, self.walk_time):
                ctx.log("走了一会儿岸上的景物没往后退，被挡住了")
                trigger_turnaround = True
            elif self.prev_motion_frame is None:
                self.prev_motion_frame = frame
                prev_motion_at = now
            elif now - prev_motion_at >= 0.40:
                motion = coastal_scene_motion(self.prev_motion_frame, frame, ocean_side=ocean_side, ocean_mask=ocean)
                self.prev_motion_frame = frame
                prev_motion_at = now
                if motion < 1.8 or (not coast.has_ahead_coast and not has_pier and motion < 2.8):
                    self.stall_ticks += 1
                else:
                    self.stall_ticks = 0
                if self.stall_ticks >= 5:
                    trigger_turnaround = True

            if trigger_turnaround:
                self.sprint.sync(frame, now, want=False)
                if self.unified_pier and (self.contour_pier_active or pier_state.detected):
                    self._reset_contour_pier()
                    pier_bypass_cooldown_until = ctx.clock() + 10.0
                elif not self.unified_pier and pier_state.detected and now >= pier_bypass_cooldown_until:
                    self._stop_walking()
                    ctx.log("贴着岸走被码头挡住了，从内陆绕过去")
                    bypassed = self._bypass_inland(ocean_side, pier_state.near_feet_px, frame, ocean)
                    pier_bypass_cooldown_until = ctx.clock() + 10.0
                    if bypassed:
                        continue
                stages, min_ocean = select_inland_nudge_budget(
                    quick_stall_streak=self.quick_stall_streak,
                    ocean_ratio=coast.ocean_ratio,
                    walk_time=self.walk_time,
                    last_inland_nudge_walk=last_inland_nudge_walk,
                    ahead_corridor_ratio=corridor,
                    player_ocean_dist_px=plan.player_ocean_dist_px,
                )
                if stages > 0:
                    self._stop_walking()
                    last_inland_nudge_walk = self.walk_time
                    stage = self.try_inland_edge_nudge(ocean_side, max_stages=stages, min_ocean_ratio=min_ocean)
                    if stage:
                        self._reset_patrol_state()
                        self.stall_grace_until = ctx.clock() + (1.6 if stage == 1 else 1.8)
                        contour_bump_boost_until = ctx.clock() + 3.5
                        ctx.log("贴着海走被轻轻挡了一下，往内陆让一小步绕过去了，接着同方向走")
                        continue
                new_side = self._turn_with_smooth_fallback(ocean_side)
                if new_side is None:
                    break
                ocean_side = new_side
                continue

            ctx.wait(0.08)

        self._stop_walking()
        self.sprint.brake_live()
        ctx.log(f"海边巡逻钓鱼结束：{self.summary()}")
