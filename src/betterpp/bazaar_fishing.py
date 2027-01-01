# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# - agent/bazaar_fishing_vision.py：水道 / 桥分割、analyze_bazaar_bridge、detect_bazaar_canal_fish（模型那一支）、
#   bazaar_scene_motion、detect_bazaar_bobber、别人抛竿的浮漂判断、BazaarBridgeLocalizer（SIFT 俯视图定位）
# - agent/action/bazaar_bridge_fishing.py：BazaarBridgeFishingAction（H 形四个钓点绕桥巡逻）
# 没搬的（都在对应位置留了 TODO）：别人鱼线的判断（只留了浮漂）、OpenCV 非模型识鱼兜底、样本 / 统计 / 渔获 OCR /
# 足迹 / 来电挂断。
"""星空街市绕桥钓鱼：星空街市中间有一条蓝色人工水道，上面一座拱桥，水道南北两岸各两个钓点，连起来像 H。

按「南岸西角 → 南岸东角 → 过桥 → 北岸东角 → 北岸西角 → 过桥 → …」转圈：每个钓点走到岸边石沿前，
把镜头转正，找能抛到的鱼（一个钓点能抛到的范围是脚下往前大约半条水道的椭圆），瞄准抛竿拉线，
钓完 8 条或者找不到鱼了就去下一个点。

位置靠 SIFT 俯视图定位（BazaarBridgeLocalizer）：把画面变成俯视图，和事先采好的几张关键帧比对，
算出角色在桥坐标系里的 (x, y, 朝向)。桥坐标系：原点在桥中间，y 往北为正，单位大约是俯视图像素。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from betterpp import fish_models
from betterpp.cast_aim import AimTracker, aim_and_cast_reticle
from betterpp.fish_aim import (
    BAG_FULL_TEXTS,
    CENTER_TOAST_ROI,
    MOVE_KEYS,
    PLAYER_SCREEN_CENTER,
    RECAST_SEARCH_RADIUS_PX,
    VK_LSHIFT,
    VK_SPACE,
    CastReticle,
    FindText,
    FishCtx,
    FishIO,
    FishShadow,
    PatrolLimits,
    ReticleVision,
    Stopped,
    finish_cast_and_reel,
    is_sprinting,
    reacquire_nearby_fish,
)

ASSETS = Path(__file__).parent / "assets" / "fishing"
ATLAS_PATH = ASSETS / "bazaar_bridge_atlas.npz"

# 星空街市俯视时找红线的范围（水道大约在 y 95~460）
BAZAAR_RED_LINE_ROI = (80, 95, 1120, 460)
# 一个钓点最远能抛到的椭圆：中心是角色脚下 (640, 445)，横向半径 345、纵向 248（大约是近岸半条水道）
BAZAAR_CAST_ORIGIN = (640.0, 445.0)
BAZAAR_CAST_RX = 345.0
BAZAAR_CAST_RY = 248.0

_PURPLE = ((112, 68, 142), (123, 208, 255))  # 桥的蓝紫色瓷砖（H, S, V），再加 R ≥ 48


@dataclass
class BazaarOptions:
    max_catches: int = 0  # 钓到这么多条就停（0 = 不限）
    avoid_competition: bool = True  # 别人已经往那条鱼抛竿了就让给别人
    bite_timeout_s: int = 18
    reel_timeout_s: int = 45
    auto_eat: bool = True
    no_catch_stop_min: int = 0  # 连续这么多分钟没钓到就停（0 = 不限）
    max_minutes: int = 0  # 最多钓这么多分钟（0 = 不限）


# ====================================================================== 水道 / 桥


def measure_far_wall_bottom_y(bgr: np.ndarray, water_mask: np.ndarray | None = None) -> float | None:
    """水道对岸水下那堵亮蓝色墙的下沿 y（墙和墙缝不能当成鱼）。"""
    water = segment_bazaar_canal(bgr) if water_mask is None else water_mask
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    vv = hsv[:, :, 2]
    wall_ys: list[int] = []
    w = bgr.shape[1]
    for xx in range(180, w - 180, 30):
        col = (water[65:225, xx] > 0) & (hh[65:225, xx] >= 104) & (vv[65:225, xx] >= 162)
        ys = np.nonzero(col)[0]
        if ys.size >= 10:
            wall_ys.append(65 + int(ys[-1]))
    return float(np.median(wall_ys)) if len(wall_ys) >= 4 else None


def bazaar_cast_ellipse_ratio(
    cx: float,
    cy: float,
    *,
    origin: tuple[float, float] = BAZAAR_CAST_ORIGIN,
    rx: float = BAZAAR_CAST_RX,
    ry: float = BAZAAR_CAST_RY,
) -> float:
    """点在抛竿椭圆里的「归一化距离平方」：≤ 1 就是抛得到。"""
    dx = (cx - origin[0]) / rx
    dy = (cy - origin[1]) / ry
    return float(dx * dx + dy * dy)


@dataclass(frozen=True)
class BazaarBridgeState:
    bridge_visible: bool
    bridge_left_x: int | None
    bridge_right_x: int | None
    bridge_cx: float | None
    bridge_top_y: int | None
    bridge_bottom_y: int | None
    bridge_area: int
    bridge_bottom_only: bool  # 只在画面底下看到桥（刚下桥）
    bridge_heading_deg: float  # > 0 镜头往右转，< 0 往左转
    water_left_ratio: float
    water_right_ratio: float
    side_water_left: float
    side_water_right: float
    curb_water_y: float | None  # 正前方水的下沿（石沿）y
    on_bridge: bool
    top_edge_bridge_px: int = 0
    top_edge_bridge_cx: float | None = None
    pose_yaw_deg: float = 0.0  # 整体朝向误差（> 0 往右转）


def build_bazaar_hud_mask(h: int, w: int) -> np.ndarray:
    """挡住星空街市 1280x720 下不动的界面（左上任务栏整块都在抛竿范围外）。"""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:92, :] = 255
    hud[:270, :384] = 255
    hud[615:, :215] = 255
    hud[520:, 960:] = 255
    return hud


def segment_bazaar_canal(bgr: np.ndarray) -> np.ndarray:
    """水道的水（很纯的宝蓝色：H 92~110、S ≥ 190、R ≤ 22），把里面的鱼、准星留下的洞补上。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]
    rr = bgr[:, :, 2]
    raw = ((hh >= 92) & (hh <= 110) & (ss >= 190) & (rr <= 22) & (vv >= 48)).astype(np.uint8) * 255
    raw[:72, :] = 0
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    water = np.zeros_like(raw)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] >= 5500:
            water[labels == lbl] = 255
    water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    inv = cv2.bitwise_not(water)
    num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv)
    for lbl in range(1, num_h):
        x, y, bw, bh, area = (int(v) for v in st_h[lbl])
        if area <= 22000 and x > 0 and y > 0 and x + bw < w and y + bh < h:
            water[lbl_h == lbl] = 255
    return water


def _purple_mask(bgr: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    (h0, s0, v0), (h1, s1, _) = _PURPLE
    return (
        (hsv[:, :, 0] >= h0)
        & (hsv[:, :, 0] <= h1)
        & (hsv[:, :, 1] >= s0)
        & (hsv[:, :, 1] <= s1)
        & (hsv[:, :, 2] >= v0)
        & (bgr[:, :, 2] >= 48)
    )


def segment_bazaar_bridge(bgr: np.ndarray) -> np.ndarray:
    """拱桥的蓝紫色桥面 / 栏杆 / 台阶（和水道、广场石砖的颜色都分得开）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    raw = _purple_mask(bgr, hsv).astype(np.uint8) * 255
    raw[:85, :] = 0
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    bridge = np.zeros_like(raw)
    for lbl in range(1, num):
        _, y, _, _, area = (int(v) for v in stats[lbl])
        if area >= 6000:
            # 左下的牌桌、右下的地毯边（只在 y ≥ 470、比桥小很多）不算
            if y >= 470 and area < 15000:
                continue
            bridge[labels == lbl] = 255
    return bridge


def analyze_bazaar_bridge(
    bgr: np.ndarray, *, water_mask: np.ndarray | None = None, bridge_mask: np.ndarray | None = None
) -> BazaarBridgeState:
    """桥在画面里的位置、离石沿多远、是不是在桥上、朝向偏了多少。"""
    water = segment_bazaar_canal(bgr) if water_mask is None else water_mask
    bridge = segment_bazaar_bridge(bgr) if bridge_mask is None else bridge_mask
    h, w = bgr.shape[:2]
    mid_x = w // 2
    w_top = water[90:430, :]
    water_left = float(np.mean(w_top[:, :mid_x] > 0))
    water_right = float(np.mean(w_top[:, mid_x:] > 0))
    side_water_left = float(np.mean(water[220:640, :280] > 0))
    side_water_right = float(np.mean(water[220:640, w - 280 :] > 0))

    # 正前方（x 520~760）水的下沿 = 石沿
    center_w_ys: list[int] = []
    for xx in range(520, 761, 15):
        ys = np.nonzero(water[90:460, xx])[0]
        if ys.size >= 20:
            center_w_ys.append(90 + int(ys[-1]))
    curb_water_y = float(np.median(center_w_ys)) if len(center_w_ys) >= 4 else None

    # 顶上一条（没有界面挡）有没有桥栏杆：掉头时身后建筑把镜头推近，桥只在顶上露一点
    top_bgr = bgr[:115, 180:840]
    top_mask = _purple_mask(top_bgr, cv2.cvtColor(top_bgr, cv2.COLOR_BGR2HSV))
    top_edge_bridge_px = int(np.count_nonzero(top_mask))
    top_edge_bridge_cx: float | None = None
    if top_edge_bridge_px >= 1200:
        _, txs = np.nonzero(top_mask)
        top_edge_bridge_cx = 180.0 + float(np.mean(txs))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(bridge)
    upper_lbl = -1
    upper_area = 0
    bottom_area = 0
    for lbl in range(1, num):
        _, y, _, _, area = (int(v) for v in stats[lbl])
        if y < 440 and area >= 10000:
            if area > upper_area:
                upper_area = area
                upper_lbl = lbl
        elif y >= 450 and area >= 4000:
            bottom_area += area

    if upper_lbl < 0:
        bot_bgr = bgr[480:, 200 : w - 200]
        bot_px = int(np.count_nonzero(_purple_mask(bot_bgr, cv2.cvtColor(bot_bgr, cv2.COLOR_BGR2HSV))))
        bridge_bottom_only = (
            (bot_px >= 4500 or bottom_area >= 4500)
            and water_left < 0.04
            and water_right < 0.04
            and min(side_water_left, side_water_right) < 0.05
        )
        return BazaarBridgeState(
            bridge_visible=False,
            bridge_left_x=None,
            bridge_right_x=None,
            bridge_cx=None,
            bridge_top_y=None,
            bridge_bottom_y=None,
            bridge_area=0,
            bridge_bottom_only=bridge_bottom_only,
            bridge_heading_deg=0.0,
            water_left_ratio=water_left,
            water_right_ratio=water_right,
            side_water_left=side_water_left,
            side_water_right=side_water_right,
            curb_water_y=curb_water_y,
            on_bridge=False,
            top_edge_bridge_px=top_edge_bridge_px,
            top_edge_bridge_cx=top_edge_bridge_cx,
        )

    main = (labels == upper_lbl).astype(np.uint8) * 255
    x0, y0, bw, bh, area = (int(v) for v in stats[upper_lbl])
    x1, y1 = x0 + bw, y0 + bh
    # 桥面中段（y 130~420）每行的左右边，顶上的侧翼、右下角界面不会带偏中线
    row_lefts: list[int] = []
    row_rights: list[int] = []
    for yy in range(max(120, y0 + 10), min(y1 - 10, 430), 10):
        xs = np.nonzero(main[yy, :])[0]
        if xs.size >= 40:
            row_lefts.append(int(xs[0]))
            row_rights.append(int(xs[-1]))
    bridge_left_x = int(np.percentile(row_lefts, 15)) if row_lefts else x0
    bridge_right_x = int(np.percentile(row_rights, 85)) if row_rights else x1
    if row_lefts and row_rights:
        bridge_cx = float(np.median([0.5 * (lx + rx) for lx, rx in zip(row_lefts, row_rights, strict=True)]))
    else:
        bridge_cx = 0.5 * (x0 + x1)
    on_bridge = area >= 115000 and y1 >= 520 and side_water_left >= 0.20 and side_water_right >= 0.20

    # 朝向误差：在桥上看左右栏杆的斜率；桥入口没被画面边截断时看底下台阶那条横线；
    # 在角上的钓点（桥被画面左 / 右边截断）看对岸水下墙和近处石沿这两条直线
    heading_deg = 0.0
    pose_yaw_deg = 0.0
    unclipped_bridge = x0 > 25 and x1 < w - 25
    if on_bridge:
        ly: list[float] = []
        lx: list[float] = []
        ry: list[float] = []
        rx: list[float] = []
        for yy in range(160, min(y1 - 20, 580), 12):
            xs = np.nonzero(main[yy, :])[0]
            if xs.size >= 80:
                if 35 < int(xs[0]) < 900:
                    ly.append(float(yy))
                    lx.append(float(xs[0]))
                if 380 < int(xs[-1]) < w - 35:
                    ry.append(float(yy))
                    rx.append(float(xs[-1]))
        slopes: list[float] = []
        if len(ly) >= 6:
            slopes.append(float(np.polyfit(ly, lx, 1)[0]))
        if len(ry) >= 6:
            slopes.append(float(np.polyfit(ry, rx, 1)[0]))
        if slopes:
            heading_deg = float(np.degrees(np.arctan(-float(np.mean(slopes)))))
            pose_yaw_deg = heading_deg
    elif bw >= 220:
        col_xs: list[float] = []
        col_ys: list[float] = []
        x_start = max(20, int(x0 + 0.15 * bw))
        x_end = min(w - 20, int(x0 + 0.85 * bw))
        for xx in range(x_start, x_end, 12):
            ys = np.nonzero(main[y0 : min(h, y1 + 5), xx])[0]
            if ys.size >= 15:
                col_xs.append(float(xx))
                col_ys.append(float(y0 + int(ys[-1])))
        if len(col_xs) >= 6:
            heading_deg = float(np.degrees(np.arctan(float(np.polyfit(col_xs, col_ys, 1)[0]))))
        if unclipped_bridge:
            pose_yaw_deg = heading_deg
        else:
            hsv_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hh_f, vv_f = hsv_full[:, :, 0], hsv_full[:, :, 2]
            wxs: list[float] = []
            wys: list[float] = []
            for xx in range(120, w - 120, 20):
                col = (water[75:240, xx] > 0) & (hh_f[75:240, xx] >= 104) & (vv_f[75:240, xx] >= 162)
                ys = np.nonzero(col)[0]
                if ys.size >= 10:
                    wxs.append(float(xx))
                    wys.append(float(75 + int(ys[-1])))
            yaw_samples: list[float] = []
            if len(wxs) >= 6:
                yaw_samples.append(float(np.degrees(np.arctan(np.polyfit(wxs, wys, 1)[0]))))
            cxs: list[float] = []
            cys: list[float] = []
            cx_lo, cx_hi = (240, 740) if x0 > w // 3 else (540, 1040)
            for xx in range(cx_lo, cx_hi, 20):
                wys_c = np.nonzero(water[120:480, xx])[0]
                if wys_c.size >= 25:
                    cxs.append(float(xx))
                    cys.append(float(120 + int(wys_c[-1])))
            if len(cxs) >= 6:
                yaw_samples.append(float(np.degrees(np.arctan(np.polyfit(cxs, cys, 1)[0]))))
            pose_yaw_deg = float(np.mean(yaw_samples)) if yaw_samples else heading_deg
    return BazaarBridgeState(
        bridge_visible=True,
        bridge_left_x=bridge_left_x,
        bridge_right_x=bridge_right_x,
        bridge_cx=bridge_cx,
        bridge_top_y=y0,
        bridge_bottom_y=y1,
        bridge_area=area,
        bridge_bottom_only=False,
        bridge_heading_deg=heading_deg,
        water_left_ratio=water_left,
        water_right_ratio=water_right,
        side_water_left=side_water_left,
        side_water_right=side_water_right,
        curb_water_y=curb_water_y,
        on_bridge=on_bridge,
        top_edge_bridge_px=top_edge_bridge_px,
        top_edge_bridge_cx=top_edge_bridge_cx,
        pose_yaw_deg=pose_yaw_deg,
    )


def detect_bazaar_canal_fish(
    bgr: np.ndarray,
    *,
    water_mask: np.ndarray | None = None,
    bridge_mask: np.ndarray | None = None,
    active_side: str | None = None,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
) -> list[FishShadow]:
    """找水道里的鱼（含金边鱼），按离角色由近到远排。

    要排除的：离水边 6 像素以内、离桥 24 像素以内、桥拱下面的桥墩（对岸墙下沿再往下 32 像素以内、离桥 145 以内）、
    贴着对岸水下墙的那一条（从这边抛不到，过桥以后在对岸近处钓）、角色自己和头上的名字、画面下面 y ≥ 520。
    active_side 给了 left（桥在右边）/ right（桥在左边）时，桥另一边的鱼不要。
    """
    # TODO(MaaPetit detect_bazaar_canal_fish 的 OpenCV 兜底：按色相偏青 + 亮度下降找鱼)：没搬，只用模型
    h, w = bgr.shape[:2]
    water = segment_bazaar_canal(bgr) if water_mask is None else water_mask
    bridge = segment_bazaar_bridge(bgr) if bridge_mask is None else bridge_mask
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    vv = hsv[:, :, 2]
    # 水道底部的水（不含亮蓝色的竖直墙）太少 = 画面里没有水道
    floor_water = (water > 0) & (vv >= 105) & (vv <= 165) & (hh >= 97.5) & (hh <= 104.0)
    if int(np.count_nonzero(floor_water)) < 2000:
        return []
    hud = build_bazaar_hud_mask(h, w)
    dist_water_edge = cv2.distanceTransform(water, cv2.DIST_L2, 5)
    if int(np.count_nonzero(bridge)) > 0:
        dist_bridge = cv2.distanceTransform(cv2.bitwise_not(bridge), cv2.DIST_L2, 5)
    else:
        dist_bridge = np.full((h, w), 999.0, dtype=np.float32)
    far_wall_y = measure_far_wall_bottom_y(bgr, water_mask=water)
    pier_y_cut = round(far_wall_y + 32.0) if far_wall_y is not None else 152
    arch_pier_zone = np.zeros((h, w), dtype=bool)
    arch_pier_zone[: min(h, pier_y_cut), :] = dist_bridge[: min(h, pier_y_cut), :] <= 145.0
    search_u8 = ((dist_water_edge >= 6.0) & (dist_bridge >= 24.0) & (~arch_pier_zone) & (hud == 0)).astype(
        np.uint8
    ) * 255
    if far_wall_y is not None:
        search_u8[: max(92, round(far_wall_y - 2.0)), :] = 0
    px_i, py_i = round(player_xy[0]), round(player_xy[1])
    cv2.circle(search_u8, (px_i, py_i), 56, 0, -1)
    search_u8[max(0, py_i - 128) : max(0, py_i - 90), max(0, px_i - 72) : min(w, px_i + 72)] = 0
    search_u8[520:, :] = 0
    if active_side:
        state = analyze_bazaar_bridge(bgr, water_mask=water, bridge_mask=bridge)
        if state.bridge_visible:
            if active_side == "left" and state.bridge_left_x is not None:
                search_u8[:, max(0, state.bridge_left_x - 16) :] = 0
            elif active_side == "right" and state.bridge_right_x is not None:
                search_u8[:, : min(w, state.bridge_right_x + 16)] = 0
    detector = fish_models.get_fish_detector()
    if not detector.ready:
        return []
    hits = detector.detect(
        bgr,
        conf_fish=0.25,
        conf_gold=0.35,
        min_y=75,
        max_y=470,
        hud_mask=hud,
        water_mask=search_u8,
        max_water_dist_px=None,
        player_xy=player_xy,
    )
    return [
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
        for d in hits
    ]


def bazaar_scene_motion(prev: np.ndarray | None, curr: np.ndarray) -> float:
    """广场 / 桥面这些不动的地面前后两帧差多少（越小越像卡住了）。水道和角色自己不算。"""
    if prev is None or prev.shape != curr.shape:
        return 99.0
    p_roi = prev[140:590, 220:1060]
    c_roi = curr[140:590, 220:1060]
    hsv = cv2.cvtColor(c_roi, cv2.COLOR_BGR2HSV)
    non_water = ~((hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 110) & (hsv[:, :, 1] >= 190))
    non_water[190:360, 340:500] = False
    diff = cv2.absdiff(p_roi, c_roi).mean(axis=2)
    if int(np.count_nonzero(non_water)) >= 3000:
        return float(np.mean(diff[non_water]))
    return float(np.mean(diff))


def _red_bobber_mask(bgr: np.ndarray, valid: np.ndarray, dist_water: np.ndarray, min_dist: float) -> np.ndarray:
    """珊瑚红的浮漂帽（水道的水几乎没有红色；黄色名字 R≈G、金边鱼 G>R 都不会进来）。"""
    hsv_v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    red_px = (
        valid & (dist_water >= min_dist) & (r >= 150.0) & ((r - b) >= 45.0) & ((r - g) >= 15.0) & (hsv_v >= 150)
    ).astype(np.uint8) * 255
    red_px[:95, :] = 0
    red_px[490:, :] = 0
    return red_px


_RING16 = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)


def _find_bobber(
    red_px: np.ndarray, water: np.ndarray, *, min_px: int, min_water: float, min_cy: float = 0.0
) -> tuple[float, float, int] | None:
    h, w = red_px.shape[:2]
    grouped = cv2.dilate(red_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(grouped)
    rcos = np.cos(_RING16)
    rsin = np.sin(_RING16)
    best: tuple[float, float, int] | None = None
    for lbl in range(1, num):
        x, y, bw, bh, _ = (int(v) for v in stats[lbl])
        if max(bw, bh) > 48:
            continue
        raw_px = int(np.sum((red_px[y : y + bh, x : x + bw] > 0) & (labels[y : y + bh, x : x + bw] == lbl)))
        if not (min_px <= raw_px <= 500):
            continue
        cx = float(centroids[lbl][0])
        cy = float(centroids[lbl][1])
        if cy < min_cy:
            continue
        rxs = np.clip(np.round(cx + 28.0 * rcos).astype(int), 0, w - 1)
        rys = np.clip(np.round(cy + 28.0 * rsin).astype(int), 0, h - 1)
        if float(np.mean(water[rys, rxs] > 0)) < min_water:
            continue
        if best is None or raw_px > best[2]:
            best = (cx, cy, raw_px)
    return best


def detect_bazaar_bobber(bgr: np.ndarray, *, water_mask: np.ndarray | None = None) -> tuple[float, float] | None:
    """抛出去以后自己的浮漂在哪（周围 28 像素一圈至少 75% 是水）。"""
    h, w = bgr.shape[:2]
    water = segment_bazaar_canal(bgr) if water_mask is None else water_mask
    hud = build_bazaar_hud_mask(h, w)
    dist_edge = cv2.distanceTransform(water, cv2.DIST_L2, 5)
    red_px = _red_bobber_mask(bgr, hud == 0, dist_edge, 10.0)
    if int(np.count_nonzero(red_px)) < 15:
        return None
    best = _find_bobber(red_px, water, min_px=15, min_water=0.75)
    return (best[0], best[1]) if best is not None else None


@dataclass(frozen=True)
class BazaarOtherCastHit:
    """水道里别的玩家抛出去的竿（只认浮漂）。"""

    kind: str  # "bobber"
    cx: float
    cy: float
    strength: float


@dataclass(frozen=True)
class BazaarOtherCastCache:
    """瞄准时镜头锁住，水道 / 桥的遮罩算一次反复用。"""

    water: np.ndarray
    dist_water: np.ndarray
    base_valid_u8: np.ndarray
    min_reach_y: float


def build_bazaar_other_cast_cache(
    bgr: np.ndarray,
    *,
    water_mask: np.ndarray | None = None,
    bridge_mask: np.ndarray | None = None,
    active_side: str | None = None,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    aiming: bool = False,
) -> BazaarOtherCastCache | None:
    h, w = bgr.shape[:2]
    water = segment_bazaar_canal(bgr) if water_mask is None else water_mask
    if int(np.count_nonzero(water)) < 12000:
        return None
    bridge = segment_bazaar_bridge(bgr) if bridge_mask is None else bridge_mask
    hud = build_bazaar_hud_mask(h, w)
    dist_water = cv2.distanceTransform(water, cv2.DIST_L2, 5)
    if int(np.count_nonzero(bridge)) > 0:
        dist_bridge = cv2.distanceTransform(cv2.bitwise_not(bridge), cv2.DIST_L2, 5)
    else:
        dist_bridge = np.full((h, w), 999.0, dtype=np.float32)
    valid_u8 = ((dist_water >= 6.0) & (dist_bridge >= 16.0) & (hud == 0)).astype(np.uint8) * 255
    # 去掉自己（瞄准时连举起的鱼竿一起）和头上的名字
    px_i, py_i = round(player_xy[0]), round(player_xy[1])
    if aiming:
        cv2.ellipse(valid_u8, (px_i, py_i + 8), (82, 108), 0.0, 0.0, 360.0, 0, -1)
    else:
        cv2.circle(valid_u8, (px_i, py_i), 62, 0, -1)
    valid_u8[max(0, py_i - 135) : max(0, py_i - 80), max(0, px_i - 82) : min(w, px_i + 82)] = 0
    valid_u8[520:, :] = 0
    if active_side:
        state = analyze_bazaar_bridge(bgr, water_mask=water, bridge_mask=bridge)
        if state.bridge_visible:
            if active_side == "left" and state.bridge_left_x is not None:
                valid_u8[:, max(0, state.bridge_left_x - 16) :] = 0
            elif active_side == "right" and state.bridge_right_x is not None:
                valid_u8[:, : min(w, state.bridge_right_x + 16)] = 0
    far_wall_y = measure_far_wall_bottom_y(bgr, water_mask=water)
    min_reach_y = max(135.0, far_wall_y + 8.0) if far_wall_y is not None else 140.0
    return BazaarOtherCastCache(water=water, dist_water=dist_water, base_valid_u8=valid_u8, min_reach_y=min_reach_y)


def detect_bazaar_other_player_cast(
    bgr: np.ndarray,
    *,
    active_side: str | None = None,
    water_mask: np.ndarray | None = None,
    bridge_mask: np.ndarray | None = None,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    aiming: bool = False,
    cache: BazaarOtherCastCache | None = None,
) -> BazaarOtherCastHit | None:
    """这一侧水道里有没有别人的浮漂（珊瑚红，在对岸墙下沿以下）。"""
    # TODO(MaaPetit detect_bazaar_other_player_cast 第 2 步：别人白色鱼线的判断)：没搬，只认浮漂
    c = cache or build_bazaar_other_cast_cache(
        bgr,
        water_mask=water_mask,
        bridge_mask=bridge_mask,
        active_side=active_side,
        player_xy=player_xy,
        aiming=aiming,
    )
    if c is None:
        return None
    red_px = _red_bobber_mask(bgr, c.base_valid_u8 > 0, c.dist_water, 8.0)
    if int(np.count_nonzero(red_px)) < 12:
        return None
    best = _find_bobber(red_px, c.water, min_px=12, min_water=0.70, min_cy=c.min_reach_y)
    if best is None:
        return None
    return BazaarOtherCastHit(kind="bobber", cx=best[0], cy=best[1], strength=float(best[2]))


# ====================================================================== SIFT 俯视图定位


@dataclass(frozen=True)
class BazaarPose:
    """角色在桥坐标系里的位置和朝向。

    原点在桥中间；+x 东（面朝北时的右手边），+y 北（野咖啡那边）；
    yaw_deg 在 [-180, 180]：0 面朝北，+90 东，±180 南，-90 西。
    """

    x: float
    y: float
    yaw_deg: float
    inliers: int
    keyframe: str
    scale: float = 1.0


def wrap_angle_deg(angle_deg: float) -> float:
    """角度换到 [-180, 180)。"""
    return ((angle_deg + 180.0) % 360.0) - 180.0


def world_delta_to_camera(dx_w: float, dy_w: float, yaw_deg: float) -> tuple[float, float]:
    """桥坐标系里的位移 (dx, dy) 换成镜头方向的 (往右走多少, 往前走多少)。"""
    rad = math.radians(yaw_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return (dx_w * c - dy_w * s, dx_w * s + dy_w * c)


class BazaarBridgeLocalizer:
    """俯视图 + CLAHE + SIFT 和关键帧比对，算 (x, y, 朝向)。关键帧在 bazaar_bridge_atlas.npz 里。"""

    def __init__(self, atlas_path: Path = ATLAS_PATH) -> None:
        self._atlas_path = atlas_path
        self._h_ipm: np.ndarray | None = None
        self._p_be: tuple[float, float] = (402.7, 323.5)
        self._keyframes: list[tuple[str, tuple[float, float, float], np.ndarray, np.ndarray]] = []
        self._sift = cv2.SIFT_create(nfeatures=750, contrastThreshold=0.025, edgeThreshold=12)
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._bf = cv2.BFMatcher(cv2.NORM_L2)
        self._load_atlas()

    def _load_atlas(self) -> None:
        if not self._atlas_path.is_file():
            return
        with np.load(str(self._atlas_path), allow_pickle=False) as data:
            self._h_ipm = np.asarray(data["h_ipm"], dtype=np.float32)
            p_be = np.asarray(data["p_be"], dtype=np.float32).reshape(-1)
            self._p_be = (float(p_be[0]), float(p_be[1]))
            names = [str(n) for n in data["names"]]
            poses = np.asarray(data["poses"], dtype=np.float32)
            for idx, name in enumerate(names):
                pts = np.asarray(data[f"pts_{name}"], dtype=np.float32)
                desc = np.asarray(data[f"desc_{name}"], dtype=np.uint8).astype(np.float32)
                pose = (float(poses[idx, 0]), float(poses[idx, 1]), float(poses[idx, 2]))
                if len(pts) >= 10:
                    self._keyframes.append((name, pose, pts, desc))

    @property
    def ready(self) -> bool:
        return self._h_ipm is not None and bool(self._keyframes)

    @property
    def keyframe_count(self) -> int:
        return len(self._keyframes)

    def _extract_bev_features(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        assert self._h_ipm is not None
        im = bgr if (bgr.shape[1] == 1280 and bgr.shape[0] == 720) else cv2.resize(bgr, (1280, 720))
        mask = np.full((720, 1280), 255, dtype=np.uint8)
        mask[:92, :180] = 0
        mask[:230, :205] = 0
        mask[:92, 830:] = 0
        mask[610:, :220] = 0
        mask[515:, 955:] = 0
        cv2.circle(mask, (640, 410), 84, 0, -1)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        water = (hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 110) & (hsv[:, :, 1] >= 190) & (im[:, :, 2] <= 25)
        mask[water] = 0  # 水面会动，不要
        bev = cv2.warpPerspective(im, self._h_ipm, (800, 600), flags=cv2.INTER_LINEAR)
        m_bev = cv2.warpPerspective(mask, self._h_ipm, (800, 600), flags=cv2.INTER_NEAREST)
        m_bev = cv2.erode(m_bev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        gray = self._clahe.apply(cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY))
        kps, desc = self._sift.detectAndCompute(gray, m_bev)
        if not kps or desc is None:
            return (np.zeros((0, 2), dtype=np.float32), None)
        return (np.float32([k.pt for k in kps]), np.asarray(desc, dtype=np.float32))

    def _match_keyframe(
        self,
        qpts: np.ndarray,
        qdesc: np.ndarray,
        kf: tuple[str, tuple[float, float, float], np.ndarray, np.ndarray],
        *,
        min_inliers: int,
    ) -> BazaarPose | None:
        name, (xk, yk, yawk), rpts, rdesc = kf
        matches = self._bf.knnMatch(qdesc, rdesc, k=2)
        good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
        if len(good) < max(8, min_inliers):
            return None
        p1 = qpts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        p2 = rpts[[m.trainIdx for m in good]].reshape(-1, 1, 2)
        mat, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=5.5, maxIters=500)
        if mat is None or inl is None:
            return None
        n_in = int(np.sum(inl))
        sc = float(math.hypot(mat[0, 0], mat[0, 1]))
        # 东南角的遮阳棚会把镜头推近（1.5~2 倍），比例掉到 0.5~0.68：这时要求更多内点，免得认错
        req_inliers = max(min_inliers, 14) if sc < 0.72 else min_inliers
        if n_in < req_inliers or not (0.45 <= sc <= 1.45):
            return None
        qx0, qy0 = self._p_be
        rx0 = float(mat[0, 0] * qx0 + mat[0, 1] * qy0 + mat[0, 2])
        ry0 = float(mat[1, 0] * qx0 + mat[1, 1] * qy0 + mat[1, 2])
        rx1 = float(mat[0, 0] * qx0 + mat[0, 1] * (qy0 - 50.0) + mat[0, 2])
        ry1 = float(mat[1, 0] * qx0 + mat[1, 1] * (qy0 - 50.0) + mat[1, 2])
        du = rx0 - qx0
        dfwd = -(ry0 - qy0)
        rel_yaw = float(math.degrees(math.atan2(rx1 - rx0, -(ry1 - ry0))))
        rad = math.radians(yawk)
        wx = xk + du * math.cos(rad) + dfwd * math.sin(rad)
        wy = yk - du * math.sin(rad) + dfwd * math.cos(rad)
        if abs(wx) > 950.0 or abs(wy) > 950.0:
            return None
        return BazaarPose(x=wx, y=wy, yaw_deg=wrap_angle_deg(yawk + rel_yaw), inliers=n_in, keyframe=name, scale=sc)

    def estimate_pose(
        self, bgr: np.ndarray, *, hint_xy: tuple[float, float] | None = None, min_inliers: int = 10
    ) -> BazaarPose | None:
        """算角色现在的 (x, y, 朝向)；hint_xy 给了先比离它近的关键帧，够准就提前结束。"""
        if not self.ready:
            return None
        qpts, qdesc = self._extract_bev_features(bgr)
        if qdesc is None or len(qpts) < min_inliers:
            return None
        ordered = self._keyframes
        if hint_xy is not None:
            hx, hy = hint_xy
            ordered = sorted(self._keyframes, key=lambda k: (k[1][0] - hx) ** 2 + (k[1][1] - hy) ** 2)
        best: BazaarPose | None = None
        for idx, kf in enumerate(ordered):
            cand = self._match_keyframe(qpts, qdesc, kf, min_inliers=min_inliers)
            if cand is not None and (best is None or cand.inliers > best.inliers):
                best = cand
            if hint_xy is not None and idx >= 3 and best is not None and best.inliers >= 22:
                break
        return best


# ====================================================================== 主流程

MAX_CATCHES_PER_SPOT = 8


@dataclass(frozen=True)
class BazaarSpot:
    label: str
    side: str  # 桥在右边 = left（只钓桥左边的水）；桥在左边 = right
    x: float
    y: float
    approach_x: float | None = None


@dataclass(frozen=True)
class BankPlan:
    bank: str
    yaw: float  # 面朝水道时的朝向
    approach_y: float  # 沿岸横着走的那条通道（离开石沿、躲开栏杆 / 花坛 / 遮阳棚）
    entrance: tuple[float, float]  # 桥头
    cross_exit: tuple[float, float]  # 对岸桥头
    opposite_yaw: float
    spots: tuple[BazaarSpot, ...] = field(default_factory=tuple)


# H 形四个钓点（桥坐标系，见 BazaarPose）
BANK_PLANS: tuple[BankPlan, ...] = (
    BankPlan(
        bank="南岸",
        yaw=0.0,
        approach_y=-295.0,
        entrance=(0.0, -300.0),
        cross_exit=(0.0, 290.0),
        opposite_yaw=180.0,
        spots=(
            BazaarSpot("南岸西角", "left", -255.0, -210.0),
            BazaarSpot("南岸东角", "right", 225.0, -195.0, approach_x=175.0),
        ),
    ),
    BankPlan(
        bank="北岸",
        yaw=180.0,
        approach_y=295.0,
        entrance=(0.0, 300.0),
        cross_exit=(0.0, -290.0),
        opposite_yaw=0.0,
        spots=(
            BazaarSpot("北岸东角", "left", 275.0, 235.0),
            BazaarSpot("北岸西角", "right", -275.0, 225.0),
        ),
    ),
)


def spot_route(start_bank: int, start_spot: int, count: int) -> list[str]:
    """从 (岸, 点) 开始按 H 形路线走 count 个钓点的名字（测试 / 日志用）。"""
    out: list[str] = []
    bank, spot = start_bank, start_spot
    while len(out) < count:
        plan = BANK_PLANS[bank % 2]
        for i in range(spot, len(plan.spots)):
            out.append(plan.spots[i].label)
            if len(out) >= count:
                break
        bank += 1
        spot = 0
    return out


def initial_spot(pose: BazaarPose) -> tuple[int, int]:
    """按开局位置选从哪个岸、哪个点开始：南岸（y < 0）从西角开始，人在东边（x > 80）就从东角开始；北岸反过来。"""
    bank_idx = 0 if pose.y < 0.0 else 1
    start = 1 if (bank_idx == 0 and pose.x > 80.0) or (bank_idx == 1 and pose.x < -80.0) else 0
    return bank_idx, start


def same_other_cast(a: BazaarOtherCastHit, b: BazaarOtherCastHit, *, max_dist_px: float = 120.0) -> bool:
    """前后两帧看到的是同一个（同类、中心偏移 ≤ 120 像素）。"""
    return a.kind == b.kind and math.hypot(b.cx - a.cx, b.cy - a.cy) <= max_dist_px


def bazaar_depth_reachable(fish: FishShadow) -> bool:
    """纵向够得着（只看 y，横向够不着可以挪一下）。"""
    return bazaar_cast_ellipse_ratio(640.0, fish.cy) <= 1.12


def bazaar_candidate_order(fish: FishShadow) -> tuple[int, int, float]:
    """候选鱼的先后：金边优先，再是在抛竿椭圆里的，再按离椭圆中心的远近。"""
    ratio = bazaar_cast_ellipse_ratio(fish.cx, fish.cy)
    return (0 if fish.is_gold else 1, 0 if ratio <= 1.05 else 1, ratio)


class BazaarBridgeFishing:
    """星空街市绕桥钓鱼。run() 一直跑到停下（用户停止 / 钓够了 / 背包满 / 定位丢了），结束时松开所有键。"""

    def __init__(
        self,
        options: BazaarOptions,
        io: FishIO,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        find_text: FindText | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        localizer: BazaarBridgeLocalizer | None = None,
    ) -> None:
        self.options = options
        self.io = io
        self.ctx = FishCtx(io, should_stop, log, find_text, sleep, clock)
        self.reticle = ReticleVision()
        self.tracker = AimTracker()
        self._localizer = localizer
        self.stop_reason = ""
        self.casts = 0
        self.catches = 0
        self.gold_catches = 0
        self.eats = 0
        self.crossings = 0
        self.avoided_spots = 0
        self.max_catches = max(0, min(500, int(options.max_catches)))
        self.limits = PatrolLimits(options.no_catch_stop_min, options.max_minutes)
        self.bite_timeout = max(8.0, min(40.0, float(options.bite_timeout_s)))
        self.reel_timeout = max(15.0, min(60.0, float(options.reel_timeout_s)))

    def _limit_reached(self) -> bool:
        """钓够了 / 到时间了：写好停止原因（只写一次），返回 True。"""
        if self.max_catches > 0 and self.catches >= self.max_catches:
            reason = f"已经钓到 {self.catches} 条，到了设定的条数，停下"
        else:
            reason = self.limits.reached(self.ctx.clock())
        if reason and self.stop_reason != reason:
            self._stop(reason)
        return bool(reason)

    @property
    def localizer(self) -> BazaarBridgeLocalizer:
        if self._localizer is None:
            self._localizer = BazaarBridgeLocalizer()
        return self._localizer

    # ------------------------------------------------------------ 对外

    def summary(self) -> str:
        gold = f"（金边 {self.gold_catches}）" if self.gold_catches else ""
        extra = ""
        if self.crossings:
            extra += f"，过桥 {self.crossings} 次"
        if self.avoided_spots:
            extra += f"，给别人让了 {self.avoided_spots} 次钓点"
        if self.eats:
            extra += f"，吃了 {self.eats} 次东西"
        return f"钓到 {self.catches} 条{gold}，抛了 {self.casts} 竿{extra}"

    def run(self) -> None:
        try:
            self._run()
        except Stopped:
            self.stop_reason = ""
        finally:
            try:
                self.ctx.release_keys()
                self.io.left_up()
            finally:
                self.io.release_all()

    # ------------------------------------------------------------ 小工具

    def _stop(self, reason: str) -> None:
        self.stop_reason = reason
        self.ctx.log(reason)

    def _pitch(self, steps: int = 7, dy_step: int = 200) -> None:
        self.ctx.pitch_to_top_down(steps=steps, dy_step=dy_step, settle_s=0.10)

    def _set_sprint(self, frame: np.ndarray, now_t: float, last_tap: float, *, want: bool) -> float:
        """右下角光晕和想要的不一样就按一下左 Shift（两次至少隔 1.1 秒）。"""
        if (now_t - last_tap) < 1.1:
            return last_tap
        if is_sprinting(frame) == want:
            return last_tap
        self.ctx.tap_key(VK_LSHIFT, 0.04)
        return now_t

    def _estimate_pose(
        self, hint_xy: tuple[float, float] | None, frame: np.ndarray | None = None
    ) -> tuple[BazaarPose | None, np.ndarray]:
        img = self.ctx.capture() if frame is None else frame
        return self.localizer.estimate_pose(img, hint_xy=hint_xy), img

    # ------------------------------------------------------------ 定位 / 走路

    def acquire_initial_pose(self) -> BazaarPose | None:
        """定位；认不出来就原地转（20 x 190，大约一圈）再找。"""
        pose, _ = self._estimate_pose(None)
        if pose is not None:
            return pose
        for _ in range(20):
            self.ctx.camera(190, 0)
            self.ctx.wait(0.09)
            pose, _ = self._estimate_pose(None)
            if pose is not None:
                self._pitch(steps=3, dy_step=180)
                pose2, _ = self._estimate_pose((pose.x, pose.y))
                return pose2 or pose
        return None

    def rotate_to_world_yaw(
        self, target_yaw_deg: float, hint_xy: tuple[float, float] | None, *, tol_deg: float = 5.0, max_steps: int = 34
    ) -> BazaarPose | None:
        """原地转镜头到 target_yaw_deg（不按 WASD）。每一步都重新定位看实际朝向，180° 不会转到一半停。"""
        ctx = self.ctx
        ctx.release_keys()
        last_xy = hint_xy
        turn_sign = 1
        blind_ticks = 0
        squish_recovered = False
        last_pose: BazaarPose | None = None
        for _ in range(max_steps):
            pose, frame = self._estimate_pose(last_xy)
            if pose is not None:
                last_pose = pose
                last_xy = (pose.x, pose.y)
                blind_ticks = 0
                err_deg = wrap_angle_deg(target_yaw_deg - pose.yaw_deg)
                if abs(err_deg) <= tol_deg:
                    self._pitch(steps=2, dy_step=160)
                    final_pose, _ = self._estimate_pose(last_xy)
                    return final_pose or pose
                if abs(err_deg) >= 165.0:
                    turn_sign = 1  # 差不多 180° 时固定往右转
                    dx = 240
                else:
                    turn_sign = 1 if err_deg >= 0.0 else -1
                    dx = int(max(-240, min(240, round(err_deg * 8.2))))
                    if abs(dx) < 18:
                        dx = 18 * turn_sign
                ctx.camera(dx, 0)
                ctx.wait(0.065 if abs(err_deg) > 25.0 else 0.10)
            else:
                blind_ticks += 1
                # 身后的建筑把镜头推到了角色头上（只在顶上露一点桥栏杆）：往前走一小步让镜头退回来
                if not squish_recovered and blind_ticks >= 3:
                    st = analyze_bazaar_bridge(frame)
                    if (
                        not st.bridge_visible
                        and st.water_left_ratio < 0.03
                        and st.water_right_ratio < 0.03
                        and st.top_edge_bridge_px >= 2500
                    ):
                        squish_recovered = True
                        ctx.hold_keys(("forward",), 0.50)
                        self._pitch(steps=3, dy_step=180)
                        continue
                ctx.camera(turn_sign * 175, 0)
                ctx.wait(0.065)
        self._pitch(steps=2, dy_step=160)
        final_pose, _ = self._estimate_pose(last_xy)
        return final_pose or last_pose

    def move_to_world_xy(
        self,
        target_x: float,
        target_y: float,
        target_yaw_deg: float,
        hint_xy: tuple[float, float] | None,
        *,
        tol_xy: float = 42.0,
        tol_x: float | None = None,
        tol_y: float | None = None,
        allow_sprint: bool = True,
        stop_on_bridge_exit: bool = False,
        max_seconds: float = 8.0,
    ) -> BazaarPose | None:
        """走到桥坐标 (target_x, target_y)，一路保持朝向 target_yaw_deg。

        每帧定位，把还要走的位移换成镜头方向的「往右 / 往前」按 WASD；远（> 165）跑、近（≤ 145）走，到了不冲过头。
        0.85 秒没前进 18 像素就后退一小步躲一下（被 NPC / 栏杆挡住），躲两次还不行就放弃。
        """
        ctx = self.ctx
        ctx.release_keys()
        last_xy = hint_xy
        start = ctx.clock()
        last_yaw_at = start
        last_sprint_tap = 0.0
        lost_ticks = 0
        held_x: str | None = None
        held_y: str | None = None
        last_prog_xy: tuple[float, float] | None = None
        last_prog_at = start
        dodges = 0
        last_pose: BazaarPose | None = None

        def release_move_keys() -> None:
            nonlocal held_x, held_y
            if held_x is not None:
                ctx.key_up(MOVE_KEYS[held_x])
                held_x = None
            if held_y is not None:
                ctx.key_up(MOVE_KEYS[held_y])
                held_y = None

        try:
            while (ctx.clock() - start) < max_seconds:
                pose, frame = self._estimate_pose(last_xy)
                now_m = ctx.clock()
                if pose is None:
                    lost_ticks += 1
                    # 过桥往下走时已经过了桥中间，桥和水刚从画面上方消失：当成到了对岸桥头
                    if (
                        stop_on_bridge_exit
                        and last_pose is not None
                        and ((target_y > 0.0 and last_pose.y > 40.0) or (target_y < 0.0 and last_pose.y < -40.0))
                    ):
                        st_ex = analyze_bazaar_bridge(frame)
                        if (
                            not st_ex.bridge_visible
                            and st_ex.water_left_ratio < 0.04
                            and st_ex.water_right_ratio < 0.04
                        ):
                            release_move_keys()
                            if is_sprinting(frame):
                                self._set_sprint(frame, now_m, 0.0, want=False)
                            return BazaarPose(
                                x=last_pose.x,
                                y=target_y,
                                yaw_deg=last_pose.yaw_deg,
                                inliers=last_pose.inliers,
                                keyframe="bridge_exit_handoff",
                            )
                    if lost_ticks == 2:
                        release_move_keys()
                    if lost_ticks >= 7:
                        break
                    ctx.wait(0.06)
                    continue
                lost_ticks = 0
                last_pose = pose
                last_xy = (pose.x, pose.y)
                dx_w = target_x - pose.x
                dy_w = target_y - pose.y
                dist = math.hypot(dx_w, dy_w)
                if tol_x is not None and tol_y is not None:
                    arrived = abs(dx_w) <= tol_x and abs(dy_w) <= tol_y
                else:
                    arrived = dist <= tol_xy
                if arrived:
                    release_move_keys()
                    if is_sprinting(frame):
                        self._set_sprint(frame, now_m, 0.0, want=False)
                    return pose
                if last_prog_xy is None or math.hypot(pose.x - last_prog_xy[0], pose.y - last_prog_xy[1]) >= 18.0:
                    last_prog_xy = (pose.x, pose.y)
                    last_prog_at = now_m
                elif (now_m - last_prog_at) >= 0.85 and (held_x is not None or held_y is not None):
                    release_move_keys()
                    dodges += 1
                    if dodges > 2:
                        break
                    ctx.hold_keys(("backward",), 0.32)
                    last_prog_xy = None
                    last_prog_at = ctx.clock()
                    continue
                yaw_err = wrap_angle_deg(target_yaw_deg - pose.yaw_deg)
                if abs(yaw_err) > 6.0 and (now_m - last_yaw_at) >= 0.22:
                    yaw_dx = int(max(-140, min(140, round(yaw_err * 6.5))))
                    if abs(yaw_dx) >= 16:
                        ctx.camera(yaw_dx, 0)
                        last_yaw_at = now_m
                move_right, move_fwd = world_delta_to_camera(dx_w, dy_w, pose.yaw_deg)
                deadband = 24.0 if dist > 90.0 else 16.0
                want_x = "right" if move_right > deadband else ("left" if move_right < -deadband else None)
                want_y = "forward" if move_fwd > deadband else ("backward" if move_fwd < -deadband else None)
                if want_x != held_x:
                    if held_x is not None:
                        ctx.key_up(MOVE_KEYS[held_x])
                    held_x = want_x
                    if held_x is not None:
                        ctx.key_down(MOVE_KEYS[held_x])
                if want_y != held_y:
                    if held_y is not None:
                        ctx.key_up(MOVE_KEYS[held_y])
                    held_y = want_y
                    if held_y is not None:
                        ctx.key_down(MOVE_KEYS[held_y])
                if allow_sprint and (now_m - start) >= 0.12 and (held_x is not None or held_y is not None):
                    if dist > 165.0:
                        last_sprint_tap = self._set_sprint(frame, now_m, last_sprint_tap, want=True)
                    elif dist <= 145.0:
                        last_sprint_tap = self._set_sprint(frame, now_m, last_sprint_tap, want=False)
                ctx.wait(0.04 if dist <= 150.0 else 0.06)
        finally:
            release_move_keys()
        ctx.wait(0.06)
        end_pose, _ = self._estimate_pose(last_xy)
        return end_pose or last_pose

    def approach_curb(self, *, target_curb_y: float = 372.0, max_seconds: float = 1.25) -> None:
        """往前轻轻贴到白色石沿上（正对水道）。"""
        ctx = self.ctx
        ctx.release_keys()
        start = ctx.clock()
        prev_frame = ctx.capture()
        st = analyze_bazaar_bridge(prev_frame)
        if st.curb_water_y is not None and st.curb_water_y >= target_curb_y:
            ctx.hold_keys(("forward",), 0.14)
            ctx.wait(0.08)
            return
        stall_ticks = 0
        ctx.key_down(MOVE_KEYS["forward"])
        try:
            while (ctx.clock() - start) < max_seconds:
                ctx.wait(0.07)
                frame = ctx.capture()
                st = analyze_bazaar_bridge(frame)
                if st.curb_water_y is not None and st.curb_water_y >= target_curb_y:
                    break
                if (ctx.clock() - start) >= 0.28:
                    if bazaar_scene_motion(prev_frame, frame) < 1.15:
                        stall_ticks += 1
                        if stall_ticks >= 3:
                            break
                    else:
                        stall_ticks = 0
                prev_frame = frame
        finally:
            ctx.key_up(MOVE_KEYS["forward"])
        ctx.wait(0.08)

    def micro_slide_for_fish(self, side: str, fish: FishShadow) -> None:
        """鱼在很偏的侧面（离画面中线 > 165）：沿石沿横着挪一小步，但别挪出桥这一侧。"""
        offset_x = fish.cx - 640.0
        if abs(offset_x) <= 165.0:
            return
        st = analyze_bazaar_bridge(self.ctx.capture())
        if not st.bridge_visible:
            return
        if offset_x < -165.0:
            if side == "left" and st.bridge_left_x is not None and st.bridge_left_x >= 1030:
                return
            if side == "right" and st.bridge_right_x is not None and st.bridge_right_x >= 445:
                return
            key = "left"
        else:
            if side == "right" and st.bridge_right_x is not None and st.bridge_right_x <= 370:
                return
            if side == "left" and st.bridge_left_x is not None and st.bridge_left_x <= 820:
                return
            key = "right"
        self.ctx.hold_keys((key,), min(0.45, max(0.18, abs(offset_x) / 860.0)))
        self.ctx.hold_keys(("forward",), 0.16)
        self.ctx.wait(0.10)

    def navigate_to_spot(self, pose: BazaarPose, spot: BazaarSpot, plan: BankPlan) -> BazaarPose | None:
        """走到钓点：先转正，横向要走很远就先退到通道上横走（躲开栏杆、花坛、东南角遮阳棚），再走到石沿前。"""
        if abs(wrap_angle_deg(plan.yaw - pose.yaw_deg)) > 12.0:
            pose2 = self.rotate_to_world_yaw(plan.yaw, (pose.x, pose.y))
            if pose2 is None:
                return None
            pose = pose2
        lane_x = spot.x if spot.approach_x is None else spot.approach_x
        if abs(spot.x - pose.x) > 120.0:
            if abs(pose.y) < abs(plan.approach_y) - 35.0:
                retreat_x = min(pose.x, 175.0) if (plan.yaw == 0.0 and pose.x > 175.0) else pose.x
                pose2 = self.move_to_world_xy(
                    retreat_x,
                    plan.approach_y,
                    plan.yaw,
                    (pose.x, pose.y),
                    tol_x=45.0 if retreat_x < pose.x else 90.0,
                    tol_y=36.0,
                    allow_sprint=False,
                    max_seconds=3.5,
                )
                if pose2 is None:
                    return None
                pose = pose2
            pose2 = self.move_to_world_xy(
                lane_x, plan.approach_y, plan.yaw, (pose.x, pose.y), tol_x=45.0, tol_y=45.0, max_seconds=7.5
            )
            if pose2 is None:
                return None
            pose = pose2
        if math.hypot(spot.x - pose.x, spot.y - pose.y) > 48.0:
            pose2 = self.move_to_world_xy(
                spot.x,
                spot.y,
                plan.yaw,
                (pose.x, pose.y),
                tol_x=45.0,
                tol_y=40.0,
                allow_sprint=False,
                max_seconds=4.5,
            )
            if pose2 is None:
                return None
            pose = pose2
        self.approach_curb()
        pose2 = self.rotate_to_world_yaw(plan.yaw, (pose.x, pose.y), tol_deg=4.5, max_steps=10)
        return pose2 or pose

    def cross_bridge_to_opposite_bank(self, pose: BazaarPose, plan: BankPlan) -> BazaarPose | None:
        """退到通道 → 对准桥头 → 直走过桥到对岸桥头 → 原地转 180°。"""
        if abs(pose.y) < abs(plan.approach_y) - 35.0:
            retreat_x = min(pose.x, 175.0) if (plan.yaw == 0.0 and pose.x > 175.0) else pose.x
            pose2 = self.move_to_world_xy(
                retreat_x,
                plan.approach_y,
                plan.yaw,
                (pose.x, pose.y),
                tol_x=45.0 if retreat_x < pose.x else 90.0,
                tol_y=36.0,
                allow_sprint=False,
                max_seconds=3.5,
            )
            if pose2 is None:
                return None
            pose = pose2
        pose2 = self.move_to_world_xy(
            plan.entrance[0], plan.entrance[1], plan.yaw, (pose.x, pose.y), tol_x=42.0, tol_y=45.0, max_seconds=6.5
        )
        if pose2 is None:
            return None
        pose = pose2
        pose2 = self.rotate_to_world_yaw(plan.yaw, (pose.x, pose.y), tol_deg=4.5, max_steps=10)
        if pose2 is None:
            return None
        pose = pose2
        pose2 = self.move_to_world_xy(
            plan.cross_exit[0],
            plan.cross_exit[1],
            plan.yaw,
            (pose.x, pose.y),
            tol_x=75.0,
            tol_y=48.0,
            stop_on_bridge_exit=True,
            max_seconds=6.5,
        )
        if pose2 is None:
            return None
        pose = pose2
        return self.rotate_to_world_yaw(plan.opposite_yaw, (pose.x, pose.y), tol_deg=5.0, max_steps=34)

    # ------------------------------------------------------------ 钓鱼

    def confirm_other_player_cast(self, frame: np.ndarray, *, side: str) -> BazaarOtherCastHit | None:
        """隔 0.11 秒两帧都看到别人的浮漂（同一个）才算别人在钓。自己在抛竿时不看。"""
        ctx = self.ctx
        if not ctx.fish.is_tool_visible(frame):
            return None
        hit1 = detect_bazaar_other_player_cast(frame, active_side=side)
        if hit1 is None:
            return None
        ctx.wait(0.11)
        frame2 = ctx.capture()
        if not ctx.fish.is_tool_visible(frame2):
            return None
        hit2 = detect_bazaar_other_player_cast(frame2, active_side=side)
        if hit2 is not None and same_other_cast(hit1, hit2):
            return hit2
        return None

    def _competition_guard(self, side: str) -> Callable[[np.ndarray, CastReticle | None], str | None]:
        """瞄准时每帧看有没有别人的浮漂（镜头锁住，遮罩只算一次），两帧确认就中止。"""
        holder: dict[str, BazaarOtherCastCache | None] = {}

        def guard(aim_frame: np.ndarray, ret: CastReticle | None) -> str | None:
            del ret
            if "cache" not in holder:
                holder["cache"] = build_bazaar_other_cast_cache(aim_frame, active_side=side, aiming=True)
            cache = holder["cache"]
            if cache is None:
                return None
            hit1 = detect_bazaar_other_player_cast(aim_frame, active_side=side, aiming=True, cache=cache)
            if hit1 is None:
                return None
            self.ctx.wait(0.09)
            hit2 = detect_bazaar_other_player_cast(self.ctx.capture(), active_side=side, aiming=True, cache=cache)
            if hit2 is not None and same_other_cast(hit1, hit2):
                return "other_player_cast"
            return None

        return guard

    def _escape_check(self, side: str) -> Callable[[np.ndarray, float], bool]:
        """抛出去 2.8 秒以后，每 0.25 秒看浮漂附近的鱼（面积 ≥ 140）：

        - 从来没靠近过（最近一直 > 110，现在 > 130）连续 5 次；
        - 靠近过（≤ 115）又平稳地游远（> 135、比最近时远 32 以上）连续 4 次；
        - 8.5 秒以后附近 135 以内一直没鱼连续 4 次；
        任意一条成立 = 鱼游走了，提前收竿。
        """
        st = {"last": -1e9, "never": 0.0, "away": 0.0, "late": 0.0, "min_d": 999.0, "prev": -1.0}

        def check(frame: np.ndarray, elapsed: float) -> bool:
            now = self.ctx.clock()
            if elapsed < 2.8 or (now - st["last"]) < 0.25:
                return False
            st["last"] = now
            water_b = segment_bazaar_canal(frame)
            bobber = detect_bazaar_bobber(frame, water_mask=water_b)
            if bobber is None:
                return False
            bx, by = bobber
            live = [
                f for f in detect_bazaar_canal_fish(frame, water_mask=water_b, active_side=side) if f.area_px >= 140
            ]
            nearest_d = min(math.hypot(f.cx - bx, f.cy - by) for f in live) if live else 999.0
            st["min_d"] = min(st["min_d"], nearest_d)
            st["never"] = st["never"] + 1 if (st["min_d"] > 110.0 and nearest_d > 130.0) else 0
            prev = st["prev"]
            smooth_outward = (
                nearest_d < 500.0
                and prev >= 0.0
                and abs(nearest_d - prev) <= 75.0
                and st["min_d"] <= 115.0
                and nearest_d > 135.0
                and (nearest_d - st["min_d"]) >= 32.0
            )
            st["away"] = st["away"] + 1 if smooth_outward else 0
            st["late"] = st["late"] + 1 if (elapsed >= 8.5 and nearest_d > 135.0) else 0
            if nearest_d < 500.0:
                st["prev"] = nearest_d
            return st["never"] >= 5 or st["away"] >= 4 or st["late"] >= 4

        return check

    def _recover_stamina(self) -> bool:
        # TODO(MaaPetit FoodVision 饥饿值识别)：BetterPP 没有右下角饥饿值识别，只看「没有力气」提示
        if not self.options.auto_eat:
            self._stop("没有力气了，没开自动吃东西，停下")
            return False
        if self.ctx.eat():
            self.eats += 1
            return True
        self._stop("没有力气了，吃东西也没恢复（快捷栏里有食物吗？），停下")
        return False

    def fish_current_spot(self, spot: BazaarSpot) -> str:
        """把这个钓点近半条水道里够得着的鱼钓完。返回 done（换下一个点）/ avoided（让给别人）/ stop（停下）。"""
        ctx = self.ctx
        side = spot.side
        label = spot.label
        avoid = bool(self.options.avoid_competition)
        caught_here = 0
        skip_zones: list[tuple[float, float, float]] = []
        consecutive_misses = 0

        def not_skipped(f: FishShadow) -> bool:
            now = ctx.clock()
            return not any(exp > now and math.hypot(f.cx - sx, f.cy - sy) <= 75.0 for sx, sy, exp in skip_zones)

        def detect_canal_fish(image: np.ndarray, _exclude: tuple[float, float] | None = None) -> list[FishShadow]:
            return detect_bazaar_canal_fish(image, active_side=side)

        def retry_candidates(image: np.ndarray) -> list[FishShadow]:
            return [
                f
                for f in detect_canal_fish(image)
                if bazaar_cast_ellipse_ratio(f.cx, f.cy) <= 1.14 and f.dist_to_player <= 540.0 and not_skipped(f)
            ]

        while True:
            if self._limit_reached():
                return "stop"
            if caught_here >= MAX_CATCHES_PER_SPOT:
                ctx.log(f"{label}已经连钓 {caught_here} 条，去下一个钓点")
                return "done"
            frame = ctx.capture()
            hit = ctx.find_any(frame, CENTER_TOAST_ROI, BAG_FULL_TEXTS)
            if hit is not None:
                self._stop(f"看到「{hit}」相关提示（背包满了、钓具出问题了或联机生机值用完了），停下")
                return "stop"
            if ctx.catch_bubble(frame):
                ctx.io.press_key(VK_SPACE)
                ctx.wait(0.45)
                continue
            # TODO(MaaPetit dismiss_fishing_blocking_popup / dismiss_overeat_confirm)：月卡、好友总结、「还不是很饿」
            # 这些弹窗的自动关闭没搬
            if ctx.stamina_toast(frame):
                if not self._recover_stamina():
                    return "stop"
                continue
            if avoid:
                other = self.confirm_other_player_cast(frame, side=side)
                if other is not None:
                    ctx.log(f"{label}已经有别人的浮漂了，不抢，去下一个钓点")
                    return "avoided"

            skip_zones[:] = [(sx, sy, exp) for sx, sy, exp in skip_zones if exp > ctx.clock()]
            fishes1 = detect_canal_fish(frame)
            if not fishes1:
                ctx.wait(0.20)
                frame = ctx.capture()
                fishes1 = detect_canal_fish(frame)
            candidates = [
                f for f in fishes1 if bazaar_depth_reachable(f) and f.dist_to_player <= 540.0 and not_skipped(f)
            ]
            candidates.sort(key=bazaar_candidate_order)
            if not candidates:
                ctx.log(f"{label}近半条水道里没有能抛到的鱼了，去下一个钓点")
                return "done"
            target = candidates[0]
            ratio = bazaar_cast_ellipse_ratio(target.cx, target.cy)
            if ratio > 0.95 and abs(target.cx - 640.0) > 165.0:
                self.micro_slide_for_fish(side, target)
                slide_frame = ctx.capture()
                if avoid and self.confirm_other_player_cast(slide_frame, side=side) is not None:
                    ctx.log(f"{label}已经有别人的浮漂了，不抢，去下一个钓点")
                    return "avoided"
                refreshed_list = [
                    f
                    for f in detect_canal_fish(slide_frame)
                    if bazaar_depth_reachable(f) and bazaar_cast_ellipse_ratio(f.cx, f.cy) <= 1.14 and not_skipped(f)
                ]
                if not refreshed_list:
                    # 挪过去还是抛不到（被桥挡着没挪动、或者挪了也不够）：这条鱼先不管，也算一次没钓到，
                    # 不然下一轮又挑中同一条，一直在这里挪来挪去
                    skip_zones.append((target.cx, target.cy, ctx.clock() + 10.0))
                    consecutive_misses += 1
                    if consecutive_misses >= 3:
                        ctx.log(f"{label}挪了几次都抛不到附近的鱼，去下一个钓点")
                        return "done"
                    ctx.wait(0.20)
                    continue
                target = refreshed_list[0]
            elif ratio > 1.14:
                skip_zones.append((target.cx, target.cy, ctx.clock() + 10.0))
                continue

            gold_tag = "金边" if target.is_gold else ""
            ctx.log(f"{label}瞄准{gold_tag}鱼影（{int(target.cx)},{int(target.cy)}，面积 {target.area_px}）")
            recast_used = False
            outcome = "miss"
            cancel_reason: str | None = None
            cast_gold = target.is_gold
            while True:
                aim_res = aim_and_cast_reticle(
                    ctx,
                    self.reticle,
                    initial_target=target,
                    fish_detector=detect_canal_fish,
                    exclude_in_detector=False,
                    ocean_side=side,
                    cancel_direction="down",
                    tracker=self.tracker,
                    abort_check=self._competition_guard(side) if avoid else None,
                )
                recovery_frame: np.ndarray | None = aim_res.frame
                if aim_res.status == "cancelled":
                    outcome = "cancelled"
                    cancel_reason = aim_res.cancel_reason
                    break
                if aim_res.status == "stamina":
                    outcome = "stamina"
                else:
                    cast_gold = aim_res.target_is_gold
                    res = finish_cast_and_reel(
                        ctx,
                        bite_timeout=self.bite_timeout,
                        reel_timeout=self.reel_timeout,
                        cast_idx=self.casts + 1,
                        red_roi=BAZAAR_RED_LINE_ROI,
                        escape_check=self._escape_check(side),
                    )
                    outcome, recovery_frame = res.outcome, res.frame
                if outcome == "stamina":
                    if not self._recover_stamina():
                        return "stop"
                    ctx.log(f"{label}体力恢复了，原地再找刚才那条鱼")
                    refreshed = reacquire_nearby_fish(ctx, target, retry_candidates)
                    if refreshed is None:
                        outcome = "target_lost"
                        break
                else:
                    self.casts += 1
                    if recast_used or outcome not in ("escaped", "miss") or recovery_frame is None:
                        break
                    refreshed = reacquire_nearby_fish(
                        ctx,
                        target,
                        retry_candidates,
                        first_frame=recovery_frame,
                        search_radius_px=RECAST_SEARCH_RADIUS_PX,
                    )
                    if refreshed is None:
                        break
                    recast_used = True
                    consecutive_misses += 1
                    ctx.log(f"{label}收竿后附近还有鱼影，原地补抛")
                target, target_frame = refreshed
                if avoid and self.confirm_other_player_cast(target_frame, side=side) is not None:
                    ctx.log(f"{label}补抛前看到别人的浮漂了，不抢，去下一个钓点")
                    return "avoided"

            if outcome == "target_lost":
                ctx.log(f"{label}吃完东西附近找不到那条鱼了，重新找")
                continue
            if outcome == "cancelled":
                if cancel_reason == "other_player_cast":
                    ctx.log(f"{label}瞄准时看到别人抛竿了，不抢，去下一个钓点")
                    return "avoided"
                skip_zones.append((target.cx, target.cy, ctx.clock() + 7.5))
                consecutive_misses += 1
                ctx.wait(0.35)
                if consecutive_misses >= 3:
                    return "done"
                continue
            if outcome == "caught":
                caught_here += 1
                self.catches += 1
                self.limits.note_catch(ctx.clock())
                if cast_gold:
                    self.gold_catches += 1
                consecutive_misses = 0
            else:
                consecutive_misses += 1
                if consecutive_misses >= 3:
                    return "done"
            # TODO(MaaPetit 渔获 OCR / 稀有度 / 统计)：没搬
            ctx.wait(0.35)
            self._pitch(steps=3, dy_step=160)

    # ------------------------------------------------------------ 主循环

    def _run(self) -> None:
        ctx = self.ctx
        problem = fish_models.models_ready(("fish", "reticle"))
        if problem:
            self._stop(f"星空街市绕桥钓鱼用不了：{problem}")
            return
        if not ctx.fish.ready:
            self._stop("缺少咬钩图标模板（assets/fishing/bite_icon.png），没法开始")
            return
        if not self.reticle.ready:
            self._stop("缺少抛竿落点模板（assets/fishing/cast_bobber_*.png），没法开始")
            return
        if not self.localizer.ready:
            self._stop("缺少星空街市拱桥定位数据（assets/fishing/bazaar_bridge_atlas.npz），没法开始")
            return
        target = "不限条数" if self.max_catches == 0 else f"钓 {self.max_catches} 条"
        avoid = "，别人在钓的点让给别人" if self.options.avoid_competition else ""
        self.limits.start(ctx.clock())
        ctx.log(f"开始星空街市绕桥钓鱼（{target}，四个钓点 H 形转圈{avoid}）")
        if not ctx.ensure_rod_equipped():
            self.stop_reason = "手上不是鱼竿，切换失败"
            return
        self._pitch(steps=7, dy_step=200)
        pose = self.acquire_initial_pose()
        if pose is None:
            self._stop("认不出现在的位置：站到星空街市蓝金色拱桥附近再开始")
            return
        bank_idx, start_spot = initial_spot(pose)
        first = BANK_PLANS[bank_idx].spots[start_spot]
        ctx.log(f"定位到了（x={pose.x:+.0f}, y={pose.y:+.0f}, 朝向 {pose.yaw_deg:+.0f}°），从{first.label}开始")

        while True:
            if self._limit_reached():
                break
            plan = BANK_PLANS[bank_idx % 2]
            stopped = False
            for spot in plan.spots[start_spot:]:
                ctx.log(f"去{spot.label}")
                new_pose = self.navigate_to_spot(pose, spot, plan)
                # TODO(MaaPetit dismiss_fishing_blocking_popup)：定位丢了先试着关弹窗再重新定位，没搬
                if new_pose is None:
                    self._stop(f"去{spot.label}的路上拱桥定位丢了，为了安全停下")
                    stopped = True
                    break
                pose = new_pose
                status = self.fish_current_spot(spot)
                if status == "avoided":
                    self.avoided_spots += 1
                if status == "stop":
                    stopped = True
                    break
                refreshed, _ = self._estimate_pose((pose.x, pose.y))
                if refreshed is not None:
                    pose = refreshed
            start_spot = 0
            if stopped:
                break
            if self._limit_reached():
                break
            ctx.log(f"{plan.bank}两个钓点都钓过了，过桥去对岸")
            new_pose = self.cross_bridge_to_opposite_bank(pose, plan)
            if new_pose is None:
                self._stop("过桥或掉头以后认不出位置了，为了安全停下")
                break
            pose = new_pose
            self.crossings += 1
            bank_idx += 1
        ctx.log(f"星空街市绕桥钓鱼结束：{self.summary()}")
