# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）v0.2.6 的 agent/navigation/map_return.py、agent/navigation/beacon_nav.py（开地图那几个函数）
# （原作者 architect9331 及贡献者，AGPL-3.0-only）。
# 去掉了 21:9 换算；「追踪友邻返海」默认关，寻路见 maapetit/beacon_nav.py。
"""用 M 地图走回海边：开地图找到自己 → 找最近的外海在哪个方向 → 关地图，转过去直走，看到海就停。"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypedDict

import cv2
import numpy as np

from betterpp.daily import VK_ESCAPE, TextLine
from betterpp.fish_aim import VK_W, FishCtx
from betterpp.maa_runtime import MaaRuntime
from betterpp.maapetit import beacon_nav
from betterpp.maapetit.runtime import FishRuntime

_log = logging.getLogger(__name__)

VK_M = 0x4D
MAP_HEADER_ROI = (900, 12, 260, 72)  # 「区域负荷显示」
MAP_TABS_ROI = (50, 500, 440, 88)  # 「友邻」「设施」「房屋」
MAP_CLOSE_PT = (1222, 40)
DIALOGUE_BUBBLE_ROI = (360, 535, 560, 145)
MAP_VIEWPORT_ROI: tuple[int, int, int, int] = (96, 30, 899, 485)
MAP_OCR_ROI: tuple[int, int, int, int] = (0, 55, 1280, 500)
OVERHEAD_NAME_ROI: tuple[int, int, int, int] = (540, 240, 200, 150)
HOME_BTN_ROI_1280: tuple[int, int, int, int] = (847, 17, 43, 46)
HOME_BTN_RING_1280: tuple[int, int, int, int] = (820, 5, 95, 80)
HOME_OCR_ROI_1280: tuple[int, int, int, int] = (820, 5, 160, 80)
MAP_NAME_TO_FEET_DY: float = 32.0
VIEWPORT_MOVE_MAD_MIN: float = 1.5
LOWER_COAST_START_FRAC: float = 0.48
LOWER_COAST_MIN_RATIO: float = 0.08
LOWER_COAST_CONFIRM_FRAMES: int = 2
YAW_PX_PER_DEG: float = 8.0  # 与 coastal_fishing 实测 90° ≈ 720px 对齐。
NEAR_COAST_DIRECT_MAX_PX: float = 260.0  # 开了追踪友邻时，外海比这远就不直走
DIRECT_WALK_MAX_S: float = 3.8
DIRECT_WALK_STEP_S: float = 0.25
DIRECT_WALK_STALL_MAD_MIN: float = 1.5
DIRECT_WALK_STALL_TICKS: int = 4
ARRIVAL_SCAN_STEPS: int = 12  # 12 × 240px = 2880px（~360°），覆盖满圈且命中即提前返回。

# 四向地图拖动坐标（1280×720）：拖动底图方向与视口移动方向相反。
_SWIPE_BY_DIR: dict[str, tuple[int, int, int, int]] = {
    "west": (280, 320, 960, 320),
    "east": (960, 320, 280, 320),
    "north": (640, 180, 640, 490),
    "south": (640, 480, 640, 140),
}
_DIR_DELTA = {"west": (-1, 0), "east": (1, 0), "north": (0, -1), "south": (0, 1)}
_DIR_CN = {"west": "西", "east": "东", "north": "北", "south": "南"}
_SPIRAL_DIRS = ("south", "west", "north", "east")
_ARROW_GLYPHS = {"west": ("◀", "◁", "←"), "east": ("▶", "▷", "→"), "north": ("▲", "△", "↑"), "south": ("▼", "▽", "↓")}
_ALL_GLYPHS = ("◀", "◁", "←", "▶", "▷", "→", "▲", "△", "↑", "▼", "▽", "↓")
_UI_EXCLUDE = (
    "星海星",
    "区域负荷",
    "区域",
    "负荷",
    "友邻",
    "设施",
    "房屋",
    "返回",
    "主页",
    "地图",
    "追踪",
    "传送",
    "定位",
    "筛选",
    "图例",
    "缩放",
    "关闭",
    "视角",
    "拾取",
    "对话",
    "交谈",
    "钓鱼",
    "抛竿",
    "收竿",
    "跳跃",
    "奔跑",
    "背包",
    "确认",
    "取消",
    "跳过",
    "继续",
    "正在",
    "回家",
    "提示",
    "设置",
    "体力",
    "力气",
    "已满",
    "距离",
    "UID",
    "CN",
    "Tab",
    "Esc",
    "Shift",
    "Alt",
    "Ctrl",
)
_LANDMARK_NPC_EXCLUDE = (
    "的家",
    "驿站",
    "广场",
    "码头",
    "沙滩",
    "海湾",
    "商店",
    "工坊",
    "营地",
    "咖啡",
    "菜市",
    "街市",
    "艾莎莎尼",
    "格连",
    "莫白",
    "墨尔斯",
    "云果",
    "幻雪",
    "塔法",
    "络米",
    "绵朵莉",
    "伊佐奇",
)
_STRIP_CHARS = "[]()【】<>《》·•:：,，.。!！?？-_+/\\|◀◁←▶▷→▲△↑▼▽↓"


def _is_dialogue_open(frame: np.ndarray) -> bool:
    """对话气泡：下方那一块大半是暖米白色。"""
    rx, ry, rw, rh = DIALOGUE_BUBBLE_ROI
    box = frame[ry : ry + rh, rx : rx + rw].astype(np.int16)
    b, g, r = box[:, :, 0], box[:, :, 1], box[:, :, 2]
    cream = (r >= 220) & (g >= 210) & (b >= 175) & (r >= b)
    return float(np.mean(cream)) >= 0.55


def _is_map_open(runtime: MaaRuntime, frame: np.ndarray) -> bool:
    if (
        runtime.find_text(("区域负荷显示", "区域负荷", "Display Area Load"), roi=MAP_HEADER_ROI, frame=frame)
        is not None
    ):
        return True
    tabs = ("友邻", "设施", "房屋", "Neighbors", "Facilities", "Houses")
    return runtime.find_text(tabs, roi=MAP_TABS_ROI, frame=frame) is not None


def open_map(runtime: MaaRuntime) -> bool:
    """Ensure the planet Map overlay is open."""
    for attempt in range(4):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if _is_dialogue_open(frame):
            return False
        if _is_map_open(runtime, frame):
            return True
        if attempt < 2:
            runtime.press_key(VK_M, post_delay=0.9)
        else:
            runtime.press_key(VK_ESCAPE, post_delay=0.8)
            if runtime.click_text("地图", roi=(90, 140, 410, 440), post_delay=0.9) is None:
                runtime.press_key(VK_M, post_delay=0.9)
    return _is_map_open(runtime, runtime.capture())


def _scale_roi(roi: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    rx, ry, rw, rh = roi
    x0 = max(0, min(w - 1, round(rx * w / 1280.0)))
    y0 = max(0, min(h - 1, round(ry * h / 720.0)))
    x1 = max(x0 + 1, min(w, round((rx + rw) * w / 1280.0)))
    y1 = max(y0 + 1, min(h, round((ry + rh) * h / 720.0)))
    return (x0, y0, x1, y1)


def _clean_token(text: str) -> str:
    return "".join(text.split()).strip(_STRIP_CHARS)


def _is_excluded_name(token: str, *, max_len: int = 10) -> bool:
    if (
        not (2 <= len(token) <= max_len)
        or token.isdigit()
        or not any(ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") for ch in token)
    ):
        return True
    low = token.lower()
    return any(ex.lower() in low for ex in _UI_EXCLUDE) or any(ex in token for ex in _LANDMARK_NPC_EXCLUDE)


def _is_excluded_map_pos(cx: float, cy: float) -> bool:
    """排除左上星球名、左下友邻胶囊与左侧固定缩放/图例图标栏（`cx < 58 and cy >= 112`）。"""
    return (cx < 240.0 and cy < 68.0) or (cx < 490.0 and cy > 480.0) or (cx < 58.0 and cy >= 112.0)


class _MapLocateResult(TypedDict):
    found: bool
    reason: str
    xy: tuple[float, float] | None
    mode: str | None
    player_name: str | None
    swipes: list[str]
    frame: np.ndarray | None
    map_open: bool


class _MapCoastBearing(TypedDict):
    coast_xy: tuple[float, float]
    dx: float
    dy: float
    distance_px: float
    bearing_deg: float
    direction: str
    direction_cn: str
    ocean_ratio: float


def _res(
    found: bool,
    reason: str,
    xy: tuple[float, float] | None,
    mode: str | None,
    name: str | None,
    swipes: list[str],
    *,
    frame: np.ndarray | None = None,
    map_open: bool = False,
) -> _MapLocateResult:
    return {
        "found": found,
        "reason": reason,
        "xy": xy,
        "mode": mode,
        "player_name": name,
        "swipes": swipes,
        "frame": frame,
        "map_open": map_open,
    }


def _safe_ocr(runtime: MaaRuntime, roi: tuple[int, int, int, int], frame: np.ndarray) -> tuple[TextLine, ...]:
    if frame.size == 0:
        return ()
    return tuple(runtime.ocr(roi=roi, frame=frame))


def _orange_home_mask(patch: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 0] >= 11) & (hsv[:, :, 0] <= 28) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 175)


def is_star_sea_island(
    bgr: np.ndarray,
    *,
    runtime: MaaRuntime | None = None,
) -> bool:
    """检测右上角「回家」橙黄门形按钮或 OCR 文本，识别星海航行岛并跳过主星球返海。"""
    if bgr.ndim == 3 and bgr.shape[2] >= 3 and bgr.shape[0] >= 180 and bgr.shape[1] >= 320:
        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = _scale_roi(HOME_BTN_ROI_1280, w, h)
        bx0, by0, bx1, by1 = _scale_roi(HOME_BTN_RING_1280, w, h)
        mask = _orange_home_mask(bgr[y0:y1, x0:x1])
        area = int(mask.size)
        if area > 0 and float(np.mean(mask)) >= 0.22:
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            max_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_cc > 1 else 0
            if (max_cc / float(area)) >= 0.14:
                rhit = _orange_home_mask(bgr[by0:by1, bx0:bx1])
                if (
                    max(0, int(np.count_nonzero(rhit)) - int(np.count_nonzero(mask))) / float(max(1, rhit.size - area))
                    <= 0.08
                ):
                    return True
    if runtime is not None:
        return runtime.find_text("回家", roi=HOME_OCR_ROI_1280, frame=bgr) is not None
    return False


def _heading_from_arrow_contour(cnt: np.ndarray, local_cx: float, local_cy: float) -> float | None:
    """从亮橙等腰三角/凹尾箭头轮廓提取尖顶相对质心的罗盘朝向角（北=0°、东=90°、南=180°、西=270°）。"""
    peri = float(cv2.arcLength(cnt, True))
    if peri < 6.0:
        return None
    poly_pts: np.ndarray | None = None
    for eps in (0.09, 0.06, 0.12):
        approx = cv2.approxPolyDP(cnt, eps * peri, True).reshape(-1, 2).astype(np.float32)
        if 3 <= len(approx) <= 5:
            poly_pts = approx
            break
    if poly_pts is None:
        poly_pts = cnt.reshape(-1, 2).astype(np.float32)
    if len(poly_pts) < 3:
        return None

    # 合并距离 < 3.5px 的相邻顶点，防止光栅化在尖端拆出双像素而拉低 d_max / d_2 区分度。
    dists = np.hypot(poly_pts[:, 0] - local_cx, poly_pts[:, 1] - local_cy)
    order = np.argsort(-dists)
    peaks: list[tuple[float, float, float]] = []
    for idx in order:
        vx, vy, rd = float(poly_pts[idx, 0]), float(poly_pts[idx, 1]), float(dists[idx])
        if all(math.hypot(vx - px, vy - py) >= 3.5 for _, px, py in peaks):
            peaks.append((rd, vx, vy))
    if len(peaks) < 2:
        return None
    d_max, tip_x, tip_y = peaks[0]
    d_second = peaks[1][0]
    # 拒绝近对称等边/圆形噪点；标准等腰尖箭头与凹尾箭头均满足 d_max / d_second >= 1.05。
    if d_max < 4.0 or (d_second > 0.0 and (d_max / d_second) < 1.05):
        return None

    # 在原始轮廓像素的尖顶邻域内取最远点细化朝向，降低多边形近似抖动。
    raw_pts = cnt.reshape(-1, 2).astype(np.float32)
    near_m = np.hypot(raw_pts[:, 0] - tip_x, raw_pts[:, 1] - tip_y) <= 3.5
    if np.any(near_m):
        sub_pts = raw_pts[near_m]
        sub_d = np.hypot(sub_pts[:, 0] - local_cx, sub_pts[:, 1] - local_cy)
        best_r = float(np.max(sub_d))
        top_pts = sub_pts[sub_d >= best_r - 0.5]
        tip_x = float(np.mean(top_pts[:, 0]))
        tip_y = float(np.mean(top_pts[:, 1]))
    dx, dy = tip_x - local_cx, tip_y - local_cy
    if math.hypot(dx, dy) < 2.0:
        return None
    return round((math.degrees(math.atan2(dx, -dy))) % 360.0, 1)


def _find_map_player_arrow_candidates(
    bgr: np.ndarray,
) -> list[tuple[float, float, float, float | None]]:
    """提取 `M` 地图主视口内的亮橙三角朝向箭头候选列表 `(score, cx, cy, heading_deg)`。"""
    if bgr.ndim != 3 or bgr.shape[2] < 3 or bgr.shape[0] < 120 or bgr.shape[1] < 160:
        return []
    img = bgr if bgr.shape[:2] == (720, 1280) else cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    hsv, lab = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hh, ss, vv, aa, bb_l = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2], lab[:, :, 1], lab[:, :, 2]
    img_h, img_w = img.shape[:2]
    vx, vy, vw, vh = MAP_VIEWPORT_ROI
    roi_m = np.zeros((img_h, img_w), dtype=bool)
    roi_m[vy : vy + vh, vx : vx + vw] = True
    roi_m[480:, :490] = False
    roi_m[:95, :240] = False
    orange = (roi_m & (hh >= 6) & (hh <= 21) & (ss >= 160) & (vv >= 175) & (aa >= 139) & (bb_l >= 162)).astype(
        np.uint8
    ) * 255
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(orange, connectivity=8)
    cands: list[tuple[float, float, float, float | None]] = []
    for idx in range(1, n_cc):
        x, y, bw, bh, area = (int(stats[idx, k]) for k in range(5))
        if not (35 <= area <= 650 and 6 <= bw <= 42 and 6 <= bh <= 42):
            continue
        if max(bw, bh) / float(min(bw, bh)) > 2.1 or not (0.34 <= area / float(bw * bh) <= 0.86):
            continue
        sub = (labels[y : y + bh, x : x + bw] == idx).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if float(cv2.contourArea(cnt)) / max(float(cv2.contourArea(cv2.convexHull(cnt))), 1.0) < 0.72:
            continue
        if not (3 <= len(cv2.approxPolyDP(cnt, 0.09 * float(cv2.arcLength(cnt, True)), True)) <= 6):
            continue
        ys, xs = np.nonzero(sub)
        ms, mv = float(np.median(ss[y + ys, x + xs])), float(np.median(vv[y + ys, x + xs]))
        ma, mb = float(np.median(aa[y + ys, x + xs])), float(np.median(bb_l[y + ys, x + xs]))
        if ms >= 175.0 and mv >= 185.0 and ma >= 142.0 and mb >= 168.0:
            lcx, lcy = float(xs.mean()), float(ys.mean())
            heading = _heading_from_arrow_contour(cnt, lcx, lcy)
            cx = x + lcx
            cands.append(((ma - 128.0) * ms * min(float(area), 240.0), cx, y + lcy, heading))
    return cands if 1 <= len(cands) <= 3 else []


def detect_map_player_arrow(
    bgr: np.ndarray,
) -> tuple[float, float] | None:
    """在 `M` 地图主视口检测亮橙色三角朝向箭头，返回归一化 `1280×720` `(cx, cy)`。"""
    cands = _find_map_player_arrow_candidates(bgr)
    if not cands:
        return None
    _, cx, cy, _ = max(cands, key=lambda it: it[0])
    return (round(cx, 1), round(cy, 1))


def estimate_map_player_heading_deg(
    map_frame: np.ndarray,
    player_xy: tuple[float, float] | None = None,
) -> float | None:
    """估算 `M` 地图上角色亮橙三角箭头的罗盘朝向角（北=0°、东=90°、南=180°、西=270°）。"""
    cands = _find_map_player_arrow_candidates(map_frame)
    if not cands:
        return None
    if player_xy is not None:
        px, py = float(player_xy[0]), float(player_xy[1])
        near = [c for c in cands if math.hypot(c[1] - px, c[2] - py) <= 140.0]
        if near:
            chosen = min(near, key=lambda c: math.hypot(c[1] - px, c[2] - py))
            return chosen[3]
        return None
    return max(cands, key=lambda it: it[0])[3]


def find_nearest_map_coast_bearing(
    map_frame: np.ndarray,
    player_xy: tuple[float, float],
) -> _MapCoastBearing | None:
    """在当前 `M` 地图帧中识别与视口外缘连通的 360° 环海蓝色海洋，返回离 `player_xy` 最近的海岸方位。

    为什么要求连通视口外缘：
    新版扩建大岛内部包含淡水湖泊与小溪，仅与地图视口四边相连的大片蓝色水体才属于外海环岸；
    若玩家深陷大岛腹地且当前视口全屏陆地，返回 `None` 供上层平滑回退 NPC 海岸追踪。
    """
    if map_frame.ndim != 3 or map_frame.shape[2] < 3:
        return None
    if map_frame.shape[0] < 120 or map_frame.shape[1] < 160:
        return None
    px, py = float(player_xy[0]), float(player_xy[1])
    img = (
        map_frame
        if map_frame.shape[:2] == (720, 1280)
        else cv2.resize(map_frame, (1280, 720), interpolation=cv2.INTER_AREA)
    )

    rx, ry, rw, rh = MAP_VIEWPORT_ROI
    crop = img[ry : ry + rh, rx : rx + rw]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_minus_r = crop[:, :, 0].astype(np.int16) - crop[:, :, 2].astype(np.int16)
    blue = (hh >= 86) & (hh <= 126) & (ss >= 55) & (vv >= 85) & (b_minus_r >= 18)

    # 屏蔽视口内固定 UI 角标（左上星球名、左下友邻标签栏），避免蓝色 UI 徽章被当作外海。
    ui_mask = np.zeros((rh, rw), dtype=bool)
    ui_tl_x, ui_tl_y = max(0, 240 - rx), max(0, 95 - ry)
    ui_mask[:ui_tl_y, :ui_tl_x] = True
    ui_bl_x, ui_bl_y = max(0, 490 - rx), max(0, 480 - ry)
    ui_mask[ui_bl_y:, :ui_bl_x] = True
    blue_u8 = (blue & (~ui_mask)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    blue_u8 = cv2.morphologyEx(blue_u8, cv2.MORPH_OPEN, kernel)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(blue_u8, connectivity=8)
    if n_cc <= 1:
        return None
    exterior = np.zeros((rh, rw), dtype=np.uint8)
    for idx in range(1, n_cc):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 180:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        touches_border = (x <= 1) or (y <= 1) or ((x + bw) >= rw - 1) or ((y + bh) >= rh - 1)
        if touches_border:
            exterior[labels == idx] = 255

    ext_px = int(np.count_nonzero(exterior))
    if ext_px < 180:
        return None

    # 仅在海岸边缘像素上求最近点，计算更快且更贴合真实登陆岸线。
    eroded = cv2.erode(exterior, kernel)
    edge_mask = (exterior > 0) & (eroded == 0)
    ys, xs = np.nonzero(edge_mask if np.any(edge_mask) else (exterior > 0))
    px_r, py_r = px - float(rx), py - float(ry)
    d2 = (xs.astype(np.float32) - px_r) ** 2 + (ys.astype(np.float32) - py_r) ** 2
    best_i = int(np.argmin(d2))
    nx = float(xs[best_i]) + float(rx)
    ny = float(ys[best_i]) + float(ry)
    dx, dy = nx - px, ny - py
    dist = math.hypot(dx, dy)
    # 标准罗盘方位角：北=0°、东=90°、南=180°、西=270°（屏幕 +x 向东，+y 向南）。
    bearing_deg = round((math.degrees(math.atan2(dx, -dy))) % 360.0, 1)
    if bearing_deg < 45.0 or bearing_deg >= 315.0:
        cardinal = "north"
    elif bearing_deg < 135.0:
        cardinal = "east"
    elif bearing_deg < 225.0:
        cardinal = "south"
    else:
        cardinal = "west"
    return {
        "coast_xy": (round(nx, 1), round(ny, 1)),
        "dx": round(dx, 1),
        "dy": round(dy, 1),
        "distance_px": round(dist, 1),
        "bearing_deg": bearing_deg,
        "direction": cardinal,
        "direction_cn": _DIR_CN[cardinal],
        "ocean_ratio": round(float(ext_px) / float(max(1, rw * rh)), 4),
    }


def make_coast_visible_checker(
    ocean_fn: Callable[[np.ndarray], np.ndarray],
    *,
    min_lower_ratio: float = LOWER_COAST_MIN_RATIO,
    lower_start_frac: float = LOWER_COAST_START_FRAC,
    confirm_frames: int = LOWER_COAST_CONFIRM_FRAMES,
) -> Callable[[np.ndarray], bool]:
    """构造返海提前停步检测器：仅评估下半屏近岸带（去天蓝）且要求连续多帧命中，防抬头平视误判天空/远海。"""
    need = max(1, int(confirm_frames))
    streak = 0

    def _check(frame: np.ndarray) -> bool:
        nonlocal streak
        if frame.size == 0 or frame.ndim < 2:
            streak = 0
            return False
        oc = ocean_fn(frame)
        if oc.size == 0 or oc.ndim < 2:
            streak = 0
            return False
        oh, ow = int(oc.shape[0]), int(oc.shape[1])
        y0 = max(0, min(oh - 1, round(oh * float(lower_start_frac))))
        lower_oc = oc[y0:, :] > 0
        if lower_oc.size == 0:
            streak = 0
            return False
        # 剔除高亮度浅天蓝区域（避免无 AI 分割或强反光抬头帧把天空/雾化远海误算为近岸海面）。
        if frame.ndim == 3 and frame.shape[2] >= 3:
            fy0 = max(0, min(frame.shape[0] - 1, round(frame.shape[0] * float(lower_start_frac))))
            lower_bgr = frame[fy0:, :]
            if lower_bgr.shape[:2] != lower_oc.shape:
                lower_bgr = cv2.resize(lower_bgr, (ow, lower_oc.shape[0]), interpolation=cv2.INTER_NEAREST)
            lhsv = cv2.cvtColor(lower_bgr, cv2.COLOR_BGR2HSV)
            sky_like = (lhsv[:, :, 0] >= 92) & (lhsv[:, :, 0] <= 122) & (lhsv[:, :, 1] <= 115) & (lhsv[:, :, 2] >= 210)
            lower_oc = lower_oc & (~sky_like)
        ratio = float(np.mean(lower_oc))
        if ratio >= float(min_lower_ratio):
            streak += 1
            return streak >= need
        streak = 0
        return False

    return _check


def detect_offscreen_player_dir(
    runtime: MaaRuntime,
    map_frame: np.ndarray,
    *,
    player_name: str | None = None,
) -> str | None:
    """检测 `M` 地图四向边缘离屏方向标签（`◀`西 / `▶`东 / `▲`北 / `▼`南）。"""
    hits = _safe_ocr(runtime, (0, 55, 1280, 445), map_frame)
    if not hits:
        return None
    sx, sy = 1280.0 / float(max(1, map_frame.shape[1])), 720.0 / float(max(1, map_frame.shape[0]))
    west_hi, west_lo = 72, 115
    east_lo, east_hi = 1165, 1208
    target = _clean_token(player_name) if player_name else ""
    lead = target[0] if target else ""
    fallback: str | None = None
    for hit in hits:
        raw = "".join(hit.text.split())
        if not raw:
            continue
        pt = hit.center
        cx, cy = float(pt[0] * sx), float(pt[1] * sy)
        edge: str | None = None
        if cx <= west_hi or (cx <= west_lo and any(g in raw for g in _ARROW_GLYPHS["west"])):
            edge = "west"
        elif cx >= east_hi or (cx >= east_lo and any(g in raw for g in _ARROW_GLYPHS["east"])):
            edge = "east"
        elif cy <= 96.0 or (cy <= 112.0 and any(g in raw for g in _ARROW_GLYPHS["north"])):
            edge = "north"
        elif cy >= 468.0 or (cy >= 455.0 and any(g in raw for g in _ARROW_GLYPHS["south"])):
            edge = "south"
        if edge is None:
            continue
        if target and (target in raw or lead in raw):
            return edge
        if fallback is None and any(g in raw for g in _ALL_GLYPHS):
            fallback = edge
    return fallback


def _extract_overhead_player_name(runtime: MaaRuntime, frame: np.ndarray) -> str | None:
    return next(
        (
            t
            for h in _safe_ocr(runtime, OVERHEAD_NAME_ROI, frame)
            if not _is_excluded_name(t := _clean_token(h.text), max_len=8)
        ),
        None,
    )


def _scan_map_player(
    runtime: MaaRuntime,
    map_frame: np.ndarray,
    *,
    cached_name: str | None,
) -> tuple[tuple[float, float] | None, str | None, str | None]:
    """同时检查玩家昵称 OCR 与亮橙三角朝向箭头，返回 `(xy, mode, updated_name)`。"""
    arrow_xy = detect_map_player_arrow(map_frame)
    sx, sy = 1280.0 / float(max(1, map_frame.shape[1])), 720.0 / float(max(1, map_frame.shape[0]))
    hits = _safe_ocr(runtime, MAP_OCR_ROI, map_frame)
    clean_cached = _clean_token(cached_name) if cached_name else ""
    if clean_cached:
        for hit in hits:
            tok = _clean_token(hit.text)
            pt = hit.center
            if tok and clean_cached in tok and not _is_excluded_map_pos(pt[0] * sx, pt[1] * sy):
                return ((round(pt[0] * sx, 1), round(pt[1] * sy + MAP_NAME_TO_FEET_DY, 1)), "name", clean_cached)
        if not hits:
            found_hit = runtime.find_text(clean_cached, roi=MAP_OCR_ROI, frame=map_frame)
            if found_hit is not None:
                pt = found_hit.center
                if not _is_excluded_map_pos(pt[0] * sx, pt[1] * sy):
                    return ((round(pt[0] * sx, 1), round(pt[1] * sy + MAP_NAME_TO_FEET_DY, 1)), "name", clean_cached)

    # 未缓存昵称时仅在亮橙箭头 125px 邻域内自动发现，防误缓存固定地标/NPC。
    if not clean_cached and arrow_xy is not None and hits:
        near = []
        for hit in hits:
            tok = _clean_token(hit.text)
            if _is_excluded_name(tok, max_len=10):
                continue
            pt = hit.center
            cx, cy = float(pt[0] * sx), float(pt[1] * sy)
            if not _is_excluded_map_pos(cx, cy):
                dist = math.hypot(cx - arrow_xy[0], cy - arrow_xy[1])
                if dist <= 125.0:
                    near.append((dist, tok, cx, cy))
        if near:
            _, tok, cx, cy = min(near, key=lambda it: it[0])
            return ((round(cx, 1), round(cy + MAP_NAME_TO_FEET_DY, 1)), "name", tok)
    return (arrow_xy, "arrow", clean_cached or None) if arrow_xy is not None else (None, None, clean_cached or None)


def _viewport_mad(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> float:
    if prev_bgr.shape != curr_bgr.shape or prev_bgr.ndim != 3:
        return 999.0
    x0, y0, x1, y1 = _scale_roi(MAP_VIEWPORT_ROI, prev_bgr.shape[1], prev_bgr.shape[0])
    pg = cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(pg, cg))) if pg.size > 0 else 0.0


def _close_map_safely(runtime: MaaRuntime) -> bool:
    """先按 `VK_M`，仅 OCR 复核仍开图时才点 `MAP_CLOSE_PT=(1222,40)` 防误点 `E` 背包。"""
    for _ in range(2):
        if runtime.stopped:
            return False
        cur = runtime.capture()
        if not _is_map_open(runtime, cur):
            return True
        runtime.press_key(VK_M, post_delay=0.38)
        if runtime.stopped:
            return False
        after_m = runtime.capture()
        if not _is_map_open(runtime, after_m):
            return True
        runtime.click(*MAP_CLOSE_PT, post_delay=0.32)
    final_f = runtime.capture()
    return not _is_map_open(runtime, final_f)


@dataclass(frozen=True)
class _StepFound:
    xy: tuple[float, float]
    mode: str | None


@dataclass(frozen=True)
class _StepAborted:
    reason: str


@dataclass(frozen=True)
class _StepMoved:
    pass


@dataclass(frozen=True)
class _StepBlocked:
    pass


_StepOutcome = _StepFound | _StepAborted | _StepMoved | _StepBlocked


@dataclass
class _MapSpiralScanner:
    """Stateful 2D map swiper with edge-hit pruning and typed step outcomes."""

    runtime: MaaRuntime
    limit: int
    cur: np.ndarray
    name: str | None
    close_on_finish: bool
    swipes: list[str] = field(default_factory=list)
    off_x: int = 0
    off_y: int = 0
    bounds: dict[str, int | None] = field(
        default_factory=lambda: {"west": None, "east": None, "north": None, "south": None}
    )
    map_still_open: bool = True

    def can_move(self, direction: str) -> bool:
        b = self.bounds[direction]
        if b is None:
            return True
        if direction == "west":
            return self.off_x > b
        if direction == "east":
            return self.off_x < b
        if direction == "north":
            return self.off_y > b
        return self.off_y < b

    def _record_edge(self, direction: str) -> None:
        self.bounds[direction] = self.off_x if direction in ("west", "east") else self.off_y

    def step_and_scan(self, direction: str) -> _StepOutcome:
        if self.runtime.stopped:
            return _StepAborted("stopped")
        if len(self.swipes) >= self.limit:
            return _StepBlocked()
        if not _is_map_open(self.runtime, self.cur):
            self.map_still_open = False
            return _StepAborted("map_closed")

        x1, y1, x2, y2 = _SWIPE_BY_DIR[direction]
        self.runtime.swipe(x1, y1, x2, y2, duration_ms=320, post_delay=0.28)
        self.swipes.append(direction)
        if self.runtime.stopped:
            return _StepAborted("stopped")

        nxt = self.runtime.capture()
        if not _is_map_open(self.runtime, nxt):
            self.map_still_open = False
            return _StepAborted("map_closed")

        moved = _viewport_mad(self.cur, nxt) >= VIEWPORT_MOVE_MAD_MIN
        self.cur = nxt
        if moved:
            dx, dy = _DIR_DELTA[direction]
            self.off_x += dx
            self.off_y += dy
        else:
            self._record_edge(direction)

        hit_xy, hit_mode, self.name = _scan_map_player(
            self.runtime,
            nxt,
            cached_name=self.name,
        )
        if hit_xy is not None:
            return _StepFound(xy=hit_xy, mode=hit_mode)
        return _StepMoved() if moved else _StepBlocked()

    def _terminal_result(self, outcome: _StepFound | _StepAborted) -> _MapLocateResult:
        if isinstance(outcome, _StepFound):
            return _res(
                True,
                "ok",
                outcome.xy,
                outcome.mode,
                self.name,
                self.swipes,
                frame=self.cur,
                map_open=not self.close_on_finish,
            )
        return _res(
            False,
            outcome.reason,
            None,
            None,
            self.name,
            self.swipes,
            frame=self.cur if self.map_still_open else None,
            map_open=self.map_still_open and not self.close_on_finish,
        )

    def scan_offscreen_hint(self) -> _MapLocateResult | None:
        """Phase A：四向边缘离屏方向标签优先滑行（最多 3 步覆盖扩建大岛，撞边即停）。"""
        hint_dir = detect_offscreen_player_dir(
            self.runtime,
            self.cur,
            player_name=self.name,
        )
        if hint_dir is None or hint_dir not in _SWIPE_BY_DIR:
            return None
        for _ in range(3):
            if not self.can_move(hint_dir):
                break
            outcome = self.step_and_scan(hint_dir)
            if isinstance(outcome, (_StepFound, _StepAborted)):
                return self._terminal_result(outcome)
            if isinstance(outcome, _StepBlocked):
                break
        return None

    def scan_spiral(self) -> _MapLocateResult | None:
        """Phase B：多环 2D 螺旋扩展扫描（S1 -> W1 -> N2 -> E2 -> S3 -> W3 ...），撞边自动剪枝避免空耗。"""
        seg_idx = 0
        idle_legs = 0
        while len(self.swipes) < self.limit and idle_legs < 4:
            direction = _SPIRAL_DIRS[seg_idx % 4]
            leg_steps = min(4, (seg_idx // 2) + 1)
            seg_idx += 1
            moved_in_leg = False
            for _ in range(leg_steps):
                if len(self.swipes) >= self.limit or not self.can_move(direction):
                    break
                outcome = self.step_and_scan(direction)
                if isinstance(outcome, (_StepFound, _StepAborted)):
                    return self._terminal_result(outcome)
                if isinstance(outcome, _StepMoved):
                    moved_in_leg = True
                else:
                    break
            idle_legs = 0 if moved_in_leg else (idle_legs + 1)
        return None


def locate_player_on_map_4way(
    runtime: MaaRuntime,
    *,
    player_name: str | None = None,
    max_swipes: int = 16,
    close_on_finish: bool = False,
) -> _MapLocateResult:
    """打开 `M` 地图执行多环 2D 扩展滑动定位（含 `MAD < 1.5` 撞边剪枝）；默认保持地图打开并带回地图帧。"""
    name = _clean_token(player_name) if player_name else None
    pre = runtime.capture()
    if is_star_sea_island(pre, runtime=runtime):
        return _res(False, "star_sea", None, None, name, [])
    already_open = _is_map_open(runtime, pre)
    # 仅在 3D 主画面探测角色头顶昵称，绝不在已打开的地图帧上误读地标/离屏标签。
    if not already_open and not name:
        name = _extract_overhead_player_name(runtime, pre)
    if not already_open and not open_map(runtime):
        return _res(False, "map_open_failed", None, None, name, [])

    limit = max(0, int(max_swipes))
    map_still_open = True
    raised = False

    try:
        cur = pre if already_open else runtime.capture()
        if not _is_map_open(runtime, cur):
            map_still_open = False
            return _res(False, "map_open_failed", None, None, name, [])
        xy, mode, name = _scan_map_player(
            runtime,
            cur,
            cached_name=name,
        )
        if xy is not None:
            return _res(True, "ok", xy, mode, name, [], frame=cur, map_open=not close_on_finish)
        if limit <= 0:
            return _res(False, "not_found", None, None, name, [], frame=cur, map_open=not close_on_finish)

        scanner = _MapSpiralScanner(
            runtime=runtime,
            limit=limit,
            cur=cur,
            name=name,
            close_on_finish=close_on_finish,
        )
        try:
            hint_res = scanner.scan_offscreen_hint()
            if hint_res is not None:
                return hint_res
            spiral_res = scanner.scan_spiral()
            if spiral_res is not None:
                return spiral_res
            return _res(
                False,
                "not_found",
                None,
                None,
                scanner.name,
                scanner.swipes,
                frame=scanner.cur,
                map_open=scanner.map_still_open and not close_on_finish,
            )
        finally:
            map_still_open = scanner.map_still_open
    except Exception:
        raised = True
        raise
    finally:
        if (close_on_finish or raised) and map_still_open and not runtime.stopped:
            _close_map_safely(runtime)


def _frame_motion_mad(prev_bgr: np.ndarray | None, curr_bgr: np.ndarray) -> float:
    """估算 3D 画面中段静态世界帧间位移（MAD），用于短距直行探海防卡阻早停。"""
    if prev_bgr is None or prev_bgr.shape != curr_bgr.shape or prev_bgr.ndim != 3:
        return 999.0
    h, w = prev_bgr.shape[:2]
    y0, y1 = int(h * 0.25), max(int(h * 0.25) + 1, int(h * 0.72))
    x0, x1 = int(w * 0.18), max(int(w * 0.18) + 1, int(w * 0.82))
    pg = cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(pg, cg))) if pg.size > 0 else 0.0


def _shortest_signed_angle_deg(target_deg: float, current_deg: float) -> float:
    """计算从 `current_deg` 转到 `target_deg` 的最短有符号角度差 `[-180, +180)`（正值向右转）。"""
    return ((float(target_deg) - float(current_deg) + 180.0) % 360.0) - 180.0


def _resolve_yaw_px_per_deg(px_per_deg: float | None) -> float:
    """校验可选水平灵敏度标定值，无效时回退默认 `YAW_PX_PER_DEG`（8.0）。"""
    if px_per_deg is not None and math.isfinite(px_per_deg) and px_per_deg > 0.0:
        return float(px_per_deg)
    return YAW_PX_PER_DEG


def _walk_toward_map_bearing(
    ctx: FishCtx,
    *,
    delta_deg: float,
    coast_visible_fn: Callable[[np.ndarray], bool],
    max_walk_s: float = DIRECT_WALK_MAX_S,
    step_s: float = DIRECT_WALK_STEP_S,
    px_per_deg: float | None = None,
) -> bool:
    """按地图计算的最短角度差转向最近外海并执行有界直行探海（双帧见海停步 + 帧间 MAD 防卡阻）。"""
    eff_px_per_deg = _resolve_yaw_px_per_deg(px_per_deg)
    rem_dx = round(float(delta_deg) * eff_px_per_deg)
    while rem_dx != 0 and not ctx.stopped:
        chunk = max(-240, min(240, rem_dx))
        ctx.camera(chunk, 0)
        rem_dx -= chunk
        ctx.wait(0.06)
    if ctx.stopped:
        return False

    max_steps = max(1, round(max(0.5, float(max_walk_s)) / max(0.05, float(step_s))))
    prev_f = ctx.capture()
    if coast_visible_fn(prev_f):
        return True
    stall_ticks = 0
    ctx.key_down(VK_W)
    try:
        for _ in range(max_steps):
            if ctx.stopped:
                return False
            ctx.wait(step_s)
            if ctx.stopped:
                return False
            cur_f = ctx.capture()
            if cur_f.size == 0:
                continue
            if coast_visible_fn(cur_f):
                return True
            mad = _frame_motion_mad(prev_f, cur_f)
            prev_f = cur_f
            if mad < DIRECT_WALK_STALL_MAD_MIN:
                stall_ticks += 1
                if stall_ticks >= DIRECT_WALK_STALL_TICKS:
                    return False
            else:
                stall_ticks = 0
    finally:
        ctx.release_keys()
    return False


def _format_coast_note(bearing: _MapCoastBearing | None, *, allow_npc_fallback: bool = False) -> str:
    if bearing is None:
        return "，地图上暂未见外海边缘" + ("" if allow_npc_fallback else "，改走本地找海")
    return (
        f"，最近环海位于{bearing['direction_cn']}侧"
        f"（方位 {bearing['bearing_deg']:.0f}°，距 {bearing['distance_px']:.0f}px）"
    )


def _scan_arrival_ocean_side(
    ctx: FishCtx,
    *,
    ocean_fn: Callable[[np.ndarray], np.ndarray],
    surf_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    side_fn: Callable[[np.ndarray], str | None],
    bearing: _MapCoastBearing | None,
    delta_deg: float | None,
    px_per_deg: float | None,
) -> str | None:
    """压回最俯视视角并按最近外海方位优先方向做满圈（12 步 ≈ 360°）扫海，命中即提前返回。"""
    for _ in range(5):
        if ctx.stopped:
            return None
        ctx.camera(0, 180)
        ctx.wait(0.06)
    eff_px_per_deg = _resolve_yaw_px_per_deg(px_per_deg)
    # 按 30°/步换算水平像素并钳制在 relative_camera 安全步幅内（默认 8.0 -> 240px）。
    step_mag = max(120, min(280, round((360.0 / float(ARRIVAL_SCAN_STEPS)) * eff_px_per_deg)))
    if delta_deg is not None:
        scan_step_dx = step_mag if delta_deg >= 0.0 else -step_mag
    elif bearing is not None:
        scan_step_dx = -step_mag if bearing["direction"] in ("west", "north") else step_mag
    else:
        scan_step_dx = step_mag
    for idx in range(ARRIVAL_SCAN_STEPS):
        if ctx.stopped:
            return None
        chk = ctx.capture()
        if chk.size > 0:
            raw_oc = ocean_fn(chk)
            eff_oc = surf_fn(chk, raw_oc) if chk.ndim == 3 and raw_oc.shape == chk.shape[:2] else raw_oc
            side = side_fn(eff_oc)
            if side in ("left", "right"):
                return side
        if idx < ARRIVAL_SCAN_STEPS - 1:
            ctx.camera(scan_step_dx, 0)
            ctx.wait(0.08)
    return None


def _navigate_npc_coast_fallback(
    runtime: FishRuntime,
    *,
    target_npc: str,
    timeout_s: float,
    ocean_fn: Callable[[np.ndarray], np.ndarray],
) -> bool:
    """已经在地图上点了追踪：跟着青色信标走，路上看到近岸海面就提前停。"""
    try:
        return bool(
            beacon_nav.BeaconNavigator(runtime).navigate_to(
                target_npc, timeout_s=timeout_s, arrival_check_fn=make_coast_visible_checker(ocean_fn)
            )
        )
    finally:
        runtime.ctx.release_keys()


def return_to_coast_via_map(
    runtime: MaaRuntime,
    ctx: FishCtx,
    *,
    player_name: str | None,
    segment_fn: Callable[[np.ndarray], np.ndarray],
    surf_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    side_fn: Callable[[np.ndarray], str | None],
    nav: FishRuntime | None = None,
    target_npc: str = "艾莎莎尼",
    timeout_s: float = 65.0,
    max_swipes: int = 16,
    px_per_deg: float | None = None,
) -> tuple[str | None, bool, str | None]:
    """多环滑图定位 + 360° 环海就近直行返海，结束必安全关图。返回（海在哪一边，成没成，角色昵称）。

    给了 nav 就开「追踪友邻返海」：就近直行不行时，在地图上追踪 target_npc 走过去（默认关，友邻可能在内陆）。
    """
    allow_npc = nav is not None
    ctx.release_keys()
    map_open = False
    tracking = False
    updated_name = player_name
    bearing: _MapCoastBearing | None = None
    delta_deg: float | None = None
    arrived = False
    miss_tail = f"改为追踪「{target_npc}」返回海边" if allow_npc else "改走本地找海"
    try:
        loc = locate_player_on_map_4way(runtime, player_name=player_name, max_swipes=max_swipes, close_on_finish=False)
        map_open = loc["map_open"]
        updated_name = loc["player_name"] or player_name
        if loc["reason"] == "star_sea":
            runtime.log("现在在星海航行岛，不用地图返岸。")
            return (None, False, updated_name)
        loc_xy, map_fr = loc["xy"], loc["frame"]
        if not loc["found"] or loc_xy is None or map_fr is None:
            runtime.log(f"地图上没找到角色（{loc['reason']}），{miss_tail}。")
        else:
            bearing = find_nearest_map_coast_bearing(map_fr, loc_xy)
            heading_deg = estimate_map_player_heading_deg(map_fr, loc_xy)
            path_s = "→".join(_DIR_CN.get(d, d) for d in loc["swipes"]) or "当前视口"
            mode_cn = "昵称" if loc["mode"] == "name" else "朝向箭头"
            note = _format_coast_note(bearing, allow_npc_fallback=allow_npc)
            where = f"地图已通过{mode_cn}定位角色（路径：{path_s}{note}）"
            if bearing is not None and heading_deg is not None:
                delta_deg = _shortest_signed_angle_deg(bearing["bearing_deg"], heading_deg)
            if (
                bearing is not None
                and heading_deg is not None
                and delta_deg is not None
                and (not allow_npc or float(bearing["distance_px"]) <= NEAR_COAST_DIRECT_MAX_PX)
            ):
                runtime.log(f"{where}，当前朝向 {heading_deg:.0f}°，转向 {delta_deg:+.0f}°，就近直行返回海岸。")
                if map_open:
                    map_open = not _close_map_safely(runtime)
                arrived = not map_open and _walk_toward_map_bearing(
                    ctx,
                    delta_deg=delta_deg,
                    coast_visible_fn=make_coast_visible_checker(segment_fn),
                    px_per_deg=px_per_deg,
                )
                if not arrived:
                    runtime.log(f"就近直行探海受阻或未见近岸海面，{miss_tail}。")
            elif allow_npc:
                runtime.log(f"{where}，用这张地图追踪「{target_npc}」返回海边。")
            else:
                runtime.log(f"{where}。")
        if not arrived:
            if nav is None:
                return (None, False, updated_name)
            tracking = bool(beacon_nav.start_map_tracking(nav, target_npc, map_already_open=map_open))
            if not tracking:
                return (None, False, updated_name)
            map_open = False
            arrived = _navigate_npc_coast_fallback(nav, target_npc=target_npc, timeout_s=timeout_s, ocean_fn=segment_fn)
        if not arrived:
            return (None, False, updated_name)
        side = _scan_arrival_ocean_side(
            ctx,
            ocean_fn=segment_fn,
            surf_fn=surf_fn,
            side_fn=side_fn,
            bearing=bearing,
            delta_deg=delta_deg,
            px_per_deg=px_per_deg,
        )
        return (side, side in ("left", "right"), updated_name)
    finally:
        ctx.release_keys()
        if not runtime.stopped:
            if tracking and nav is not None:
                # 见海停步、到达、超时还是出错都要取消，不然青色信标一直留在画面上
                try:
                    beacon_nav.cancel_map_tracking(nav, target_name=target_npc)
                except Exception:  # noqa: BLE001 - 取消不掉不能盖住真正的结果
                    _log.exception("取消追踪「%s」没成", target_npc)
            elif map_open:
                _close_map_safely(runtime)
