# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）agent/fishing_vision.py，
# 原作者 architect9331 及贡献者，AGPL-3.0-only。改动：去掉 MaaFramework 依赖，改成 BetterPP 的截图格式，只留定点钓鱼用到的部分。
"""自动钓鱼的画面识别：咬钩图标、右下角 Tab 工具标记、鱼竿图标、拉线时的红线。

坐标都按 1280x720 算（MaaPetit 的模板就是这个大小量的）：先用 to_base 把截图缩到 1280x720 再识别。

- 咬钩：鱼咬钩时画面上出现一个金色鱼钩图标。先在半分辨率下找金色的小块，再在附近做多尺度模板匹配。
- Tab 标记：没在用鱼竿（空闲）时右下角有「Tab」工具轮盘标记；抛竿以后它会消失，收竿后再出现。
- 鱼竿图标：右下角白色的鱼竿剪影。空闲时在 ROD_ACTION_ROI，瞄准 / 线在水里时往右挪到 ROD_ACTION_ACTIVE_ROI。
- 红线：拉鱼时线太紧会变成细红线，一直按着左键 0.8 秒就断。看到红线要马上松开一下。
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).parent / "assets" / "fishing"
BASE_SIZE = (1280, 720)

# 1280x720 下的区域 (x, y, 宽, 高)
BITE_SEARCH_ROI = (80, 40, 1120, 620)
TOOL_TAB_ROI = (1175, 570, 90, 60)
ROD_ACTION_ROI = (1104, 598, 108, 114)
# 瞄准（按着左键）或线在水里时，跳跃和 Tab 标记藏起来，鱼竿剪影往右挪 70 像素
ROD_ACTION_ACTIVE_ROI = (1176, 598, 90, 114)
RED_LINE_ROI = (80, 100, 1120, 480)

BITE_SCALES = (0.72, 0.80, 0.88, 0.96, 1.00, 1.08, 1.18, 1.30)
BITE_CC_THRESHOLD = 0.78
BITE_SQ_THRESHOLD = 0.70
TOOL_TAB_CC_THRESHOLD = 0.75
TOOL_TAB_SQ_THRESHOLD = 0.75
ROD_ACTION_CC_THRESHOLD = 0.62
ROD_ACTION_SCALES = (1.0, 0.95, 0.90, 0.85)  # 游戏里把界面调小一点图标也跟着小
DIM_ROD_MIN_BRIGHTNESS = 170  # 界面变暗时放宽亮度，匹配分要求更高
DIM_ROD_CC_THRESHOLD = 0.80

# 拉线时机（MaaPetit 按游戏的拉鱼规则定的）：红线时一直按着 0.80 秒就断线，中间只要有一帧没按就从 0 重新算；
# 红线时按着拉总比松开好。所以：没红线一直按；红线一出来马上松开 45ms，之后每按 160ms 松开 45ms。
INITIAL_LIFT_HOLD_S = 1.10  # 咬钩后先一直按这么久（最快 1.3 秒才会出红线，这段时间看到的红色都是背景）
RED_HOLD_S = 0.16
RED_RELEASE_S = 0.045
# 开了 Windows HDR 时颜色发白、红线可能认不出来：没看到红线也每按 0.48 秒松开 45ms，保证不会连按 0.8 秒
HDR_HEARTBEAT_HOLD_S = 0.48
HDR_HEARTBEAT_RELEASE_S = 0.045
RED_ENTRY_MIN_HOLD_S = 0.08  # 按了至少这么久，红线一出来才马上松开（一帧闪烁不连着松两次）
RED_EVENT_DEBOUNCE_S = 0.35  # 两次红线隔这么久以上才算两次（只影响日志里的次数）

Segment = tuple[int, int, int, int]
Region = tuple[int, int, int, int]


def to_base(frame: np.ndarray) -> np.ndarray:
    """缩到 1280x720（已经是就原样返回）。"""
    h, w = frame.shape[:2]
    if (w, h) == BASE_SIZE:
        return frame
    interp = cv2.INTER_AREA if w > BASE_SIZE[0] else cv2.INTER_LINEAR
    return cv2.resize(frame, BASE_SIZE, interpolation=interp)


@dataclass(frozen=True)
class BiteHit:
    scale: float
    cc_score: float
    sq_score: float
    box: tuple[int, int, int, int]  # 1280x720 下的 (x, y, 宽, 高)


def lines_compatible(a: Segment, b: Segment, max_angle_deg: float = 18.0, max_perp_px: float = 24.0) -> bool:
    """两条线段方向差不多、又在同一条直线附近。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    avx, avy = float(ax2 - ax1), float(ay2 - ay1)
    bvx, bvy = float(bx2 - bx1), float(by2 - by1)
    alen = math.hypot(avx, avy)
    if alen < 1.0:
        return False
    angle_a = math.atan2(avy, avx)
    angle_b = math.atan2(bvy, bvx)
    angle_diff = abs((angle_b - angle_a + math.pi / 2.0) % math.pi - math.pi / 2.0)
    if angle_diff >= math.radians(max_angle_deg):
        return False
    mx = (bx1 + bx2) * 0.5 - ax1
    my = (by1 + by2) * 0.5 - ay1
    perp = abs(avx * my - avy * mx) / alen
    return perp <= max_perp_px


def matches_static_background(seg: Segment, bg_seg: Segment, margin_px: float = 36.0) -> bool:
    """seg 和咬钩刚拉起来时记下的背景红色线段（红衣服、栏杆之类）是同一条。"""
    if not lines_compatible(seg, bg_seg, max_perp_px=28.0):
        return False
    bx1, by1, bx2, by2 = bg_seg
    bvx, bvy = float(bx2 - bx1), float(by2 - by1)
    blen = math.hypot(bvx, bvy)
    if blen < 1.0:
        return False
    ux, uy = bvx / blen, bvy / blen
    ax1, ay1, ax2, ay2 = seg
    p1 = (ax1 - bx1) * ux + (ay1 - by1) * uy
    p2 = (ax2 - bx1) * ux + (ay2 - by1) * uy
    lo, hi = (p1, p2) if p1 <= p2 else (p2, p1)
    return hi >= -margin_px and lo <= blen + margin_px


class RoundLineLock:
    """这一轮拉鱼里，连着两次在差不多的位置看到红线后，只在那条线附近找红线（别处的红色灯笼、岸边不会误判）。"""

    def __init__(self, bounds: Region = RED_LINE_ROI) -> None:
        self._bounds = bounds
        self.region: Region | None = None
        self._anchor: Segment | None = None
        self._box: Segment | None = None
        self._samples = 0

    def reset(self) -> None:
        self.region = None
        self._anchor = None
        self._box = None
        self._samples = 0

    def observe(self, line: Segment | None) -> Region | None:
        if self.region is not None or line is None:
            return self.region
        x1, y1, x2, y2 = line
        seg_box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if self._anchor is not None and lines_compatible(self._anchor, line):
            ax0, ay0, ax1, ay1 = self._box or seg_box
            self._box = (min(ax0, seg_box[0]), min(ay0, seg_box[1]), max(ax1, seg_box[2]), max(ay1, seg_box[3]))
            self._samples += 1
        else:
            self._anchor = line
            self._box = seg_box
            self._samples = 1
        if self._samples >= 2 and self._box is not None:
            bx, by, bw, bh = self._bounds
            x0 = max(bx, self._box[0] - 110)
            y0 = max(by, self._box[1] - 75)
            x1c = min(bx + bw, self._box[2] + 110)
            y1c = min(by + bh, self._box[3] + 75)
            if x1c - x0 >= 140 and y1c - y0 >= 60:
                self.region = (x0, y0, x1c - x0, y1c - y0)
        return self.region


class ReelBackgroundModel:
    """拉线时画面里不动的红色东西（码头栏杆、红柱子、夕阳沙滩、红衣服）的底图。

    没看到红线时每 0.16 秒记一帧，按镜头平移对齐以后，取相隔至少 0.3 秒的两帧里每个像素红色的较小值再撑大一圈：
    一直红着的东西两帧都红，留在底图里，找红线时减掉；鱼线是从白 / 黄变红的，至少有一帧不红，不会被减掉。
    镜头对不上（转得太快）时 aligned_bg 返回 None，找红线就不减，宁可多松一下也不漏掉真红线。
    """

    _SUBSAMPLE = 4
    _OBSERVE_INTERVAL_S = 0.16
    _MIN_SPAN_S = 0.30
    _DILATE_KSIZE = 9
    _MIN_PHASE_RESPONSE = 0.15
    _MAX_SHIFT_X = 120
    _MAX_SHIFT_Y = 90
    MIN_DELTA_RED = 28

    def __init__(self, bounds: Region = RED_LINE_ROI):
        self.bounds = bounds
        _, _, rw, rh = bounds
        self._sw = max(16, int(rw) // self._SUBSAMPLE)
        self._sh = max(16, int(rh) // self._SUBSAMPLE)
        self._hann: np.ndarray | None = None
        self._kernel: np.ndarray | None = None
        self._history: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=16)
        self._locked_bg: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._last_observe_ts = -1e9
        self._cached_frame: np.ndarray | None = None
        self._cached_aligned: tuple[np.ndarray, np.ndarray, Region] | None = None
        self.last_shift: tuple[int, int] = (0, 0)
        self.last_response: float = 0.0

    def reset(self) -> None:
        self._history.clear()
        self._locked_bg = None
        self._last_observe_ts = -1e9
        self._cached_frame = None
        self._cached_aligned = None
        self.last_shift = (0, 0)
        self.last_response = 0.0

    def _valid_frame(self, frame: np.ndarray) -> bool:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            return False
        rx, ry, rw, rh = self.bounds
        fh, fw = frame.shape[:2]
        return rx >= 0 and ry >= 0 and rw >= 32 and rh >= 32 and (rx + rw) <= fw and (ry + rh) <= fh

    def _small_gray(self, frame: np.ndarray) -> np.ndarray:
        rx, ry, rw, rh = self.bounds
        sub = frame[ry : ry + rh : self._SUBSAMPLE, rx : rx + rw : self._SUBSAMPLE]
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        if gray.shape[1] != self._sw or gray.shape[0] != self._sh:
            gray = cv2.resize(gray, (self._sw, self._sh), interpolation=cv2.INTER_AREA)
        return gray.astype(np.float32)

    def _extract_red_maps(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rx, ry, rw, rh = self.bounds
        roi = frame[ry : ry + rh, rx : rx + rw]
        b_u8 = roi[:, :, 0]
        g_u8 = roi[:, :, 1]
        r_u8 = roi[:, :, 2]
        red_pos = cv2.subtract(r_u8, cv2.max(g_u8, b_u8))
        rg_pos = cv2.subtract(r_u8, g_u8)
        return red_pos, rg_pos

    @staticmethod
    def _shift_u8(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
        if dx == 0 and dy == 0:
            return img
        h, w = img.shape[:2]
        out = np.zeros_like(img)
        sx0 = max(0, -dx)
        sx1 = min(w, w - dx)
        sy0 = max(0, -dy)
        sy1 = min(h, h - dy)
        dx0 = max(0, dx)
        dx1 = min(w, w + dx)
        dy0 = max(0, dy)
        dy1 = min(h, h + dy)
        if sx1 > sx0 and sy1 > sy0:
            out[dy0:dy1, dx0:dx1] = img[sy0:sy1, sx0:sx1]
        return out

    def _align_shift(self, src_small: np.ndarray, dst_small: np.ndarray) -> tuple[int, int, float, bool]:
        if self._hann is None:
            self._hann = cv2.createHanningWindow((self._sw, self._sh), cv2.CV_32F)
        (dx_s, dy_s), resp = cv2.phaseCorrelate(src_small, dst_small, self._hann)
        dx_f = float(dx_s)
        dy_f = float(dy_s)
        resp_f = float(resp)
        if not (math.isfinite(dx_f) and math.isfinite(dy_f) and math.isfinite(resp_f)):
            return 0, 0, 0.0, False
        dx = round(dx_f * self._SUBSAMPLE)
        dy = round(dy_f * self._SUBSAMPLE)
        ok = resp_f >= self._MIN_PHASE_RESPONSE and abs(dx) <= self._MAX_SHIFT_X and abs(dy) <= self._MAX_SHIFT_Y
        return dx, dy, resp_f, ok

    def observe_safe(self, ts: float, frame: np.ndarray) -> bool:
        """记一帧没有红线的画面。"""
        if (ts - self._last_observe_ts) < self._OBSERVE_INTERVAL_S:
            return False
        if not self._valid_frame(frame):
            return False
        self._last_observe_ts = ts
        small = self._small_gray(frame)
        red_pos, rg_pos = self._extract_red_maps(frame)
        self._history.append((ts, small, red_pos, rg_pos))

        old = self._history[0]
        for item in self._history:
            if (ts - item[0]) >= self._MIN_SPAN_S:
                old = item
        if old is self._history[-1]:
            min_red, min_rg = red_pos, rg_pos
        else:
            dx, dy, _, ok = self._align_shift(old[1], small)
            if ok:
                min_red = np.minimum(self._shift_u8(old[2], dx, dy), red_pos)
                min_rg = np.minimum(self._shift_u8(old[3], dx, dy), rg_pos)
            else:
                min_red, min_rg = red_pos, rg_pos

        if self._kernel is None:
            self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self._DILATE_KSIZE, self._DILATE_KSIZE))
        self._locked_bg = (
            small,
            cv2.dilate(min_red, self._kernel),
            cv2.dilate(min_rg, self._kernel),
        )
        self._cached_frame = None
        self._cached_aligned = None
        return True

    def aligned_bg(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, Region] | None:
        """对齐到这一帧的（红色底图, 红减绿底图, 范围）；没有底图或者对不上返回 None。"""
        if self._locked_bg is None or not self._valid_frame(frame):
            return None
        if self._cached_frame is frame:
            return self._cached_aligned
        ref_small, dil_red, dil_rg = self._locked_bg
        small_cur = self._small_gray(frame)
        dx, dy, resp, ok = self._align_shift(ref_small, small_cur)
        self.last_shift = (dx, dy)
        self.last_response = resp
        if not ok:
            self._cached_frame = frame
            self._cached_aligned = None
            return None
        aligned = (
            self._shift_u8(dil_red, dx, dy),
            self._shift_u8(dil_rg, dx, dy),
            self.bounds,
        )
        self._cached_frame = frame
        self._cached_aligned = aligned
        return aligned


def _load(name: str, flags: int) -> np.ndarray | None:
    path = ASSETS / name
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if raw is None:
        return None
    if raw.ndim == 3:
        raw = raw[:, :, :3]
    return np.ascontiguousarray(raw)


class FishingVision:
    """钓鱼用的几个识别。传进来的画面都要先 to_base 成 1280x720。"""

    def __init__(self) -> None:
        self._bite: list[tuple[float, np.ndarray]] = []
        self._bite_half: list[tuple[float, np.ndarray]] = []
        self._max_bite_dim = 32
        bite = _load("bite_icon.png", cv2.IMREAD_UNCHANGED)
        if bite is not None:
            bh, bw = bite.shape[:2]
            max_dim = 0
            for scale in BITE_SCALES:
                sw = max(8, round(bw * scale))
                sh = max(8, round(bh * scale))
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                scaled = bite if abs(scale - 1.0) < 1e-6 else cv2.resize(bite, (sw, sh), interpolation=interp)
                scaled = np.ascontiguousarray(scaled)
                self._bite.append((scale, scaled))
                max_dim = max(max_dim, sw, sh)
                half = cv2.resize(
                    scaled, (max(5, round(sw * 0.5)), max(5, round(sh * 0.5))), interpolation=cv2.INTER_AREA
                )
                self._bite_half.append((scale, np.ascontiguousarray(half)))
            self._max_bite_dim = max_dim or 32
        self._tool_tab = _load("tool_tab.png", cv2.IMREAD_COLOR)
        rod = _load("rod_action_icon.png", cv2.IMREAD_GRAYSCALE)
        self._rod_action: list[np.ndarray] = []
        if rod is not None:
            for scale in ROD_ACTION_SCALES:
                size = (max(1, round(rod.shape[1] * scale)), max(1, round(rod.shape[0] * scale)))
                self._rod_action.append(rod if scale == 1.0 else cv2.resize(rod, size, interpolation=cv2.INTER_AREA))

    @property
    def ready(self) -> bool:
        return bool(self._bite) and self._tool_tab is not None and bool(self._rod_action)

    # ------------------------------------------------------------ 咬钩

    def _match_bite_in_crop(self, sub: np.ndarray, ox: int, oy: int, best: BiteHit | None) -> BiteHit | None:
        sh, sw = sub.shape[:2]
        for scale, tpl in self._bite:
            th, tw = tpl.shape[:2]
            if sh < th or sw < tw:
                continue
            _, max_val, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED))
            cc_score = float(max_val)
            if cc_score < BITE_CC_THRESHOLD:
                continue
            lx, ly = int(max_loc[0]), int(max_loc[1])
            patch = sub[ly : ly + th, lx : lx + tw]
            sq_score = 1.0 - float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
            if sq_score < BITE_SQ_THRESHOLD:
                continue
            if best is None or cc_score > best.cc_score:
                best = BiteHit(scale, cc_score, sq_score, (ox + lx, oy + ly, tw, th))
        return best

    def detect_bite(self, frame: np.ndarray) -> BiteHit | None:
        """找金色鱼钩图标。先在半分辨率下找亮金色的小块（图标六成以上是亮金色，比晒着太阳的沙滩还亮），
        只在这些小块附近做 8 个尺度的模板匹配；金色太多（夕阳沙滩）时改成先粗后细。"""
        if not self._bite:
            return None
        rx, ry, rw, rh = BITE_SEARCH_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        ch, cw = crop.shape[:2]
        if ch < 16 or cw < 16:
            return None
        crop_half = cv2.resize(crop, (max(8, cw // 2), max(8, ch // 2)), interpolation=cv2.INTER_AREA)
        hh_c, hw_c = crop_half.shape[:2]
        sx = cw / float(hw_c)
        sy = ch / float(hh_c)
        hb = crop_half[:, :, 0].astype(np.int16)
        hg = crop_half[:, :, 1].astype(np.int16)
        hr = crop_half[:, :, 2].astype(np.int16)
        gold_half = ((hr >= 200) & (hg >= 150) & ((hr - hb) >= 65) & ((hg - hb) >= 35)).astype(np.uint8) * 255
        if cv2.countNonZero(gold_half) < 8:
            return None
        gold_dil = cv2.dilate(gold_half, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        num_g, _, stats_g, _ = cv2.connectedComponentsWithStats(gold_dil)
        pad = self._max_bite_dim + 12
        boxes: list[tuple[int, int, int, int]] = []
        for lbl in range(1, num_g):
            gx, gy, gw, gh, _ = (int(v) for v in stats_g[lbl])
            if cv2.countNonZero(gold_half[gy : gy + gh, gx : gx + gw]) < 8:
                continue
            boxes.append(
                (
                    max(0, int(gx * sx) - pad),
                    max(0, int(gy * sy) - pad),
                    min(cw, int((gx + gw) * sx) + 1 + pad),
                    min(ch, int((gy + gh) * sy) + 1 + pad),
                )
            )
        if not boxes:
            return None
        merged: list[list[int]] = []
        for x0, y0, x1, y1 in sorted(boxes):
            for mb in merged:
                if x0 <= mb[2] and x1 >= mb[0] and y0 <= mb[3] and y1 >= mb[1]:
                    mb[0], mb[1], mb[2], mb[3] = min(mb[0], x0), min(mb[1], y0), max(mb[2], x1), max(mb[3], y1)
                    break
            else:
                merged.append([x0, y0, x1, y1])
        total_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in merged)
        best: BiteHit | None = None
        if total_area <= int(cw * ch * 0.20) and len(merged) <= 10:
            for x0, y0, x1, y1 in merged:
                best = self._match_bite_in_crop(crop[y0:y1, x0:x1], rx + x0, ry + y0, best)
            return best
        # 金色占了两成以上（夕阳下的沙滩、反光）：先在半分辨率上粗找，再在最像的几处细找
        peaks: list[tuple[float, int, int]] = []
        for _, tpl_h in self._bite_half:
            th, tw = tpl_h.shape[:2]
            if hh_c < th or hw_c < tw:
                continue
            _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(crop_half, tpl_h, cv2.TM_CCOEFF_NORMED))
            if float(mv) >= BITE_CC_THRESHOLD - 0.16:
                peaks.append((float(mv), round(int(ml[0]) * sx), round(int(ml[1]) * sy)))
        peaks.sort(key=lambda item: item[0], reverse=True)
        chosen: list[tuple[int, int]] = []
        for _, px, py in peaks:
            if all(abs(px - ox) > 24 or abs(py - oy) > 24 for ox, oy in chosen):
                chosen.append((px, py))
                if len(chosen) >= 4:
                    break
        for px, py in chosen:
            x0, y0 = max(0, px - pad), max(0, py - pad)
            x1, y1 = min(cw, px + self._max_bite_dim + pad), min(ch, py + self._max_bite_dim + pad)
            best = self._match_bite_in_crop(crop[y0:y1, x0:x1], rx + x0, ry + y0, best)
        return best

    # ------------------------------------------------------------ 右下角工具栏

    def is_tool_visible(self, frame: np.ndarray) -> bool:
        """右下角的「Tab」工具标记在（空闲，没在钓鱼）。"""
        tpl = self._tool_tab
        if tpl is None:
            return False
        rx, ry, rw, rh = TOOL_TAB_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        th, tw = tpl.shape[:2]
        if crop.shape[0] < th or crop.shape[1] < tw:
            return False
        _, max_val, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED))
        if float(max_val) < TOOL_TAB_CC_THRESHOLD:
            return False
        lx, ly = int(max_loc[0]), int(max_loc[1])
        patch = crop[ly : ly + th, lx : lx + tw]
        sq_score = 1.0 - float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
        return sq_score >= TOOL_TAB_SQ_THRESHOLD

    def rod_action_score(self, frame: np.ndarray, roi: Region = ROD_ACTION_ROI, min_brightness: int = 195) -> float:
        """右下角白色鱼竿剪影的匹配分（只看白色像素，换了鱼竿皮肤也认得出）。"""
        if not self._rod_action:
            return 0.0
        rx, ry, rw, rh = roi
        crop = frame[ry : ry + rh, rx : rx + rw]
        if not crop.size:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        v, s = hsv[:, :, 2], hsv[:, :, 1]
        h, w = v.shape

        def match(mask: np.ndarray) -> float:
            if np.count_nonzero(mask) < 80:
                return 0.0
            return max(
                (
                    float(cv2.matchTemplate(mask, tpl, cv2.TM_CCOEFF_NORMED).max())
                    for tpl in self._rod_action
                    if tpl.shape[0] <= h and tpl.shape[1] <= w
                ),
                default=0.0,
            )

        white = ((v >= min_brightness) & (s <= 60)).astype(np.uint8) * 255
        best = match(white)
        if best >= ROD_ACTION_CC_THRESHOLD or np.count_nonzero(white) < 0.14 * white.size:
            return best
        # 背后是雪地、浅色石板：整块都是白的，鱼竿淹在里面。只留更亮的，再不行只留比周围亮的细笔画
        bright = ((v >= max(min_brightness + 30, 225)) & (s <= 55)).astype(np.uint8) * 255
        best = max(best, match(bright))
        if best < ROD_ACTION_CC_THRESHOLD:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, kernel)
            best = max(best, match(((tophat >= 12) & (v >= min_brightness) & (s <= 65)).astype(np.uint8) * 255))
        return best

    def is_rod_equipped(self, frame: np.ndarray) -> bool:
        """右下角显示手上拿的是鱼竿（空闲的位置）。"""
        if self.rod_action_score(frame) >= ROD_ACTION_CC_THRESHOLD:
            return True
        # 界面变暗时按正常亮度一个像素都选不上：Tab 标记在、剪影又很像才算
        return (
            self.is_tool_visible(frame)
            and self.rod_action_score(frame, min_brightness=DIM_ROD_MIN_BRIGHTNESS) >= DIM_ROD_CC_THRESHOLD
        )

    def is_rod_active(self, frame: np.ndarray, tab_visible: bool | None = None) -> bool:
        """鱼竿剪影挪到了右边（正在瞄准，或者线在水里）。Tab 标记在的话不算（别的工具图标可能挨着跳跃图标）。"""
        if tab_visible is None:
            tab_visible = self.is_tool_visible(frame)
        if tab_visible:
            return False
        return (
            self.rod_action_score(frame, ROD_ACTION_ACTIVE_ROI) >= ROD_ACTION_CC_THRESHOLD
            or self.rod_action_score(frame, ROD_ACTION_ACTIVE_ROI, DIM_ROD_MIN_BRIGHTNESS) >= DIM_ROD_CC_THRESHOLD
        )

    def is_idle(self, frame: np.ndarray) -> bool:
        """回到空闲了：Tab 标记或者空闲位置的鱼竿图标在。"""
        return self.is_tool_visible(frame) or self.is_rod_equipped(frame)

    # ------------------------------------------------------------ 红线

    @staticmethod
    def detect_red_line(
        frame: np.ndarray,
        region: Region | None = None,
        ignore: Iterable[Segment] = (),
        background: ReelBackgroundModel | None = None,
    ) -> Segment | None:
        """找拉紧的细红线，返回 1280x720 下的线段 (x1, y1, x2, y2)，没有返回 None。

        HSV 红色掩码 + 霍夫直线，再沿线检查：线要细、两侧都不红、红色沿线连续。
        这样夕阳沙滩的渐变、岸边、桥边、整块红色的东西都不会当成红线。ignore 是咬钩刚拉起时记下的背景红色线段，
        background 是画面里不动的红色东西的底图（拉线时边拉边学），先逐像素减掉。
        """
        rx, ry, rw, rh = region if region is not None else RED_LINE_ROI
        fh, fw = frame.shape[:2]
        rx = max(0, min(fw - 1, int(rx)))
        ry = max(0, min(fh - 1, int(ry)))
        rw = max(1, min(fw - rx, int(rw)))
        rh = max(1, min(fh - ry, int(rh)))
        roi = frame[ry : ry + rh, rx : rx + rw]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # 游戏里危险红线是很亮的红色；夕阳调色下会偏到 H=5..8，不危险的橙色挣扎状态在 H=13..20
        masks = (
            cv2.inRange(hsv, np.array([166, 110, 140], np.uint8), np.array([179, 255, 255], np.uint8)),
            cv2.inRange(hsv, np.array([0, 130, 150], np.uint8), np.array([2, 255, 255], np.uint8)),
            cv2.inRange(hsv, np.array([3, 185, 180], np.uint8), np.array([8, 255, 255], np.uint8)),
            # 浅色水面、浪花上 1~2 像素的细红线，饱和度会掉下来
            cv2.inRange(hsv, np.array([170, 75, 165], np.uint8), np.array([179, 255, 255], np.uint8)),
            cv2.inRange(hsv, np.array([0, 95, 180], np.uint8), np.array([2, 255, 255], np.uint8)),
        )
        # 细红线叠在青蓝色的水上会偏成洋红（H=146..165）；红比绿多 50 以上才算，不然星空街市紫色的桥边也会进来
        cool_hsv = cv2.inRange(hsv, np.array([146, 85, 165], np.uint8), np.array([165, 255, 255], np.uint8))
        core = masks[0]
        for m in masks[1:]:
            core = cv2.bitwise_or(core, m)
        if cv2.countNonZero(cv2.bitwise_or(core, cool_hsv)) < 60:
            return None
        b_u8, g_u8, r_u8 = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        red_pos = cv2.subtract(r_u8, cv2.max(g_u8, b_u8))
        rg_pos = cv2.subtract(r_u8, g_u8)
        cool = cv2.bitwise_and(cool_hsv, (rg_pos >= 50).astype(np.uint8) * 255)
        raw_mask = cv2.bitwise_or(core, cool)
        aligned = background.aligned_bg(frame) if background is not None else None
        if background is not None and aligned is not None:
            bg_red, bg_rg, (brx, bry, brw, brh) = aligned
            ox, oy = rx - brx, ry - bry
            if ox >= 0 and oy >= 0 and ox + rw <= brw and oy + rh <= brh:
                fresh = cv2.subtract(red_pos, bg_red[oy : oy + rh, ox : ox + rw]) >= background.MIN_DELTA_RED
                fresh_rg = cv2.subtract(rg_pos, bg_rg[oy : oy + rh, ox : ox + rw]) >= background.MIN_DELTA_RED
                fresh |= (cool > 0) & fresh_rg
                raw_mask = cv2.bitwise_and(raw_mask, fresh.astype(np.uint8) * 255)
        if cv2.countNonZero(raw_mask) < 60:
            return None
        redness = r_u8.astype(np.int16) - np.maximum(g_u8, b_u8).astype(np.int16)
        # 只留比周围红的细条：整块红的（夕阳沙滩、红衣服）先去掉，不然霍夫直线全出在它们里面，轮不到真鱼线
        redness_u8 = np.clip(redness + 128, 0, 255).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        tophat = cv2.morphologyEx(redness_u8, cv2.MORPH_TOPHAT, kernel)
        red_mask = cv2.bitwise_and(raw_mask, (tophat >= 28).astype(np.uint8) * 255)
        if cv2.countNonZero(red_mask) < 60:
            return None
        dilated = cv2.dilate(red_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        lines = cv2.HoughLinesP(dilated, rho=1, theta=math.pi / 180.0, threshold=22, minLineLength=55, maxLineGap=16)
        if lines is None or len(lines) == 0:
            return None
        segs = [tuple(int(v) for v in row) for row in np.asarray(lines).reshape(-1, 4)]
        candidates = sorted(((math.hypot(s[2] - s[0], s[3] - s[1]), s) for s in segs), reverse=True)
        ignored = tuple(ignore)
        ys: np.ndarray | None = None
        xs: np.ndarray | None = None
        checked = 0
        for best_len, (x1, y1, x2, y2) in candidates:
            if best_len < 75.0 or checked >= 12:
                break
            global_seg = (rx + x1, ry + y1, rx + x2, ry + y2)
            if ignored and any(matches_static_background(global_seg, bg) for bg in ignored):
                continue
            checked += 1
            ux, uy = (x2 - x1) / best_len, (y2 - y1) / best_len
            nx, ny = -uy, ux
            thicknesses: list[int] = []
            ridges: list[float] = []
            hit_samples = 0
            flank_red_hits = 0
            for i in range(40):
                t = (i + 0.5) / 40
                cx = x1 + (x2 - x1) * t
                cy = y1 + (y2 - y1) * t
                if not (0 <= round(cx) < rw and 0 <= round(cy) < rh):
                    continue
                found_center = False
                center_red = -999
                peak_d = 0
                for d in (0, -1, 1, -2, 2):
                    px, py = round(cx + nx * d), round(cy + ny * d)
                    if 0 <= px < rw and 0 <= py < rh:
                        rv = int(redness[py, px])
                        if rv > center_red:
                            center_red = rv
                            peak_d = d
                        if red_mask[py, px] > 0:
                            found_center = True
                if not found_center:
                    continue
                hit_samples += 1
                pcx, pcy = cx + nx * peak_d, cy + ny * peak_d
                width = 1
                for sign in (1, -1):
                    for step in range(1, 11):
                        px, py = round(pcx + sign * nx * step), round(pcy + sign * ny * step)
                        if 0 <= px < rw and 0 <= py < rh and red_mask[py, px] > 0:
                            width += 1
                        else:
                            break
                thicknesses.append(width)
                pos_flank: list[int] = []
                neg_flank: list[int] = []
                for d in (7, 9, 12):
                    for sign, flank in ((1, pos_flank), (-1, neg_flank)):
                        px, py = round(pcx + sign * nx * d), round(pcy + sign * ny * d)
                        if 0 <= px < rw and 0 <= py < rh:
                            if red_mask[py, px] > 0:
                                flank_red_hits += 1
                            flank.append(int(redness[py, px]))
                if pos_flank and neg_flank:
                    ridges.append(
                        min(center_red - float(np.median(pos_flank)), center_red - float(np.median(neg_flank)))
                    )
            if hit_samples < 26 or not thicknesses or not ridges:
                continue
            if float(np.median(thicknesses)) > 6.5:
                continue  # 太粗：整块红色的东西
            if flank_red_hits / max(1, hit_samples * 6) > 0.18:
                continue  # 两边也是红的：不是孤零零的一条线
            if float(np.median(ridges)) < 45.0:
                continue  # 和两边比不够红：渐变、边缘
            if ys is None or xs is None:
                ys, xs = np.nonzero(red_mask)
            if xs.size == 0:
                return None
            dx = xs.astype(np.float32) - float(x1)
            dy = ys.astype(np.float32) - float(y1)
            proj = dx * ux + dy * uy
            perp = np.abs(dx * nx + dy * ny)
            near_proj = proj[(perp <= 6.0) & (proj >= 0.0) & (proj <= best_len)]
            if near_proj.size < 25:
                continue
            bins = 9
            counts = np.bincount(np.clip((near_proj / best_len * bins).astype(np.int32), 0, bins - 1), minlength=bins)
            min_bin_px = 4 if best_len < 130.0 else 5
            min_active_bins = 6 if best_len < 130.0 else 4
            if int(np.sum(counts >= min_bin_px)) < min_active_bins:
                continue  # 沿线断断续续
            return global_seg
        return None
