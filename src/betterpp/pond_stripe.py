"""不看地板认白线：又亮、又窄、又长、两边齐的一条。

MaaPetit 的白线模型学的是「棕色耕种土路上的绿茵场」，铺在石板、草皮这些别的地板上就认不出来，所以补这一个。自己写的。
做法：找比两边都亮的窄条 → 只留粗细均匀、由一两段直线组成、颜色不偏黄不偏紫的 → 只留和脚下那条连得上的，
或者颜色和它一样的另一截（斜坡对面接上的那段）。夜里的紫水、路沿、花、昵称和角色的衣服靠这几条排除。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from betterpp.tree.vision import PLAYER_TILE_CENTER_XY

_SCALE = 2  # 在 640x360 上算，快四倍
_KERNEL = 21  # 比白线宽一点（小图上的像素）：只留比这窄的亮条
_BRIGHTER = 34  # 比两边至少亮这么多（Lab 的 L）
_BRIGHT_MIN = 112
_WIDTH_PX = (11.0, 34.0)  # 白线在画面上的粗细：远处约 14，脚下约 24
_LENGTH_MIN_PX = 100.0
_SHORT_MIN_PX = 42.0  # 和已经认出来的白线在一条直线上的，短成这样也要（角色脚边常常只露一小截）
_IN_LINE_PX = 9.0
_APART_LENGTH_PX = 130.0  # 跟脚下不相连、只是颜色一样的，至少这么长（木栏杆一截不到这么长）
_BODY = (560, 286, 712, 474)  # 角色和昵称挡住的一块（x0, y0, x1, y1）
_A_RANGE = (116, 137)
_B_RANGE = (86, 142)
_EVEN_MIN = 0.62  # 最细处和最粗处的比
_STRAIGHT_MIN = 0.86  # 中线上这么多的点要落在两条直线以内
_FEET_PX = 150.0  # 角色挡住脚下一截，离脚这么近就算踩着
_JOIN_PX = 48.0
_COLOR_DIFF = 9.0
_LONE_LENGTH_PX = 190.0  # 脚下没有线（正在过斜坡）时，前面那截至少这么长才认


_FEET = np.array(PLAYER_TILE_CENTER_XY, np.float64) / _SCALE


@dataclass
class _Stripe:
    mask: np.ndarray
    length: float
    width: float
    color: np.ndarray
    near_feet: bool

    def line(self) -> tuple[np.ndarray, np.ndarray]:
        """离脚最近的那一段的直线：（线上一点，方向），小图坐标。"""
        ys, xs = np.nonzero(self.mask)
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        d = np.hypot(*(pts - _FEET).T)
        part = pts[d <= d.min() + 60]
        vx, vy, x, y = cv2.fitLine(part, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        return np.array([x, y]), np.array([vx, vy])

    def points(self) -> np.ndarray:
        ys, xs = np.nonzero(self.mask)
        return np.stack([xs, ys], axis=1).astype(np.float64)


def _straight_share(pts: np.ndarray, rng: np.random.Generator) -> float:
    """两条直线最多能解释中线上多少点（拐角是两段）。"""
    left = pts
    for _ in range(2):
        if len(left) < 12:
            break
        pair = left[rng.integers(0, len(left), (60, 2))]
        d = pair[:, 1] - pair[:, 0]
        norm = np.hypot(d[:, 0], d[:, 1])
        good = norm > 8
        if not good.any():
            break
        n = np.stack([-d[good, 1], d[good, 0]], axis=1) / norm[good, None]
        off = np.abs(left @ n.T - np.sum(pair[good, 0] * n, axis=1))
        left = left[off[:, int(np.argmax((off <= 2.5).sum(axis=0)))] > 2.5]
    return 1.0 - len(left) / max(1, len(pts))


def _stripes(frame: np.ndarray, skip: np.ndarray | None) -> list[_Stripe]:
    h, w = frame.shape[0] // _SCALE, frame.shape[1] // _SCALE
    lab = cv2.cvtColor(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    light = cv2.GaussianBlur(lab[:, :, 0], (3, 3), 0)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_KERNEL, _KERNEL))
    bright = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, ellipse)
    a, b = lab[:, :, 1], lab[:, :, 2]
    mask = (
        (bright >= _BRIGHTER)
        & (light >= _BRIGHT_MIN)
        & (a >= _A_RANGE[0])
        & (a <= _A_RANGE[1])
        & (b >= _B_RANGE[0])
        & (b <= _B_RANGE[1])
    ).astype(np.uint8)
    fx, fy = _FEET
    x0, y0, x1, y1 = (v // _SCALE for v in _BODY)
    mask[y0:y1, x0:x1] = 0
    if skip is not None:
        mask[cv2.resize(skip, (w, h), interpolation=cv2.INTER_NEAREST) > 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rng = np.random.default_rng(0)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if max(bw, bh) * _SCALE < _SHORT_MIN_PX * 0.7 or area * _SCALE**2 < 450:
            continue
        part = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8)
        dist = cv2.distanceTransform(cv2.copyMakeBorder(part, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[
            1:-1, 1:-1
        ]
        ridge = (part > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 0.05) & (dist > 1.5)
        ys, xs = np.nonzero(ridge)
        if len(xs) < 8:
            continue
        thin, thick = np.percentile(dist[ridge], [15, 85])
        width = 2.0 * float(np.median(dist[ridge])) * _SCALE
        length = area * _SCALE**2 / max(width, 1.0)
        if not _WIDTH_PX[0] <= width <= _WIDTH_PX[1] or length < _SHORT_MIN_PX or thin / thick < _EVEN_MIN:
            continue
        if _straight_share(np.stack([xs, ys], axis=1).astype(np.float64), rng) < _STRAIGHT_MIN:
            continue
        full = np.zeros((h, w), np.uint8)
        full[y : y + bh, x : x + bw] = part * 255
        py, px = np.nonzero(part)
        near = float(np.hypot(px + x - fx, py + y - fy).min()) * _SCALE <= _FEET_PX
        out.append(_Stripe(full, length, width, np.median(lab[full > 0][:, 1:], axis=0), near))
    return out


def _behind_body(kept: list[_Stripe], out: np.ndarray) -> None:
    """白线从角色身后穿过去的那一截画面上看不见，按两头的直线补上；只有一头看得见就补到脚边。"""
    x0, y0, x1, y1 = (v / _SCALE for v in _BODY)
    edge = 8.0
    for s in kept:
        at, along = s.line()
        foot = at + along * float(np.dot(_FEET - at, along))
        if float(np.hypot(*(foot - _FEET))) > 24.0:
            continue
        pts = s.points()
        end = pts[int(np.argmin(np.hypot(*(pts - foot).T)))]
        if x0 - edge <= end[0] <= x1 + edge and y0 - edge <= end[1] <= y1 + edge:
            a, b = (tuple(int(v) for v in np.round(p)) for p in (end, foot))
            cv2.line(out, a, b, 255, max(3, round(s.width / _SCALE)))


def find_white_stripe(frame: np.ndarray, known: np.ndarray, skip: np.ndarray | None = None) -> np.ndarray:
    """frame 是 1280x720；known = 模型已经认出来的白线；skip = 不可能有白线的地方（水面、按钮）。返回要补上的白线。"""
    h, w = frame.shape[:2]
    found = _stripes(frame, skip)
    stripes = [s for s in found if s.length >= _LENGTH_MIN_PX]
    short = [s for s in found if s.length < _LENGTH_MIN_PX]
    if not stripes:
        return np.zeros((h, w), np.uint8)
    reach = cv2.resize(known, (w // _SCALE, h // _SCALE), interpolation=cv2.INTER_NEAREST)
    size = round(_JOIN_PX / _SCALE) | 1
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    kept = [s for s in stripes if s.near_feet]
    rest = [s for s in stripes if not s.near_feet]
    for s in kept:
        reach |= s.mask
    while rest:
        halo = cv2.dilate(reach, grow)
        joined = [s for s in rest if np.any(halo[s.mask > 0])]
        if not joined:
            break
        for s in joined:
            reach |= s.mask
        kept += joined
        rest = [s for s in rest if not any(s is j for j in joined)]
    if kept:
        color = np.median([s.color for s in kept], axis=0)

        def alike(s: _Stripe) -> bool:
            return float(np.abs(s.color - color).max()) <= _COLOR_DIFF

        kept += [s for s in rest if s.length >= _APART_LENGTH_PX and alike(s)]
        lines = [s.line() for s in kept]
        for s in short:
            mid = s.points().mean(axis=0)
            off = min(abs(float(np.dot(mid - at, (-d[1], d[0])))) for at, d in lines)
            if alike(s) and off * _SCALE <= _IN_LINE_PX:
                kept.append(s)
    else:
        kept = [s for s in rest if s.length >= _LONE_LENGTH_PX]
    out = np.zeros((h // _SCALE, w // _SCALE), np.uint8)
    for s in kept:
        out |= s.mask
    _behind_body(kept, out)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)


__all__ = ["find_white_stripe"]
