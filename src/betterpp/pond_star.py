"""认鱼塘拐角处的粉色星星地贴：沿白线走到贴了星星的拐角，就停下转一圈找鱼影。

夜里星星被灯光照得偏紫，和温泉水的颜色差不多，只看颜色分不开，所以要同时满足三样：
比周围一圈更偏粉、大小像一格地贴、外轮廓正好五个角。自己写的，MaaPetit 没有这一段。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from betterpp.tree.line_contour import _FORESHORTENING_Y
from betterpp.tree.vision import PLAYER_TILE_CENTER_XY

NEAR_PX = (80.0, 300.0)  # 拐角上的星星离脚大概这么远；再近是角色自己，再远多半是粉色的花
_CONTRAST = 14.0  # 比周围的 Lab a 值（偏粉的程度）至少高这么多
_AREA_PX = (380, 3200)
_WIDTH_PX = (26, 90)
_HEIGHT_PX = (16, 76)
_SOLIDITY = (0.62, 0.93)  # 五角星比它的外包多边形小一圈；圆的、方的接近 1
_FIVE_MIN = 0.07  # 轮廓半径里「一圈五个尖」那部分有多明显


def _five_pointed(contour: np.ndarray) -> bool:
    """轮廓到中心的距离绕一圈正好起伏五次。俯视时竖着被压扁了，先拉回来。"""
    pts = contour.reshape(-1, 2).astype(np.float64)
    pts[:, 1] /= _FORESHORTENING_Y
    m = cv2.moments(pts.astype(np.float32).reshape(-1, 1, 2))
    if m["m00"] <= 0:
        return False
    d = pts - (m["m10"] / m["m00"], m["m01"] / m["m00"])
    angle, radius = np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])
    order = np.argsort(angle)
    ring = np.interp(np.linspace(-np.pi, np.pi, 90, endpoint=False), angle[order], radius[order], period=2 * np.pi)
    waves = 2 * np.abs(np.fft.rfft(ring / ring.mean()))[:13] / len(ring)
    return bool(waves[5] >= _FIVE_MIN and waves[5] >= 1.3 * max(waves[3], waves[4], waves[6], waves[7]))


def find_stars(frame: np.ndarray) -> list[tuple[float, float]]:
    """画面（1280x720）里的粉色星星地贴中心，离脚近的在前。"""
    a = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2LAB)[:, :, 1]
    # 周围多偏粉：缩小了取中值，窗口比星星大一倍多，星星自己不影响它
    around = cv2.resize(cv2.medianBlur(cv2.resize(a, (320, 180), interpolation=cv2.INTER_AREA), 37), (1280, 720))
    mask = ((a.astype(np.float32) - around >= _CONTRAST) & (a >= 138)).astype(np.uint8)
    mask[:90] = 0  # 顶上一排按钮
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    found = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if not (_AREA_PX[0] <= area <= _AREA_PX[1] and _WIDTH_PX[0] <= w <= _WIDTH_PX[1]):
            continue
        if not _HEIGHT_PX[0] <= h <= _HEIGHT_PX[1]:
            continue
        solidity = area / max(1.0, cv2.contourArea(cv2.convexHull(contour)))
        if _SOLIDITY[0] <= solidity <= _SOLIDITY[1] and _five_pointed(contour):
            found.append((x + w / 2, y + h / 2))
    return sorted(found, key=star_distance)


def star_distance(star: tuple[float, float]) -> float:
    """星星离脚多远（按地面算，像素）。"""
    dx, dy = star[0] - PLAYER_TILE_CENTER_XY[0], star[1] - PLAYER_TILE_CENTER_XY[1]
    return math.hypot(dx, dy / _FORESHORTENING_Y)


def star_nearby(frame: np.ndarray) -> bool:
    return any(NEAR_PX[0] <= star_distance(s) <= NEAR_PX[1] for s in find_stars(frame))


__all__ = ["find_stars", "star_distance", "star_nearby"]
