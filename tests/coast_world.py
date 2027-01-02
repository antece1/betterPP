"""模拟海岸：一张俯视地图（海、木板、挡路的东西），按键走路、鼠标转向，截图和分割结果都从地图上转出来。

量的是巡逻的走法（会不会绕着木板转、能不能回到海边），不是识别准不准。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

SPEED = 260.0  # 俯视画面里每秒走多少像素
PX_PER_90 = 720.0  # 鼠标横移多少转 90 度
MOVES = {0x57: (0.0, 1.0), 0x53: (0.0, -1.0), 0x41: (-1.0, 0.0), 0x44: (1.0, 0.0)}


class CoastWorld:
    def __init__(self, size: tuple[int, int], start: tuple[float, float], yaw_deg: float = 0.0) -> None:
        w, h = size
        self.sea = np.zeros((h, w), np.uint8)
        self.pier = np.zeros((h, w), np.uint8)
        self.solid = np.zeros((h, w), np.uint8)
        rng = np.random.default_rng(7)
        coarse = rng.integers(60, 200, (h // 12, w // 12, 3), dtype=np.uint8)
        self.ground = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
        self.x, self.y = start
        self.yaw = math.radians(yaw_deg)  # 0 = 朝上，顺时针为正
        self.t = 100.0
        self.down: set[int] = set()
        self.trail: list[tuple[float, float, float]] = []

    # ------------------------------------------------------------ 时钟 + 走路

    def clock(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        left = max(1e-6, float(seconds))  # 至少走一点，免得等的人因为浮点误差一直等不完
        while left > 1e-9:
            dt = min(0.05, left)
            left -= dt
            self.t += dt
            side = sum(MOVES[k][0] for k in self.down if k in MOVES)
            ahead = sum(MOVES[k][1] for k in self.down if k in MOVES)
            norm = math.hypot(side, ahead)
            if norm < 1e-6:
                continue
            side, ahead = side / norm * SPEED * dt, ahead / norm * SPEED * dt
            s, c = math.sin(self.yaw), math.cos(self.yaw)
            nx, ny = self.x + ahead * s + side * c, self.y - ahead * c + side * s
            if not self._blocked(nx, ny):
                self.x, self.y = nx, ny
            elif not self._blocked(nx, self.y):
                self.x = nx
            elif not self._blocked(self.x, ny):
                self.y = ny
        self.trail.append((self.t, self.x, self.y))

    def _blocked(self, x: float, y: float) -> bool:
        h, w = self.sea.shape
        xi, yi = round(x), round(y)
        return not (0 <= xi < w and 0 <= yi < h) or bool(self.sea[yi, xi] or self.solid[yi, xi])

    # ------------------------------------------------------------ 画面

    def _view(self, layer: np.ndarray, flags: int) -> np.ndarray:
        s, c = math.sin(self.yaw), math.cos(self.yaw)
        # 画面 (u, v) → 地图：角色在 (640, 420)，画面上方是朝向
        m = np.array([[c, -s, self.x - 640 * c + 420 * s], [s, c, self.y - 640 * s - 420 * c]], np.float64)
        return cv2.warpAffine(layer, m, (1280, 720), flags=flags | cv2.WARP_INVERSE_MAP)

    def masks(self) -> tuple[np.ndarray, np.ndarray]:
        return self._view(self.sea, cv2.INTER_NEAREST), self._view(self.pier, cv2.INTER_NEAREST)

    def sea_distance(self) -> float:
        """离最近的海多远（像素）。"""
        ys, xs = np.nonzero(self.sea[::4, ::4])
        return float(np.hypot(xs * 4 - self.x, ys * 4 - self.y).min())

    # ------------------------------------------------------------ FishIO

    def grab(self) -> np.ndarray | None:
        self.sleep(0.03)
        return self._view(self.ground, cv2.INTER_LINEAR)

    def press_key(self, vk: int) -> bool:
        return True

    def hold_key(self, vk: int, seconds: float) -> bool:
        self.down.add(vk)
        self.sleep(seconds)
        self.down.discard(vk)
        return True

    def key_down(self, vk: int) -> bool:
        self.down.add(vk)
        return True

    def key_up(self, vk: int) -> None:
        self.down.discard(vk)

    def move_relative(self, dx: int, dy: int) -> bool:
        self.yaw += math.radians(dx / PX_PER_90 * 90.0)
        return True

    def left_down(self) -> bool:
        return True

    def left_up(self) -> None:
        pass

    def click(self, x: int, y: int) -> bool:
        return True

    def release_all(self) -> None:
        self.down.clear()
