# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/navigation/map_session.py 里用到的部分。代码没改，只把 import 换成了 BetterPP 的。
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from betterpp.maapetit.shims import Frame

# 基于 1280x720 实机《星布谷地》大地图截图校准的 ROI 常量。
MAP_HEADER_ROI = (900, 12, 260, 72)  # "区域负荷显示"
MAP_TABS_ROI = (50, 500, 440, 88)  # "友邻" | "设施" | "房屋"


def is_map_overlay_frame(bgr: Frame) -> bool:
    """判断画面是否为打开的大地图（M）界面，避免把大地图底图或外海误当 3D 场景。

    直接内联自 `river_vision.py:23-60`，消除上游仓库无 `river_vision` 模块的断链懒导入。
    要求底栏主色紧贴游戏大地图纯深灰 UI 条（`BGR≈(59, 64, 65) ± 8` 且 `R >= B`），
    `near_ui` 占比 `>= 0.72`、区域内 V 通道标准差 `<= 3.5`、4 邻域拉普拉斯平滑占比 `>= 0.85`。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return False
    fh, fw = bgr.shape[:2]
    y0, y1 = int(fh * 0.91), max(int(fh * 0.91) + 1, int(fh * 0.98))
    # 21:9 下底栏按左/右/居中三种锚点落在不同横向位置，取三者交集（画面中央 37%..63%）即可
    # 稳定采到底栏纯灰条，同时 16:9 下仍完全落在底栏内部。
    x0, x1 = int(fw * 0.37), max(int(fw * 0.37) + 1, int(fw * 0.63))
    bar = bgr[y0:y1, x0:x1]
    if bar.size == 0:
        return False
    hsv_b = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    dark_flat = (hsv_b[:, :, 1] <= 55) & (hsv_b[:, :, 2] >= 25) & (hsv_b[:, :, 2] <= 88)
    if float(np.mean(dark_flat)) < 0.68:
        return False
    bb = bar[:, :, 0].astype(np.int16)
    bg = bar[:, :, 1].astype(np.int16)
    br = bar[:, :, 2].astype(np.int16)
    near_ui = (np.abs(bb - 59) <= 8) & (np.abs(bg - 64) <= 8) & (np.abs(br - 65) <= 8) & (br >= bb)
    if float(np.mean(near_ui)) < 0.72:
        return False
    # 仅在 near_ui 像素内统计方差与平滑度，避免底栏白字/图标拉高整条 stdV。
    if float(np.std(hsv_b[:, :, 2][near_ui])) > 3.5:
        return False
    gray_b = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY)
    # 4 邻域 ksize=1 拉普拉斯可识别 1px 棋盘格纹理（ksize=3 对角核对其失明）。
    lap_b = np.abs(cv2.Laplacian(gray_b, cv2.CV_32F, ksize=1))
    return float(np.mean(lap_b[near_ui] <= 2.5)) >= 0.85


def _default_overlay_fn(frame: Any) -> bool:
    """底栏像素快检默认入口，保留单测 patch 锚点。"""
    return bool(is_map_overlay_frame(frame))


def is_map_open(runtime: Any, frame: Frame | None) -> bool:
    """通过顶部标题或底部页签 OCR 明确确认当前画面处于 `M` 大地图界面。"""
    # 守卫 frame is None，避免 Runtime.ocr 在空帧时隐式触发二次 capture() 或假桩抛错。
    if frame is None:
        return False
    if runtime.find_text(("区域负荷显示", "区域负荷"), roi=MAP_HEADER_ROI, frame=frame) is not None:
        return True
    return runtime.find_text(("友邻", "设施", "房屋"), roi=MAP_TABS_ROI, frame=frame) is not None


def is_map_blocking(
    runtime: Any,
    frame: Any,
    *,
    is_map_open_fn: Callable[[Any, Any], bool] | None = None,
    overlay_fn: Callable[[Any], bool] | None = None,
) -> bool:
    """只读守卫：判断 `frame` 是否为阻塞钓鱼交互的全屏 `M` 大地图遮罩。"""
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[0] < 360
        or frame.shape[1] < 640
        or int(frame.max()) <= 0
    ):
        return False
    ov_chk = _default_overlay_fn if overlay_fn is None else overlay_fn
    if not ov_chk(frame):
        return False
    if callable(getattr(runtime, "find_text", None)):
        open_chk = is_map_open if is_map_open_fn is None else is_map_open_fn
        return bool(open_chk(runtime, frame))
    return True
