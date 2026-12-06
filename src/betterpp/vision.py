"""星布谷地画面识别：对话框、对话选项、黑屏。

所有坐标按 2560x1440 量出，运行时按窗口宽度等比缩放（要求 16:9 窗口）。
颜色一律是 BGR（OpenCV 习惯）。

- 正在对话：底部那块米色对话框 + 左上角的土黄色名字牌 / 右上角引号水印。
- 选项：屏幕右侧一排深色（或金色）胶囊，用颜色 + 形状找。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np

BASE_W = 2560
BASE_H = 1440
ASSETS = Path(__file__).parent / "assets"

# 对话框底色：米色
CREAM_BGR = (212, 234, 236)
# 名字牌：土黄色
PLATE_BGR = (126, 192, 223)
# 普通选项胶囊：深炭色
OPTION_DARK_BGR = (42, 46, 53)
# 任务选项胶囊：金色
OPTION_GOLD_BGR = (106, 211, 244)
# 大世界交互提示左边那个「F」按键小方块的底色
KEY_ICON_BGR = (59, 73, 83)

# 对话框里不会出现文字的几条区域（x0, y0, x1, y1，2560x1440 坐标）
BOX_LEFT_STRIP = (690, 1100, 745, 1300)
BOX_TOP_STRIP = (1000, 1030, 1600, 1045)
# 名字牌左边一段（名字文字从 x≈760 开始）
PLATE_STRIP = (715, 995, 745, 1040)
# 对话框中心，「点击对话框」推进时点这里
BOX_CENTER = (1280, 1220)
# 选项出现的范围：屏幕右侧
OPTION_ROI = (1500, 120, 2560, 1000)

# 大世界界面的标志（对话时都隐藏）。对话框收起的那几帧，对话框还在、这些已经出来了，
# 这时候已经回到大世界，不能再按推进键（按 F 会又跟 NPC 搭话）。
# 左上角手机图标（「Esc」那个），模板取自 2560x1440 画面 (72, 22)
HUD_PHONE_ROI = (0, 0, 320, 220)
HUD_PHONE_THRESHOLD = 0.7
# 交互提示左边的「F」按键图标
KEY_F_ROI = (1400, 300, 2500, 1200)
KEY_F_THRESHOLD = 0.8


@dataclass(frozen=True)
class Rect:
    """矩形，坐标是当前画面的像素坐标。"""

    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


@dataclass(frozen=True)
class DialogueOption:
    """一个对话选项胶囊。"""

    rect: Rect
    gold: bool  # 金色 = 任务相关选项


def scale_of(frame: np.ndarray) -> float:
    """当前画面相对 2560 宽度的缩放比例。"""
    return frame.shape[1] / BASE_W


def _scaled_box(frame: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    s = scale_of(frame)
    x0, y0, x1, y1 = box
    return round(x0 * s), round(y0 * s), max(round(x1 * s), round(x0 * s) + 1), max(round(y1 * s), round(y0 * s) + 1)


def scaled_point(frame: np.ndarray, point: tuple[int, int]) -> tuple[int, int]:
    s = scale_of(frame)
    return round(point[0] * s), round(point[1] * s)


def color_ratio(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    bgr: tuple[int, int, int],
    tol: int,
) -> float:
    """区域里颜色与 bgr 每个通道相差都不超过 tol 的像素占比。"""
    x0, y0, x1, y1 = _scaled_box(frame, box)
    roi = frame[y0:y1, x0:x1].astype(np.int16)
    if roi.size == 0:
        return 0.0
    diff = np.abs(roi - np.array(bgr, dtype=np.int16)).max(axis=2)
    return float((diff <= tol).mean())


@dataclass(frozen=True)
class DialogueState:
    """一帧画面的对话识别结果。"""

    in_dialogue: bool
    box_ratio: float
    plate_ratio: float
    world_ui: bool  # 大世界界面已经出来了（对话框正在收起）
    options: list[DialogueOption]


@cache
def _template(name: str, scale: float) -> np.ndarray:
    """读 assets 里按 2560 宽量的模板，缩放到当前画面大小。"""
    tpl = cv2.imdecode(np.fromfile(ASSETS / name, dtype=np.uint8), cv2.IMREAD_COLOR)
    if abs(scale - 1) > 1e-3:
        size = (max(4, round(tpl.shape[1] * scale)), max(4, round(tpl.shape[0] * scale)))
        tpl = cv2.resize(tpl, size, interpolation=cv2.INTER_AREA)
    return tpl


def _match(frame: np.ndarray, name: str, box: tuple[int, int, int, int]) -> float:
    """在 box 区域里找模板，返回最高匹配分（TM_CCOEFF_NORMED）。"""
    tpl = _template(name, round(scale_of(frame), 4))
    x0, y0, x1, y1 = _scaled_box(frame, box)
    roi = frame[y0:y1, x0:x1]
    if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
        return 0.0
    return float(cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED).max())


def world_ui_visible(frame: np.ndarray) -> bool:
    """左上角手机图标或「F」交互提示出现了 → 已经回到大世界。"""
    return (
        _match(frame, "hud_phone.png", HUD_PHONE_ROI) >= HUD_PHONE_THRESHOLD
        or _match(frame, "key_f.png", KEY_F_ROI) >= KEY_F_THRESHOLD
    )


def is_dialogue_box(frame: np.ndarray) -> tuple[bool, float, float]:
    """底部米色对话框 + 名字牌都在 → 正在对话。

    返回 (是否在对话, 对话框米色占比, 名字牌颜色占比)。
    """
    left = color_ratio(frame, BOX_LEFT_STRIP, CREAM_BGR, 14)
    top = color_ratio(frame, BOX_TOP_STRIP, CREAM_BGR, 14)
    plate = color_ratio(frame, PLATE_STRIP, PLATE_BGR, 16)
    box = min(left, top)
    return box >= 0.9 and plate >= 0.6, box, plate


def find_options(frame: np.ndarray) -> list[DialogueOption]:
    """在屏幕右侧找对话选项胶囊，按从上到下排序（第一个就是最上面的）。"""
    s = scale_of(frame)
    x0, y0, x1, y1 = _scaled_box(frame, OPTION_ROI)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return []
    found: list[DialogueOption] = []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi16 = roi.astype(np.int16)
    # 胶囊是不透明的纯色块（实测深色胶囊内部就是 (42,46,53)），容差收紧到 6，
    # 人物的深色裤腿、背景暗处都对不上，不会和胶囊连成一块。金色胶囊还没实测过，容差放宽些。
    for bgr, tol, gold in ((OPTION_DARK_BGR, 6, False), (OPTION_GOLD_BGR, 14, True)):
        diff = np.abs(roi16 - np.array(bgr, dtype=np.int16)).max(axis=2)
        mask = (diff <= tol).astype(np.uint8) * 255
        # 胶囊里有文字，只做横向闭运算把字的空洞填上。
        # 不能纵向闭：两个选项上下只隔约 20px，纵向一闭就粘成一块了。
        k = max(3, round(61 * s)) | 1
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
        # 实测胶囊高 93-96px；最短的选项（「嗯。」）大约 135px 宽，所以宽度下限放到 110
        for x, y, w, h in _horizontal_bands(closed, min_w=round(110 * s)):
            if not (70 * s <= h <= 140 * s) or w < 1.2 * h:
                continue
            # 胶囊左对齐在 x≈1730，不会贴着搜索区域左边：贴左边的是画面里的东西。
            # 右边不判断：选项文字很长（英文客户端）时胶囊可以一直伸到屏幕右边。
            if x <= 1:
                continue
            # 原始掩码（不含闭运算）在框内的占比：胶囊是实心色块，文字占不了多少
            fill = float((mask[y : y + h, x : x + w] > 0).mean())
            if fill < 0.55:
                continue
            # 胶囊里一定有字：深色胶囊是浅色字，金色胶囊是深色字
            text = gray[y : y + h, x : x + w]
            text_ratio = float((text < 90).mean() if gold else (text > 170).mean())
            if text_ratio < 0.01:
                continue
            rect = Rect(x + x0, y + y0, w, h)
            if _has_key_icon(frame, rect):
                continue
            found.append(DialogueOption(rect, gold))
    found.sort(key=lambda o: o.rect.y)
    return found


def _horizontal_bands(mask: np.ndarray, min_w: int) -> list[tuple[int, int, int, int]]:
    """逐行找最长的一段连续色块，长度够 min_w 的行连起来算一个胶囊。

    不用轮廓：人物的深色裤腿会和下面那个选项连成一块，轮廓框就变得又高又大。
    裤腿是竖着的窄条，单看一行它很短，按行找就能把它排除掉。
    返回 [(x, y, w, h)]，坐标相对 mask。
    """
    rows: list[tuple[int, int, int]] = []  # (y, 起点, 终点)
    for y in range(mask.shape[0]):
        line = mask[y] > 0
        if line.sum() < min_w:
            continue
        padded = np.concatenate(([False], line, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        starts, ends = edges[0::2], edges[1::2]
        i = int(np.argmax(ends - starts))
        if ends[i] - starts[i] >= min_w:
            rows.append((y, int(starts[i]), int(ends[i])))

    bands: list[list[tuple[int, int, int]]] = []
    for row in rows:
        last = bands[-1][-1] if bands else None
        # 和上一行紧挨着、横向有重叠 → 同一个胶囊
        if last is not None and row[0] - last[0] <= 2 and row[1] < last[2] and last[1] < row[2]:
            bands[-1].append(row)
        else:
            bands.append([row])

    result: list[tuple[int, int, int, int]] = []
    for band in bands:
        x0 = int(np.median([r[1] for r in band]))
        x1 = int(np.median([r[2] for r in band]))
        # 胶囊两头是圆的，短胶囊（「嗯。」）靠上靠下的行不够 min_w，按行数算高度会偏小。
        # 从这一段的上下边沿往外，沿胶囊中间那一列把圆角部分补上（那里没有字，是纯色块）。
        col = mask[:, (x0 + x1) // 2] > 0
        y0, y1 = band[0][0], band[-1][0] + 1
        while y0 > 0 and col[y0 - 1]:
            y0 -= 1
        while y1 < mask.shape[0] and col[y1]:
            y1 += 1
        result.append((x0, y0, x1 - x0, y1 - y0))
    return result


def _has_key_icon(frame: np.ndarray, rect: Rect) -> bool:
    """胶囊左边紧挨着一个「F」按键小方块 → 是大世界的交互提示（查看 / NPC 名字），不是对话选项。

    对话框收起的那一瞬间，对话框和交互提示会同时出现在画面上，不排除会误点「查看」。
    """
    s = scale_of(frame)
    cx, cy = rect.x - round(36 * s), rect.y + rect.h // 2
    half = max(2, round(14 * s))
    x0, y0 = max(cx - half, 0), max(cy - half, 0)
    roi = frame[y0 : cy + half, x0 : cx + half].astype(np.int16)
    if roi.size == 0:
        return False
    diff = np.abs(roi - np.array(KEY_ICON_BGR, dtype=np.int16)).max(axis=2)
    return float((diff <= 12).mean()) >= 0.3


def analyze(frame: np.ndarray) -> DialogueState:
    """识别一帧画面：是否在对话、有哪些选项。"""
    has_box, box, plate = is_dialogue_box(frame)
    world_ui = has_box and world_ui_visible(frame)
    in_dialogue = has_box and not world_ui
    options = find_options(frame) if in_dialogue else []
    return DialogueState(in_dialogue, box, plate, world_ui, options)


def black_ratio(frame: np.ndarray) -> float:
    """画面中间三分之一的纯黑像素占比。"""
    h = frame.shape[0]
    mid = cv2.cvtColor(frame[h // 3 : h * 2 // 3], cv2.COLOR_BGR2GRAY)
    return float((mid == 0).mean())
