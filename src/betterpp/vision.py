"""星布谷地画面识别：对话框、对话选项、黑屏、大世界的交互提示（「F 拾取」等）。

所有坐标按 2560x1440 量出，运行时按窗口宽度等比缩放（要求 16:9 窗口）。
颜色一律是 BGR（OpenCV 习惯）。

- 正在对话：底部那块米色对话框 + 左上角的土黄色名字牌 / 右上角引号水印。
- 选项：屏幕右侧一排深色（或金色）胶囊，用颜色 + 形状找。
- 交互提示：大世界里靠近物品 / NPC 时，屏幕中间偏右出现一排深色胶囊，当前选中的那条左边有个「F」图标。
  拾取提示和「查看」、NPC 名字长得一样，只有文字不同，所以先找「F」图标，再看它右边的文字是不是「拾取」。
- 没有名字牌的气泡：新捕获的提示（「抓到了！」「上钩了！」「网到了！第一次…」）、角色自言自语，
  和对话框一模一样，只是没有左上角的名字牌，也不会有选项。按推进键关掉。
- 开始界面：底部中间一行黄字按钮「• 开始游戏 •」，点了以后下载 / 加载数据，然后同一个位置换成「• 进入游戏 •」。
- 络米足迹：手机菜单里的图标、页面上的两个标签、能领的亮黄色卡片、橙色礼物图标（见文件末尾那一段）。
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
# 对话框中间写字的区域（没有名字牌的气泡用它判断字出来没有）
BOX_TEXT_AREA = (800, 1120, 1760, 1330)
# 字出来了：这块区域里非米色像素（字）的占比。空气泡 0，刚打出一两个字约 0.01，一整句 0.07-0.10
BUBBLE_TEXT_MIN_RATIO = 0.02
# 对话框中心，「点击对话框」推进时点这里
BOX_CENTER = (1280, 1220)
# 选项出现的范围：屏幕右侧
OPTION_ROI = (1500, 120, 2560, 1000)

# 大世界界面的标志（对话时都隐藏）。对话框收起的那几帧，对话框还在、这些已经出来了，
# 这时候已经回到大世界，不能再按推进键（按 F 会又跟 NPC 搭话）。
# 左上角手机图标（「Esc」那个）。模板取自 2560x1440 画面 (42, 24)，带透明通道：只比「Esc」胶囊的下半截和手机的
# 左、右、下边框。手机屏幕里的图案会换（以前是星星，后来是黄色笑脸），右上角的礼物角标有时有有时没有，
# 周围的天空 / 雪地颜色也一直变，这些都不比（以前把星星图案和背景一起比，换了图案、背景亮的时候只有 0.6）。
# 模板不带胶囊上半截：界面出来时会从上往下滑，手机图标会比平时高出二十来像素。
# 录下的 1818 帧 + 测试截图：大世界 0.97 以上（640 宽的小窗口 0.87），其他画面都不到 0.7
HUD_PHONE_ROI = (0, 0, 320, 220)
HUD_PHONE_THRESHOLD = 0.8
# 交互提示左边的「F」按键图标。模板只取按键方块里面（36x30，2560 画面里左上角在 (1682, 872)），
# 不带方块外的背景：带上背景的话分数随地面颜色变，草地上只有 0.5-0.8。只取里面时，
# 录下的 28 帧交互提示都在 0.96 以上，其他画面最高 0.74。
KEY_F_ROI = (1400, 300, 2500, 1200)
KEY_F_THRESHOLD = 0.88

# ---- 交互提示（「F 拾取」）。偏移都是相对「F」模板左上角，按 2560x1440 量。
# 「F」图标只会出现在这一竖条里（实测在 x 1682，y 随选中的那一条上下移动）
PROMPT_COLUMN = (1620, 200, 1780, 1300)
# 「拾取」两个字的模板（110x56），左上角在 F 的 (+98, -12)。胶囊是不透明的，字在什么背景上都一模一样：
# 「拾取」1.0，「查看」0.65，「格连」0.73，「艾莎莎尼」0.49
PICK_TEXT_OFFSET = (98, -12)
PICK_TEXT_THRESHOLD = 0.9
# 「拾取」左边那段空的胶囊（用来确认 F 右边确实是一条交互提示），以及整条提示的文字区域
PROMPT_PILL_SAMPLE = (68, 3, 93, 28)
PROMPT_TEXT_BOX = (98, -12, 458, 44)
# 「拾取」后面还有没有字（「拾取雪球」这种）：两个字的提示到 F+192 就结束了
PROMPT_EXTRA_TEXT_BOX = (204, -3, 438, 35)

# ---- 开始界面的按钮。两个文字模板都是 172x50，2560 画面里左上角在 (1194, 1150)。
# 录下的开始界面上都是 1.00（1080p 0.96），别的画面（加载、黑屏、大世界）最高 0.68
TITLE_BUTTON_ROI = (1050, 1050, 1510, 1300)
TITLE_BUTTONS = {"start_game.png": "开始游戏", "enter_game.png": "进入游戏"}
TITLE_BUTTON_THRESHOLD = 0.85
# 模板匹配只看明暗变化不看亮度：画面整体变暗（弹窗的半透明黑底、淡入淡出）时分数照样是 1。
# 所以再数一下按钮里亮黄色的像素，至少要有模板的这么多倍才算按钮真的露在外面、能点
TITLE_BUTTON_YELLOW_RATIO = 0.6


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
    return _match_at(frame, name, _scaled_box(frame, box))[0]


def _match_at(frame: np.ndarray, name: str, px_box: tuple[int, int, int, int]) -> tuple[float, tuple[int, int]]:
    """在 px_box（当前画面像素坐标）里找模板，返回 (最高分, 最高分处模板左上角的画面坐标)。"""
    tpl = _template(name, round(scale_of(frame), 4))
    h, w = frame.shape[:2]
    x0, y0 = max(px_box[0], 0), max(px_box[1], 0)
    x1, y1 = min(px_box[2], w), min(px_box[3], h)
    roi = frame[y0:y1, x0:x1]
    if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
        return 0.0, (0, 0)
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED))
    return float(score), (x + x0, y + y0)


@cache
def _masked_template(name: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """读带透明通道的模板，返回 (图, 要比的像素)：透明的地方不比。缩放跟 _template 一样。"""
    tpl = cv2.imdecode(np.fromfile(ASSETS / name, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    img, mask = tpl[:, :, :3], tpl[:, :, 3]
    if abs(scale - 1) > 1e-3:
        size = (max(4, round(img.shape[1] * scale)), max(4, round(img.shape[0] * scale)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(img), mask


def _masked_match(frame: np.ndarray, name: str, box: tuple[int, int, int, int]) -> float:
    """在 box 区域里找带透明通道的模板，只比不透明的像素，返回最高匹配分（TM_CCOEFF_NORMED）。"""
    img, mask = _masked_template(name, round(scale_of(frame), 4))
    x0, y0, x1, y1 = _scaled_box(frame, box)
    roi = frame[max(y0, 0) : y1, max(x0, 0) : x1]
    if roi.shape[0] < img.shape[0] or roi.shape[1] < img.shape[1]:
        return 0.0
    result = cv2.matchTemplate(roi, img, cv2.TM_CCOEFF_NORMED, mask=mask)
    # 区域里颜色完全一样（黑屏）时分母是 0，结果是 nan / inf；几乎一样时分母很小，会算出大于 1 的分：都算没找到
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    result[result > 1.001] = 0.0
    return float(result.max())


def hud_phone_visible(frame: np.ndarray) -> bool:
    """大世界左上角的手机图标（「Esc」那个）在。"""
    return _masked_match(frame, "hud_phone.png", HUD_PHONE_ROI) >= HUD_PHONE_THRESHOLD


def world_ui_visible(frame: np.ndarray) -> bool:
    """左上角手机图标或「F」交互提示出现了 → 已经回到大世界。"""
    return hud_phone_visible(frame) or _match(frame, "key_f.png", KEY_F_ROI) >= KEY_F_THRESHOLD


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


@dataclass(frozen=True)
class NamelessBubble:
    """没有名字牌的米色气泡（新捕获提示 / 自言自语）。"""

    text_ratio: float  # 气泡中间字的像素占比

    @property
    def has_text(self) -> bool:
        """字已经开始出来了（气泡刚弹出时是空的，那时候按键没用）。"""
        return self.text_ratio >= BUBBLE_TEXT_MIN_RATIO


def find_nameless_bubble(frame: np.ndarray) -> NamelessBubble | None:
    """底部有米色气泡、但没有名字牌，并且大世界界面没出来（气泡正在收起时不算）→ 返回气泡；否则 None。"""
    left = color_ratio(frame, BOX_LEFT_STRIP, CREAM_BGR, 14)
    top = color_ratio(frame, BOX_TOP_STRIP, CREAM_BGR, 14)
    if min(left, top) < 0.9 or color_ratio(frame, PLATE_STRIP, PLATE_BGR, 16) >= 0.2:
        return None
    if world_ui_visible(frame):
        return None
    x0, y0, x1, y1 = _scaled_box(frame, BOX_TEXT_AREA)
    roi = frame[y0:y1, x0:x1].astype(np.int16)
    ink = np.abs(roi - np.array(CREAM_BGR, dtype=np.int16)).max(axis=2) > 35
    return NamelessBubble(float(ink.mean()))


@dataclass(frozen=True)
class InteractPrompt:
    """大世界里当前选中的交互提示（左边带「F」图标的那一条）。"""

    key: Rect  # 「F」图标
    text_rect: Rect  # 整条提示的文字区域（给 OCR 读）
    pick_score: float  # 文字和「拾取」模板的匹配分
    pick: bool  # 文字开头是「拾取」
    extra_text: bool  # 「拾取」后面还有字（「拾取雪球」这种），要读出来才知道是什么


def find_interact_prompt(frame: np.ndarray) -> InteractPrompt | None:
    """找当前选中的交互提示；没有「F」图标（不在大世界、附近没东西）时返回 None。

    只看选中的那一条：按 F 只会对它起作用。叠在下面、没选中的几条（半透明、没有 F）不管。
    """
    s = scale_of(frame)
    score, (fx, fy) = _match_at(frame, "key_f.png", _scaled_box(frame, PROMPT_COLUMN))
    if score < KEY_F_THRESHOLD:
        return None

    def box(offset: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return (
            fx + round(offset[0] * s),
            fy + round(offset[1] * s),
            fx + max(round(offset[2] * s), round(offset[0] * s) + 1),
            fy + max(round(offset[3] * s), round(offset[1] * s) + 1),
        )

    # F 右边要真的是一条不透明的深色胶囊（防止别的界面上碰巧有个「F」按键图标）
    x0, y0, x1, y1 = box(PROMPT_PILL_SAMPLE)
    pill = frame[max(y0, 0) : y1, max(x0, 0) : x1].astype(np.int16)
    if pill.size == 0:
        return None
    pill_ratio = float((np.abs(pill - np.array(OPTION_DARK_BGR, dtype=np.int16)).max(axis=2) <= 8).mean())
    if pill_ratio < 0.8:
        return None

    tpl = _template("pick_text.png", round(s, 4))
    tx, ty = fx + round(PICK_TEXT_OFFSET[0] * s), fy + round(PICK_TEXT_OFFSET[1] * s)
    m = round(10 * s) + 2  # F 和字的相对位置有一两个像素的误差，搜索范围放宽一点
    pick_score, _ = _match_at(frame, "pick_text.png", (tx - m, ty - m, tx + tpl.shape[1] + m, ty + tpl.shape[0] + m))
    pick = pick_score >= PICK_TEXT_THRESHOLD

    # 「拾取」后面那一段有没有浅色的字
    x0, y0, x1, y1 = box(PROMPT_EXTRA_TEXT_BOX)
    extra = cv2.cvtColor(frame[max(y0, 0) : y1, max(x0, 0) : x1], cv2.COLOR_BGR2GRAY)
    extra_text = extra.size > 0 and float((extra > 150).mean()) >= 0.02

    x0, y0, x1, y1 = box(PROMPT_TEXT_BOX)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    return InteractPrompt(
        key=Rect(fx, fy, round(36 * s), round(30 * s)),
        text_rect=Rect(x0, y0, x1 - x0, y1 - y0),
        pick_score=pick_score,
        pick=pick,
        extra_text=extra_text,
    )


def black_ratio(frame: np.ndarray) -> float:
    """画面中间三分之一的纯黑像素占比。"""
    h = frame.shape[0]
    mid = cv2.cvtColor(frame[h // 3 : h * 2 // 3], cv2.COLOR_BGR2GRAY)
    return float((mid == 0).mean())


@dataclass(frozen=True)
class TitleButton:
    """开始界面底部的「开始游戏」/「进入游戏」按钮。"""

    text: str
    rect: Rect
    score: float


def _yellow_ratio(img: np.ndarray) -> float:
    """按钮文字那种亮黄色（BGR 约 (55, 213, 250)）的像素占比。"""
    b, g, r = img[..., 0].astype(np.int16), img[..., 1].astype(np.int16), img[..., 2].astype(np.int16)
    return float(((r > 220) & (g > 170) & (b < 120)).mean())


def find_title_button(frame: np.ndarray) -> TitleButton | None:
    """找开始界面的按钮；不在开始界面、按钮还没出来、或者被弹窗压暗了时返回 None。"""
    best: TitleButton | None = None
    px_box = _scaled_box(frame, TITLE_BUTTON_ROI)
    scale = round(scale_of(frame), 4)
    for name, text in TITLE_BUTTONS.items():
        score, (x, y) = _match_at(frame, name, px_box)
        if score < TITLE_BUTTON_THRESHOLD or (best is not None and score <= best.score):
            continue
        tpl = _template(name, scale)
        patch = frame[y : y + tpl.shape[0], x : x + tpl.shape[1]]
        if _yellow_ratio(patch) < TITLE_BUTTON_YELLOW_RATIO * _yellow_ratio(tpl):
            continue
        best = TitleButton(text, Rect(x, y, tpl.shape[1], tpl.shape[0]), score)
    return best


def in_game(frame: np.ndarray) -> bool:
    """已经进到游戏里了：大世界界面（左上角手机 / F 交互提示）或者正在对话。

    刚进游戏时经常直接是一段对话，这时手机图标是藏起来的，所以对话框也算。
    """
    return is_dialogue_box(frame)[0] or world_ui_visible(frame)


# ------------------------------------------------------------ 络米足迹
# 按 Esc 出来的手机菜单里有「络米足迹」，打开后是一个全屏页面：左上角「常驻」「每日」两个标签，右上角关闭的 X。
# 能领奖励的地方都有一样的橙色圆形礼物图标：标签和左边栏的小角标、常驻页右下角的大按钮、每日页 400 气泡上的角标。

# 手机菜单里「络米足迹」四个字（找到字就点它上面的图标）
PHONE_ROI = (100, 250, 1100, 1300)
FOOTPRINT_LABEL_THRESHOLD = 0.85
FOOTPRINT_ICON_ABOVE_LABEL = 93  # 图标中心在文字中心上面多少像素
# 络米足迹页面右上角的关闭按钮
CLOSE_X_ROI = (2250, 0, 2560, 200)
CLOSE_X_THRESHOLD = 0.8
# 两个标签的中心（点它切换）：选中的是黄色，没选中的是深灰绿色
TAB_RESIDENT = (275, 81)
TAB_DAILY = (666, 81)
# 看标签颜色的点：标签里没有字、也没有礼物角标的地方（中心有字，取到字的笔画颜色就不准了）
TAB_RESIDENT_SAMPLE = (180, 81)
TAB_DAILY_SAMPLE = (560, 81)
# 「常驻」标签右上角的礼物角标：常驻里还有能领的
RESIDENT_BADGE_ROI = (400, 0, 510, 95)
# 常驻页：能领的卡片是亮黄色（饱和度比普通米色卡片高一截）。上面标签栏、左边分类栏不算
CARD_AREA = (340, 220, 2560, 1440)
CARD_MIN_SIZE = (300, 160)  # 卡片下半截露在屏幕外时也要认得出
CARD_MIN_AREA = 40000
# 常驻页右下角「跳到下一个能领的卡片」的大礼物按钮（当前分类领完、别的分类还有能领的才出现）
JUMP_GIFT_ROI = (2200, 1150, 2560, 1440)
JUMP_GIFT_DIAMETER = (70, 120)
# 常驻页左边的分类栏：分组（大图标，比如斧头）下面是分类（小图标，01 02 …），有能领的就带礼物角标。
# 角标在图标右上角：分类的角标 x 约 176，分组的约 232（2560 宽）
SIDEBAR_ROI = (0, 130, 330, 1440)
SIDEBAR_CHILD_MAX_X = 205
CHILD_ICON_OFFSET = (-43, 35)  # 角标中心 → 分类图标中心
HEADER_ICON_OFFSET = (-75, 47)  # 角标中心 → 分组图标中心
# 当前选中的分组图标底色是黄色
SELECTED_HEADER_YELLOW = 0.35
# 每日页：400 气泡上的礼物角标（顶部标签上的角标不算）
DAILY_GIFT_ROI = (1100, 200, 2560, 1300)
DAILY_GIFT_DIAMETER = (30, 75)


def footprint_entry(frame: np.ndarray) -> tuple[int, int] | None:
    """手机菜单开着时，返回「络米足迹」图标的中心；没看到返回 None。"""
    score, (x, y) = _match_at(frame, "footprint_label.png", _scaled_box(frame, PHONE_ROI))
    if score < FOOTPRINT_LABEL_THRESHOLD:
        return None
    tpl = _template("footprint_label.png", round(scale_of(frame), 4))
    s = scale_of(frame)
    return x + tpl.shape[1] // 2, round(y + tpl.shape[0] / 2 - FOOTPRINT_ICON_ABOVE_LABEL * s)


def _tab_color(frame: np.ndarray, point: tuple[int, int]) -> str:
    """标签中心的颜色："yellow"（选中）、"dark"（没选中）或 "other"。"""
    x, y = scaled_point(frame, point)
    r = max(1, round(4 * scale_of(frame)))
    patch = frame[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1].reshape(-1, 3)
    if patch.size == 0:
        return "other"
    b, g, red = np.median(patch, axis=0)
    if red > 190 and g > 150 and b < 140:
        return "yellow"
    if red < 150 and g < 150 and b < 140:
        return "dark"
    return "other"


def footprint_tab(frame: np.ndarray) -> str | None:
    """在络米足迹页面里时返回选中的标签 "resident"（常驻）/ "daily"（每日），不在返回 None。"""
    if _match(frame, "close_x.png", CLOSE_X_ROI) < CLOSE_X_THRESHOLD:
        return None
    tabs = (_tab_color(frame, TAB_RESIDENT_SAMPLE), _tab_color(frame, TAB_DAILY_SAMPLE))
    if tabs == ("yellow", "dark"):
        return "resident"
    if tabs == ("dark", "yellow"):
        return "daily"
    return None


def close_button(frame: np.ndarray) -> tuple[int, int]:
    """络米足迹页面右上角关闭按钮的中心。"""
    _, (x, y) = _match_at(frame, "close_x.png", _scaled_box(frame, CLOSE_X_ROI))
    tpl = _template("close_x.png", round(scale_of(frame), 4))
    return x + tpl.shape[1] // 2, y + tpl.shape[0] // 2


def tab_point(frame: np.ndarray, tab: str) -> tuple[int, int]:
    """标签的中心（点它切换）。"""
    return scaled_point(frame, TAB_RESIDENT if tab == "resident" else TAB_DAILY)


def find_claimable_cards(frame: np.ndarray) -> list[Rect]:
    """常驻页上能领奖励的亮黄色卡片，从上到下、从左到右排好。"""
    h, w = frame.shape[:2]
    # 缩到 640 宽再找，快，也把卡片上的字和图案糊掉
    k = 640 / w
    small = cv2.resize(frame, (640, round(h * k)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((hue >= 18) & (hue <= 35) & (sat >= 95) & (val >= 180)).astype(np.uint8)
    s = 640 / BASE_W
    x0, y0, x1, y1 = (round(v * s) for v in CARD_AREA)
    keep = np.zeros_like(mask)
    keep[y0:y1, x0:x1] = 1
    mask = cv2.morphologyEx(mask * keep, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    cards: list[Rect] = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if cw >= CARD_MIN_SIZE[0] * s and ch >= CARD_MIN_SIZE[1] * s and area >= CARD_MIN_AREA * s * s:
            cards.append(Rect(round(x / k), round(y / k), round(cw / k), round(ch / k)))
    return sorted(cards, key=lambda r: (r.y // max(1, round(200 * scale_of(frame))), r.x))


def card_click_point(frame: np.ndarray, card: Rect) -> tuple[int, int]:
    """点卡片上「领取」两个字附近（卡片中间偏下）；卡片下半截在屏幕外时点露出来的部分。"""
    x, y = card.center
    y = min(y + card.h // 5, frame.shape[0] - round(30 * scale_of(frame)))
    return x, y


def find_gift_icons(
    frame: np.ndarray, box: tuple[int, int, int, int], diameter: tuple[int, int]
) -> list[tuple[int, int]]:
    """在 box 里找橙色圆形礼物图标（中间是米白色的礼物盒），返回中心点。diameter 是 2560 宽时的直径范围。"""
    x0, y0, x1, y1 = _scaled_box(frame, box)
    roi = frame[y0:y1, x0:x1].astype(np.int16)
    if roi.size == 0:
        return []
    b, g, r = roi[..., 0], roi[..., 1], roi[..., 2]
    mask = ((r > 215) & (g > 95) & (g < 170) & (b < 120)).astype(np.uint8)
    s = scale_of(frame)
    lo, hi = diameter[0] * s, diameter[1] * s
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    found: list[tuple[int, int]] = []
    for i in range(1, n):
        x, y, w, h, _area = stats[i]
        if not (lo <= w <= hi and lo <= h <= hi) or abs(w - h) > 0.3 * max(w, h):
            continue
        inner = roi[y : y + h, x : x + w]
        cream = (inner[..., 2] > 235) & (inner[..., 1] > 225) & (inner[..., 0] > 170)
        if cream.mean() >= 0.12:
            # 转成 Python 的 int：numpy 的整数传给 Windows 的 SetCursorPos 会报错
            found.append((int(x0 + x + w // 2), int(y0 + y + h // 2)))
    return found


def find_jump_gift(frame: np.ndarray) -> tuple[int, int] | None:
    """常驻页右下角的大礼物按钮。"""
    icons = find_gift_icons(frame, JUMP_GIFT_ROI, JUMP_GIFT_DIAMETER)
    return icons[0] if icons else None


def resident_has_rewards(frame: np.ndarray) -> bool:
    """「常驻」标签上还有礼物角标（常驻里还有没领的，可能在屏幕外面）。"""
    return bool(find_gift_icons(frame, RESIDENT_BADGE_ROI, DAILY_GIFT_DIAMETER))


@dataclass(frozen=True)
class SidebarBadge:
    """左边分类栏上一个带礼物角标的图标。"""

    icon: tuple[int, int]  # 图标中心（点这里）
    header: bool  # True = 分组（大图标），False = 分类（01 02 …）
    selected: bool  # 当前选中的分组（底色是黄的）


def _yellow_fraction(frame: np.ndarray, center: tuple[int, int], half: tuple[int, int]) -> float:
    h, w = frame.shape[:2]
    x0, y0 = max(0, center[0] - half[0]), max(0, center[1] - half[1])
    x1, y1 = min(w, center[0] + half[0]), min(h, center[1] + half[1])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float(((hue >= 15) & (hue <= 35) & (sat >= 90) & (val >= 180)).mean())


def sidebar_badges(frame: np.ndarray) -> list[SidebarBadge]:
    """常驻页左边分类栏上带礼物角标的图标，从上到下。"""
    s = scale_of(frame)
    found: list[SidebarBadge] = []
    for bx, by in sorted(find_gift_icons(frame, SIDEBAR_ROI, DAILY_GIFT_DIAMETER), key=lambda p: p[1]):
        header = bool(bx > SIDEBAR_CHILD_MAX_X * s)
        dx, dy = HEADER_ICON_OFFSET if header else CHILD_ICON_OFFSET
        icon = (round(bx + dx * s), round(by + dy * s))
        selected = header and bool(
            _yellow_fraction(frame, icon, (round(70 * s), round(60 * s))) >= SELECTED_HEADER_YELLOW
        )
        found.append(SidebarBadge(icon, header, selected))
    return found


def find_daily_gift(frame: np.ndarray) -> tuple[int, int] | None:
    """每日页上能领的奖励气泡的礼物角标。"""
    icons = find_gift_icons(frame, DAILY_GIFT_ROI, DAILY_GIFT_DIAMETER)
    return icons[0] if icons else None


# ---------------------------------------------------------------- 捕虫

# 拿着捕虫网走到虫子旁边，虫子头上出现的黄色圆形标记：浅黄色的圆、深一点的橙黄色描边、
# 下面带个小尖，中间是深棕色的虫子图案。别处也有不少黄色的圆（星星、开始界面的门、手机菜单图标），
# 靠「圆里填满、圆外没有黄色、描边是深橙黄、下面的尖很窄、中间有图案」几条一起分开
BUG_MARKER_ROI = (160, 160, 2400, 1250)  # 避开四边的界面（左上角任务、右下角工具栏）
BUG_MARKER_WIDTH = (55, 170)  # 标记宽度（2560 宽时的像素）
BUG_MARKER_ASPECT = (1.02, 1.4)  # 高 / 宽：下面有个尖，比宽稍高
BUG_MARKER_COVER = 0.95  # 圆里是黄色或图案的比例
BUG_MARKER_OUTSIDE = 0.08  # 圆外（上半边和两侧）最多这么多黄色
BUG_MARKER_RIM = 0.75  # 圆边一圈是深橙黄描边的比例
BUG_MARKER_TIP = (0.1, 0.5)  # 圆下面那个尖的宽度 / 圆的宽度
BUG_GLYPH_RATIO = (0.08, 0.35)  # 圆里深棕色图案的比例
# 工具轮盘（按住 Tab）：中心在画面正中，捕虫网在右上
TOOL_WHEEL_CENTER = (1280, 720)
TOOL_WHEEL_NET = (1510, 442)


def _bug_marker_ok(yellow: np.ndarray, glyph: np.ndarray, rim: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    x, y, w, h = box
    r = w / 2
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(yy + 0.5 - r, xx + 0.5 - r)
    ys, gs, rs = yellow[y : y + h, x : x + w], glyph[y : y + h, x : x + w], rim[y : y + h, x : x + w]
    disc = dist <= r * 0.95
    if float((ys | gs)[disc].mean()) < BUG_MARKER_COVER:
        return False
    outside = (dist > r * 1.08) & (yy < r * 1.5)
    if outside.any() and float(ys[outside].mean()) > BUG_MARKER_OUTSIDE:
        return False
    band = (dist > r * 0.78) & (dist <= r) & (yy < r * 1.6)
    if float(rs[band].mean()) < BUG_MARKER_RIM:
        return False
    tip = ys[w:, :]
    if tip.size == 0 or not BUG_MARKER_TIP[0] <= tip.any(axis=0).sum() / w <= BUG_MARKER_TIP[1]:
        return False
    inner = gs[:w, :w][dist[:w, :w] <= r]
    return BUG_GLYPH_RATIO[0] <= float(inner.mean()) <= BUG_GLYPH_RATIO[1]


def find_bug_marker(frame: np.ndarray) -> tuple[int, int] | None:
    """找虫子头上的黄色标记，返回圆心（画面坐标）。有好几个时返回离画面中心最近的。"""
    s = scale_of(frame)
    x0, y0, x1, y1 = _scaled_box(frame, BUG_MARKER_ROI)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    # 缩到 1280 宽再找：标记很大，用不着全分辨率
    k = min(0.5 / s, 1.0)
    small = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else roi
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue = (h >= 15) & (h <= 32)
    yellow = hue & (sat >= 110) & (v >= 200)
    rim = (h >= 15) & (h <= 30) & (sat >= 180) & (v >= 170)
    glyph = (h >= 8) & (h <= 32) & (sat >= 60) & (v >= 50) & (v < 190)
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(yellow.astype(np.uint8))
    to_base = 1 / (k * s)  # 小图像素 → 2560 宽的像素
    center = (frame.shape[1] / 2, frame.shape[0] / 2)
    best: tuple[float, tuple[int, int]] | None = None
    for i in range(1, count):
        x, y, w, hh = (int(n) for n in stats[i][:4])
        if not BUG_MARKER_WIDTH[0] <= w * to_base <= BUG_MARKER_WIDTH[1]:
            continue
        if not BUG_MARKER_ASPECT[0] <= hh / w <= BUG_MARKER_ASPECT[1]:
            continue
        if not _bug_marker_ok(yellow, glyph, rim, (x, y, w, hh)):
            continue
        cx = x0 + round((x + w / 2) / k)
        cy = y0 + round((y + w / 2) / k)
        dist = (cx - center[0]) ** 2 + (cy - center[1]) ** 2
        if best is None or dist < best[0]:
            best = (dist, (cx, cy))
    return best[1] if best else None


# ---------------------------------------------------------------- 烹饪

# 烹饪台的菜谱界面：左边是三列菜谱卡片（往下可以一直翻），点了某道菜以后右下角才有黄色「开始烹饪」按钮
RECIPE_GRID_ROI = (40, 150, 900, 1440)
RECIPE_GRID_COLUMNS = (89, 352, 615)  # 三列卡片里面浅蓝绿色底的左边 x
RECIPE_CARD_WIDTH = (190, 240)
RECIPE_CARD_HEIGHT = (100, 275)  # 整张 258；翻到一半时上下两行只露出一截
RECIPE_CARD_FILL = 0.3  # 浅蓝绿色占外框的比例（中间有菜的图案）
RECIPE_GRID_MIN_CARDS = 6
# 做菜动画右上角的「Esc 跳过 ▶|」：用 OCR 在画面上面一条里找「跳过」两个字
COOK_SKIP_ROI = (0, 0, 2560, 300)
COOK_SKIP_TEXT = "跳过"
COOK_START_ROI = (1900, 1150, 2560, 1440)
COOK_START_THRESHOLD = 0.8
# 按钮范围（相对「开始烹饪」四个字模板的左上角），看黄色占比判断按钮能不能点（灰的 = 做不了）
COOK_BUTTON_BOX = (-150, -35, 280, 105)
COOK_BUTTON_YELLOW = 0.3
RECIPE_ROI = (30, 140, 900, 1440)
RECIPE_THRESHOLD = 0.88
# 菜谱：名字 → (显示名, 卡片中间菜的图案模板)
RECIPES = {"tea": ("和煦花果茶", "recipe_tea.png")}


def recipe_cards(frame: np.ndarray) -> list[tuple[int, int]]:
    """左边菜谱卡片（浅蓝绿色底、三列对齐）的左上角，2560 宽时的坐标。"""
    s = scale_of(frame)
    x0, y0, x1, y1 = _scaled_box(frame, RECIPE_GRID_ROI)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    teal = ((h >= 80) & (h <= 105) & (sat >= 35) & (sat <= 120) & (val >= 150)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(teal, connectivity=8)
    cards = []
    for i in range(1, n):
        x, y, w, hh, area = (int(v) for v in stats[i])
        left, width, height = (x + x0) / s, w / s, hh / s
        if (
            RECIPE_CARD_WIDTH[0] <= width <= RECIPE_CARD_WIDTH[1]
            and RECIPE_CARD_HEIGHT[0] <= height <= RECIPE_CARD_HEIGHT[1]
            and area >= RECIPE_CARD_FILL * w * hh
            and min(abs(left - c) for c in RECIPE_GRID_COLUMNS) <= 25
        ):
            cards.append((round(left), round((y + y0) / s)))
    return sorted(cards, key=lambda c: (c[1], c[0]))


def recipe_screen(frame: np.ndarray) -> bool:
    """是不是烹饪台的菜谱界面：左边看得到一格格三列对齐的菜谱卡片。"""
    return len(recipe_cards(frame)) >= RECIPE_GRID_MIN_CARDS


@dataclass(frozen=True)
class CookButton:
    point: tuple[int, int]  # 点这里
    enabled: bool  # 按钮是黄的（能点）


def cook_start_button(frame: np.ndarray) -> CookButton | None:
    """菜谱界面右下角的「开始烹饪」按钮；不在菜谱界面返回 None。"""
    s = scale_of(frame)
    score, (x, y) = _match_at(frame, "cook_start.png", _scaled_box(frame, COOK_START_ROI))
    if score < COOK_START_THRESHOLD:
        return None
    tw, th = round(235 * s), round(75 * s)  # 模板大小（2560 宽时 235x75）
    bx0, by0, bx1, by1 = COOK_BUTTON_BOX
    h, w = frame.shape[:2]
    area = frame[
        max(0, y + round(by0 * s)) : min(h, y + round(by1 * s)), max(0, x + round(bx0 * s)) : min(w, x + round(bx1 * s))
    ]
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    yellow = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 32) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 180)
    return CookButton((int(x + tw // 2), int(y + th // 2)), float(yellow.mean()) >= COOK_BUTTON_YELLOW)


def find_recipe(frame: np.ndarray, recipe: str) -> tuple[int, int] | None:
    """在左边的菜谱卡片里找某道菜，返回卡片上菜的图案中心；看不到（没解锁 / 要往下翻）返回 None。"""
    _name, template = RECIPES[recipe]
    score, (x, y) = _match_at(frame, template, _scaled_box(frame, RECIPE_ROI))
    if score < RECIPE_THRESHOLD:
        return None
    tpl = _template(template, round(scale_of(frame), 4))
    return int(x + tpl.shape[1] // 2), int(y + tpl.shape[0] // 2)


# ---------------------------------------------------------------- 自动吃饭

# 力气用光时画面上方的提示「没有力气时无法使用工具，试试摇树或烹饪，获得并食用食物。」，模板是前面「没有力气时无法使用工具」几个字
HUNGRY_TOAST_ROI = (760, 250, 1800, 520)
HUNGRY_TOAST_THRESHOLD = 0.75


def find_hungry_toast(frame: np.ndarray) -> tuple[int, int] | None:
    """「没有力气时无法使用工具…」提示在的话返回字的左上角（画面坐标），没有返回 None。"""
    score, point = _match_at(frame, "hungry_toast.png", _scaled_box(frame, HUNGRY_TOAST_ROI))
    if score < HUNGRY_TOAST_THRESHOLD:
        return None
    return int(point[0]), int(point[1])


# ---------------------------------------------------------------- 跳过每日广播

# 每日广播下面的对话框：一整块纯色的深橄榄色（BGR），2560 画面里大约 (657,1020)-(1907,1425)，两头是圆的
BROADCAST_BGR = (56, 75, 81)
BROADCAST_TOL = 10
# 对话框里面靠边的四条：不会有字（字从左边 x≈750 开始），都得几乎全是这个颜色
BROADCAST_EDGES = (
    (670, 1180, 730, 1270),  # 左
    (1840, 1180, 1890, 1270),  # 右
    (1000, 1045, 1500, 1070),  # 上
    (1000, 1375, 1500, 1400),  # 下
)
BROADCAST_EDGE_MIN = 0.9
# 对话框中间一大块：字只占一小部分
BROADCAST_INNER = (800, 1080, 1760, 1380)
BROADCAST_INNER_MIN = 0.6
# 对话框上面一条：是星空 / 桌子，不能也是这个颜色（免得一大片同色的墙、地面被当成对话框）
BROADCAST_ABOVE = (800, 975, 1760, 1005)
BROADCAST_ABOVE_MAX = 0.3


def broadcast_bubble(frame: np.ndarray) -> bool:
    """画面下方是不是每日广播的深橄榄色对话框。"""
    for box in BROADCAST_EDGES:
        if color_ratio(frame, box, BROADCAST_BGR, BROADCAST_TOL) < BROADCAST_EDGE_MIN:
            return False
    if color_ratio(frame, BROADCAST_INNER, BROADCAST_BGR, BROADCAST_TOL) < BROADCAST_INNER_MIN:
        return False
    return color_ratio(frame, BROADCAST_ABOVE, BROADCAST_BGR, BROADCAST_TOL) <= BROADCAST_ABOVE_MAX


# ---------------------------------------------------------------- 快速购买星锚

# 购物商城页面左上角「购物商城」几个字（模板从整屏截图里取，左上角在 (190, 36)）
SHOP_TITLE_ROI = (0, 0, 700, 200)
SHOP_TITLE_THRESHOLD = 0.8
# 左边商品格子里星锚的图案（不管选没选中都认得出；卖完 / 没解锁的格子是灰的，认不出）
SHOP_ANCHOR_ROI = (100, 150, 1150, 1300)
SHOP_ANCHOR_THRESHOLD = 0.75
# 右下角「购买」按钮（整个按钮做模板，左上角在 (2085, 1273)）。购买窗口里的「购买」按钮长得很像，
# 只在右下角找；购买窗口开着的时候商城还在后面（压暗了也认得出），所以要先看购买窗口
SHOP_BUY_ROI = (1800, 1100, 2560, 1440)
SHOP_BUY_THRESHOLD = 0.8
# 购买窗口标题「购买物品」：窗口在画面哪里没量过，在中间一大块里找
BUY_DIALOG_ROI = (200, 0, 2360, 1000)
BUY_DIALOG_THRESHOLD = 0.8
# 下面这些都是相对「购买物品」模板左上角的偏移（2560 画面里的像素）
BUY_NAME_OFFSET = (-38, 113)  # 商品名字「星锚」模板的左上角
BUY_NAME_MARGIN = 25  # 名字模板的搜索范围往外放宽多少
BUY_NAME_THRESHOLD = 0.8
BUY_PLUS_OFFSET = (521, 448)  # 「+」按钮中心
BUY_PLUS_RING = (20, 30)  # 「+」按钮圆圈里深色那一圈的半径范围：能点是深棕色，买到上限就变灰
BUY_PLUS_DARK_MAX = 80  # 那一圈的平均颜色（三个通道里最大的）低于这个算能点
BUY_CONFIRM_OFFSET = (306, 690)  # 窗口里「购买」按钮中心
BUY_CANCEL_OFFSET = (-140, 690)  # 「取消」按钮中心
# 点「+」前后比一比这两块变没变：「购买数量：N」最后的数字（留了两位数的地方），和下面的滑条（滑块会往右挪）
BUY_DIGITS_OFFSET = (352, 368, 430, 410)
BUY_SLIDER_OFFSET = (114, 414, 474, 484)


def shop_open(frame: np.ndarray) -> bool:
    """是不是在购物商城页面（左上角「购物商城」）。购买窗口盖在上面时也算。"""
    return _match(frame, "shop_title.png", SHOP_TITLE_ROI) >= SHOP_TITLE_THRESHOLD


def find_shop_anchor(frame: np.ndarray) -> tuple[int, int] | None:
    """商城左边商品格子里星锚图案的中心（画面坐标），没有返回 None。"""
    score, (x, y) = _match_at(frame, "shop_anchor.png", _scaled_box(frame, SHOP_ANCHOR_ROI))
    if score < SHOP_ANCHOR_THRESHOLD:
        return None
    tpl = _template("shop_anchor.png", round(scale_of(frame), 4))
    return int(x + tpl.shape[1] // 2), int(y + tpl.shape[0] // 2)


def shop_buy_button(frame: np.ndarray) -> tuple[int, int] | None:
    """商城右下角「购买」按钮的中心（画面坐标），没有返回 None。"""
    score, (x, y) = _match_at(frame, "shop_buy.png", _scaled_box(frame, SHOP_BUY_ROI))
    if score < SHOP_BUY_THRESHOLD:
        return None
    tpl = _template("shop_buy.png", round(scale_of(frame), 4))
    return int(x + tpl.shape[1] // 2), int(y + tpl.shape[0] // 2)


@dataclass(frozen=True)
class BuyDialog:
    """点了「购买」弹出来的「购买物品」窗口。坐标都是画面坐标。"""

    is_anchor: bool  # 商品名字是「星锚」
    plus: tuple[int, int]  # 「+」按钮中心
    plus_enabled: bool  # 「+」还能点（灰了 = 已经是今天能买的最多了）
    confirm: tuple[int, int]  # 「购买」按钮中心
    cancel: tuple[int, int]  # 「取消」按钮中心
    digits_rect: Rect  # 「购买数量：N」最后的数字
    slider_rect: Rect  # 数量滑条


def find_buy_dialog(frame: np.ndarray) -> BuyDialog | None:
    """「购买物品」窗口开着就返回它，没有返回 None。"""
    score, (tx, ty) = _match_at(frame, "buy_dialog_title.png", _scaled_box(frame, BUY_DIALOG_ROI))
    if score < BUY_DIALOG_THRESHOLD:
        return None
    s = scale_of(frame)

    def point(offset: tuple[int, int]) -> tuple[int, int]:
        return tx + round(offset[0] * s), ty + round(offset[1] * s)

    nx, ny = point(BUY_NAME_OFFSET)
    name = _template("buy_anchor_name.png", round(s, 4))
    m = round(BUY_NAME_MARGIN * s)
    name_score, _ = _match_at(
        frame, "buy_anchor_name.png", (nx - m, ny - m, nx + name.shape[1] + m, ny + name.shape[0] + m)
    )

    px, py = point(BUY_PLUS_OFFSET)
    r0, r1 = (round(r * s) for r in BUY_PLUS_RING)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(px - r1, 0), max(py - r1, 0), min(px + r1 + 1, w), min(py + r1 + 1, h)
    roi = frame[y0:y1, x0:x1].astype(np.int16)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - px, yy - py)
    ring = roi[(dist >= r0) & (dist < r1)]
    plus_enabled = ring.size > 0 and float(ring.mean(axis=0).max()) < BUY_PLUS_DARK_MAX

    def rect(offset: tuple[int, int, int, int]) -> Rect:
        x0, y0 = point(offset[:2])
        x1, y1 = point(offset[2:])
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        return Rect(x0, y0, max(x1 - x0, 1), max(y1 - y0, 1))

    return BuyDialog(
        is_anchor=name_score >= BUY_NAME_THRESHOLD,
        plus=(px, py),
        plus_enabled=plus_enabled,
        confirm=point(BUY_CONFIRM_OFFSET),
        cancel=point(BUY_CANCEL_OFFSET),
        digits_rect=rect(BUY_DIGITS_OFFSET),
        slider_rect=rect(BUY_SLIDER_OFFSET),
    )


# ---------------------------------------------------------------- 一键领取

# 各个界面上「有奖励可以领」的礼物角标：橙色实心圆、中间米白色礼物盒，直径大约 45 像素（2560 宽时）。
# 别处也有橙色的圆（星湾上的「!」角标、「篇章完成」的橙色字、松鼠的橙毛白脸），靠下面几条一起分开：
# 圆里几乎填满橙色和米白色、橙色占一半左右（「!」角标橙色多、米白色少）、圆心是米白色的礼物盒、圆外一圈没有橙色
REWARD_GIFT_DIAMETER = (30, 140)
REWARD_GIFT_FILL = 0.65  # 圆里橙色 + 米白色的比例
REWARD_GIFT_ORANGE = (0.35, 0.65)  # 圆里橙色的比例
REWARD_GIFT_CORE_CREAM = 0.45  # 圆心（半径 55% 以内）米白色的比例
REWARD_GIFT_OUTSIDE = 0.05  # 圆外一圈（半径 1.12 到 1.45 倍）橙色最多这么多


def find_reward_gifts(frame: np.ndarray) -> list[tuple[int, int]]:
    """整个画面上的礼物角标中心（画面坐标），从上到下、从左到右。"""
    img = frame.astype(np.int16)
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    orange = (r > 215) & (g > 95) & (g < 170) & (b < 120)
    cream = (r > 235) & (g > 225) & (b > 170)
    s = scale_of(frame)
    lo, hi = REWARD_GIFT_DIAMETER[0] * s, REWARD_GIFT_DIAMETER[1] * s
    h, w = frame.shape[:2]
    n, _, stats, _ = cv2.connectedComponentsWithStats(orange.astype(np.uint8))
    found: list[tuple[int, int]] = []
    for i in range(1, n):
        x, y, cw, ch, _area = stats[i]
        if not (lo <= cw <= hi and lo <= ch <= hi) or abs(cw - ch) > 0.3 * max(cw, ch):
            continue
        cx, cy, rad = x + cw / 2, y + ch / 2, max(cw, ch) / 2
        x0, y0 = max(0, int(cx - 1.5 * rad)), max(0, int(cy - 1.5 * rad))
        x1, y1 = min(w, int(cx + 1.5 * rad) + 1), min(h, int(cy + 1.5 * rad) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) / rad
        o, c = orange[y0:y1, x0:x1], cream[y0:y1, x0:x1]
        disc, core, ring = dist <= 0.92, dist <= 0.55, (dist > 1.12) & (dist < 1.45)
        if float((o | c)[disc].mean()) < REWARD_GIFT_FILL:
            continue
        if not REWARD_GIFT_ORANGE[0] <= float(o[disc].mean()) <= REWARD_GIFT_ORANGE[1]:
            continue
        if float(c[core].mean()) < REWARD_GIFT_CORE_CREAM:
            continue
        if ring.any() and float(o[ring].mean()) > REWARD_GIFT_OUTSIDE:
            continue
        # 转成 Python 的 int：numpy 的整数传给 Windows 的 SetCursorPos 会报错
        found.append((int(cx), int(cy)))
    row = max(1, round(60 * s))
    return sorted(found, key=lambda p: (p[1] // row, p[0]))


# ------------------------------------------------------------ 递茶
# 背包（按 E）「消耗品」里的和煦花果茶，和按 T 分享以后头上冒出来的表情气泡。
# 这两个模板是从 1883x1055 的截图里切的（不是 2560 宽），所以先把画面缩到这个大小再找；
# 截图可能裁过一点边、气泡那张不知道原来多大，所以在这个大小上下再试几个比例。
TEA_TEMPLATE_WIDTH = 1883
# 背包右边的物品格子（2560 宽坐标）。左边大世界、右边分类栏不算
TEA_GRID_ROI = (1700, 120, 2420, 1330)
TEA_CUP_SCALES = (0.9, 1.0, 1.1)
# 模板只留杯子上半截（杯口和里面的水果）：「完美」的花果茶左下角有厨师帽角标、右下角有数量，会盖住下半截。
# 截图里的花果茶（带不带角标）0.94 以上，别的东西（同样杯子的另一种汤）最高 0.66
TEA_CUP_THRESHOLD = 0.85
TEA_CUP_DOWN = 10  # 模板中心往下这么多（2560 宽）才是整个杯子的中心
TEA_CUP_SPACING = 70  # 两个格子中心至少隔这么远（2560 宽）
# 表情气泡在角色头上：画面中间偏上
SHARE_BUBBLE_ROI = (560, 0, 2000, 1100)
SHARE_BUBBLE_SCALES = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
# 气泡贴到测试画面上（各种大小、1280 和 2560 宽）0.79 以上；测试截图里别的画面最高 0.33
SHARE_BUBBLE_THRESHOLD = 0.65
SHARE_BUBBLE_SHRINK = 0.6  # 气泡大，画面和模板都再缩小一些找，快很多（一次一百毫秒左右）


@cache
def _tea_template(name: str, shrink: float) -> np.ndarray:
    tpl = cv2.imdecode(np.fromfile(ASSETS / name, dtype=np.uint8), cv2.IMREAD_COLOR)
    if shrink != 1.0:
        size = (max(4, round(tpl.shape[1] * shrink)), max(4, round(tpl.shape[0] * shrink)))
        tpl = cv2.resize(tpl, size, interpolation=cv2.INTER_AREA)
    return tpl


def _scaled_matches(
    frame: np.ndarray,
    name: str,
    box: tuple[int, int, int, int],
    scales: tuple[float, ...],
    threshold: float,
    spacing: int,
    shrink: float = 1.0,
) -> list[tuple[float, tuple[int, int]]]:
    """把 box 那块画面缩到模板的大小（TEA_TEMPLATE_WIDTH 宽时），再按 scales 里每个比例找模板。

    返回分数不低于 threshold 的位置 [(分数, 画面坐标中心)]，分数高的在前；隔得比 spacing（2560 宽像素）近的只留分高的。
    shrink < 1 时画面和模板都再缩小这么多倍找（模板大的时候快很多）。
    """
    tpl = _tea_template(name, shrink)
    x0, y0, x1, y1 = _scaled_box(frame, box)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return []
    found: list[tuple[float, tuple[int, int]]] = []
    for m in scales:
        r = TEA_TEMPLATE_WIDTH / w * m * shrink  # 画面缩放的比例：m 大 = 模板在画面里比截图里大
        small = cv2.resize(
            roi, (max(1, round(roi.shape[1] * r)), max(1, round(roi.shape[0] * r))), interpolation=cv2.INTER_AREA
        )
        if small.shape[0] < tpl.shape[0] or small.shape[1] < tpl.shape[1]:
            continue
        result = cv2.matchTemplate(small, tpl, cv2.TM_CCOEFF_NORMED)
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        ys, xs = np.where(result >= threshold)
        for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
            cx = round((x + tpl.shape[1] / 2) / r) + x0
            cy = round((y + tpl.shape[0] / 2) / r) + y0
            found.append((float(result[y, x]), (cx, cy)))
    found.sort(key=lambda item: -item[0])
    gap = spacing * scale_of(frame)
    kept: list[tuple[float, tuple[int, int]]] = []
    for score, (cx, cy) in found:
        if all(abs(cx - kx) > gap or abs(cy - ky) > gap for _, (kx, ky) in kept):
            kept.append((score, (cx, cy)))
    return kept


def find_tea_cups(frame: np.ndarray) -> list[tuple[int, int]]:
    """背包「消耗品」里的和煦花果茶格子中心（画面坐标），从上到下、从左到右。没找到返回空列表。

    大世界右下角 Z 快捷栏里放的是花果茶时也会找到它：要先确认不在大世界（world_ui_visible 为 False）再用。
    """
    down = round(TEA_CUP_DOWN * scale_of(frame))
    cups = [
        (x, y + down)
        for _, (x, y) in _scaled_matches(
            frame, "tea_cup.png", TEA_GRID_ROI, TEA_CUP_SCALES, TEA_CUP_THRESHOLD, TEA_CUP_SPACING
        )
    ]
    row = 40 * scale_of(frame)
    return sorted(cups, key=lambda p: (round(p[1] / row), p[0]))


def share_bubble_visible(frame: np.ndarray) -> bool:
    """按 T 分享以后角色头上的表情气泡（白色小人在挥手、下面两个点）在不在。"""
    return bool(find_share_bubbles(frame))


def find_share_bubbles(frame: np.ndarray) -> list[tuple[int, int]]:
    """画面上所有分享表情气泡的中心（画面坐标）：自己的和旁边别的玩家的都算。"""
    found = _scaled_matches(
        frame,
        "share_bubble.png",
        SHARE_BUBBLE_ROI,
        SHARE_BUBBLE_SCALES,
        SHARE_BUBBLE_THRESHOLD,
        200,
        SHARE_BUBBLE_SHRINK,
    )
    return [p for _, p in found]


# ------------------------------------------------------------ 自动演奏：乐器的音符键
#
# 拿起乐器后屏幕上出现一排 7 个米白色圆形按键：1 do（A）、2 re（S）……7 ti（L）。
# 用「1 do」那个圆做模板（只比圆里面，圆外的背景不比），在整个画面上找（位置没量过）。
# 模板是在 2560x1440 的画面上切的，圆直径大约 154 像素。为了快（演奏中要常看），画面先缩到 800 宽再找（大约 30 毫秒），
# 再上下试几个比例。界面大小按 min(宽/2560, 高/1440) 算：带鱼屏（21:9）界面跟着高度缩
MUSIC_SEARCH_WIDTH = 800
MUSIC_KEY_SCALES = (0.9, 1.0, 1.1)
# 竖笛等旋律乐器看「1 do」键；吉他看「C」键（吉他每个键是一个和弦：C Dm Em F G Am G7）
MUSIC_KEY_TEMPLATES = ("music_do.png", "music_guitar_c.png", "music_maracas_f.png", "music_drum_f.png")
MUSIC_KEY_THRESHOLD = 0.82  # 演奏界面 0.93 以上；别的音符键（数字不一样）最高 0.70，别的画面最高 0.65


def music_keys_visible(frame: np.ndarray, templates: tuple[str, ...] = MUSIC_KEY_TEMPLATES) -> bool:
    """乐器的音符键那一排在不在画面上（竖笛看「1 do」键，吉他看「C」键，沙锤 / 架子鼓看 F 键）。"""
    h, w = frame.shape[:2]
    f = MUSIC_SEARCH_WIDTH / w
    small = cv2.resize(frame, (MUSIC_SEARCH_WIDTH, max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    ui = min(w / BASE_W, h / 1440)  # 界面相对 2560x1440 的大小
    for name, m in ((n, m) for n in templates for m in MUSIC_KEY_SCALES):
        img, mask = _masked_template(name, round(ui * f * m, 4))
        if small.shape[0] < img.shape[0] or small.shape[1] < img.shape[1]:
            continue
        result = cv2.matchTemplate(small, img, cv2.TM_CCOEFF_NORMED, mask=mask)
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        result[result > 1.001] = 0.0
        if float(result.max()) >= MUSIC_KEY_THRESHOLD:
            return True
    return False


# ------------------------------------------------------------ 自动演奏：背包「杂物」里的乐器
BAG_ITEM_ROI = (1700, 100, 2400, 1320)  # 背包右边的物品格子
BAG_ITEM_THRESHOLD = 0.8  # 自己 1.0；别的物品最高 0.55


def find_bag_item(frame: np.ndarray, template: str) -> tuple[int, int] | None:
    """在背包物品格子里找某个物品（带透明通道的图标模板），返回中心点（画面坐标）；没找到 None。"""
    img, mask = _masked_template(template, round(scale_of(frame), 4))
    x0, y0, x1, y1 = _scaled_box(frame, BAG_ITEM_ROI)
    roi = frame[max(y0, 0) : y1, max(x0, 0) : x1]
    if roi.shape[0] < img.shape[0] or roi.shape[1] < img.shape[1]:
        return None
    result = cv2.matchTemplate(roi, img, cv2.TM_CCOEFF_NORMED, mask=mask)
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    result[result > 1.001] = 0.0
    if float(result.max()) < BAG_ITEM_THRESHOLD:
        return None
    y, x = np.unravel_index(int(result.argmax()), result.shape)
    return max(x0, 0) + int(x) + img.shape[1] // 2, max(y0, 0) + int(y) + img.shape[0] // 2


# ------------------------------------------------------------ 自动演奏：乐器拿在手上时右下角的「♫ T」图标
MUSIC_T_ROI = (1850, 1150, 2560, 1440)  # 右下角
MUSIC_T_THRESHOLD = 0.75  # 拿着竖笛 0.96 以上；别的画面最高 0.30


def music_t_visible(frame: np.ndarray) -> bool:
    """右下角有没有「♫ T」图标（乐器已经拿在手上，按 T 就打开演奏界面）。"""
    return _masked_match(frame, "music_t_icon.png", MUSIC_T_ROI) >= MUSIC_T_THRESHOLD
