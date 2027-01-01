# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）agent/action/claim_tasks.py、agent/claim_assist.py
# 里的每日领奖任务，画面换算规则来自 agent/game_view.py（原作者 architect9331 及贡献者，AGPL-3.0-only）。
# 改动：去掉 MaaFramework 依赖，截图、点击、按键、文字识别都换成 BetterPP 传进来的接口；只留前台操作那一套
# （BetterPP 一直用 SendInput 在前台发操作）；星空街市只在已经站在街市里时才领（自动走过去以后再做）；
# 络米足迹不在这里（BetterPP 有自己的 FootprintClaim）。
"""每日领奖：飞件箱 → 活动中心 → 万象收藏 → 星空街市每日交游 → 兑换码。

坐标、区域、阈值、等待时间、重试次数都照搬 MaaPetit（按 1280x720 量的）。截图先换成 1280x720 再识别：
16:9 的直接缩放；16:10 的上下有黑边时先切掉黑边再缩放。点击时再换回原始截图的像素。

- 飞件箱：Esc 打开手机 → 点底栏的飞件箱 → 「日常飞件」「系统飞件」两个标签各点一次「领取全部」，可选「删除已读」
- 活动中心：大世界按 F2（不行就从手机进）→ 两个分类里的每个活动标签，名字带七日 / 七盏茶 / 成长礼 / 签到、
  或者标签上有小红点的才点进去；只点「领取」「签到」这类按钮，带「购买」「充值」「前往」等字的按钮一律不点。
  树下七日七盏茶每天只能领一张：只点第一张还没领的卡片
- 万象收藏：从手机进，主界面上哪个按钮带橙色礼物角标就点那个按钮（不点角标本身），进去领完再返回
- 星空街市每日交游：只有右上角已经显示「街市导览」（人在街市里）才按 F5 打开领；不在街市就跳过
- 兑换码：手机 → 设置 → 账号 → 前往兑换，一个个粘贴提交。兑换成功 / 已用过 / 过期 / 无效的码记下来，以后不再试

文字识别的结果按从上到下、同一高度从左到右排好；找字时先按要找的字的先后，再按这个顺序取
（MaaPetit 用 MaaFramework 的识别结果顺序，这里定成固定的从上到下）。
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple, Protocol

import cv2
import numpy as np

ASSETS = Path(__file__).parent / "assets" / "daily"
TOOL_TAB_PATH = Path(__file__).parent / "assets" / "fishing" / "tool_tab.png"
REDEEM_CODES_PATH = ASSETS / "redeem_codes.json"

REFERENCE_SIZE = (1280, 720)
FULL_ROI = (0, 0, 1280, 720)

VK_ESCAPE = 0x1B
VK_F2 = 0x71
VK_F5 = 0x74

WAIT_STEP = 0.1  # 等待时每隔这么久看一下是不是要停
NO_FRAME_RETRY = 0.5  # 拿不到游戏画面（不在前台）时隔这么久再试

# ---------------------------------------------------------------- 1280x720 下的区域 (x, y, 宽, 高) 和点
PHONE_APPS_ROI = (90, 140, 410, 440)
PHONE_DOCK_ROI = (100, 570, 390, 90)
PHONE_MAIL_FALLBACK = (368, 615)

CLOSE_X_ROI = (1150, 0, 130, 100)
CLOSE_X_FALLBACK = (1222, 40)

MAIL_HEADER_ROI = (20, 15, 480, 120)
MAIL_HEADER_KEYWORDS = ("飞件箱", "日常飞件", "系统飞件")
MAIL_TABS_ROI = (20, 55, 470, 75)
MAIL_DAILY_TAB_FALLBACK = (145, 92)
MAIL_SYS_TAB_FALLBACK = (335, 92)
MAIL_CLAIM_ALL_ROI = (210, 620, 240, 80)
MAIL_CLAIM_ALL_FALLBACK = (326, 661)
MAIL_DELETE_READ_ROI = (20, 620, 220, 80)
MAIL_DELETE_READ_FALLBACK = (125, 661)
MAIL_DELETE_CONFIRM_ROI = (380, 320, 520, 260)

EVENTS_HEADER_ROI = (30, 15, 240, 85)
EVENTS_PILLS_ROI = (25, 130, 250, 460)
EVENTS_CONTENT_ROI = (280, 100, 980, 600)
EVENTS_CAT_POINTS = ((75, 108), (152, 108))
# 树下七日七盏茶 01..07 号卡片的中心
SEVEN_TEA_CARDS = (
    (826, 488),
    (945, 488),
    (1064, 488),
    (826, 628),
    (945, 628),
    (1064, 628),
    (1182, 558),
)

BAZAAR_GUIDE_ROI = (20, 15, 420, 260)
BAZAAR_GUIDE_KEYWORDS = ("街市导览", "每日交游")
BAZAAR_HUD_ROI = (1060, 0, 180, 100)
BAZAAR_DAILY_TAB_ROI = (170, 130, 260, 100)
BAZAAR_CAP_ROI = (750, 15, 340, 65)
BAZAAR_CARDS_ROI = (160, 320, 960, 330)
BAZAAR_TAB_DAILY = (145, 215)

# 万象收藏（点按钮中间，永远不点右上角的角标）
ENCYCLOPEDIA_HEADER_ROI = (20, 15, 220, 75)
ENCYCLOPEDIA_MAIN_BADGE_ROI = (10, 80, 1250, 620)
ENCYCLOPEDIA_MAIN_TARGETS: tuple[tuple[str, int, int], ...] = (
    ("植物", 584, 238),
    ("杂物", 1014, 244),
    ("家具", 258, 478),
    ("服饰", 872, 399),
    ("生物", 598, 535),
    ("菜肴", 995, 577),
    ("当前收藏值", 147, 655),
)
ENCYCLOPEDIA_TOP_PILL_ROI = (340, 6, 600, 76)
ENCYCLOPEDIA_MILESTONE_BAR_ROI = (280, 608, 940, 98)
ENCYCLOPEDIA_CAPSULE_ROI = (50, 605, 280, 95)
ENCYCLOPEDIA_CAPSULE_PT = (180, 656)
# 分类页内容区（底部收集度上面），右边每组的宝箱和服饰→套装这种 6 列卡片上的角标都在里面
ENCYCLOPEDIA_CONTENT_GIFT_ROI = (60, 82, 1165, 526)
ENCYCLOPEDIA_SCROLL_DIFF_ROI = (60, 85, 1160, 520)
ENCYCLOPEDIA_SCROLL_PT = (640, 380)
ENCYCLOPEDIA_SCROLL_NOTCHES = -5  # 滚轮往下 5 格（MaaPetit：delta -120 × 5 次）
ENCYCLOPEDIA_SCROLL_START = (640, 540)
ENCYCLOPEDIA_SCROLL_END = (640, 180)
ENCYCLOPEDIA_SCROLL_DRAG_S = 0.16  # 滚轮不行时拖动用的时间
ENCYCLOPEDIA_SCROLL_POST_DELAY = 0.25
ENCYCLOPEDIA_MAX_SCROLL_STEPS = 16
ENCYCLOPEDIA_RETURN_PT = (1222, 40)
ENCYCLOPEDIA_CATEGORY_HEADER_ROI = (70, 15, 220, 75)
ENCYCLOPEDIA_CATEGORY_KEYWORDS = ("生物", "植物", "杂物", "家具", "服饰", "菜肴")
# 新记录结算画面（「有XX条新的万象记录」「其中包含XX条稀有记录」）和右下角的「确认」
ENCYCLOPEDIA_SETTLE_CONFIRM_ROI = (860, 610, 360, 100)
ENCYCLOPEDIA_SETTLE_TEXT_ROI = (260, 180, 760, 260)
ENCYCLOPEDIA_SETTLE_KEYWORDS = ("新的万象记录", "万象记录", "稀有记录")
ENCYCLOPEDIA_CLAIM_ROI = (100, 90, 1080, 600)
ENCYCLOPEDIA_VALUE_BADGE_ROI = (80, 90, 1120, 600)
ENCYCLOPEDIA_SETTLE_MAX_WAIT = 15.0

PHONE_SETTINGS_FALLBACK = (163, 615)
SETTINGS_HEADER_ROI = (40, 15, 200, 85)
SETTINGS_TOP_PILL_ROI = (485, 10, 315, 75)
SETTINGS_ACCOUNT_FALLBACK = (751, 44)
REDEEM_GO_ROI = (960, 180, 240, 90)
REDEEM_GO_FALLBACK = (1084, 220)
REDEEM_MODAL_TITLE_ROI = (480, 185, 320, 60)
REDEEM_MODAL_KEYWORDS = ("请输入兑换码", "输入兑换码")
REDEEM_INLINE_ERR_ROI = (450, 248, 380, 62)
REDEEM_INPUT_PT = (580, 322)
REDEEM_CLEAR_PT = (737, 319)
REDEEM_PASTE_PT = (793, 322)
REDEEM_SUBMIT_ROI = (520, 410, 240, 85)
REDEEM_SUBMIT_FALLBACK = (639, 449)
REDEEM_RESULT_DIALOG_ROI = (420, 180, 440, 340)
REDEEM_RESULT_TEXT_ROI = (410, 250, 460, 150)
REDEEM_CONFIRM_ROI = (520, 420, 240, 85)
REDEEM_CONFIRM_FALLBACK = (639, 458)
REDEEM_MODAL_CLOSE_PT = (859, 212)
REDEEM_SUBMIT_READY_TIMEOUT = 7.5  # 「兑换(5s)」冷却最多等这么久
REDEEM_RESULT_TIMEOUT = 4.5

TOOL_TAB_ROI = (1175, 570, 90, 60)
MAIN_HUD_TEXT_ROI = (950, 0, 330, 120)
PHONE_APP_KEYWORDS = ("奇物商城", "星海唤舟", "络米足迹", "万象收藏", "星订单", "小栖地")
MAIN_HUD_KEYWORDS = ("星湾", "络米足迹", "背包", "街市导览")
REWARD_POPUP_PROMPT_KEYWORDS = ("点击屏幕继续", "点击空白处继续", "点击任意位置继续", "点击继续")
REWARD_POPUP_TITLE_KEYWORDS = ("获得物品", "恭喜获得")
REWARD_POPUP_PROMPT_ROI = (420, 560, 440, 150)
REWARD_POPUP_TITLE_ROI = (480, 110, 320, 95)
REWARD_DISMISS_PT = (640, 675)  # 关奖励弹窗点的位置（屏幕下方中间的空白处）
SAFE_CLAIM_KEYWORDS = ("一键领取", "全部领取", "领取全部", "领取奖励", "领奖", "签到", "领取")
FORBIDDEN_BUTTON_KEYWORDS = ("购买", "充值", "前往", "去完成", "解锁", "兑换", "抽取", "祈愿")

# 兑换结果的字：哪些说明这个码已经用不了（以后不用再试），哪些只是暂时的（下次还要试）
REDEEM_NON_TERMINAL_HINTS = (
    "频繁",
    "冷却",
    "网络",
    "服务器",
    "连接",
    "超时",
    "繁忙",
    "重试",
    "稍后再试",
    "稍候再试",
    "系统错误",
    "系统繁忙",
    "系统异常",
    "系统维护",
    "未开启",
    "尚未",
    "暂未",
    "未成功",
    "不成功",
)
REDEEM_DEFINITE_TERMINAL_KEYWORDS = (
    "兑换成功",
    "已被使用",
    "已使用",
    "已兑换",
    "已领取",
    "已被领完",
    "已领完",
    "已用完",
    "重复兑换",
    "过期",
    "失效",
    "不存在",
    "上限",
    "兑换码错误",
    "格式错误",
    "输入错误",
    "有误",
    "不匹配",
)
REDEEM_FALLBACK_TERMINAL_KEYWORDS = ("成功", "重复", "无效")

# 兑换码之间的分隔：空白、中英文逗号分号、竖线、顿号
CODE_SEPARATORS = r"[\s,，;；|、]+"

Roi = tuple[int, int, int, int]
Point = tuple[int, int]


# ================================================================ 对外接口


class DailyIO(Protocol):
    """每日领奖往游戏发操作、拿截图的接口（BetterPP 引擎实现）。坐标都是原始截图的像素。"""

    def grab(self) -> np.ndarray | None: ...  # BGR 截图；None = 游戏不在前台 / 没了

    def click(self, x: int, y: int) -> bool: ...

    def press_key(self, vk: int) -> bool: ...

    def scroll(self, x: int, y: int, notches: int) -> bool: ...  # notches < 0 往下滚（一格 = 120）

    def drag(self, x0: int, y0: int, x1: int, y1: int, seconds: float) -> bool: ...

    def set_clipboard(self, text: str) -> bool: ...  # 兑换码用游戏里的「粘贴」按钮输入

    def type_text(self, text: str) -> bool: ...  # 剪贴板用不了时直接打字


class TextReader(Protocol):
    """文字识别：认出图里的每一行字，返回 [(文字, (x, y, 宽, 高))]，坐标是传进来这张图的像素。"""

    def lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]: ...


class Stopped(Exception):
    """用户要停了（should_stop 变成 True）。Screen 的每个操作都会检查，一路往外抛。"""


class TextLine(NamedTuple):
    """认出来的一行字，box 是 1280x720 下的 (x, y, 宽, 高)。"""

    text: str
    box: Roi

    @property
    def center(self) -> Point:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)


class TextHit(NamedTuple):
    """找到的字：文字和它在 1280x720 下的中心。"""

    text: str
    cx: int
    cy: int


@dataclass(frozen=True)
class Viewport:
    """原始截图里游戏画面占的那一条（16:10 全屏上下有黑边时只算中间 16:9 的部分）。"""

    frame_size: tuple[int, int]  # 原始截图 (宽, 高)
    top: int
    height: int

    def normalize(self, frame: np.ndarray) -> np.ndarray:
        """换成 1280x720。"""
        if self.frame_size == REFERENCE_SIZE and self.top == 0 and self.height == REFERENCE_SIZE[1]:
            return frame
        content = frame[self.top : self.top + self.height]
        shrink = self.frame_size[0] >= REFERENCE_SIZE[0] and self.height >= REFERENCE_SIZE[1]
        return cv2.resize(content, REFERENCE_SIZE, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)

    def to_native(self, x: int, y: int) -> Point:
        """1280x720 下的点换回原始截图的像素。"""
        ref_w, ref_h = REFERENCE_SIZE
        width = self.frame_size[0]
        x = min(ref_w - 1, max(0, int(x)))
        y = min(ref_h - 1, max(0, int(y)))
        return (
            min(width - 1, round(x * width / ref_w)),
            self.top + min(self.height - 1, round(y * self.height / ref_h)),
        )


def _dark_bar(band: np.ndarray) -> bool:
    """一条黑边：抽样的像素里亮一点（任一通道 > 16）的不到 1%。"""
    height, width = band.shape[:2]
    sample = band[:: max(1, height // 8), :: max(1, width // 48), :3]
    return np.count_nonzero(np.any(sample > 16, axis=2)) <= sample.shape[0] * sample.shape[1] // 100


def viewport_of(frame: np.ndarray) -> Viewport:
    """看一张原始截图里游戏画面在哪：16:10 且上下都是黑边就只取中间 16:9，其余整张缩放。"""
    height, width = frame.shape[:2]
    if width * 10 == height * 16:
        inner = round(width * 9 / 16)
        top = (height - inner) // 2
        bottom = top + inner
        if top >= 2 and bottom + 1 < height and _dark_bar(frame[: top - 1]) and _dark_bar(frame[bottom + 1 :]):
            return Viewport((width, height), top, inner)
    return Viewport((width, height), 0, height)


# ================================================================ 识别（只看 1280x720 画面，不发操作）


@cache
def load_template(name: str) -> np.ndarray:
    """读模板图（BGR）。tool_tab 用钓鱼那边已有的那张，其余在 assets/daily/。"""
    path = TOOL_TAB_PATH if name == "tool_tab" else ASSETS / f"{name}.png"
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(img)


def match_template(frame: np.ndarray, name: str, roi: Roi, threshold: float = 0.78) -> Point | None:
    """在 roi 里找模板，返回最像那处的中心；不够像返回 None。"""
    tpl = load_template(name)
    rx, ry, rw, rh = roi
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return None
    res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < threshold:
        return None
    return (rx + int(max_loc[0]) + tw // 2, ry + int(max_loc[1]) + th // 2)


_ORANGE_BADGE_LOWER = np.array([2, 130, 160], dtype=np.uint8)
_ORANGE_BADGE_UPPER = np.array([20, 255, 255], dtype=np.uint8)


def find_gift_badges(frame: np.ndarray, roi: Roi, threshold: float = 0.76, prefilter: bool = True) -> list[Point]:
    """找 roi 里所有橙色礼物角标的中心，挨得近（16 像素内）的算一个，按从左到右、再从上到下排。

    prefilter：先在半分辨率下数橙色像素，太少就直接当没有（万象收藏分类页、收藏值页用；主界面不用，和 MaaPetit 一样）。
    """
    tpl = load_template("gift_badge")
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return []
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return []
    if prefilter:
        # 一个 20x20 的角标大约 200 个橙色像素，半分辨率下 50 个左右
        hsv = cv2.cvtColor(crop[::2, ::2], cv2.COLOR_BGR2HSV)
        if int(cv2.countNonZero(cv2.inRange(hsv, _ORANGE_BADGE_LOWER, _ORANGE_BADGE_UPPER))) < 14:
            return []
    res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= threshold)
    raw_hits = sorted(
        ((float(res[y, x]), rx + int(x) + tw // 2, ry + int(y) + th // 2) for y, x in zip(ys, xs, strict=True)),
        reverse=True,
    )
    deduped: list[Point] = []
    for _, px, py in raw_hits:
        if all(abs(px - hx) > 16 or abs(py - hy) > 16 for hx, hy in deduped):
            deduped.append((px, py))
    deduped.sort(key=lambda pt: (pt[0], pt[1]))
    return deduped


def is_card_claimed(frame: np.ndarray, cx: int, cy: int) -> bool:
    """七盏茶卡片领过了：卡片上半截变成暗一点的橄榄金色（没领的是亮奶油色）。"""
    patch = frame[max(0, cy - 42) : min(720, cy - 12), max(0, cx - 35) : min(1280, cx + 35)]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    olive_ratio = float(np.mean((hsv[:, :, 1] >= 65) & (hsv[:, :, 2] <= 205)))
    return olive_ratio >= 0.45


def has_red_dot(frame: np.ndarray, roi: Roi) -> bool:
    """roi 里有小红点（鲜红色像素至少 24 个）。"""
    rx, ry, rw, rh = roi
    patch = frame[ry : ry + rh, rx : rx + rw]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 145, 165], dtype=np.uint8), np.array([15, 255, 255], dtype=np.uint8))
    mask2 = cv2.inRange(hsv, np.array([165, 145, 165], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    return int(cv2.countNonZero(cv2.bitwise_or(mask1, mask2))) >= 24


def frame_changed(prev: np.ndarray | None, curr: np.ndarray, roi: Roi) -> bool:
    """roi 里两帧差得够多（平均差 > 2.5）= 画面动了。"""
    if prev is None or prev.shape != curr.shape:
        return True
    rx, ry, rw, rh = roi
    diff = cv2.absdiff(prev[ry : ry + rh, rx : rx + rw], curr[ry : ry + rh, rx : rx + rw])
    return float(np.mean(diff)) > 2.5


def frame_animating(prev: np.ndarray | None, curr: np.ndarray) -> bool:
    """结算画面还在动：整屏（去掉一圈边）平均差 > 1，或者有至少 150 个像素变化很大（进度条在走）。"""
    if prev is None or prev.shape != curr.shape:
        return True
    fh, fw = curr.shape[:2]
    margin_x = min(40, fw // 10)
    margin_y = min(40, fh // 10)
    a = prev[margin_y : fh - margin_y, margin_x : fw - margin_x]
    b = curr[margin_y : fh - margin_y, margin_x : fw - margin_x]
    if a.size == 0:
        return False
    diff = cv2.absdiff(a, b)
    if float(np.mean(diff)) > 1.0:
        return True
    max_ch = np.max(diff, axis=2)
    return int(np.count_nonzero(max_ch > 20)) >= 150


def encyclopedia_main_target(bx: int, by: int) -> tuple[str, int, int]:
    """万象收藏主界面上的角标 → 它所在按钮的名字和中心（点按钮中间，不点角标）。

    角标在按钮的右上方：找左边不超过角标右 18 像素、下边不超过角标上 18 像素、150 像素以内最近的按钮；
    都不符合就点角标左下方一点。
    """
    best: tuple[float, str, int, int] | None = None
    for name, cx, cy in ENCYCLOPEDIA_MAIN_TARGETS:
        if cx <= bx + 18 and cy >= by - 18:
            dist = ((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5
            if dist <= 150.0 and (best is None or dist < best[0]):
                best = (dist, name, cx, cy)
    if best is not None:
        return (best[1], best[2], best[3])
    return ("分类", max(40, bx - 46), min(680, by + 30))


def is_encyclopedia_bar_expanded(frame: np.ndarray) -> bool:
    """分类页底部的收集度进度条展开了：(380..1160, 640..688) 大半是深棕色。"""
    hsv = cv2.cvtColor(frame[640:688, 380:1160], cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2] < 95)) >= 0.55


def is_encyclopedia_top_tab_selected(frame: np.ndarray, tab_x: int) -> bool:
    """顶上的子标签选中了：圆圈下半截（y=45..63）是亮黄色。"""
    x1 = max(0, tab_x - 14)
    x2 = min(frame.shape[1], tab_x + 14)
    patch = frame[45:63, x1:x2]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 180)
    return float(np.mean(mask)) >= 0.18


def has_redeem_inline_error(frame: np.ndarray) -> bool:
    """兑换框里输入框上面出了红字提示（红色像素至少 300 个）。"""
    rx, ry, rw, rh = REDEEM_INLINE_ERR_ROI
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 100, 140], dtype=np.uint8), np.array([15, 255, 255], dtype=np.uint8))
    m2 = cv2.inRange(hsv, np.array([165, 100, 140], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    return int(cv2.countNonZero(cv2.bitwise_or(m1, m2))) >= 300


def parse_redeem_codes(raw: str) -> list[str]:
    """把用户填的兑换码拆开（空白、逗号、分号、竖线、顿号都算分隔），去掉重复的，保持原来的先后。"""
    codes: list[str] = []
    seen: set[str] = set()
    for tok in re.split(CODE_SEPARATORS, str(raw or "").strip()):
        code = tok.strip()
        if not code or code in seen:
            continue
        seen.add(code)
        codes.append(code)
    return codes


def load_builtin_codes(path: Path = REDEEM_CODES_PATH) -> list[str]:
    """读内置兑换码（redeem_codes.json 里的 codes）；文件坏了就当没有。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    raw = data.get("codes") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        return []
    return parse_redeem_codes(" ".join(str(x) for x in raw if x))


def is_terminal_redeem_message(msg_text: str) -> bool:
    """这条兑换结果说明这个码已经结束了（成功 / 用过 / 过期 / 无效），以后不用再试。

    「未开启」这类和网络、冷却之类暂时的提示不算。
    """
    text = str(msg_text or "").strip()
    if not text:
        return False
    if any(kw in text for kw in ("未开启", "尚未开启", "暂未开启")):
        return False
    if any(kw in text for kw in REDEEM_DEFINITE_TERMINAL_KEYWORDS):
        return True
    if any(kw in text for kw in REDEEM_NON_TERMINAL_HINTS):
        return False
    return any(kw in text for kw in REDEEM_FALLBACK_TERMINAL_KEYWORDS)


# ================================================================ Screen：1280x720 下的游戏画面


class Screen:
    """1280x720 下看游戏：截图换成 1280x720、在区域里认字、找模板，点击时换回原始截图的像素。

    每个操作开始前都看一下 should_stop，要停就抛 Stopped。等待也是一小段一小段地等，随时能停。
    拿不到截图（游戏不在前台）时一直等到能拿到为止，这段时间不算进 wait_for_text 之类的超时。
    """

    def __init__(
        self,
        io: DailyIO,
        reader: TextReader | None,
        should_stop: Callable[[], bool],
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.io = io
        self.reader = reader
        self.should_stop = should_stop
        self.sleep = sleep
        self.clock = clock
        self.viewport: Viewport | None = None  # 最近一张截图的画面位置，点击按它换算
        self._paused = 0.0  # 等截图（游戏不在前台）总共花了多久

    @property
    def can_read(self) -> bool:
        return self.reader is not None

    def check(self) -> None:
        if self.should_stop():
            raise Stopped()

    def now(self) -> float:
        """不算等截图那些时间的钟，超时都按它算。"""
        return self.clock() - self._paused

    def wait(self, seconds: float) -> None:
        """等这么久，每 WAIT_STEP 秒看一下要不要停。"""
        self.check()
        remaining = float(seconds)
        while remaining > 0:
            step = min(WAIT_STEP, remaining)
            self.sleep(step)
            remaining -= step
            self.check()

    def grab(self) -> np.ndarray:
        """截一张图换成 1280x720。拿不到就一直等（随时能停）。"""
        self.check()
        started: float | None = None
        while True:
            frame = self.io.grab()
            if frame is not None and frame.ndim == 3 and frame.shape[2] >= 3 and frame.size > 0:
                break
            if started is None:
                started = self.clock()
            self.wait(NO_FRAME_RETRY)
        if started is not None:
            self._paused += self.clock() - started
        frame = np.ascontiguousarray(frame[:, :, :3])
        self.viewport = viewport_of(frame)
        return self.viewport.normalize(frame)

    def _frame(self, frame: np.ndarray | None) -> np.ndarray:
        return self.grab() if frame is None else frame

    # ------------------------------------------------------------ 认字

    def read(self, roi: Roi = FULL_ROI, frame: np.ndarray | None = None) -> list[TextLine]:
        """认 roi 里的字，按从上到下、再从左到右排。没有文字识别时返回空。"""
        frame = self._frame(frame)
        if self.reader is None:
            return []
        rx, ry, rw, rh = roi
        # 直接把这块区域（不复制）交给文字识别；RapidOcrReader 自己会转成连续内存
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.size == 0:
            return []
        out: list[TextLine] = []
        for text, (x, y, w, h) in self.reader.lines(crop):
            text = str(text).strip()
            if text and w > 0 and h > 0:
                out.append(TextLine(text, (rx + int(x), ry + int(y), int(w), int(h))))
        out.sort(key=lambda line: (line.box[1], line.box[0]))
        return out

    def find_text(
        self,
        patterns: str | Iterable[str],
        roi: Roi = FULL_ROI,
        exact: bool = False,
        frame: np.ndarray | None = None,
    ) -> list[TextHit]:
        """在 roi 里找字：exact 要整行一样，否则包含就算。先按 patterns 的先后，再按从上到下的顺序排，每行只出现一次。"""
        pattern_list = [patterns] if isinstance(patterns, str) else list(patterns)
        if not pattern_list:
            return []
        lines = self.read(roi, frame)
        hits: list[TextHit] = []
        used: set[int] = set()
        for pattern in pattern_list:
            for i, line in enumerate(lines):
                if i in used:
                    continue
                if (line.text == pattern) if exact else (pattern in line.text):
                    used.add(i)
                    hits.append(TextHit(line.text, *line.center))
        return hits

    def first_text(
        self,
        patterns: str | Iterable[str],
        roi: Roi = FULL_ROI,
        exact: bool = False,
        frame: np.ndarray | None = None,
    ) -> TextHit | None:
        hits = self.find_text(patterns, roi, exact, frame)
        return hits[0] if hits else None

    def wait_for_text(
        self,
        patterns: str | Iterable[str],
        roi: Roi = FULL_ROI,
        timeout: float = 5.0,
        exact: bool = False,
        interval: float = 0.45,
    ) -> TextHit | None:
        """每 interval 秒截一张图找字，最多等 timeout 秒。"""
        deadline = self.now() + max(0.1, float(timeout))
        while True:
            hit = self.first_text(patterns, roi, exact)
            if hit is not None:
                return hit
            if self.now() >= deadline:
                return None
            self.wait(interval)

    # ------------------------------------------------------------ 模板

    def match_template(
        self, name: str, roi: Roi, threshold: float = 0.78, frame: np.ndarray | None = None
    ) -> Point | None:
        return match_template(self._frame(frame), name, roi, threshold)

    def find_badges(
        self, roi: Roi, threshold: float = 0.76, frame: np.ndarray | None = None, prefilter: bool = True
    ) -> list[Point]:
        return find_gift_badges(self._frame(frame), roi, threshold, prefilter)

    # ------------------------------------------------------------ 操作（坐标都是 1280x720 的）

    def _native(self, x: int, y: int) -> Point:
        if self.viewport is None:
            self.grab()
        assert self.viewport is not None
        return self.viewport.to_native(x, y)

    def _after(self, ok: bool, post_delay: float) -> bool:
        if ok and post_delay > 0:
            self.wait(post_delay)
        return ok

    def click(self, x: int, y: int, post_delay: float = 0.45) -> bool:
        self.check()
        nx, ny = self._native(x, y)
        return self._after(bool(self.io.click(nx, ny)), post_delay)

    def key(self, vk: int, post_delay: float = 0.4) -> bool:
        self.check()
        return self._after(bool(self.io.press_key(vk)), post_delay)

    def scroll(self, x: int, y: int, notches: int, post_delay: float = 0.25) -> bool:
        self.check()
        nx, ny = self._native(x, y)
        return self._after(bool(self.io.scroll(nx, ny, notches)), post_delay)

    def drag(self, x0: int, y0: int, x1: int, y1: int, seconds: float, post_delay: float = 0.35) -> bool:
        self.check()
        a = self._native(x0, y0)
        b = self._native(x1, y1)
        return self._after(bool(self.io.drag(a[0], a[1], b[0], b[1], seconds)), post_delay)


# ================================================================ 每日领奖流程


@dataclass
class DailyOptions:
    mail: bool = True
    events: bool = True
    encyclopedia: bool = True
    bazaar: bool = False  # 只在已经站在星空街市里（右上角有「街市导览」）时领；不在就跳过
    redeem: bool = False
    delete_read_mail: bool = False
    builtin_codes: bool = True
    custom_codes: str = ""  # 用空白、逗号、分号、竖线、顿号隔开


class DailyRoutine:
    """按顺序跑每日领奖。每一项开始时先看自己在哪个画面，结束时回到大世界。

    某一项失败（返回 False 或出了 Stopped 以外的错）只记日志，接着做下一项；Stopped 一路往外抛。
    每一项的结果写在 last_result 里：「完成」「跳过：原因」「失败：原因」。
    """

    def __init__(
        self,
        options: DailyOptions,
        screen: Screen,
        log: Callable[[str], None],
        redeemed: set[str],
        on_redeemed: Callable[[str], None],
    ) -> None:
        self.options = options
        self.screen = screen
        self.log = log
        self.redeemed = redeemed
        self.on_redeemed = on_redeemed
        self.last_result = ""
        self._skip_reason: str | None = None
        self._fail_reason: str | None = None

    # ------------------------------------------------------------ 整体

    def run(self) -> dict[str, str]:
        """按 飞件箱 → 活动中心 → 万象收藏 → 星空街市每日交游 → 兑换码 的顺序跑勾选了的项。"""
        plan: list[tuple[str, bool, Callable[[], bool]]] = [
            ("飞件箱", self.options.mail, self.claim_mail),
            ("活动中心", self.options.events, self.claim_events),
            ("万象收藏", self.options.encyclopedia, self.claim_encyclopedia),
            ("星空街市每日交游", self.options.bazaar, self.claim_bazaar_daily),
            ("兑换码", self.options.redeem, self.redeem_codes),
        ]
        results: dict[str, str] = {}
        for name, enabled, step in plan:
            if not enabled:
                results[name] = "跳过：没勾选"
                continue
            step()
            results[name] = self.last_result
        summary = "，".join(f"{k}{v}" for k, v in results.items())
        self.log(f"每日领奖结束：{summary}")
        return results

    def claim_mail(self) -> bool:
        return self._module("飞件箱", self._claim_mail)

    def claim_events(self) -> bool:
        return self._module("活动中心", self._claim_events)

    def claim_encyclopedia(self) -> bool:
        return self._module("万象收藏", self._claim_encyclopedia)

    def claim_bazaar_daily(self) -> bool:
        return self._module("星空街市每日交游", self._claim_bazaar_daily)

    def redeem_codes(self) -> bool:
        return self._module("兑换码", self._redeem_codes)

    def _module(self, name: str, body: Callable[[], bool]) -> bool:
        """跑一项：返回 True = 做完了（或者没什么要做、跳过了），False = 没做成。"""
        self._skip_reason = None
        self._fail_reason = None
        if not self.screen.can_read:
            self.last_result = "跳过：没有文字识别（OCR）"
            self.log(f"【{name}】跳过：没装文字识别（OCR），认不出按钮上的字")
            return False
        self.log(f"开始【{name}】")
        try:
            ok = body()
        except Stopped:
            raise
        except Exception as exc:  # noqa: BLE001 —— 一项出错不影响后面几项
            self.last_result = f"失败：出错了（{exc!r}）"
            self.log(f"【{name}】出错了（{exc!r}），先回到大世界，接着做下一项")
            self._safe_return()
            return False
        if ok:
            self.last_result = f"跳过：{self._skip_reason}" if self._skip_reason else "完成"
        else:
            self.last_result = f"失败：{self._fail_reason or '没走完'}"
            self.log(f"【{name}】没做成（{self._fail_reason or '没走完'}），先回到大世界，接着做下一项")
            self._safe_return()
        return ok

    def _safe_return(self) -> None:
        try:
            self._return_to_main_hud()
        except Stopped:
            raise
        except Exception as exc:  # noqa: BLE001
            self.log(f"回大世界时又出错了（{exc!r}）")

    def _skip(self, reason: str) -> bool:
        self._skip_reason = reason
        self.log(f"跳过：{reason}")
        return True

    def _fail(self, reason: str) -> bool:
        self._fail_reason = reason
        return False

    # ------------------------------------------------------------ 小动作（带日志）

    def _click(self, x: int, y: int, why: str, post_delay: float = 0.45) -> bool:
        self.log(f"点{why} ({x},{y})")
        return self.screen.click(x, y, post_delay)

    def _key(self, vk: int, why: str, post_delay: float = 0.4) -> bool:
        names = {VK_ESCAPE: "Esc", VK_F2: "F2", VK_F5: "F5"}
        self.log(f"按 {names.get(vk, hex(vk))} {why}")
        return self.screen.key(vk, post_delay)

    def _click_text(
        self,
        patterns: str | Iterable[str],
        roi: Roi,
        post_delay: float = 0.65,
        exact: bool = False,
        frame: np.ndarray | None = None,
    ) -> TextHit | None:
        """找到字就点它的中心；找不到返回 None，不点。"""
        hit = self.screen.first_text(patterns, roi, exact, frame)
        if hit is None:
            return None
        self.log(f"点「{hit.text}」({hit.cx},{hit.cy})")
        if self.screen.click(hit.cx, hit.cy, post_delay):
            return hit
        return None

    def _click_text_or(
        self,
        patterns: str | Iterable[str],
        roi: Roi,
        fallback: Point,
        what: str,
        post_delay: float = 0.65,
        exact: bool = False,
    ) -> None:
        """找到字就点字，找不到就点默认位置。"""
        if self._click_text(patterns, roi, post_delay, exact) is None:
            self._click(fallback[0], fallback[1], f"{what}（没认出字，点默认位置）", post_delay)

    # ------------------------------------------------------------ 认画面

    def _is_main_hud(self, frame: np.ndarray) -> bool:
        """大世界：右下角有 Tab 工具标记，或者右上角有 星湾 / 络米足迹 / 背包 / 街市导览。"""
        if match_template(frame, "tool_tab", TOOL_TAB_ROI, 0.75) is not None:
            return True
        return self.screen.first_text(MAIN_HUD_KEYWORDS, MAIN_HUD_TEXT_ROI, frame=frame) is not None

    def _is_phone_open(self, frame: np.ndarray) -> bool:
        """手机菜单开着：底栏有飞件箱 / 设置图标，或者认出了手机里的应用名。"""
        if match_template(frame, "phone_mail", PHONE_DOCK_ROI, 0.78) is not None:
            return True
        if match_template(frame, "phone_settings", PHONE_DOCK_ROI, 0.78) is not None:
            return True
        return self.screen.first_text(PHONE_APP_KEYWORDS, PHONE_APPS_ROI, exact=True, frame=frame) is not None

    def _has_reward_popup(self, frame: np.ndarray, include_title: bool = True) -> bool:
        """奖励弹窗：只看屏幕下方中间的「点击屏幕继续」和上方中间的「获得物品」，不会误认卡片说明。"""
        if self.screen.first_text(REWARD_POPUP_PROMPT_KEYWORDS, REWARD_POPUP_PROMPT_ROI, frame=frame) is not None:
            return True
        return (
            include_title
            and self.screen.first_text(REWARD_POPUP_TITLE_KEYWORDS, REWARD_POPUP_TITLE_ROI, frame=frame) is not None
        )

    def _dismiss_reward_popup(self, anchor: tuple[str, ...], anchor_roi: Roi) -> bool:
        """关奖励弹窗，直到看到原来页面的标题（最多点 4 次）。点过就返回 True。"""
        dismissed = False
        for _ in range(4):
            frame = self.screen.grab()
            if self._has_reward_popup(frame, include_title=False):
                self._click(*REWARD_DISMISS_PT, "屏幕下方关掉奖励弹窗", 0.55)
                dismissed = True
                continue
            if self.screen.first_text(anchor, anchor_roi, frame=frame) is not None:
                return dismissed
            # 原来页面的标题不见了：多半是没有「点击屏幕继续」的奖励弹窗，点下方空白处
            self._click(*REWARD_DISMISS_PT, "屏幕下方（页面标题不见了，可能有弹窗）", 0.55)
            dismissed = True
        return dismissed

    def _ensure_phone_open(self) -> bool:
        """打开手机菜单：大世界按 Esc；在别的页面就点右上角 X（没有就按 Esc）关掉。最多试 4 次。"""
        for _ in range(4):
            frame = self.screen.grab()
            if self._is_phone_open(frame):
                return True
            if self._is_main_hud(frame):
                self._key(VK_ESCAPE, "打开手机", 0.8)
                continue
            pt = match_template(frame, "close_x", CLOSE_X_ROI, 0.78)
            if pt is not None:
                self._click(pt[0], pt[1], "右上角 X 关掉当前页面", 0.7)
            else:
                self._key(VK_ESCAPE, "关掉当前页面（没看到 X）", 0.7)
        return self._is_phone_open(self.screen.grab())

    def back_to_world(self) -> bool:
        """关掉开着的页面回到大世界（一条龙里换到不会自己关页面的任务之前用）。"""
        return self._return_to_main_hud()

    def _return_to_main_hud(self) -> bool:
        """关掉打开的页面回到大世界：手机开着按 Esc；别的页面点右上角 X（没有就按 Esc）。最多 4 次。"""
        for _ in range(4):
            frame = self.screen.grab()
            if self._is_main_hud(frame):
                return True
            if self._is_phone_open(frame):
                self._key(VK_ESCAPE, "关掉手机", 0.65)
                continue
            pt = match_template(frame, "close_x", CLOSE_X_ROI, 0.78)
            if pt is not None:
                self._click(pt[0], pt[1], "右上角 X 关掉页面", 0.65)
            else:
                self._key(VK_ESCAPE, "关掉页面（没看到 X）", 0.65)
        return self._is_main_hud(self.screen.grab())

    # ------------------------------------------------------------ 飞件箱

    def _claim_mail(self) -> bool:
        delete_read = self.options.delete_read_mail
        frame = self.screen.grab()
        in_mail = self.screen.first_text(MAIL_HEADER_KEYWORDS, MAIL_HEADER_ROI, frame=frame) is not None
        if not in_mail:
            if not self._ensure_phone_open():
                self.log("打不开手机菜单，不领飞件箱了")
                return self._fail("打不开手机菜单")
            frame = self.screen.grab()
            mail_pt = match_template(frame, "phone_mail", PHONE_DOCK_ROI, 0.74) or PHONE_MAIL_FALLBACK
            self._click(mail_pt[0], mail_pt[1], "手机底栏的飞件箱", 0.9)
            if self.screen.wait_for_text(MAIL_HEADER_KEYWORDS, MAIL_HEADER_ROI, timeout=4.0) is None:
                self.log("没看到飞件箱页面")
                self._return_to_main_hud()
                return self._fail("没进到飞件箱")

        claimed_tabs: list[str] = []
        for tab_name, tab_fallback in (("日常飞件", MAIL_DAILY_TAB_FALLBACK), ("系统飞件", MAIL_SYS_TAB_FALLBACK)):
            self._click_text_or(tab_name, MAIL_TABS_ROI, tab_fallback, f"「{tab_name}」标签", 0.6)
            self._click_text_or(
                ("领取全部", "一键领取"), MAIL_CLAIM_ALL_ROI, MAIL_CLAIM_ALL_FALLBACK, "「领取全部」", 0.8
            )
            self._dismiss_reward_popup(MAIL_HEADER_KEYWORDS, MAIL_HEADER_ROI)
            claimed_tabs.append(tab_name)
            if delete_read:
                self._click_text_or("删除已读", MAIL_DELETE_READ_ROI, MAIL_DELETE_READ_FALLBACK, "「删除已读」", 0.6)
                # 有确认框就点确认
                self._click_text(("确认", "确定"), MAIL_DELETE_CONFIRM_ROI, 0.5)

        self._return_to_main_hud()
        suffix = "（并删了已读）" if delete_read else ""
        self.log(f"飞件箱领完了：{' / '.join(claimed_tabs)}{suffix}")
        return True

    # ------------------------------------------------------------ 活动中心

    def _claim_safe_buttons(self) -> int:
        """在活动内容区找「领取」「签到」之类的按钮点，带购买 / 充值 / 前往等字的不点。最多点 6 次。"""
        claimed = 0
        for _ in range(6):
            lines = self.screen.read(EVENTS_CONTENT_ROI)
            target: TextLine | None = None
            for kw in SAFE_CLAIM_KEYWORDS:
                for line in lines:
                    text = line.text
                    if any(bad in text for bad in FORBIDDEN_BUTTON_KEYWORDS):
                        continue
                    if text == kw or (len(text) <= 6 and kw in text):
                        target = line
                        break
                if target is not None:
                    break
            if target is None:
                break
            cx, cy = target.center
            self._click(cx, cy, f"「{target.text}」按钮", 0.8)
            self._dismiss_reward_popup(("活动中心",), EVENTS_HEADER_ROI)
            claimed += 1
        return claimed

    def _handle_seven_tea(self) -> int:
        """七盏茶每天只能领一张：只点第一张没领过的卡片，点完不管领没领到都不再点后面的。"""
        frame = self.screen.grab()
        for i, (cx, cy) in enumerate(SEVEN_TEA_CARDS, 1):
            if is_card_claimed(frame, cx, cy):
                continue
            self._click(cx, cy, f"七盏茶第 {i} 张卡片（第一张没领的）", 0.75)
            if self._dismiss_reward_popup(("活动中心",), EVENTS_HEADER_ROI):
                return 1
            return 0
        self.log("七盏茶的卡片都领过了")
        return 0

    def _claim_events(self) -> bool:
        frame = self.screen.grab()
        in_events = self.screen.first_text("活动中心", EVENTS_HEADER_ROI, frame=frame) is not None
        if not in_events:
            opened = False
            if self._is_main_hud(frame):
                self._key(VK_F2, "打开活动中心", 1.0)
                opened = self.screen.wait_for_text("活动中心", EVENTS_HEADER_ROI, timeout=2.5) is not None
            if not opened:
                if not self._ensure_phone_open():
                    self.log("打不开手机菜单，不领活动中心了")
                    return self._fail("打不开手机菜单")
                if self._click_text("活动中心", PHONE_APPS_ROI, 1.0) is None:
                    self.log("手机里没认出「活动中心」")
                    self._return_to_main_hud()
                    return self._fail("手机里没找到活动中心")
                if self.screen.wait_for_text("活动中心", EVENTS_HEADER_ROI, timeout=4.5) is None:
                    self.log("没进到活动中心")
                    self._return_to_main_hud()
                    return self._fail("没进到活动中心")

        total = 0
        visited: set[str] = set()
        for cat_idx, (cat_x, cat_y) in enumerate(EVENTS_CAT_POINTS):
            if cat_idx > 0:
                self._click(cat_x, cat_y, "活动中心第二个分类", 0.65)
            frame = self.screen.grab()
            # 标签：去掉一个字的碎片和已经看过的；同一行（上下差不到 24 像素）只留最上面那个
            rows: list[TextLine] = []
            for line in sorted(self.screen.read(EVENTS_PILLS_ROI, frame), key=lambda ln: ln.box[1]):
                if len(line.text) < 2 or line.text in visited:
                    continue
                if rows and abs(line.box[1] - rows[-1].box[1]) < 24:
                    continue
                rows.append(line)

            for line in rows:
                label = line.text
                visited.add(label)
                px, py, pw, ph = line.box
                pill_roi = (max(0, px - 25), max(0, py - 22), min(250, pw + 75), min(70, ph + 36))
                is_tea = "七日" in label or "七盏茶" in label
                named = is_tea or "成长礼" in label or "签到" in label
                if not named and not has_red_dot(frame, pill_roi):
                    continue
                why = "名字是签到类活动" if named else "标签上有小红点"
                cx, cy = line.center
                self._click(cx, cy, f"活动「{label}」（{why}）", 0.75)
                if is_tea:
                    total += self._handle_seven_tea()
                total += self._claim_safe_buttons()
                frame = self.screen.grab()

        self._return_to_main_hud()
        self.log(f"活动中心领完了：一共点了 {total} 次领奖 / 签到")
        return True

    # ------------------------------------------------------------ 星空街市每日交游

    def _claim_bazaar_daily(self) -> bool:
        frame = self.screen.grab()
        in_guide = self.screen.first_text(BAZAAR_GUIDE_KEYWORDS, BAZAAR_GUIDE_ROI, frame=frame) is not None
        if not in_guide:
            if self._is_phone_open(frame):
                self._return_to_main_hud()
                frame = self.screen.grab()
            if self.screen.first_text("街市导览", BAZAAR_HUD_ROI, frame=frame) is None:
                return self._skip("不在星空街市（右上角没有「街市导览」），自动走过去以后再做")
            self._key(VK_F5, "打开街市导览", 0.9)
            if self.screen.wait_for_text(BAZAAR_GUIDE_KEYWORDS, BAZAAR_GUIDE_ROI, timeout=3.5) is not None:
                frame = self.screen.grab()
                in_guide = True
        if not in_guide:
            self.log("没打开街市导览")
            return self._fail("没打开街市导览")

        if self.screen.first_text("每日交游", BAZAAR_DAILY_TAB_ROI, frame=frame) is None:
            self._click(*BAZAAR_TAB_DAILY, "「每日交游」标签", 0.6)
            frame = self.screen.grab()
        cap_hit = self.screen.first_text("上限", BAZAAR_CAP_ROI, frame=frame)
        cap_before = cap_hit.text if cap_hit else ""

        claimed = 0
        for _ in range(8):
            hit = self.screen.first_text("领取", BAZAAR_CARDS_ROI, exact=True)
            if hit is None:
                break
            self._click(hit.cx, hit.cy, "每日交游卡片上的「领取」", 0.8)
            self._dismiss_reward_popup(BAZAAR_GUIDE_KEYWORDS, BAZAAR_GUIDE_ROI)
            claimed += 1

        after = self.screen.grab()
        cap_after = self.screen.first_text("上限", BAZAAR_CAP_ROI, frame=after)
        cap_info = cap_after.text if cap_after else cap_before
        pt = match_template(after, "close_x", CLOSE_X_ROI, 0.75)
        if pt is not None:
            self._click(pt[0], pt[1], "右上角 X 关掉街市导览", 0.6)
        else:
            self._key(VK_ESCAPE, "关掉街市导览（没看到 X）", 0.6)
        self._return_to_main_hud()
        extra = f"（{cap_info}）" if cap_info else ""
        self.log(f"每日交游领完了：领了 {claimed} 项{extra}")
        return True

    # ------------------------------------------------------------ 万象收藏

    def _is_encyclopedia_main_header(self, frame: np.ndarray) -> bool:
        """万象收藏主界面（标题是「万象收藏」，不是「万象收藏值」）。"""
        hit = self.screen.first_text("万象收藏", ENCYCLOPEDIA_HEADER_ROI, frame=frame)
        return hit is not None and "收藏值" not in hit.text

    def _is_encyclopedia_value_header(self, frame: np.ndarray) -> bool:
        hit = self.screen.first_text("万象收藏", ENCYCLOPEDIA_HEADER_ROI, frame=frame)
        return hit is not None and "收藏值" in hit.text

    def _dismiss_encyclopedia_reward(self) -> bool:
        """关万象收藏里的「获得物品」弹窗（最多点 4 次）。"""
        dismissed = False
        for _ in range(4):
            if not self._has_reward_popup(self.screen.grab()):
                break
            self._click(*REWARD_DISMISS_PT, "屏幕下方关掉获得物品弹窗", 0.65)
            dismissed = True
        return dismissed

    def _settle_confirm(self, frame: np.ndarray) -> TextHit | None:
        return self.screen.first_text("确认", ENCYCLOPEDIA_SETTLE_CONFIRM_ROI, exact=True, frame=frame)

    def _settle_value_intro(self) -> np.ndarray:
        """进收藏值页时可能先放「有XX条新的万象记录」结算动画，再出一个「确认」：等它放完、点掉，最多 15 秒。"""
        deadline = self.screen.now() + ENCYCLOPEDIA_SETTLE_MAX_WAIT
        prev: np.ndarray | None = None
        quiet = 0
        splash_static = 0
        confirm_clicks = 0
        frame = self.screen.grab()
        while True:
            if self._is_encyclopedia_main_header(frame) or self._is_encyclopedia_value_header(frame):
                return frame
            if self._has_reward_popup(frame):
                self._dismiss_encyclopedia_reward()
                prev, quiet, splash_static = None, 0, 0
                frame = self.screen.grab()
                continue
            confirm = self._settle_confirm(frame)
            if confirm is not None and confirm_clicks < 4:
                self._click(confirm.cx, confirm.cy, "万象记录结算的「确认」", 0.9)
                confirm_clicks += 1
                prev, quiet, splash_static = None, 0, 0
                frame = self.screen.grab()
                continue
            animating = prev is not None and frame_animating(prev, frame)
            splash = self.screen.first_text(ENCYCLOPEDIA_SETTLE_KEYWORDS, ENCYCLOPEDIA_SETTLE_TEXT_ROI, frame=frame)
            if splash is not None:
                quiet = 0
                if animating:
                    splash_static = 0
                else:
                    splash_static += 1
                    if splash_static >= 5:
                        self._click(640, 660, "屏幕下方跳过万象记录结算（停了好一会儿）", 0.7)
                        splash_static = 0
                        prev = None
                        frame = self.screen.grab()
                        continue
            elif animating or prev is None:
                quiet = 0
            else:
                quiet += 1
                if quiet >= 4:
                    return frame
            if self.screen.now() >= deadline:
                return frame
            prev = frame
            self.screen.wait(0.35)
            frame = self.screen.grab()

    def _claim_value_page(self) -> int:
        """「当前收藏值」页：点「领取」按钮或带角标的奖励，领完点右上角返回主界面。"""
        claimed = 0
        frame = self._settle_value_intro()
        for step in range(8):
            if step > 0:
                frame = self.screen.grab()
            if self._is_encyclopedia_main_header(frame):
                break
            if self._has_reward_popup(frame):
                self._dismiss_encyclopedia_reward()
                continue
            if not self._is_encyclopedia_value_header(frame):
                confirm = self._settle_confirm(frame)
                if confirm is not None:
                    self._click(confirm.cx, confirm.cy, "结算的「确认」", 0.9)
                    frame = self._settle_value_intro()
                    continue
            hit = self.screen.first_text(
                ("一键领取", "全部领取", "领取全部", "领取奖励", "领取"),
                ENCYCLOPEDIA_CLAIM_ROI,
                exact=True,
                frame=frame,
            )
            if hit is not None:
                self._click(hit.cx, hit.cy, f"收藏值的「{hit.text}」", 0.75)
                self._dismiss_encyclopedia_reward()
                claimed += 1
                continue
            badges = find_gift_badges(frame, ENCYCLOPEDIA_VALUE_BADGE_ROI, 0.76)
            if badges:
                bx, by = badges[0]
                self._click(max(60, bx - 24), min(685, by + 20), "收藏值里带角标的奖励", 0.75)
                self._dismiss_encyclopedia_reward()
                claimed += 1
                continue
            break

        for _ in range(3):
            frame = self.screen.grab()
            if self._is_encyclopedia_main_header(frame):
                break
            if self._has_reward_popup(frame):
                self._dismiss_encyclopedia_reward()
                continue
            if not self._is_encyclopedia_value_header(frame):
                confirm = self._settle_confirm(frame)
                if confirm is not None:
                    self._click(confirm.cx, confirm.cy, "结算的「确认」", 0.9)
                    continue
            self._click(*ENCYCLOPEDIA_RETURN_PT, "右上角返回万象收藏主界面", 0.75)
        return claimed

    def _claim_category_page(self) -> int:
        """分类页（植物、杂物……）：底部进度条、内容区、顶上子标签里带角标的都点一遍，领完返回主界面。"""
        claimed = 0
        tried_tabs: list[int] = []
        tried_content: list[Point] = []
        expanded_this_tab = False
        scroll_steps = 0
        last_scroll_frame: np.ndarray | None = None

        for _ in range(50):
            frame = self.screen.grab()
            if self._is_encyclopedia_main_header(frame):
                break
            if self._has_reward_popup(frame):
                self._dismiss_encyclopedia_reward()
                continue

            # 1. 底部进度条展开了：点带角标的奖励圈（角标左下方）；没展开但收集度胶囊上有角标就点开它
            bar_expanded = is_encyclopedia_bar_expanded(frame)
            if bar_expanded:
                bar_badges = find_gift_badges(frame, ENCYCLOPEDIA_MILESTONE_BAR_ROI, 0.76)
                if bar_badges:
                    bx, by = bar_badges[0]
                    self._click(max(80, bx - 24), min(690, by + 20), "收集度进度条上带角标的奖励", 0.8)
                    self._dismiss_encyclopedia_reward()
                    claimed += 1
                    continue
            elif find_gift_badges(frame, ENCYCLOPEDIA_CAPSULE_ROI, 0.76):
                expanded_this_tab = True
                self._click(*ENCYCLOPEDIA_CAPSULE_PT, "左下角收集度（上面有角标，展开进度条）", 0.65)
                continue

            # 2. 内容区里带角标的礼物（右边每组的宝箱、套装卡片），每个位置只点一次
            content = find_gift_badges(frame, ENCYCLOPEDIA_CONTENT_GIFT_ROI, 0.76)
            untried = next(
                (p for p in content if all(abs(p[0] - t[0]) > 14 or abs(p[1] - t[1]) > 14 for t in tried_content)),
                None,
            )
            if untried is not None:
                bx, by = untried
                tried_content.append(untried)
                self._click(max(70, bx - 16), min(605, by + 16), "内容区带角标的礼物", 0.8)
                if not self._dismiss_encyclopedia_reward():
                    btn = self.screen.first_text(("一键领取", "领取奖励", "领取"), ENCYCLOPEDIA_CLAIM_ROI, exact=True)
                    if btn is not None:
                        self._click(btn.cx, btn.cy, f"弹出来的「{btn.text}」", 0.8)
                        self._dismiss_encyclopedia_reward()
                claimed += 1
                continue

            # 3. 顶上带角标的子标签
            selected_has_badge = False
            next_tab: Point | None = None
            for bx, by in find_gift_badges(frame, ENCYCLOPEDIA_TOP_PILL_ROI, 0.76):
                tab_x = max(360, bx - 18)
                tab_y = max(44, min(62, by + 20))
                if is_encyclopedia_top_tab_selected(frame, tab_x):
                    selected_has_badge = True
                    continue
                if all(abs(tab_x - tx) > 22 for tx in tried_tabs):
                    next_tab = (tab_x, tab_y)
                    break

            # 4. 当前子标签自己还带角标：先展开一次收集度，再往下滚到底
            if selected_has_badge:
                if (
                    not bar_expanded
                    and not expanded_this_tab
                    and self.screen.first_text("收集度", ENCYCLOPEDIA_CAPSULE_ROI, frame=frame) is not None
                ):
                    expanded_this_tab = True
                    self._click(*ENCYCLOPEDIA_CAPSULE_PT, "左下角收集度（当前标签还有角标，展开看看）", 0.65)
                    continue
                if scroll_steps < ENCYCLOPEDIA_MAX_SCROLL_STEPS and frame_changed(
                    last_scroll_frame, frame, ENCYCLOPEDIA_SCROLL_DIFF_ROI
                ):
                    last_scroll_frame = frame
                    sx, sy = ENCYCLOPEDIA_SCROLL_PT
                    self.log(f"当前标签还有角标，在 ({sx},{sy}) 往下滚 {-ENCYCLOPEDIA_SCROLL_NOTCHES} 格")
                    if not self.screen.scroll(sx, sy, ENCYCLOPEDIA_SCROLL_NOTCHES, ENCYCLOPEDIA_SCROLL_POST_DELAY):
                        self.log("滚轮没成功，改成往上拖")
                        self.screen.drag(
                            *ENCYCLOPEDIA_SCROLL_START,
                            *ENCYCLOPEDIA_SCROLL_END,
                            ENCYCLOPEDIA_SCROLL_DRAG_S,
                            ENCYCLOPEDIA_SCROLL_POST_DELAY,
                        )
                    scroll_steps += 1
                    tried_content.clear()
                    continue

            if next_tab is not None:
                tried_tabs.append(next_tab[0])
                tried_content.clear()
                expanded_this_tab = False
                scroll_steps = 0
                last_scroll_frame = None
                self._click(next_tab[0], next_tab[1], "顶上带角标的子标签", 0.85)
                continue
            break

        for _ in range(3):
            if self._is_encyclopedia_main_header(self.screen.grab()):
                break
            self._click(*ENCYCLOPEDIA_RETURN_PT, "右上角返回万象收藏主界面", 0.8)
        return claimed

    def _claim_encyclopedia(self) -> bool:
        claimed = 0
        frame = self.screen.grab()
        in_main = self._is_encyclopedia_main_header(frame)
        in_value = (
            not in_main and self.screen.first_text("万象收藏值", ENCYCLOPEDIA_HEADER_ROI, frame=frame) is not None
        )
        in_category = (
            not in_main
            and not in_value
            and self.screen.first_text(ENCYCLOPEDIA_CATEGORY_KEYWORDS, ENCYCLOPEDIA_CATEGORY_HEADER_ROI, frame=frame)
            is not None
            and (
                is_encyclopedia_bar_expanded(frame)
                or self.screen.first_text("收集度", ENCYCLOPEDIA_CAPSULE_ROI, frame=frame) is not None
            )
        )
        if in_value:
            self.log("已经在万象收藏值页面，先领这一页")
            claimed += self._claim_value_page()
            in_main = self._is_encyclopedia_main_header(self.screen.grab())
        elif in_category:
            self.log("已经在万象收藏分类页面，先领这一页")
            claimed += self._claim_category_page()
            in_main = self._is_encyclopedia_main_header(self.screen.grab())

        if not in_main:
            if not self._ensure_phone_open():
                self.log("打不开手机菜单，不领万象收藏了")
                return self._fail("打不开手机菜单")
            if self._click_text("万象收藏", PHONE_APPS_ROI, 1.0) is None:
                self.log("手机里没认出「万象收藏」")
                self._return_to_main_hud()
                return self._fail("手机里没找到万象收藏")
            if self.screen.wait_for_text("万象收藏", ENCYCLOPEDIA_HEADER_ROI, timeout=4.5) is None:
                self.log("没进到万象收藏")
                self._return_to_main_hud()
                return self._fail("没进到万象收藏")

        tried: set[str] = set()
        for _ in range(8):
            frame = self.screen.grab()
            if not self._is_encyclopedia_main_header(frame):
                self._click(*ENCYCLOPEDIA_RETURN_PT, "右上角返回万象收藏主界面", 0.8)
                continue
            target: tuple[str, int, int] | None = None
            for bx, by in find_gift_badges(frame, ENCYCLOPEDIA_MAIN_BADGE_ROI, 0.76, prefilter=False):
                name, tx, ty = encyclopedia_main_target(bx, by)
                key = f"{name}:{tx // 20}:{ty // 20}"
                if key not in tried:
                    tried.add(key)
                    target = (name, tx, ty)
                    break
            if target is None:
                break
            name, tx, ty = target
            self._click(tx, ty, f"「{name}」（上面有礼物角标）", 0.95)
            if name == "当前收藏值":
                claimed += self._claim_value_page()
            else:
                claimed += self._claim_category_page()

        self._return_to_main_hud()
        self.log(f"万象收藏领完了：领了 {claimed} 项")
        return True

    # ------------------------------------------------------------ 兑换码

    def _pending_codes(self) -> tuple[list[str], int]:
        """要提交的码（内置的在前，自己填的在后，去掉重复）和跳过的已兑换过的个数。"""
        codes: list[str] = []
        skipped: set[str] = set()
        sources = (load_builtin_codes() if self.options.builtin_codes else []) + parse_redeem_codes(
            self.options.custom_codes
        )
        for code in sources:
            if code in self.redeemed:
                skipped.add(code)
            elif code not in codes:
                codes.append(code)
        return codes, len(skipped)

    def _wait_submit_ready(self, timeout: float = REDEEM_SUBMIT_READY_TIMEOUT) -> bool:
        """等「兑换(5s)」冷却走完，按钮上只剩「兑换」两个字。"""
        deadline = self.screen.now() + max(0.5, float(timeout))
        while True:
            text = "".join(line.text for line in self.screen.read(REDEEM_SUBMIT_ROI))
            if "兑换" in text and not any(ch in text for ch in "(（sS0123456789"):
                return True
            if self.screen.now() >= deadline:
                return False
            self.screen.wait(0.4)

    def _mark_redeemed(self, code: str) -> None:
        if code in self.redeemed:
            return  # 结果晚到的码可能已经记过了
        self.redeemed.add(code)
        self.on_redeemed(code)

    def _late_redeem_result(self, code: str | None) -> int | None:
        """上一个码的「兑换提示」对话框晚到了（等它的时候没出来）：读结果、记下来、点「确认」关掉。
        没有这个对话框返回 None；有的话返回成功了几个（0 或 1）。"""
        if self.screen.first_text(("兑换提示",), REDEEM_RESULT_DIALOG_ROI) is None:
            return None
        msg = " ".join(line.text for line in self.screen.read(REDEEM_RESULT_TEXT_ROI))
        ok = 0
        if code is not None:
            if "成功" in msg:
                ok = 1
            if is_terminal_redeem_message(msg):
                self._mark_redeemed(code)
        self.log(f"兑换码 {code or '上一个码'} 的结果晚到了：{msg or '已提交'}")
        self._click_text_or("确认", REDEEM_CONFIRM_ROI, REDEEM_CONFIRM_FALLBACK, "「确认」", 0.65, exact=True)
        return ok

    def _redeem_codes(self) -> bool:
        codes, skipped = self._pending_codes()
        if not codes:
            if skipped:
                return self._skip(f"{skipped} 个兑换码都兑换过了")
            return self._skip("没有要兑换的码（没填，也没开内置兑换码）")
        skip_note = f"（跳过 {skipped} 个兑换过的）" if skipped else ""
        self.log(f"要提交 {len(codes)} 个兑换码{skip_note}")

        # 1. 走到 设置 → 账号（兑换框或账号页已经开着就不用）
        frame = self.screen.grab()
        in_modal = self.screen.first_text(REDEEM_MODAL_KEYWORDS, REDEEM_MODAL_TITLE_ROI, frame=frame) is not None
        in_account = in_modal or self.screen.first_text("前往兑换", REDEEM_GO_ROI, frame=frame) is not None
        if not in_account:
            if self.screen.first_text("设置", SETTINGS_HEADER_ROI, frame=frame) is None:
                if not self._ensure_phone_open():
                    self.log("打不开手机菜单，不兑换了")
                    return self._fail("打不开手机菜单")
                frame = self.screen.grab()
                gear = match_template(frame, "phone_settings", PHONE_DOCK_ROI, 0.74) or PHONE_SETTINGS_FALLBACK
                self._click(gear[0], gear[1], "手机底栏的设置", 0.9)
                if self.screen.wait_for_text("设置", SETTINGS_HEADER_ROI, timeout=4.0) is None:
                    self.log("没进到设置")
                    self._return_to_main_hud()
                    return self._fail("没进到设置")
            frame = self.screen.grab()
            if self.screen.first_text("前往兑换", REDEEM_GO_ROI, frame=frame) is None:
                acct = (
                    match_template(frame, "settings_account", SETTINGS_TOP_PILL_ROI, 0.72) or SETTINGS_ACCOUNT_FALLBACK
                )
                self._click(acct[0], acct[1], "设置顶上的「账号」", 0.75)
                if self.screen.wait_for_text("前往兑换", REDEEM_GO_ROI, timeout=3.5) is None:
                    self.log("设置 → 账号里没找到「前往兑换」")
                    self._return_to_main_hud()
                    return self._fail("没找到前往兑换")

        # 2. 一个个兑换：用游戏里的「粘贴」按钮（不怕输入法），粘贴不了再直接打字
        succeeded = 0
        modal_open = in_modal
        prev_code: str | None = None  # 上一个提交的码（它的「兑换提示」可能晚到）
        for idx, code in enumerate(codes, 1):
            # 上一个码的结果对话框晚到了：先点「确认」关掉，不然下面点 ×、「粘贴」都点在对话框上
            late = self._late_redeem_result(prev_code) if modal_open else None
            if late is not None:
                succeeded += late
                modal_open = False
            prev_code = None
            if not modal_open:
                if self.screen.first_text(REDEEM_MODAL_KEYWORDS, REDEEM_MODAL_TITLE_ROI) is not None:
                    modal_open = True
                else:
                    self._click_text_or("前往兑换", REDEEM_GO_ROI, REDEEM_GO_FALLBACK, "「前往兑换」", 0.65)
                    if self.screen.wait_for_text(REDEEM_MODAL_KEYWORDS, REDEEM_MODAL_TITLE_ROI, timeout=3.5) is None:
                        self.log(f"第 {idx} 个兑换码（{code}）没弹出输入框，跳过")
                        continue
                    modal_open = True
            else:
                # 上一个码出了红字以后输入框还开着：先点输入框里的 × 清空
                self._click(*REDEEM_CLEAR_PT, "输入框的 × 清空上一个码", 0.25)

            if self.screen.io.set_clipboard(code):
                self._click(*REDEEM_PASTE_PT, f"「粘贴」填入 {code}", 0.4)
            else:
                self._click(*REDEEM_INPUT_PT, "输入框（剪贴板用不了，直接打字）", 0.25)
                self.log(f"打字输入 {code}")
                self.screen.io.type_text(code)
                self.screen.wait(0.35)

            self._wait_submit_ready()
            # 点「兑换」前输入框上面已经有红字（上一个码留下的）：记下来，点完以后还是这句话就不算这个码的结果
            before = self.screen.grab()
            stale_err = (
                " ".join(line.text for line in self.screen.read(REDEEM_INLINE_ERR_ROI, before))
                if has_redeem_inline_error(before)
                else None
            )
            self._click_text_or("兑换", REDEEM_SUBMIT_ROI, REDEEM_SUBMIT_FALLBACK, "「兑换」", 0.6, exact=True)

            # 等结果：弹出「兑换提示」对话框，或者输入框上面出红字
            deadline = self.screen.now() + REDEEM_RESULT_TIMEOUT
            resolved = False
            same_err: str | None = None  # 等的这段时间里一直看到的、和上一个码一样的红字
            while self.screen.now() < deadline:
                res = self.screen.grab()
                if self.screen.first_text(("兑换提示", "确认"), REDEEM_RESULT_DIALOG_ROI, frame=res) is not None:
                    msg = " ".join(line.text for line in self.screen.read(REDEEM_RESULT_TEXT_ROI, res))
                    if "成功" in msg:
                        succeeded += 1
                    terminal = is_terminal_redeem_message(msg)
                    if terminal:
                        self._mark_redeemed(code)
                    self.log(f"兑换码 {code}：{msg or '已提交'}{'（记下来，以后不再试）' if terminal else ''}")
                    self._click_text_or(
                        "确认", REDEEM_CONFIRM_ROI, REDEEM_CONFIRM_FALLBACK, "「确认」", 0.65, exact=True
                    )
                    modal_open = False
                    resolved = True
                    break
                if has_redeem_inline_error(res):
                    msg = " ".join(line.text for line in self.screen.read(REDEEM_INLINE_ERR_ROI, res))
                    if stale_err is not None and msg == stale_err:
                        same_err = msg
                        self.screen.wait(0.35)  # 还是上一个码的红字：接着等这个码自己的结果（可能是对话框）
                        continue
                    terminal = is_terminal_redeem_message(msg)
                    if terminal:
                        self._mark_redeemed(code)
                    self.log(
                        f"兑换码 {code}：{msg or '红字提示没认出来'}{'（记下来，以后不再试）' if terminal else ''}"
                    )
                    resolved = True
                    break
                same_err = None
                self.screen.wait(0.35)
            if not resolved and same_err is not None:
                # 等满了都只有上一个码留下的这句红字：多半是同一个结果（几个过期的码连着兑换时常见），
                # 但也可能是服务器还没回。不记下来（下次再试一遍），免得把有效的码当成失效的
                self.log(f"兑换码 {code}：只看到和上一个码一样的「{same_err}」，分不清是不是它的结果，下次再试")
                resolved = True
            if not resolved:
                self.log(f"兑换码 {code} 没等到结果提示，接着下一个")
            prev_code = code

        # 最后一个码的结果对话框晚到了：别在它上面点兑换框的 ×
        late = self._late_redeem_result(prev_code) if modal_open else None
        if late is not None:
            succeeded += late
            modal_open = False
        if modal_open:
            self._click(*REDEEM_MODAL_CLOSE_PT, "兑换框右上角关掉", 0.5)
        self._return_to_main_hud()
        self.log(f"兑换码提交了 {len(codes)} 个，成功 {succeeded} 个（奖励在飞件箱里）")
        return True
