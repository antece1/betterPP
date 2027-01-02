# SPDX-License-Identifier: AGPL-3.0-only
# 友呼列表的位置、选中标记、拜访被拒的提示、赠礼面板的识别移植自 MaaPetit（https://github.com/architect9331/MaaPetit，
# 原作者 architect9331 及贡献者，AGPL-3.0-only）的 auto_recovery.py、visit_status.py、planet_gift.py。
"""去好友家放礼物（测试中）。

Esc 打开手机 → 友呼 → 星空好友里选一位 → 互动 → 拜访星球 → 过场动画按 Esc 跳过 → 等到码头
→ 拉高视角，按路线走到赠礼台（默认 W 0.6 秒、A 2 秒；没走到就转着圈找，对准了走过去），出现「放置赠礼」就按 F → 选友情惊喜礼盒 → 赠送 → 下一位，最后回家。

只送友情惊喜礼盒，没有就停下，不拿别的东西顶替。「赠送」每位好友只点一次，点了没反应也不再点，免得送两份。
"""

from __future__ import annotations

import difflib
import re
import time
from collections.abc import Callable, Iterator
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import NamedTuple, Protocol

import cv2
import numpy as np

from betterpp.config import GiftConfig
from betterpp.daily import (
    PHONE_APPS_ROI,
    VK_ESCAPE,
    DailyIO,
    DailyOptions,
    DailyRoutine,
    Roi,
    Screen,
    Stopped,
    TextLine,
    TextReader,
)

ASSETS = Path(__file__).parent / "assets" / "gift"
BOX_PATH = ASSETS / "surprise_box.png"
# 赠礼台的参考图（透明的地方是人和界面文字，不参与比对）和图里桌面中间的位置
TABLE_REFS = {
    "table_front.png": (265, 65),
    "table_near.png": (480, 120),
    "table_far.png": (175, 60),
    "table_back.png": (195, 130),
    "table_empty.png": (200, 110),  # 桌上还没有礼物，视角拉高后看到的
    "table_night.png": (110, 50),
    "table_night_near.png": (130, 50),
    "table_night_back.png": (110, 60),
}

VK_ALT = 0x12
VK_F = 0x46
VK_W = 0x57

# 下面的坐标都是 1280x720 的
PHONE_ICON_UP = 48  # 手机里图标中心在名字上面这么多
FRIENDS_TAB_ROI: Roi = (227, 10, 216, 69)
FRIEND_LIST_ROI: Roi = (115, 84, 220, 556)  # 右边的「新」角标和下面固定的「好友申请」不读
FRIEND_CLICK_X = 200
FRIEND_LINE_GAP = 34  # 同一张卡片里两行字隔 24 左右，两张卡片之间隔 45 左右
FRIEND_BARE_GAP = 52  # 没有称号的卡片，名字和状态隔 48 左右
FRIEND_STATUS = re.compile(r"^[·•.。]?(正在|在线|离线|忙碌|离开|刚刚|昨天|\d+.{0,3}前)")
FRIEND_NAME_TO_CENTER = 20
FRIEND_CENTER_RANGE = (112, 612)  # 卡片中心在这中间才算整张露出来
INTERACT_ROI: Roi = (1035, 628, 223, 67)
VISIT_ROI: Roi = (1015, 280, 260, 340)
SKIP_ROI: Roi = (1060, 10, 220, 70)
HOME_ROI: Roi = (740, 50, 120, 45)
HOME_ICON_UP = 32  # 「回家」两个字上面的门
HOME_DIALOG_ROI: Roi = (388, 180, 504, 310)
PROMPT_ROI: Roi = (730, 170, 460, 475)
PANEL_TITLE_ROI: Roi = (825, 0, 235, 115)
PANEL_BOX_ROI: Roi = (860, 56, 330, 564)
PANEL_DETAIL_ROI: Roi = (520, 120, 420, 530)

BOX_NAME = "友情惊喜礼盒"
BOX_SCORE = 0.81
# 认赠礼台：比对局部特征，朝向、光线、远近变了也认得。有赠礼台的截图对上 12 处以上，没有的最多 3 处
TABLE_MIN_POINTS = 7
TABLE_MAX_TILT = 30.0
TABLE_SCALE = (0.15, 4.0)
TABLE_HUD_TOP = 130  # 上面这一条是界面，不看
LIFT = 720  # 视角往上拉多少（鼠标往下挪）。实测鼠标 240 约转 13 度，这里约 40 度
LOOK_LOWER = 480  # 转着找赠礼台前放低这么多：太高了看不远，也和参考图差太多
SWEEP_TURN = 480  # 一次转约 26 度
SWEEP_LOOKS = 15  # 转一整圈
TABLE_CENTER = 80  # 离画面正中这么近就算对准了
TURN_PER_PX = 1.2
TURN_MAX = 480
TURN_STEP = 240  # 鼠标一下最多挪这么多，大的分几下
TURN_WAIT = 0.4
APPROACH_STEPS = 45
BLIND_STEPS = 5  # 对准以后角色会挡住它，看不见也接着往前走这么多小段，再不行就重新转着找
STUCK_DIFF = 2.5  # 走了一段画面几乎没变：撞上东西了
MAX_SWEEPS = 3

VISIT_TIMEOUT = 90.0  # 对方要同意，可能等很久
ARRIVE_TIMEOUT = 60.0
PANEL_TIMEOUT = 8.0
SEND_TIMEOUT = 6.0
HOME_TIMEOUT = 40.0
WALK_SLICE = 0.3  # 每走这么久看一眼有没有「放置赠礼」
SETTLE = 1.5  # 到码头以后镜头还在动
MAX_SCROLLS = 40
MAX_LOST = 2  # 连着这么多位都没走到赠礼台：路线不对，别把好友白跑一遍
LOST = "没走到赠礼台，要调一下路线"
GAME_DAY_HOUR = 6  # 每天早上 6 点算新的一天

# 路线走完还没看到「放置赠礼」时在附近找一找
SEARCH_ROUTE = "A0.6 W0.6 D1.2 S1.2 A1.2"

REJECTIONS = (
    (re.compile("建设中"), "星球正在建设中"),
    (re.compile("正忙|没有回应|未回应"), "对方正忙，没有回应"),
    (re.compile("关闭访问权限|未开放|未开启"), "对方关闭了访问权限"),
    (re.compile("版本不一致"), "客户端版本不一致"),
    (re.compile("人数已满|人数已达上限|满员"), "对方星球人数已满"),
    (re.compile("拒绝"), "对方拒绝了"),
    (re.compile("无法拜访|无法访问|拜访失败|访问失败"), "现在没法拜访"),
)


class GiftIO(DailyIO, Protocol):
    def move_relative(self, dx: int, dy: int) -> bool: ...

    def hold_key(self, vk: int, seconds: float) -> bool: ...

    def key_down(self, vk: int) -> bool: ...

    def key_up(self, vk: int) -> None: ...


class Friend(NamedTuple):
    name: str
    y: int  # 卡片中心


class FrameKeeper:
    """把找赠礼台时看到的画面存到文件夹里，只留最近 KEEP 张。"""

    KEEP = 60

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def __call__(self, name: str, frame: np.ndarray) -> None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
                (self.folder / f"gift-{stamp}-{name}.jpg").write_bytes(data.tobytes())
            for old in sorted(self.folder.glob("gift-*.jpg"))[: -self.KEEP]:
                old.unlink()
        except OSError:
            pass  # 存不下来不耽误送礼


class NoMoreBoxes(Exception):
    """背包里没有友情惊喜礼盒了。"""


def game_day(now: datetime | None = None) -> date:
    return ((now or datetime.now()) - timedelta(hours=GAME_DAY_HOUR)).date()


def parse_route(text: str) -> list[tuple[int, float]]:
    """「W1.5 A2」→ [(W 键, 1.5), (A 键, 2.0)]；一步最多 15 秒，看不懂的报 ValueError。"""
    steps: list[tuple[int, float]] = []
    for part in text.replace("，", " ").replace(",", " ").split():
        m = re.fullmatch(r"([WASDwasd])(\d+(?:\.\d+)?)", part)
        if m is None or not 0 < float(m[2]) <= 15:
            raise ValueError(f"看不懂「{part}」，要写成 W1.5 这样：方向 W/A/S/D + 秒数（最多 15）")
        steps.append((ord(m[1].upper()), float(m[2])))
    return steps


def parse_names(text: str) -> list[str]:
    return [n.strip() for n in re.split(r"[,，;；、\n]+", text) if n.strip()]


def _plain(text: str) -> str:
    return "".join(text.split()).casefold()


def friends_on_page(lines: list[TextLine]) -> list[Friend]:
    """把名单上的字按行距分成一张张卡片，第一行是名字。只露出半张的、只有一行字的不要。"""
    groups: list[list[TextLine]] = []
    for line in sorted(lines, key=lambda t: t.center[1]):
        if "置顶显示" in line.text or line.text == "挚友":
            continue
        gap = line.center[1] - groups[-1][-1].center[1] if groups else 0
        bare = (
            bool(groups)
            and len(groups[-1]) == 1
            and gap <= FRIEND_BARE_GAP
            and FRIEND_STATUS.match(line.text) is not None
            and FRIEND_STATUS.match(groups[-1][0].text) is None
        )
        if groups and (gap <= FRIEND_LINE_GAP or bare):
            groups[-1].append(line)
        else:
            groups.append([line])
    out: list[Friend] = []
    for group in groups:
        y = group[0].center[1] + FRIEND_NAME_TO_CENTER
        if len(group) >= 2 and FRIEND_CENTER_RANGE[0] <= y <= FRIEND_CENTER_RANGE[1]:
            out.append(Friend(group[0].text.strip(), y))
    return out


def selected_y(frame: np.ndarray) -> int | None:
    """选中的卡片左边有个黄色小标记，返回它的高度；没有或者不止一个返回 None。"""
    hsv = cv2.cvtColor(frame[96:644, 12:40], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([12, 90, 140], np.uint8), np.array([40, 255, 255], np.uint8))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    rows = [96 + int(y) + int(h) // 2 for _, y, w, h, n in stats if 6 <= w <= 24 and 11 <= h <= 30 and 55 <= n <= 480]
    return rows[0] if len(rows) == 1 else None


@cache
def _box_template() -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(BOX_PATH), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(BOX_PATH)
    return img


def find_box(frame: np.ndarray) -> tuple[int, int] | None:
    """在礼物面板里找友情惊喜礼盒的图标。"""
    x, y, w, h = PANEL_BOX_ROI
    gray = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    best: tuple[float, int, int] = (-1.0, 0, 0)
    for scale in (1.0, 0.95, 1.05, 0.9, 1.1):
        tpl = cv2.resize(_box_template(), None, fx=scale, fy=scale)
        _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED))
        best = max(best, (float(score), x + u + tpl.shape[1] // 2, y + v + tpl.shape[0] // 2))
    return (best[1], best[2]) if best[0] >= BOX_SCORE else None


class _TableRef(NamedTuple):
    points: np.ndarray
    features: np.ndarray
    center: tuple[int, int]


def _sift() -> cv2.SIFT:
    return cv2.SIFT_create(contrastThreshold=0.02)


@cache
def _table_refs() -> tuple[_TableRef, ...]:
    out: list[_TableRef] = []
    for name, center in TABLE_REFS.items():
        img = cv2.imdecode(np.fromfile(str(ASSETS / name), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(ASSETS / name)
        # 透明处的边缘不能当特征：往里缩几个像素
        mask = cv2.erode(img[:, :, 3], np.ones((9, 9), np.uint8))
        points, features = _sift().detectAndCompute(cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY), mask)
        out.append(_TableRef(np.float32([p.pt for p in points]), features, center))
    return tuple(out)


def match_table(frame: np.ndarray) -> tuple[int, int, int]:
    """(对上几处, 礼物堆的 x, y)。"""
    gray = cv2.cvtColor(frame[TABLE_HUD_TOP:], cv2.COLOR_BGR2GRAY)
    points, features = _sift().detectAndCompute(gray, None)
    best = (0, 0, 0)
    if features is None or len(points) < 2:
        return best
    for ref in _table_refs():
        pairs = cv2.BFMatcher().knnMatch(ref.features, features, k=2)
        good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        if len(good) < 5:
            continue
        src = ref.points[[m.queryIdx for m in good]]
        dst = np.float32([points[m.trainIdx].pt for m in good])
        matrix, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=10)
        if matrix is None:
            continue
        scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        tilt = abs(float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))))
        if not TABLE_SCALE[0] <= scale <= TABLE_SCALE[1] or tilt > TABLE_MAX_TILT:
            continue
        # 好几处对到同一个点上只算一处
        count = len(np.unique(dst[inliers.ravel() == 1].round(), axis=0))
        x, y = matrix @ np.array([*ref.center, 1.0])
        best = max(best, (count, round(float(x)), round(float(y)) + TABLE_HUD_TOP))
    return best


def find_table(frame: np.ndarray) -> tuple[int, int] | None:
    count, x, y = match_table(frame)
    return (x, y) if count >= TABLE_MIN_POINTS else None


def same_name(a: str, b: str) -> bool:
    """同一个好友的名字。长名字允许认错一两个字，但数字要完全一样（免得 player1 当成 player2）。"""
    a, b = _plain(a), _plain(b)
    if a == b:
        return True
    if min(len(a), len(b)) < 5 or re.findall(r"\d", a) != re.findall(r"\d", b):
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def pick_targets(text: str, known: list[str]) -> tuple[list[str], list[str]]:
    """「1，2，Luna」→ 名字。编号是名单上从上往下第几位。返回 (名字, 超出名单的编号)。"""
    names: list[str] = []
    missing: list[str] = []
    for token in parse_names(text):
        name = token
        if re.fullmatch(r"\d{1,2}", token) and token not in known:
            if not 1 <= int(token) <= len(known):
                missing.append(token)
                continue
            name = known[int(token) - 1]
        if name not in names:
            names.append(name)
    return names, missing


class FriendGift(DailyRoutine):
    """run() 阻塞到做完或被停下。结果看 stop_reason 和 summary()。"""

    def __init__(
        self,
        config: GiftConfig,
        io: GiftIO,
        reader: TextReader | None,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        on_given: Callable[[], None] = lambda: None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], date] = game_day,
        scan_only: bool = False,
        keep_frame: Callable[[str, np.ndarray], None] = lambda _name, _frame: None,
    ) -> None:
        super().__init__(DailyOptions(), Screen(io, reader, should_stop, sleep, clock), log, set(), lambda _: None)
        self.config = config
        self.io = io
        self.on_given = on_given
        self.scan_only = scan_only  # 只读好友名单，不拜访
        self.keep_frame = keep_frame  # 找赠礼台时看到的画面存下来，认不出时好调
        self.today = today
        self.stop_reason = ""
        self.given: list[str] = []
        self.skipped: dict[str, str] = {}
        self._tried: list[str] = []
        self._targets: list[str] = []  # 指定的好友；空的 = 从上往下
        self._away = False  # 现在在别人的星球上

    def summary(self) -> str:
        if self.scan_only:
            return f"名单上有 {len(self.config.known)} 位"
        text = f"送了 {len(self.given)} 位"
        if self.given:
            text += f"（{'、'.join(self.given)}）"
        if self.skipped:
            text += "，没送成：" + "、".join(f"{n}（{why}）" for n, why in self.skipped.items())
        return text

    # ------------------------------------------------------------ 整体

    def run(self) -> dict[str, str]:
        try:
            self._run()
        except Stopped:
            pass
        return {**dict.fromkeys(self.given, "完成"), **self.skipped}

    def _run(self) -> None:
        if not self.screen.can_read:
            self.stop_reason = "没装文字识别（OCR），认不出按钮上的字"
            return
        try:
            route = parse_route(self.config.route)
        except ValueError as e:
            self.stop_reason = f"路线写错了：{e}"
            return
        self._away = self.screen.first_text("回家", HOME_ROI) is not None
        if self.scan_only:
            self.stop_reason = "读完了" if self._scan_friends() else self.stop_reason
            self._return_to_main_hud()
            return
        day = self.today().isoformat()
        if self.config.given_day != day:
            self.config.given_day = day
            self.config.given_names = []
        self._tried = list(self.config.given_names)
        limit = self.config.max_friends
        if parse_names(self.config.names):
            if not self._load_targets():
                self._return_to_main_hud()
                return
            limit = len(self._targets)
        lost = 0
        try:
            while len(self.given) < limit:
                friend = self._next_friend()
                if friend is None:
                    self.stop_reason = self.stop_reason or "名单上没有别的好友要送了"
                    break
                self._tried.append(friend.name)
                why = self._visit(friend)
                if not why:
                    why = self._give(route)
                if why:
                    self.skipped[friend.name] = why
                    self.log(f"「{friend.name}」没送成：{why}")
                    lost = lost + 1 if why == LOST else 0
                    if lost >= MAX_LOST:
                        self.stop_reason = f"连着 {lost} 位都没走到赠礼台，先调一下路线"
                        break
                    continue
                lost = 0
                self.given.append(friend.name)
                self.config.given_names.append(friend.name)
                self._save_config()
                self.log(f"给「{friend.name}」放好礼物了（{len(self.given)}/{limit}）")
            else:
                self.stop_reason = "都送完了"
            for name in self._targets:
                if not any(same_name(name, t) for t in self._tried):
                    self.skipped[name] = "名单里没找到"
        except NoMoreBoxes:
            self.stop_reason = f"礼物面板里没看到{BOX_NAME}，不拿别的东西代替"
        self._return_to_main_hud()
        if self._away and self.config.return_home and not self._go_home():
            self.stop_reason += "；没能自动回家"

    # ------------------------------------------------------------ 选好友

    def _open_friends(self) -> bool:
        if self.screen.first_text("星空好友", FRIENDS_TAB_ROI) is None:
            if not self._ensure_phone_open():
                self.stop_reason = "打不开手机菜单"
                return False
            app = self.screen.wait_for_text("友呼", PHONE_APPS_ROI, timeout=4.0, exact=True)
            if app is None:
                self.stop_reason = "手机菜单里没找到「友呼」"
                return False
            self._click(app.cx, app.cy - PHONE_ICON_UP, "「友呼」", 1.0)
        tab = self.screen.wait_for_text("星空好友", FRIENDS_TAB_ROI, timeout=5.0)
        if tab is None:
            self.stop_reason = "没打开好友列表"
            return False
        self._click(tab.cx, tab.cy, "「星空好友」标签", 0.8)
        return True

    def _save_config(self) -> None:
        try:
            self.on_given()
        except OSError as e:
            self.log(f"保存设置失败：{e}")

    def _pages(self) -> Iterator[list[Friend]]:
        """先滚回名单最上面，再一页一页往下，到底为止。"""
        last: list[str] = []
        for down in (False, True):
            for _ in range(MAX_SCROLLS):
                page = friends_on_page(self.screen.read(FRIEND_LIST_ROI))
                if down:
                    yield page
                seen = [f.name for f in page]
                if not seen or seen == last:
                    break
                last = seen
                # 每次翻 3 张，留一半重叠
                y0, y1 = (550, 268) if down else (268, 550)
                self.screen.drag(FRIEND_CLICK_X, y0, FRIEND_CLICK_X, y1, 0.5, 1.0)
            last = []

    def _scan_friends(self) -> bool:
        """把整个好友名单读到 config.known 里，按名单从上往下的顺序。"""
        if not self._open_friends():
            return False
        known: list[str] = []
        for page in self._pages():
            known += [f.name for f in page if f.name not in known]
        if not known:
            self.stop_reason = "好友名单上没认出名字"
            return False
        self.config.known = known
        self._save_config()
        self.log("好友名单：" + "，".join(f"{i}.{n}" for i, n in enumerate(known, 1)))
        return True

    def _load_targets(self) -> bool:
        """弄清要送给谁。写的是编号就先读一遍名单：在线状态一变名单顺序就变，编号按现在的算。"""
        text = self.config.names
        if any(re.fullmatch(r"\d{1,2}", n) for n in parse_names(text)) and not self._scan_friends():
            return False
        self._targets, missing = pick_targets(text, self.config.known)
        for number in missing:
            self.skipped[f"{number} 号"] = f"名单只有 {len(self.config.known)} 位"
        self.log(f"要送给：{'、'.join(self._targets) or '没有'}")
        if not self._targets:
            self.stop_reason = "指定的编号都不在名单上"
        return bool(self._targets)

    def _wanted(self, name: str) -> bool:
        if any(same_name(name, t) for t in self._tried):
            return False
        return not self._targets or any(same_name(name, t) for t in self._targets)

    def _next_friend(self) -> Friend | None:
        """从上往下找下一位还没送过的，点中并确认选中了。"""
        if self._targets and all(any(same_name(n, t) for t in self._tried) for n in self._targets):
            return None
        if not self._open_friends():
            return None
        for page in self._pages():
            for friend in page:
                if not self._wanted(friend.name):
                    continue
                if self._select(friend):
                    return friend
                self._tried.append(friend.name)
                self.skipped[friend.name] = "点了没选中"
        return None

    def _select(self, friend: Friend) -> bool:
        for _ in range(2):
            self._click(FRIEND_CLICK_X, friend.y, f"好友「{friend.name}」", 0.7)
            y = selected_y(self.screen.grab())
            if y is not None and abs(y - friend.y) <= 39:
                return True
        return False

    # ------------------------------------------------------------ 拜访

    def _visit(self, friend: Friend) -> str:
        """拜访选中的好友，直到站在码头上。成功返回空字符串，否则返回原因。"""
        if self._click_text("互动", INTERACT_ROI, 0.8, exact=True) is None:
            return "没看到「互动」"
        go = self.screen.wait_for_text("拜访星球", VISIT_ROI, timeout=3.0, exact=True)
        if go is None:
            return "没有「拜访星球」"
        self._click(go.cx, go.cy, f"「拜访星球」，去「{friend.name}」家", 0.3)
        end = self.screen.now() + VISIT_TIMEOUT
        while self.screen.now() < end:
            frame = self.screen.grab()
            # 从别人家出发时「回家」一直都在，只有过场动画才说明真的去了
            if self._skippable(frame) or (not self._away and self._on_pier(frame)):
                self._away = True
                return self._wait_pier()
            text = "".join(t.text for t in self.screen.read(frame=frame))
            for pattern, reason in REJECTIONS:
                if pattern.search(text):
                    self.screen.wait(4.0)  # 等提示消失，别算到下一位头上
                    return reason
            self.screen.wait(0.3)
        return "等了很久没有回应"

    def _skippable(self, frame: np.ndarray) -> bool:
        return self.screen.first_text("跳过", SKIP_ROI, frame=frame) is not None

    def _on_pier(self, frame: np.ndarray) -> bool:
        return self.screen.first_text("回家", HOME_ROI, frame=frame) is not None and self._is_main_hud(frame)

    def _wait_pier(self) -> str:
        """过场动画能跳过就按 Esc；等到看见「回家」，也就是站在对方星球的码头上、能走了。"""
        end = self.screen.now() + ARRIVE_TIMEOUT
        while self.screen.now() < end:
            frame = self.screen.grab()
            if self._skippable(frame):
                self._key(VK_ESCAPE, "跳过过场动画", 1.0)
            elif self._on_pier(frame):
                self.log("到码头了")
                self.screen.wait(SETTLE)
                return ""
            else:
                self.screen.wait(0.4)
        return "过场动画以后没等到码头"

    # ------------------------------------------------------------ 放礼物

    def _at_stand(self) -> bool:
        return self.screen.first_text("放置赠礼", PROMPT_ROI) is not None

    def _walk(self, route: list[tuple[int, float]]) -> bool:
        """一小段一小段地走，看到「放置赠礼」就停下返回 True。"""
        if self._at_stand():
            return True
        for vk, seconds in route:
            self.log(f"按住 {chr(vk)} 走 {seconds:g} 秒")
            left = seconds
            while left > 0.01:
                self.screen.check()
                step = min(WALK_SLICE, left)
                self.io.hold_key(vk, step)
                left -= step
                if self._at_stand():
                    return True
        return False

    def _hold(self, route: list[tuple[int, float]]) -> bool:
        """每一段按住不放走完（不中途停下来看，停停走走走不到一样远），走完一段看一眼有没有「放置赠礼」。"""
        for vk, seconds in route:
            self.screen.check()
            self.log(f"按住 {chr(vk)} 走 {seconds:g} 秒")
            self.io.hold_key(vk, seconds)
            self.screen.wait(0.3)
            if self._at_stand():
                return True
        return False

    def _turn(self, dx: int, dy: int = 0) -> None:
        steps = max(1, -(-max(abs(dx), abs(dy)) // TURN_STEP))
        for i in range(steps):
            self.io.move_relative(dx * (i + 1) // steps - dx * i // steps, dy * (i + 1) // steps - dy * i // steps)
            self.screen.wait(0.03)
        self.screen.wait(TURN_WAIT)

    def _look(self, name: str) -> tuple[np.ndarray, tuple[int, int] | None]:
        frame = self.screen.grab()
        count, x, y = match_table(frame)
        found = count >= TABLE_MIN_POINTS
        self.keep_frame(f"{name}-{count}", frame)
        if found:
            self.log(f"看到赠礼台了（对上 {count} 处），在 ({x},{y})")
        return frame, (x, y) if found else None

    def _sweep(self) -> bool:
        """原地转一圈找赠礼台，找到就停在那个方向。"""
        for i in range(SWEEP_LOOKS):
            if self._look(f"sweep{i:02d}")[1] is not None:
                return True
            self._turn(-SWEEP_TURN)  # 截图里它多半在左边，先往左转
        return False

    def _approach_table(self) -> bool | None:
        """转着找赠礼台、对准走过去。走到了 True，没走到 False，一圈都没看到 None。"""
        sweeps = 1
        if not self._sweep():
            self.log("转了一圈没看到赠礼台")
            return None
        blind = 0
        side = ord("A")
        for _ in range(APPROACH_STEPS):
            before, spot = self._look("walk")
            if spot is not None:
                blind = 0
                off = spot[0] - 640
                if abs(off) > TABLE_CENTER:
                    self._turn(max(-TURN_MAX, min(TURN_MAX, round(off * TURN_PER_PX))))
                    continue
            else:
                blind += 1
                if blind > BLIND_STEPS:
                    if sweeps >= MAX_SWEEPS or not self._sweep():
                        return False
                    sweeps += 1
                    blind = 0
                    continue
            if self._walk([(VK_W, WALK_SLICE)]):
                return True
            moved = float(cv2.absdiff(before[130:600], self.screen.grab()[130:600]).mean())
            if moved < STUCK_DIFF:
                self.log(f"好像被挡住了（画面变化 {moved:.1f}），往旁边挪一点")
                if self._walk([(side, 0.6)]):
                    return True
                side = ord("D") if side == ord("A") else ord("A")
        return False

    def _reach_stand(self, route: list[tuple[int, float]]) -> bool:
        """拉高视角，按路线走；走完没到再转着找，还不行就在附近挪一挪。"""
        if self._at_stand():
            return True
        self.log("拉高视角，走去赠礼台")
        self._turn(0, LIFT)
        if self._hold(route):
            return True
        self.keep_frame("route-end", self.screen.grab())
        self.log("按路线走完没看到「放置赠礼」，转着找赠礼台")
        self._turn(0, -LOOK_LOWER)
        return bool(self._approach_table()) or self._walk(parse_route(SEARCH_ROUTE))

    def _panel_open(self, frame: np.ndarray) -> bool:
        return self.screen.first_text("礼物", PANEL_TITLE_ROI, frame=frame) is not None

    def _give(self, route: list[tuple[int, float]]) -> str:
        if not self._reach_stand(route):
            return LOST
        self.log("看到「放置赠礼」，按 F")
        self.screen.key(VK_F, 0.8)
        end = self.screen.now() + PANEL_TIMEOUT
        opened = False
        picks = 0
        while self.screen.now() < end:
            frame = self.screen.grab()
            if self._panel_open(frame):
                opened = True
                detail = self.screen.read(PANEL_DETAIL_ROI, frame)
                send = next((t for t in detail if t.text == "赠送"), None)
                if send is not None and any(BOX_NAME in t.text for t in detail):
                    return self._send(*send.center)
                box = find_box(frame) if picks < 2 else None
                if box is not None:
                    picks += 1
                    self._click(*box, BOX_NAME, 0.7)
                    continue
            self.screen.wait(0.4)
        if not opened:
            return "没打开礼物面板"
        if picks == 0:
            raise NoMoreBoxes
        return "选了礼盒，没看到「赠送」"

    def _send(self, x: int, y: int) -> str:
        """只点一次「赠送」，按钮消失才算送出去了。"""
        self._click(x, y, "「赠送」", 1.0)
        end = self.screen.now() + SEND_TIMEOUT
        while self.screen.now() < end:
            if self.screen.first_text("赠送", PANEL_DETAIL_ROI, exact=True) is None:
                self.screen.wait(1.0)
                return ""
            self.screen.wait(0.4)
        return "点了「赠送」没反应（今天可能送过了）"

    # ------------------------------------------------------------ 回家

    def _go_home(self) -> bool:
        home = self.screen.wait_for_text("回家", HOME_ROI, timeout=10.0)
        if home is None:
            return False
        self.io.key_down(VK_ALT)  # 按住 Alt 才有鼠标
        try:
            self.screen.wait(0.4)
            self._click(home.cx, home.cy - HOME_ICON_UP, "「回家」", 0.3)
        finally:
            self.io.key_up(VK_ALT)
        if self.screen.wait_for_text("确认回家", HOME_DIALOG_ROI, timeout=6.0) is None:
            return False
        if self._click_text("确认", HOME_DIALOG_ROI, 1.0, exact=True) is None:
            return False
        end = self.screen.now() + HOME_TIMEOUT
        while self.screen.now() < end:
            frame = self.screen.grab()
            if self._skippable(frame):
                self._key(VK_ESCAPE, "跳过过场动画", 1.0)
            elif self._is_main_hud(frame) and self.screen.first_text("回家", HOME_ROI, frame=frame) is None:
                self._away = False
                self.log("回到自己家了")
                return True
            self.screen.wait(0.5)
        return False
