"""快速购买星锚：在售货柜旁边按 F 打开「洛米电视购」，点星锚 → 点「购买」→ 在购买窗口里点「+」加到设置里的个数 → 点「购买」。

要先自己走到售货柜旁边（出现「F 洛米电视购」提示），或者已经打开了商城，再点「快速购买星锚」按钮或按热键。

步骤：
1. 没在商城里：找「F」交互提示，用 OCR 读提示的字，是「洛米电视购」才按 F（读不出来 / 是别的提示不按）；
   没装 OCR 的话不按 F，要自己打开商城
2. 商城里：在左边商品格子里找星锚的图案，点它；再点右下角「购买」
3. 弹出「购买物品」窗口：先看商品名字是不是「星锚」，不是就点「取消」，什么都不买
4. 点「+」，每点一下看数字和滑条有没有变（变了才算加上了），加到设置里的个数；
   「+」变灰了（今天库存就这么多）就不再加
5. 点窗口里的「购买」；窗口关掉就算买好了

宁可少买不多买：
- 购买窗口不是这次自己点开的（原来就开着，数量不知道是几）：先点「取消」，再从商城重新点开
- 点了「+」一直看不出数量变了：不再点第二下（可能其实加上了），点「取消」停下
- 窗口里的「购买」只点一次：买成了窗口要是还开着，再点就多买了一份
- 自己停下（数量没变、卡住了）时购买窗口还开着：点「取消」

什么时候停：
- 买好了（购买窗口关掉了）
- 附近没有「F 洛米电视购」提示、按了 F 商城没打开、商城里没看到星锚（卖完了 / 不在第一排）、找不到「购买」按钮
- 点了「购买」没弹出购买窗口、窗口里不是星锚、点了窗口里的「购买」窗口还在（星星不够之类）
- 商城被关掉了、好一会儿没进展
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from betterpp import vision

VK_F = 0x46
PROMPT_TEXT = "电视购"  # 「F 洛米电视购」提示里要有这几个字（「洛」「络」OCR 可能读错，不看）
PROMPT_TIMEOUT = 5.0  # 开始后这么久没看到这个提示、也没在商城里：没走到售货柜旁边
SHOP_WAIT = 4.0  # 按完 F 等多久商城出来
MAX_F_PRESSES = 2  # 按了几次 F 商城都没出来就停
CARD_WAIT = 0.8  # 点完星锚格子等多久再点「购买」
NO_ANCHOR_SECONDS = 1.0  # 商城里一直看不到星锚这么久就停
NO_BUTTON_SECONDS = 2.0  # 商城里一直找不到右下角「购买」按钮这么久就停
DIALOG_WAIT = 2.0  # 点完商城「购买」等多久购买窗口出来
MAX_BUY_CLICKS = 2  # 点了几次商城「购买」都没弹出窗口就停
CANCEL_WAIT = 1.0  # 点完「取消」等多久窗口关掉
SETTLE_SECONDS = 0.3  # 购买窗口连续看到这么久才开始点（刚弹出来时有动画）
PLUS_WAIT = 0.4  # 点完「+」等多久开始看数量变没变
PLUS_CONFIRM = 1.5  # 点完「+」这么久还看不出变了：当作没加上（不再点，点「取消」停下）
CONFIRM_WAIT = 2.0  # 点完窗口里「购买」等多久窗口关掉（只点一次）
GONE_SECONDS = 0.5  # 窗口 / 商城连续看不到这么久才算关掉了
IDLE_TIMEOUT = 30.0  # 这么久没有进展算卡住
FRAME_GAP = 2.0  # 两帧隔了这么久以上（游戏切到后台，引擎不送帧）：多出来的时间不算进超时
CHANGED_PIXEL = 25  # 灰度差这么多以上算这个像素变了
DIGITS_CHANGED = 0.02  # 数字那一块有这么多像素变了，算数量变了（两个数字之间至少差 6%，画面不动时是 0）
SLIDER_CHANGED = 0.02  # 滑条那一块有这么多像素变了（滑块挪了），也算数量变了
MAX_COUNT = 99


class ShopSink(Protocol):
    """快速购买往游戏发操作的接口。坐标是游戏画面坐标。"""

    def click(self, x: int, y: int) -> bool: ...

    def press_key(self, vk: int) -> bool: ...


class TextReader(Protocol):
    """读一块区域里的字（OCR）。"""

    def read(self, frame: np.ndarray, rect: vision.Rect) -> str: ...


def _grey(frame: np.ndarray, rect: vision.Rect) -> np.ndarray:
    crop = frame[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.int16)


def _changed(before: np.ndarray, after: np.ndarray, ratio: float) -> bool:
    if before.shape != after.shape:
        return False  # 窗口挪了：比不了，当作没看出变化（宁可停下不买）
    return float((np.abs(after - before) > CHANGED_PIXEL).mean()) >= ratio


class BuyAnchor:
    """每帧调用 on_frame；返回这一帧做了什么（给日志和测试看），没做事返回 None。done 为 True 时结束了。"""

    def __init__(
        self,
        sink: ShopSink,
        count: int = 3,
        reader: TextReader | None = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.sink = sink
        self.count = min(max(count, 1), MAX_COUNT)
        self.reader = reader
        self.clock = clock
        self.log = log
        self.done = False
        self.ok = False
        self.quantity = 1  # 这次点开的购买窗口里现在的数量（窗口刚打开是 1）
        # open（打开商城）→ card（点星锚）→ buy（点商城「购买」）→ dialog（加数量）→ confirm（点了窗口「购买」，等窗口关）
        self.step = "open"
        now = clock()
        self._started = now
        self._last_progress = now
        self._last_frame = now
        self._wait_until = 0.0
        self._f_presses = 0
        self._buy_clicks = 0
        self._stale_cancelled = False  # 原来就开着的购买窗口已经点过「取消」了
        self._plus_before: tuple[np.ndarray, np.ndarray] | None = None  # 点「+」之前的数字和滑条
        self._plus_at = 0.0
        self._no_anchor_since: float | None = None
        self._no_button_since: float | None = None
        self._dialog_since: float | None = None  # 购买窗口从什么时候开始一直看得到
        self._dialog_gone_since: float | None = None  # 购买窗口从什么时候开始一直看不到
        self._shop_gone_since: float | None = None  # 商城从什么时候开始一直看不到
        self._last_dialog: vision.BuyDialog | None = None
        self._last_log = ""

    # ------------------------------------------------------------ 内部

    def _finish(self, ok: bool, message: str) -> None:
        self.done = True
        self.ok = ok
        self.log(message)

    def _abort(self, message: str) -> None:
        """自己停下：购买窗口还开着的话点「取消」，别留下一个加了数量的窗口。"""
        if self._last_dialog is not None and self.step == "dialog":
            self.sink.click(*self._last_dialog.cancel)
            message += "（点了「取消」）"
        self._finish(False, message)

    def _log_once(self, text: str) -> None:
        if text != self._last_log:
            self._last_log = text
            self.log(text)

    def _progress(self) -> None:
        self._last_progress = self.clock()

    def _click(self, point: tuple[int, int], wait: float, what: str) -> bool:
        if not self.sink.click(*point):
            return False  # 游戏不在前台等：下一帧再试
        self._wait_until = self.clock() + wait
        self._progress()
        self.log(f"点{what} ({point[0]},{point[1]})，等 {wait:g} 秒")
        return True

    def _shift(self, gap: float) -> None:
        """中间没有帧（游戏在后台）：超时和「一直看得到 / 看不到」的计时都往后挪。"""
        self._started += gap
        self._last_progress += gap
        self._wait_until += gap
        self._plus_at += gap
        for name in (
            "_no_anchor_since",
            "_no_button_since",
            "_dialog_since",
            "_dialog_gone_since",
            "_shop_gone_since",
        ):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value + gap)

    # ------------------------------------------------------------ 每帧

    def on_frame(self, frame: np.ndarray) -> str | None:
        if self.done:
            return None
        now = self.clock()
        gap = now - self._last_frame - FRAME_GAP
        if gap > 0:
            self._shift(gap)
        self._last_frame = now
        if now - self._last_progress > IDLE_TIMEOUT:
            self._abort(f"快速购买星锚 {IDLE_TIMEOUT:g} 秒没有进展，停下了，没买")
            return None
        if now < self._wait_until:
            return None

        dialog = vision.find_buy_dialog(frame)
        if dialog is not None:
            self._last_dialog = dialog
        if self.step == "confirm":
            return self._confirm(dialog, now)
        if dialog is not None:
            self._dialog_gone_since = None
            if self.step != "dialog":
                if self.step != "buy" or self._buy_clicks == 0:
                    return self._cancel_stale(dialog)
                self.step = "dialog"
                self._dialog_since = now
                self._progress()
            return self._in_dialog(frame, dialog, now)
        if self.step == "dialog":
            # 窗口刚才还在，现在没了（没点「购买」）：可能是被手动关掉了
            if self._dialog_gone_since is None:
                self._dialog_gone_since = now
            if now - self._dialog_gone_since >= GONE_SECONDS:
                self._finish(False, "购买窗口被关掉了，没买")
            return None

        shop = vision.shop_open(frame)
        if self.step == "open":
            if shop:
                self.step = "card"
                self._progress()
                self.log("在购物商城里了")
                return self._pick_card(frame, now)
            return self._open_shop(frame, now)
        if not shop:
            if self._shop_gone_since is None:
                self._shop_gone_since = now
            if now - self._shop_gone_since >= GONE_SECONDS:
                self._finish(False, "商城被关掉了，没买")
            return None
        self._shop_gone_since = None
        if self.step == "card":
            return self._pick_card(frame, now)
        return self._click_buy(frame, now)

    # ------------------------------------------------------------ 打开商城

    def _open_shop(self, frame: np.ndarray, now: float) -> str | None:
        prompt = vision.find_interact_prompt(frame)
        if self._f_presses > 0 and prompt is None:
            # 按过 F、等过 SHOP_WAIT 了：提示没了，商城也没认出来
            self._finish(False, "按了 F 以后没认出商城（没打开，或者是别的界面），停下了")
            return None
        if self._f_presses >= MAX_F_PRESSES:
            self._finish(False, f"按了 {self._f_presses} 次 F 商城都没打开，停下了")
            return None
        if prompt is None:
            if now - self._started > PROMPT_TIMEOUT:
                self._finish(False, "没看到「F 洛米电视购」提示：先走到售货柜旁边，再点「快速购买星锚」")
            return None
        if self.reader is None:
            self._finish(False, "没装 OCR，认不出「洛米电视购」提示：自己按 F 打开商城，再点「快速购买星锚」")
            return None
        try:
            text = self.reader.read(frame, prompt.text_rect).strip()
        except Exception as e:  # noqa: BLE001 - OCR 出错就当读不出来，下一帧再读
            self._log_once(f"OCR 出错：{e}")
            return None
        if PROMPT_TEXT not in text:
            self._log_once(f"附近的提示是「{text}」，不是洛米电视购：不按 F")
            if now - self._started > PROMPT_TIMEOUT:
                self._finish(False, "没看到「F 洛米电视购」提示：先走到售货柜旁边，再点「快速购买星锚」")
            return None
        if not self.sink.press_key(VK_F):
            return None
        self._f_presses += 1
        self._wait_until = now + SHOP_WAIT
        self._progress()
        self.log(f"看到「F {text}」：按 F 打开商城，等 {SHOP_WAIT:g} 秒")
        return "shop-open"

    # ------------------------------------------------------------ 商城

    def _pick_card(self, frame: np.ndarray, now: float) -> str | None:
        card = vision.find_shop_anchor(frame)
        if card is None:
            if self._no_anchor_since is None:
                self._no_anchor_since = now
            if now - self._no_anchor_since >= NO_ANCHOR_SECONDS:
                self._finish(False, "商城里没看到星锚（今天可能卖完了，或者不在左边第一排），没买")
            return None
        self._no_anchor_since = None
        if not self._click(card, CARD_WAIT, "星锚"):
            return None
        self.step = "buy"
        return "shop-card"

    def _click_buy(self, frame: np.ndarray, now: float) -> str | None:
        if self._buy_clicks >= MAX_BUY_CLICKS:
            self._finish(False, f"点了 {self._buy_clicks} 次「购买」都没弹出购买窗口（今天可能卖完了），没买")
            return None
        button = vision.shop_buy_button(frame)
        if button is None:
            if self._no_button_since is None:
                self._no_button_since = now
            if now - self._no_button_since >= NO_BUTTON_SECONDS:
                self._finish(False, "商城右下角找不到「购买」按钮，没买")
            return None
        self._no_button_since = None
        if not self._click(button, DIALOG_WAIT, "「购买」"):
            return None
        self._buy_clicks += 1
        return "shop-buy"

    # ------------------------------------------------------------ 购买窗口

    def _cancel_stale(self, dialog: vision.BuyDialog) -> str | None:
        """购买窗口不是这次点开的：里面的数量不知道是几，点「取消」，回商城重新点开。"""
        if self._stale_cancelled:
            # 点过一次「取消」窗口还在
            self._finish(False, "购买窗口原来就开着，点了「取消」也没关掉：自己看一下，没买")
            return None
        if not self._click(dialog.cancel, CANCEL_WAIT, "「取消」（购买窗口原来就开着，不知道数量是几，重新打开）"):
            return None
        self._stale_cancelled = True
        self.step = "card"
        return "shop-cancel"

    def _in_dialog(self, frame: np.ndarray, dialog: vision.BuyDialog, now: float) -> str | None:
        if self._dialog_since is None or now - self._dialog_since < SETTLE_SECONDS:
            return None
        if not dialog.is_anchor:
            if self.sink.click(*dialog.cancel):
                self._finish(False, "购买窗口里的商品不是星锚：点了「取消」，没买")
                return "shop-cancel"
            return None
        if self._plus_before is not None:
            # 刚点过「+」：看数字和滑条变没变。变了才算加上；一直看不出来就当没加上，不再点（可能其实加上了）
            digits, slider = self._plus_before
            if _changed(digits, _grey(frame, dialog.digits_rect), DIGITS_CHANGED) or _changed(
                slider, _grey(frame, dialog.slider_rect), SLIDER_CHANGED
            ):
                self._plus_before = None
                self.quantity += 1
            elif now - self._plus_at < PLUS_CONFIRM:
                return None
            else:
                self._abort(f"点了「+」看不出数量变了，停下了（不知道现在是不是 {self.quantity} 个），没买")
                return None
        if self.quantity < self.count and dialog.plus_enabled:
            before = (_grey(frame, dialog.digits_rect), _grey(frame, dialog.slider_rect))
            if not self._click(dialog.plus, PLUS_WAIT, f"「+」（加到 {self.quantity + 1} 个）"):
                return None
            self._plus_before = before
            self._plus_at = now
            return "shop-plus"
        if self.quantity < self.count:
            self.log(f"「+」灰了：今天最多还能买 {self.quantity} 个")
        if not self._click(dialog.confirm, CONFIRM_WAIT, f"「购买」（{self.quantity} 个星锚）"):
            return None
        self.step = "confirm"
        return "shop-confirm"

    def _confirm(self, dialog: vision.BuyDialog | None, now: float) -> str | None:
        if dialog is None:
            if self._dialog_gone_since is None:
                self._dialog_gone_since = now
            if now - self._dialog_gone_since >= GONE_SECONDS:
                self._finish(True, f"买好了（购买窗口关了）：星锚 ×{self.quantity}")
            return None
        # 等了 CONFIRM_WAIT 窗口还在：不再点（买成了窗口还开着的话，再点就多买了一份）
        self._finish(False, "点了「购买」等了一会儿购买窗口还在（星星可能不够，或者没点上）：自己看一下买到没有")
        return None
