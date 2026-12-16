"""快速购买星锚：商城、星锚格子、购买窗口的识别，和整个购买流程。用假的游戏（按 F / 点按钮换画面）、假的时钟、假的 OCR。

shop_anchor 是购物商城「每日上新」页面（左上「旅行用品」第一格是星锚）；
shop_buy_dialog 是商城压暗、中间盖上「购买物品」窗口（数量 1，今日库存 3）。
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from betterpp import vision
from betterpp.shop import IDLE_TIMEOUT, PROMPT_TIMEOUT, SHOP_WAIT, VK_F, BuyAnchor

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


SHOP = load("shop_anchor")
DIALOG = load("shop_buy_dialog")
PROMPT = load("world_prompt_npc")  # 大世界里有一条「F」交互提示（字是什么由假 OCR 说了算）
WORLD = load("world_after_pick")
SHOP_FRAMES = ("shop_anchor", "shop_buy_dialog")
FONT = "C:/Windows/Fonts/msyhbd.ttc"


def draw_quantity(frame: np.ndarray, rect: vision.Rect, quantity: int) -> np.ndarray:
    """把「购买数量：N」最后的数字换成 quantity：和游戏里一样细、颜色浅（灰棕色字、米色底）。"""
    out = frame.copy()
    bg = tuple(int(v) for v in out[rect.y + 2, rect.x + rect.w - 3])
    out[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w] = bg
    crop = Image.fromarray(cv2.cvtColor(out[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w], cv2.COLOR_BGR2RGB))
    size = max(8, round(30 * frame.shape[1] / 2560))
    ImageDraw.Draw(crop).text(
        (round(rect.w * 0.12), -round(size * 0.12)),
        str(quantity),
        font=ImageFont.truetype(FONT, size),
        fill=(148, 136, 115),
    )
    out[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w] = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR)
    return out


def sized(frame: np.ndarray, width: int) -> np.ndarray:
    return cv2.resize(frame, (width, width * 9 // 16), interpolation=cv2.INTER_CUBIC)


def grey_plus(frame: np.ndarray, dialog: vision.BuyDialog) -> np.ndarray:
    """把「+」按钮那一圈深棕色涂成灰色（买到今天的上限时就是这样）。"""
    out = frame.copy()
    px, py = dialog.plus
    r = round(36 * frame.shape[1] / 2560)
    yy, xx = np.mgrid[0 : frame.shape[0], 0 : frame.shape[1]]
    mask = (np.hypot(xx - px, yy - py) < r) & (frame.max(axis=2) < 90)
    out[mask] = (110, 121, 126)
    return out


def not_anchor(frame: np.ndarray) -> np.ndarray:
    """把购买窗口里的商品名字「星锚」盖掉（换成别的商品）。"""
    out = frame.copy()
    s = frame.shape[1] / 2560
    x0, y0, x1, y1 = (round(v * s) for v in (1160, 455, 1270, 515))
    out[y0:y1, x0:x1] = out[y0 - 5, x0 - 5]
    cv2.putText(out, "ABC", (x0, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * s, (60, 70, 90), 3)
    return out


# ---------------------------------------------------------------- 识别


@pytest.mark.parametrize("width", [1280, 1920, 2560])
def test_shop_found_at_any_size(width: int) -> None:
    frame = sized(SHOP, width)
    s = width / 2560
    assert vision.shop_open(frame)
    assert vision.find_buy_dialog(frame) is None
    card = vision.find_shop_anchor(frame)
    assert card is not None and abs(card[0] - 370 * s) <= 4 and abs(card[1] - 402 * s) <= 4
    button = vision.shop_buy_button(frame)
    assert button is not None and abs(button[0] - 2285 * s) <= 4 and abs(button[1] - 1323 * s) <= 4
    assert all(type(v) is int for v in (*card, *button))


@pytest.mark.parametrize("width", [1280, 1920, 2560])
def test_dialog_found_at_any_size(width: int) -> None:
    frame = sized(DIALOG, width)
    s = width / 2560
    dialog = vision.find_buy_dialog(frame)
    assert dialog is not None
    assert dialog.is_anchor and dialog.plus_enabled
    # 拼图时窗口放在画面正中间：左上角 (675, 320)，「+」在窗口里 (1047, 474)、「购买」(832, 716)、「取消」(386, 716)
    for (x, y), (ex, ey) in ((dialog.plus, (1722, 794)), (dialog.confirm, (1507, 1036)), (dialog.cancel, (1061, 1036))):
        assert abs(x - ex * s) <= 4 and abs(y - ey * s) <= 4
    greyed = vision.find_buy_dialog(grey_plus(frame, dialog))
    assert greyed is not None and not greyed.plus_enabled
    other = vision.find_buy_dialog(not_anchor(frame))
    assert other is not None and not other.is_anchor


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.webp")), ids=lambda p: p.stem)
def test_nothing_on_other_fixtures(path: Path) -> None:
    if path.stem in SHOP_FRAMES:
        return
    frame = load(path.stem)
    assert not vision.shop_open(frame)
    assert vision.find_shop_anchor(frame) is None
    assert vision.shop_buy_button(frame) is None
    assert vision.find_buy_dialog(frame) is None


def test_prompt_fixture_has_interact_prompt() -> None:
    assert vision.find_interact_prompt(PROMPT) is not None


# ---------------------------------------------------------------- 流程


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class FakeOcr:
    def __init__(self, text: str = "洛米电视购") -> None:
        self.text = text

    def read(self, frame: np.ndarray, rect: vision.Rect) -> str:
        return self.text


class FakeGame:
    """假的游戏：按 F / 点按钮会换画面。"""

    def __init__(self, screen: str = "world", stock: int = 3, width: int = 1280) -> None:
        self.screen = screen  # world（售货柜旁边，有提示）/ shop / dialog / away（走开了，没有提示）
        self.stock = stock
        self.width = width
        self.quantity = 1
        self.bought = 0
        self.allow = True
        self.ignore_plus = 0  # 接下来几下「+」不起作用
        self.confirm_fails = False  # 点「购买」没反应（星星不够）
        self.shop_buy_works = True  # 点商城「购买」弹不出窗口（卖完了）
        self.anchor = True  # 窗口里的商品是星锚
        self.keys: list[int] = []
        self.clicks: list[str] = []
        self._shop = sized(SHOP, width)
        self._dialog = sized(DIALOG, width)
        dialog = vision.find_buy_dialog(self._dialog)
        assert dialog is not None
        self._layout = dialog
        self._card = vision.find_shop_anchor(self._shop)
        self._buy = vision.shop_buy_button(self._shop)

    # -------- 输入

    def press_key(self, vk: int) -> bool:
        if not self.allow:
            return False
        self.keys.append(vk)
        if vk == VK_F and self.screen == "world":
            self.screen = "shop"
        return True

    def click(self, x: int, y: int) -> bool:
        if not self.allow:
            return False
        target = self._target(x, y)
        self.clicks.append(target)
        if self.screen == "shop" and target == "shop-buy" and self.shop_buy_works:
            self.screen = "dialog"
        elif self.screen == "dialog" and target == "plus":
            if self.ignore_plus > 0:
                self.ignore_plus -= 1
            elif self.quantity < self.stock:
                self.quantity += 1
        elif self.screen == "dialog" and target == "confirm" and not self.confirm_fails:
            self.bought += self.quantity
            self.stock -= self.quantity
            self.quantity = 1
            self.screen = "shop"
        elif self.screen == "dialog" and target == "cancel":
            self.quantity = 1
            self.screen = "shop"
        return True

    def _target(self, x: int, y: int) -> str:
        near = 6 * self.width / 1280
        points = {"card": self._card, "shop-buy": self._buy}
        if self.screen == "dialog":
            points = {"plus": self._layout.plus, "confirm": self._layout.confirm, "cancel": self._layout.cancel}
        for name, p in points.items():
            if p is not None and abs(p[0] - x) <= near and abs(p[1] - y) <= near:
                return name
        return f"?({x},{y})"

    # -------- 画面

    def frame(self) -> np.ndarray:
        if self.screen == "world":
            return sized(PROMPT, self.width)
        if self.screen == "away":
            return sized(WORLD, self.width)
        if self.screen == "shop":
            return self._shop
        frame = draw_quantity(self._dialog, self._layout.digits_rect, self.quantity)
        if self.quantity >= self.stock:
            frame = grey_plus(frame, self._layout)
        if not self.anchor:
            frame = not_anchor(frame)
        return frame


def run(
    game: FakeGame, count: int = 3, reader: FakeOcr | None = None, seconds: float = 40.0
) -> tuple[BuyAnchor, list[str], list[str]]:
    clock, logs, actions = Clock(), [], []
    buy = BuyAnchor(game, count=count, reader=reader, clock=clock, log=logs.append)
    end = clock.t + seconds
    while not buy.done and clock.t < end:
        action = buy.on_frame(game.frame())
        if action:
            actions.append(action)
        clock.t += 0.05
    return buy, logs, actions


def test_buys_three_from_vending_counter() -> None:
    game = FakeGame()
    buy, logs, actions = run(game, reader=FakeOcr())
    assert buy.done and buy.ok
    assert game.bought == 3 and game.keys == [VK_F]
    assert game.clicks == ["card", "shop-buy", "plus", "plus", "confirm"]
    assert actions == ["shop-open", "shop-card", "shop-buy", "shop-plus", "shop-plus", "shop-confirm"]
    assert logs[-1] == "买好了（购买窗口关了）：星锚 ×3"


@pytest.mark.parametrize("width", [1920, 2560])
def test_buys_at_other_sizes(width: int) -> None:
    game = FakeGame(width=width)
    buy, _, _ = run(game, reader=FakeOcr())
    assert buy.ok and game.bought == 3


def test_shop_already_open_needs_no_f_or_ocr() -> None:
    game = FakeGame(screen="shop")
    buy, logs, _ = run(game)
    assert buy.ok and game.bought == 3 and game.keys == []
    assert "在购物商城里了" in logs


@pytest.mark.parametrize("shown", [1, 2, 3])
def test_dialog_already_open_is_cancelled_and_reopened(shown: int) -> None:
    """购买窗口原来就开着（上次停在一半 / 自己点过「+」）：数量不知道是几，点「取消」重新打开，不会多买。"""
    game = FakeGame(screen="dialog", stock=5)
    game.quantity = shown
    buy, logs, _ = run(game)
    assert buy.ok and game.bought == 3
    assert game.clicks == ["cancel", "card", "shop-buy", "plus", "plus", "confirm"]
    assert any("原来就开着" in line for line in logs)


def test_dialog_that_does_not_close_on_cancel() -> None:
    game = FakeGame(screen="dialog")
    game.click = lambda x, y: game.clicks.append(game._target(x, y)) or True  # type: ignore[method-assign]
    buy, logs, _ = run(game)
    assert buy.done and not buy.ok and game.clicks == ["cancel"] and game.bought == 0
    assert "取消」也没关掉" in logs[-1]


def test_stock_limits_quantity() -> None:
    game = FakeGame(stock=2)
    buy, logs, _ = run(game, reader=FakeOcr())
    assert buy.ok and game.bought == 2
    assert game.clicks.count("plus") == 1
    assert "「+」灰了：今天最多还能买 2 个" in logs


def test_only_one_left() -> None:
    game = FakeGame(stock=1)
    buy, _, _ = run(game, reader=FakeOcr())
    assert buy.ok and game.bought == 1 and "plus" not in game.clicks


def test_count_setting() -> None:
    game = FakeGame()
    buy, logs, _ = run(game, count=1, reader=FakeOcr())
    assert buy.ok and game.bought == 1 and "plus" not in game.clicks
    assert logs[-1] == "买好了（购买窗口关了）：星锚 ×1"


@pytest.mark.parametrize("width", [1280, 1920, 2560])
def test_every_quantity_step_is_seen(width: int) -> None:
    """每个数字换下一个（1→2 … 9→10）都认得出变了：细的浅色字、各种大小。"""
    game = FakeGame(screen="dialog", stock=20, width=width)
    rect = game._layout.digits_rect
    from betterpp.shop import DIGITS_CHANGED, _changed, _grey

    for n in range(1, 10):
        a = _grey(draw_quantity(game._dialog, rect, n), rect)
        b = _grey(draw_quantity(game._dialog, rect, n + 1), rect)
        assert _changed(a, b, DIGITS_CHANGED), (n, width)
        assert not _changed(a, a, DIGITS_CHANGED)


def test_plus_that_did_not_register_is_not_clicked_again() -> None:
    """点了「+」看不出变了：不再点第二下（可能其实加上了，再点就多买），点「取消」停下。"""
    game = FakeGame()
    game.ignore_plus = 1
    buy, logs, _ = run(game, reader=FakeOcr())
    assert buy.done and not buy.ok
    assert game.clicks == ["card", "shop-buy", "plus", "cancel"] and game.bought == 0
    assert "看不出数量变了" in logs[-1] and "点了「取消」" in logs[-1]


def test_wrong_item_is_cancelled() -> None:
    game = FakeGame(screen="shop")
    game.anchor = False
    buy, logs, _ = run(game)
    assert buy.done and not buy.ok
    assert game.clicks == ["card", "shop-buy", "cancel"] and game.bought == 0
    assert "不是星锚" in logs[-1]


def test_confirm_clicked_only_once() -> None:
    """点了窗口里的「购买」窗口还在：不再点第二次（免得多买）。"""
    game = FakeGame(screen="shop")
    game.confirm_fails = True
    buy, logs, _ = run(game)
    assert buy.done and not buy.ok
    assert game.clicks.count("confirm") == 1
    assert "购买窗口还在" in logs[-1]


def test_sold_out_dialog_never_opens() -> None:
    game = FakeGame(screen="shop")
    game.shop_buy_works = False
    buy, logs, _ = run(game)
    assert buy.done and not buy.ok
    assert game.clicks.count("shop-buy") == 2 and game.bought == 0
    assert "没弹出购买窗口" in logs[-1]


def test_no_anchor_in_shop() -> None:
    game = FakeGame(screen="shop")
    s = game.width / 2560
    x0, y0, x1, y1 = (round(v * s) for v in (230, 260, 520, 560))
    game._shop = game._shop.copy()
    game._shop[y0:y1, x0:x1] = game._shop[y0 - 5, x0 - 5]  # 星锚格子没了（卖完 / 换了商品）
    buy, logs, _ = run(game)
    assert buy.done and not buy.ok and game.clicks == []
    assert "没看到星锚" in logs[-1]


def test_shop_not_recognised_after_f_stops_quickly() -> None:
    """按了 F 以后提示没了、商城也没认出来：别等 30 秒，按完等够就停。"""
    game = FakeGame()
    game.press_key = lambda vk: game.keys.append(vk) or setattr(game, "screen", "away") or True  # type: ignore[method-assign]
    buy, logs, _ = run(game, reader=FakeOcr(), seconds=SHOP_WAIT + 1)
    assert buy.done and not buy.ok and game.keys == [VK_F]
    assert "没认出商城" in logs[-1]


def test_missing_buy_button_stops() -> None:
    game = FakeGame(screen="shop")
    s = game.width / 2560
    x0, y0, x1, y1 = (round(v * s) for v in (2050, 1240, 2530, 1410))
    game._shop = game._shop.copy()
    game._shop[y0:y1, x0:x1] = game._shop[y0 - 5, x0 - 5]
    buy, logs, _ = run(game, seconds=5)
    assert buy.done and not buy.ok and game.clicks == ["card"]
    assert "找不到「购买」按钮" in logs[-1]


def test_idle_timeout_in_dialog_cancels() -> None:
    from betterpp import shop

    game = FakeGame(screen="shop")
    clock, logs = Clock(), []
    buy = BuyAnchor(game, clock=clock, log=logs.append)
    while buy.step != "dialog":
        buy.on_frame(game.frame())
        clock.t += 0.05
    buy._last_progress = clock.t - shop.IDLE_TIMEOUT - 1  # 卡住了
    buy.on_frame(game.frame())
    assert buy.done and not buy.ok and game.clicks[-1] == "cancel" and game.bought == 0


def test_needs_ocr_to_press_f() -> None:
    game = FakeGame()
    buy, logs, _ = run(game, reader=None)
    assert buy.done and not buy.ok and game.keys == []
    assert "没装 OCR" in logs[-1]


def test_other_prompt_is_not_pressed() -> None:
    game = FakeGame()
    buy, logs, _ = run(game, reader=FakeOcr("和小熊聊天"))
    assert buy.done and not buy.ok and game.keys == []
    assert any("不是洛米电视购" in line for line in logs)
    assert "先走到售货柜旁边" in logs[-1]


def test_no_prompt_times_out() -> None:
    game = FakeGame(screen="away")
    buy, logs, _ = run(game, reader=FakeOcr())
    assert buy.done and not buy.ok and game.keys == []
    assert "先走到售货柜旁边" in logs[-1]
    assert PROMPT_TIMEOUT < IDLE_TIMEOUT


def test_shop_closed_midway() -> None:
    game = FakeGame(screen="shop")
    clock, logs = Clock(), []
    buy = BuyAnchor(game, clock=clock, log=logs.append)
    buy.on_frame(game.frame())  # 进了商城、点了星锚
    game.screen = "away"  # 自己把商城关了
    for _ in range(60):
        clock.t += 0.05
        buy.on_frame(game.frame())
    assert buy.done and not buy.ok and "商城被关掉了" in logs[-1]


def test_refused_input_retries() -> None:
    game = FakeGame(screen="shop")
    game.allow = False  # 游戏不在前台
    clock, logs = Clock(), []
    buy = BuyAnchor(game, clock=clock, log=logs.append)
    for _ in range(20):
        buy.on_frame(game.frame())
        clock.t += 0.05
    assert game.clicks == [] and not buy.done
    game.allow = True
    while not buy.done and clock.t < 200:
        buy.on_frame(game.frame())
        clock.t += 0.05
    assert buy.ok and game.bought == 3


def test_frame_gap_does_not_time_out() -> None:
    """游戏切到后台一会儿（引擎不送帧）：超时不算这段时间。"""
    game = FakeGame(screen="away")
    clock, logs = Clock(), []
    buy = BuyAnchor(game, reader=FakeOcr(), clock=clock, log=logs.append)
    buy.on_frame(game.frame())
    clock.t += 60  # 切走了一分钟
    game.screen = "world"  # 回来时已经站在售货柜旁边
    while not buy.done and clock.t < 200:
        buy.on_frame(game.frame())
        clock.t += 0.05
    assert buy.ok and game.bought == 3


# ---------------------------------------------------------------- 引擎


def test_engine_buy_request_without_window() -> None:
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    logs: list[str] = []
    engine = Engine(AppConfig(), logs.append)
    engine.toggle_buy()
    engine._check_buy()
    assert engine._buy is None and not engine.status.buying
    assert logs[-1] == "没找到游戏窗口，没法买星锚"


def test_engine_buy_exclusive_with_cook_claim_and_start(monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp import win32
    from betterpp.config import AppConfig
    from betterpp.engine import Engine

    monkeypatch.setattr(win32, "is_foreground", lambda _hwnd: True)
    logs: list[str] = []
    cfg = AppConfig()
    cfg.shop.anchor_count = 2
    engine = Engine(cfg, logs.append)
    engine._hwnd = 1234
    engine.buy_anchor()
    engine._check_buy()
    assert engine.status.buying and engine._buy is not None and engine._buy.count == 2
    assert logs[-1] == "开始快速购买星锚：买 2 个"
    engine.cook()
    engine._check_cook()
    assert engine._cook is None and "买完再烹饪" in logs[-1]
    engine.claim_footprint()
    engine._check_claim()
    assert engine._claim is None and "买完再领络米足迹" in logs[-1]
    engine.quick_start()
    engine._check_start()
    assert engine._enter is None and "买完再启动游戏" in logs[-1]
    engine.toggle_buy()  # 正在买：停下
    engine._check_buy()
    assert engine._buy is None and not engine.status.buying
    assert logs[-1] == "已停止快速购买星锚"
    engine.cook()
    engine._check_cook()
    assert engine._cook is not None
    engine.buy_anchor()
    engine._check_buy()
    assert engine._buy is None and "先停下烹饪再买星锚" in logs[-1]
