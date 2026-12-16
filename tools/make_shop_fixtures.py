"""用购物商城的几张截图做「快速购买星锚」的模板和测试图。

用法：uv run python tools/make_shop_fixtures.py 商城整屏截图 星锚卡片 商城购买按钮 购买窗口

- 商城整屏截图：「购物商城 / 每日上新」页面，左上「旅行用品」第一格是星锚（任意 16:9 大小）
- 星锚卡片、商城购买按钮、购买窗口：从 2560x1440 画面里原样截下来的（不缩放）
  - 星锚卡片：只截一张卡片（紫色底、星锚图案、下面价格）
  - 商城购买按钮：右下角「购买」那个按钮
  - 购买窗口：点了「购买」弹出来的「购买物品」窗口，整个截下来

模板放到 src/betterpp/assets，测试图放到 tests/fixtures（缩到 1280x720，抹掉右下角 UID）：
- shop_anchor：商城整屏
- shop_buy_dialog：商城画面压暗，中间盖上购买窗口（没有整屏的购买窗口截图，按画面正中间拼的）
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "betterpp" / "assets"
OUT = ROOT / "tests" / "fixtures"
UID = (2250, 1395, 2560, 1440)  # 2560x1440 坐标
# 模板在各自截图里的位置（x0, y0, x1, y1）
SHOP_TITLE = (190, 36, 342, 78)  # 整屏（2560）里左上角「购物商城」
ANCHOR_ICON = (45, 60, 245, 270)  # 卡片截图里星锚图案
SHOP_BUY = (25, 22, 425, 122)  # 按钮截图里整个按钮
DIALOG_TITLE = (526, 26, 686, 72)  # 购买窗口截图里「购买物品」
DIALOG_NAME = (488, 139, 581, 189)  # 购买窗口截图里「星锚」


def crop(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def save_fixture(img: np.ndarray, name: str) -> None:
    img = img.copy()
    x0, y0, x1, y1 = UID
    img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), 12)
    img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / f"{name}.webp"), img, [cv2.IMWRITE_WEBP_QUALITY, 101])


def main() -> None:
    shop, card, button, dialog = (cv2.imread(p) for p in sys.argv[1:5])
    shop = cv2.resize(shop, (2560, 1440), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(ASSETS / "shop_title.png"), crop(shop, SHOP_TITLE))
    cv2.imwrite(str(ASSETS / "shop_anchor.png"), crop(card, ANCHOR_ICON))
    cv2.imwrite(str(ASSETS / "shop_buy.png"), crop(button, SHOP_BUY))
    cv2.imwrite(str(ASSETS / "buy_dialog_title.png"), crop(dialog, DIALOG_TITLE))
    cv2.imwrite(str(ASSETS / "buy_anchor_name.png"), crop(dialog, DIALOG_NAME))
    save_fixture(shop, "shop_anchor")
    dim = (shop * 0.45).astype(np.uint8)
    h, w = dialog.shape[:2]
    x, y = (2560 - w) // 2, (1440 - h) // 2
    dim[y : y + h, x : x + w] = dialog
    save_fixture(dim, "shop_buy_dialog")
    print("ok")


if __name__ == "__main__":
    main()
