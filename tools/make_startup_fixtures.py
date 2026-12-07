"""从「启动游戏」那段录屏里挑几帧做测试图，并切出「开始游戏」「进入游戏」两个按钮模板。

录屏是 2560x1440 的 jpg（文件名以帧号开头）。测试图缩到 1280x720 存成无损 webp，
抹掉顶部的「xxx@xxx 欢迎进入游戏」提示条和右下角 UID。

用法：uv run python tools/make_startup_fixtures.py 录屏目录
"""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures"
ASSETS = ROOT / "src" / "betterpp" / "assets"
WEBP = [cv2.IMWRITE_WEBP_QUALITY, 101]

PICK = {
    100: "title_start_game",
    262: "title_loading",
    270: "title_enter_game",
}
# 按钮文字模板（2560x1440 坐标 x0, y0, x1, y1）
TEMPLATES = {
    100: ("start_game.png", (1194, 1150, 1366, 1200)),
    270: ("enter_game.png", (1194, 1150, 1366, 1200)),
}


def frame(rec: Path, idx: int):
    path = next(rec.glob(f"{idx:04d}_*.jpg"))
    return cv2.imread(str(path))


def scrub(img):
    h, w = img.shape[:2]
    # 顶部登录提示条（带账号）
    top = int(h * 0.04)
    img[:top] = cv2.GaussianBlur(img[:top], (0, 0), 20)
    # 右下角 UID
    y0, x0 = int(h * 0.965), int(w * 0.88)
    img[y0:, x0:] = cv2.GaussianBlur(img[y0:, x0:], (0, 0), 12)
    return img


def main() -> None:
    rec = Path(sys.argv[1])
    for idx, (name, (x0, y0, x1, y1)) in TEMPLATES.items():
        cv2.imwrite(str(ASSETS / name), frame(rec, idx)[y0:y1, x0:x1])
    for idx, name in PICK.items():
        img = scrub(frame(rec, idx))
        cv2.imwrite(str(OUT / f"{name}.webp"), cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA), WEBP)


if __name__ == "__main__":
    main()
