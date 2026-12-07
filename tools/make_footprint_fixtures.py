"""从「领取络米足迹」那段录屏里挑几帧做测试图，并切出「络米足迹」文字和关闭按钮两个模板。

录屏是 2560x1440 的 png（文件名以帧号开头）。测试图缩到 1280x720 存成无损 webp，
抹掉右下角 UID，手机菜单那张再抹掉手机上的昵称和 UID。

用法：uv run python tools/make_footprint_fixtures.py 录屏目录
"""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures"
ASSETS = ROOT / "src" / "betterpp" / "assets"
WEBP = [cv2.IMWRITE_WEBP_QUALITY, 101]

PICK = {
    51: "phone_menu",
    177: "footprint_resident_claimable",
    186: "footprint_resident_claiming",
    200: "footprint_resident_jump",
    22: "footprint_daily_counting",
    25: "footprint_daily_gift",
}
# 模板（2560x1440 坐标 x0, y0, x1, y1）
TEMPLATES = {
    51: ("footprint_label.png", (840, 500, 970, 545)),
    177: ("close_x.png", (2386, 35, 2499, 127)),
}
# 手机菜单上的昵称和 UID
PHONE_NAME = (260, 230, 760, 350)


def frame(rec: Path, idx: int):
    path = next(rec.glob(f"{idx:04d}_*.png"))
    return cv2.imread(str(path))


def blur(img, box):
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), 14)


def scrub(img, idx: int):
    h, w = img.shape[:2]
    blur(img, (int(w * 0.88), int(h * 0.965), w, h))  # 右下角 UID
    if PICK[idx] == "phone_menu":
        blur(img, PHONE_NAME)
    return img


def main() -> None:
    rec = Path(sys.argv[1])
    for idx, (name, (x0, y0, x1, y1)) in TEMPLATES.items():
        cv2.imwrite(str(ASSETS / name), frame(rec, idx)[y0:y1, x0:x1])
    for idx, name in PICK.items():
        img = scrub(frame(rec, idx), idx)
        cv2.imwrite(str(OUT / f"{name}.webp"), cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA), WEBP)


if __name__ == "__main__":
    main()
