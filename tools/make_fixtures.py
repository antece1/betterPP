"""从录屏里挑几帧做测试图：缩到 1280x720 存成无损 webp（另存一张 1920x1080 测缩放），并把右下角 UID 抹掉。

用法：uv run python tools/make_fixtures.py 录屏目录 [额外截图.png]
"""

import sys
from pathlib import Path

import cv2

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
# 无损 webp，比 png 小一半
WEBP = [cv2.IMWRITE_WEBP_QUALITY, 101]

PICK = {
    0: "world_beach",
    10: "dialogue_plain",
    18: "dialogue_dots",
    62: "dialogue_closing_with_interact_prompt",
    63: "chapter_banner",
    66: "world_two_interact_prompts",
    173: "dialogue_closing_with_hud",
    195: "catch_popup",
    380: "black_screen",
    506: "dialogue_one_option",
    738: "dialogue_two_options",
    739: "dialogue_two_options_touching_legs",
}


def scrub(img):
    h, w = img.shape[:2]
    # 右下角 UID
    y0, x0 = int(h * 0.965), int(w * 0.88)
    img[y0:, x0:] = cv2.GaussianBlur(img[y0:, x0:], (0, 0), 12)
    return img


def main() -> None:
    rec = sorted(Path(sys.argv[1]).glob("*.png"))
    OUT.mkdir(parents=True, exist_ok=True)
    for idx, name in PICK.items():
        img = scrub(cv2.imread(str(rec[idx])))
        cv2.imwrite(str(OUT / f"{name}.webp"), cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA), WEBP)
    big = scrub(cv2.imread(str(rec[738])))
    cv2.imwrite(
        str(OUT / "dialogue_two_options_1080p.webp"), cv2.resize(big, (1920, 1080), interpolation=cv2.INTER_AREA), WEBP
    )
    if len(sys.argv) > 2:
        inv = scrub(cv2.imread(sys.argv[2]))
        cv2.imwrite(str(OUT / "world_inventory.webp"), cv2.resize(inv, (1280, 720), interpolation=cv2.INTER_AREA), WEBP)


if __name__ == "__main__":
    main()
