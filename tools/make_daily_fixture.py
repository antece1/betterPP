"""把一张每日页截图（200 足迹气泡带礼物角标）做成测试图 footprint_daily_200：缩到 1280x720，抹掉右下角 UID。

用法：uv run python tools/make_daily_fixture.py 截图
"""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures"
UID = (2250, 1400, 2560, 1440)  # 2560x1440 坐标


def main() -> None:
    img = cv2.resize(cv2.imread(sys.argv[1]), (2560, 1440), interpolation=cv2.INTER_CUBIC)
    x0, y0, x1, y1 = UID
    img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), 12)
    img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "footprint_daily_200.webp"), img, [cv2.IMWRITE_WEBP_QUALITY, 101])
    print("ok")


if __name__ == "__main__":
    main()
