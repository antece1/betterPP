"""从两张捕虫截图做测试图：

- world_bug_marker：大世界的测试图（world_after_pick）上，贴上虫子和它头上黄色标记那一块（截图里裁下来的）
- tool_wheel_net：按住 Tab 打开工具轮盘、选中捕虫网的整张截图

都缩到 1280x720 存成无损 webp，抹掉右下角的 UID。

用法：uv run python tools/make_bug_fixtures.py 标记截图 轮盘截图
"""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures"
WEBP = [cv2.IMWRITE_WEBP_QUALITY, 101]
# 右下角 UID（2560x1440 坐标）
UID = (2250, 1400, 2560, 1440)


def blur_uid(img):
    s = img.shape[1] / 2560
    x0, y0, x1, y1 = (round(v * s) for v in UID)
    img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), 12)
    return img


def main() -> None:
    marker_shot, wheel_shot = (cv2.imread(p) for p in sys.argv[1:3])
    world = cv2.imread(str(OUT / "world_after_pick.webp"))
    # 标记截图按 2560 宽的原始大小裁的：贴到 1280 宽的图上要缩一半
    crop = cv2.resize(marker_shot, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    x, y = 420, 150
    world[y : y + crop.shape[0], x : x + crop.shape[1]] = crop
    cv2.imwrite(str(OUT / "world_bug_marker.webp"), world, WEBP)
    wheel = cv2.resize(wheel_shot, (2560, 1440), interpolation=cv2.INTER_CUBIC)
    wheel = cv2.resize(blur_uid(wheel), (1280, 720), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "tool_wheel_net.webp"), wheel, WEBP)
    print("ok")


if __name__ == "__main__":
    main()
