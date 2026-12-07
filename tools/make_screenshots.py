"""跑一遍 tests/test_gui_screenshots.py，把设置窗口各个状态的截图存到 docs/images/gui-tests/（README 里用）。

用法：uv run --extra ocr python tools/make_screenshots.py
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "gui-tests"
TESTS = ROOT / "tests" / "test_gui_screenshots.py"
# offscreen 平台自己找不到系统字体，不设的话中文是方块
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()  # 删掉上次的，免得留下改了名的旧图
    env = {
        **os.environ,
        "BETTERPP_SCREENSHOT_DIR": str(OUT),
        "QT_QPA_FONTDIR": FONT_DIR.as_posix(),
        "QT_QPA_PLATFORM": "offscreen",
    }
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", str(TESTS)], cwd=ROOT, env=env, check=False)
    for path in sorted(OUT.glob("*.png")):
        print(path.relative_to(ROOT).as_posix())
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
