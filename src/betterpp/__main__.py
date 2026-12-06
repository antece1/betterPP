"""入口：python -m betterpp [--nogui] [--check 图片 ...]"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _check(paths: list[str]) -> None:
    """对截图跑一遍识别，打印结果（调试 / 确认识别准不准用）。"""
    import cv2

    from betterpp import vision

    for p in paths:
        frame = cv2.imdecode(__import__("numpy").fromfile(p, dtype="uint8"), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"{p}: 读不了")
            continue
        st = vision.analyze(frame)
        opts = ", ".join(f"({o.rect.x},{o.rect.y},{o.rect.w}x{o.rect.h}{' 金' if o.gold else ''})" for o in st.options)
        print(
            f"{Path(p).name}: {'对话中' if st.in_dialogue else '不在对话'}"
            f"  对话框={st.box_ratio:.2f} 名字牌={st.plate_ratio:.2f}  选项=[{opts}]"
        )


def _nogui(config) -> None:
    from betterpp import win32
    from betterpp.engine import Engine

    def log(text: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)

    engine = Engine(config, log)
    engine.start()
    hotkey = win32.HotkeyThread(config.toggle_hotkey, engine.toggle)
    hotkey.start()
    log(f"已启动（无界面）。按 {config.toggle_hotkey} 开关自动对话，Ctrl+C 退出")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        engine.stop()
        hotkey.stop()


def main() -> None:
    parser = argparse.ArgumentParser(prog="betterpp", description="星布谷地自动对话")
    parser.add_argument("--nogui", action="store_true", help="不开窗口，只在命令行运行")
    parser.add_argument("--check", nargs="+", metavar="图片", help="对截图跑一遍识别并打印结果")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if args.check:
        _check(args.check)
        return

    from betterpp import win32
    from betterpp.config import AppConfig

    win32.set_dpi_aware()
    config = AppConfig.load()
    config.save()  # 把缺的字段补上，方便手动改
    if not win32.is_admin():
        print("提示：没有以管理员身份运行。游戏是管理员权限时，按键会被 Windows 拦掉。", file=sys.stderr)
    if args.nogui:
        _nogui(config)
    else:
        from betterpp.gui import main as gui_main

        gui_main(config)


if __name__ == "__main__":
    main()
