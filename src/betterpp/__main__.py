"""入口：python -m betterpp [--nogui] [--check 图片 ...]"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _check(paths: list[str]) -> None:
    """对截图跑一遍识别，打印结果（调试 / 确认识别准不准用）。"""
    import cv2
    import numpy as np

    from betterpp import vision

    for p in paths:
        try:
            buf = np.fromfile(p, dtype=np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        except (OSError, ValueError, cv2.error) as e:
            print(f"{p}: 读不了（{e}）")
            continue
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

    try:
        hotkey = win32.HotkeyThread(config.toggle_hotkey, lambda: None, on_error=log)
    except ValueError as e:
        log(f"{e}，请改 user/config.json 里的 toggle_hotkey")
        return
    engine = Engine(config, log)
    hotkey.callback = engine.toggle
    engine.start()
    hotkey.start()
    hotkey.ok.wait(4)
    if hotkey.failed:
        log(f"热键 {config.toggle_hotkey} 注册失败（可能被别的程序占用），只能按 Ctrl+C 退出")
    else:
        log(f"已启动（无界面）。按 {config.toggle_hotkey} 开关自动对话，Ctrl+C 退出")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        engine.stop()
        hotkey.stop()


def _log_errors_to_file() -> None:
    """用桌面快捷方式（pythonw，没有命令行窗口）启动时，把报错写到 user/error.log，不然出错了什么都看不到。"""
    if sys.stderr is not None:
        return
    from betterpp.config import CONFIG_PATH

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    sys.stderr = open(CONFIG_PATH.parent / "error.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    sys.stderr.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} 启动 ---\n")


def main() -> None:
    _log_errors_to_file()
    # 先把输出改成 UTF-8：argparse 的中文帮助在输出被重定向（cp1252）时会直接报错
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="betterpp", description="星布谷地自动对话")
    parser.add_argument("--nogui", action="store_true", help="不开窗口，只在命令行运行")
    parser.add_argument("--check", nargs="+", metavar="图片", help="对截图跑一遍识别并打印结果")
    args = parser.parse_args()

    if args.check:
        _check(args.check)
        return

    from betterpp import win32
    from betterpp.config import AppConfig

    win32.set_dpi_aware()
    config, can_save = AppConfig.load_checked()
    if can_save:
        try:
            config.save()  # 把缺的字段补上，方便手动改
        except OSError as e:
            print(f"保存设置失败：{e}", file=sys.stderr)
    if not win32.is_admin():
        print("提示：没有以管理员身份运行。游戏是管理员权限时，按键会被 Windows 拦掉。", file=sys.stderr)
    if args.nogui:
        _nogui(config)
    else:
        from betterpp.gui import main as gui_main

        gui_main(config)


if __name__ == "__main__":
    main()
