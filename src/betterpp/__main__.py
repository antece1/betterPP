"""入口：python -m betterpp [--nogui] [--start] [--check 图片 ... [--ocr]]"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _check(paths: list[str], ocr: bool = False) -> None:
    """对截图跑一遍识别，打印结果（调试 / 确认识别准不准用）。ocr=True 时再用 OCR 读一遍整张图的字。"""
    import cv2
    import numpy as np

    from betterpp import fishing_vision, vision
    from betterpp.auto_jump import find_jump_prompt
    from betterpp.ocr import RapidOcrReader, ocr_available

    fish_eyes = fishing_vision.FishingVision()

    reader = RapidOcrReader() if ocr and ocr_available() else None
    if ocr and reader is None:
        print("OCR：没装（uv sync --extra ocr）")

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
        pr = vision.find_interact_prompt(frame)
        prompt = (
            "无"
            if pr is None
            else f"{'拾取' if pr.pick else '其他'}{'（后面还有字）' if pr.extra_text else ''} 分数={pr.pick_score:.2f}"
        )
        button = vision.find_title_button(frame)
        title = "无" if button is None else f"{button.text} 分数={button.score:.2f}"
        print(
            f"{Path(p).name}: {'对话中' if st.in_dialogue else '不在对话'}"
            f"  对话框={st.box_ratio:.2f} 名字牌={st.plate_ratio:.2f}  选项=[{opts}]  交互提示={prompt}"
            f"  开始界面按钮={title}  在游戏里={'是' if vision.in_game(frame) else '否'}"
        )
        if reader is not None:
            h, w = frame.shape[:2]
            print(f"  OCR：{reader.read(frame, vision.Rect(0, 0, w, h)) or '（没读到字）'}")
        tab = vision.footprint_tab(frame)
        if tab is not None:
            cards = len(vision.find_claimable_cards(frame)) if tab == "resident" else 0
            jump = vision.find_jump_gift(frame) if tab == "resident" else None
            gift = vision.find_daily_gift(frame) if tab == "daily" else None
            print(
                f"  络米足迹：{'常驻' if tab == 'resident' else '每日'}  能领的卡片={cards}"
                f"  右下角礼物={'有' if jump else '无'}  每日礼物={'有' if gift else '无'}"
            )
        elif vision.footprint_entry(frame) is not None:
            print("  手机菜单：看到「络米足迹」")
        bug = vision.find_bug_marker(frame)
        if bug is not None:
            print(f"  虫子头上的黄色标记：{bug}")
        if vision.find_hungry_toast(frame) is not None:
            print("  看到「没有力气时无法使用工具」提示（自动吃饭会按 Z）")
        jump_prompt = find_jump_prompt(frame)
        if jump_prompt is not None:
            print(f"  看到黄色跳跃提示：{jump_prompt}（自动跳跃会按空格）")
        base = fishing_vision.to_base(frame)
        bite = fish_eyes.detect_bite(base)
        red = fish_eyes.detect_red_line(base)
        print(
            f"  钓鱼：Tab 标记={'在' if fish_eyes.is_tool_visible(base) else '无'}"
            f"  鱼竿(空闲)={fish_eyes.rod_action_score(base):.2f}"
            f"  鱼竿(线在水里)={fish_eyes.rod_action_score(base, fishing_vision.ROD_ACTION_ACTIVE_ROI):.2f}"
            f"  咬钩={'无' if bite is None else f'{bite.box} 分数={bite.cc_score:.2f}'}"
            f"  红线={red or '无'}（坐标按 1280x720）"
        )
        dialog = vision.find_buy_dialog(frame)
        if dialog is not None:
            print(
                f"  购买窗口：{'是' if dialog.is_anchor else '不是'}星锚  「+」{'能点' if dialog.plus_enabled else '灰的'}"
                f"  「购买」{dialog.confirm}"
            )
        elif vision.shop_open(frame):
            print(
                f"  购物商城：星锚格子={vision.find_shop_anchor(frame)}  「购买」按钮={vision.shop_buy_button(frame)}"
            )
        gifts = vision.find_reward_gifts(frame)
        if gifts:
            print(f"  礼物角标（一键领取会点，大世界里不点）：{gifts}")
        if vision.broadcast_bubble(frame):
            print("  看到每日广播的对话框（跳过每日广播会一直点击 / 按空格）")
        cups = [] if vision.world_ui_visible(frame) else vision.find_tea_cups(frame)
        if cups:
            print(f"  背包里的和煦花果茶（递茶会点）：{cups}")
        if vision.music_keys_visible(frame):
            print("  看到乐器的音符键（自动演奏会按 A S D F J K L）")
        if vision.share_bubble_visible(frame):
            print("  看到按 T 分享的表情气泡（递茶等它消失）")
        cook = vision.cook_start_button(frame)
        cards = len(vision.recipe_cards(frame))
        if cards:
            print(f"  菜谱卡片 {cards} 张（{'是' if vision.recipe_screen(frame) else '不是'}烹饪台菜谱界面）")
        if cook is not None:
            recipes = "、".join(
                f"{name}{vision.find_recipe(frame, key)}"
                for key, (name, _) in vision.RECIPES.items()
                if vision.find_recipe(frame, key) is not None
            )
            print(
                f"  烹饪：「开始烹饪」{cook.point} {'能点' if cook.enabled else '灰的'}  看到的菜谱={recipes or '无'}"
            )


def _nogui(config, start_game: bool) -> None:
    from betterpp import win32
    from betterpp.engine import Engine
    from betterpp.logfile import LogFile, stamp

    log_file = LogFile(lambda: config.log.file, config.log.keep_days)
    log_file.cleanup()

    def log(text: str) -> None:
        line = f"{stamp()} {text}"
        print(line, flush=True)
        log_file.write(line)

    engine = Engine(config, log)
    hk = config.hotkeys
    labels = {
        "toggle_dialogue": "自动对话开关",
        "toggle_pick": "自动拾取开关",
        "toggle_catch": "跳过新捕获开关",
        "toggle_bug": "半自动捕虫开关",
        "toggle_eat": "自动吃饭开关",
        "toggle_jump": "自动跳跃开关",
        "toggle_broadcast": "跳过每日广播开关",
        "toggle_all": "全部开关",
        "claim_footprint": "领取络米足迹",
        "cook": "半自动烹饪",
        "fish": "自动钓鱼",
        "daily": "每日一条龙",
        "fish_coastal": "海岸巡逻钓鱼",
        "fish_bazaar": "星空街市绕桥钓鱼",
        "fish_pond": "鱼塘巡逻钓鱼",
        "chop_trees": "自动砍树",
        "pickup_drops": "拾取砍树掉落物",
        "recipe_plan": "按菜谱清单做菜",
        "value_cook": "凑整做菜",
        "flower_place": "自动摆花",
        "friend_gift": "去好友家放礼物",
        "water_flowers": "去好友家浇花",
        "buy_anchor": "快速购买星锚",
        "collect_all": "一键领取",
        "share_tea": "递茶",
        "play_music": "自动演奏",
    }
    hotkey = win32.HotkeyThread(
        {
            "toggle_dialogue": (hk.toggle_dialogue, engine.toggle_dialogue),
            "toggle_pick": (hk.toggle_pick, engine.toggle_pick),
            "toggle_catch": (hk.toggle_catch, engine.toggle_catch),
            "toggle_bug": (hk.toggle_bug, engine.toggle_bug),
            "toggle_eat": (hk.toggle_eat, engine.toggle_eat),
            "toggle_jump": (hk.toggle_jump, engine.toggle_jump),
            "toggle_broadcast": (hk.toggle_broadcast, engine.toggle_broadcast),
            "toggle_all": (hk.toggle_all, engine.toggle_all),
            "claim_footprint": (hk.claim_footprint, engine.toggle_claim),
            "cook": (hk.cook, engine.toggle_cook),
            "fish": (hk.fish, engine.toggle_fish),
            "daily": (hk.daily, engine.toggle_daily),
            "fish_coastal": (hk.fish_coastal, lambda: engine.toggle_patrol("coastal")),
            "fish_bazaar": (hk.fish_bazaar, lambda: engine.toggle_patrol("bazaar")),
            "fish_pond": (hk.fish_pond, lambda: engine.toggle_patrol("pond")),
            "chop_trees": (hk.chop_trees, lambda: engine.toggle_patrol("tree")),
            "pickup_drops": (hk.pickup_drops, lambda: engine.toggle_patrol("tree_pickup")),
            "recipe_plan": (hk.recipe_plan, lambda: engine.toggle_patrol("recipe_plan")),
            "value_cook": (hk.value_cook, lambda: engine.toggle_patrol("value_cook")),
            "flower_place": (hk.flower_place, lambda: engine.toggle_patrol("flower_place")),
            "friend_gift": (hk.friend_gift, lambda: engine.toggle_patrol("gift")),
            "water_flowers": (hk.water_flowers, lambda: engine.toggle_patrol("water")),
            "buy_anchor": (hk.buy_anchor, engine.toggle_buy),
            "collect_all": (hk.collect_all, engine.toggle_collect),
            "share_tea": (hk.share_tea, engine.toggle_tea),
            "play_music": (hk.play_music, engine.toggle_music),
        },
        on_error=log,
        labels=labels,
    )
    engine.start()
    hotkey.start()
    if start_game:
        engine.quick_start()
    hotkey.ok.wait(4)
    for name, reason in hotkey.failures.items():
        log(f"热键「{labels[name]}」{getattr(hk, name)} 不能用：{reason}（改 user/config.json 里的 hotkeys）")
    keys = "，".join(f"{labels[n]} {getattr(hk, n)}" for n in labels if getattr(hk, n) and n not in hotkey.failures)
    log(f"已启动（无界面）。热键：{keys or '没有'}。Ctrl+C 退出")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        engine.shutdown()
        hotkey.stop()


def _log_errors_to_file() -> None:
    """用桌面快捷方式（pythonw，没有命令行窗口）启动时，把报错写到 user/error.log，不然出错了什么都看不到。"""
    if sys.stderr is not None:
        return
    from betterpp.config import CONFIG_PATH

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    sys.stderr = open(CONFIG_PATH.parent / "error.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    sys.stderr.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} 启动 ---\n")


NO_CONSOLE_HINT = "BetterPP.exe 是窗口程序，没有命令行窗口。\n--check、--ocr、--nogui 请在命令行里运行同一文件夹里的 BetterPP-cli.exe。"


def _no_console_hint() -> None:
    """打包好的 BetterPP.exe 没有命令行窗口：--check 打印的东西看不到，--nogui 会变成关不掉的后台进程。弹窗提示改用 BetterPP-cli.exe。"""
    import ctypes

    print(NO_CONSOLE_HINT, file=sys.stderr)
    ctypes.windll.user32.MessageBoxW(None, NO_CONSOLE_HINT, "BetterPP", 0x40)


def main() -> None:
    _log_errors_to_file()
    # 先把输出改成 UTF-8：argparse 的中文帮助在输出被重定向（cp1252）时会直接报错
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="betterpp", description="星布谷地自动对话 / 自动拾取")
    parser.add_argument("--nogui", action="store_true", help="不开窗口，只在命令行运行")
    parser.add_argument("--start", action="store_true", help="打开后马上启动游戏并自动进入")
    parser.add_argument("--check", nargs="+", metavar="图片", help="对截图跑一遍识别并打印结果")
    parser.add_argument("--ocr", action="store_true", help="配合 --check：再用 OCR 读出整张图里的字（确认 OCR 能用）")
    args = parser.parse_args()

    if sys.stdout is None and (args.check or args.nogui):
        _no_console_hint()
        return
    if args.check:
        _check(args.check, ocr=args.ocr)
        return

    from betterpp import win32
    from betterpp.config import AppConfig

    config, can_save = AppConfig.load_checked()
    # 跳过每日广播每次启动都打开：「全部开关」会顺带把它关掉并存进设置，下次进游戏碰到广播就不跳了
    config.auto_broadcast.enabled = True
    if can_save:
        try:
            config.save()  # 把缺的字段补上，方便手动改
        except OSError as e:
            print(f"保存设置失败：{e}", file=sys.stderr)
    if not win32.is_admin():
        print("提示：没有以管理员身份运行。游戏是管理员权限时，按键会被 Windows 拦掉。", file=sys.stderr)
    start_game = args.start or config.quick_start.on_launch
    if args.nogui:
        # 坐标要按物理像素算（125% 缩放的屏幕上不然会点歪）。有窗口时 Qt 会自己设好，这里只管没窗口的情况
        win32.set_dpi_aware()
        _nogui(config, start_game)
    else:
        from betterpp.gui import main as gui_main

        gui_main(config, start_game)


if __name__ == "__main__":
    main()
