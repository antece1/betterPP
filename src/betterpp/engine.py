"""截图循环：找游戏窗口 → 截图 → 交给自动进入游戏 / 领取络米足迹 / 半自动烹饪 / 自动钓鱼 / 自动吃饭 / 自动跳跃 / 自动拾取 / 跳过每日广播 / 跳过新捕获 / 自动对话。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from betterpp import vision, win32
from betterpp.auto_broadcast import AutoBroadcast
from betterpp.auto_bug import AutoBug
from betterpp.auto_catch import AutoCatch
from betterpp.auto_dialogue import AutoDialogue
from betterpp.auto_eat import AutoEat
from betterpp.auto_fish import AutoFish
from betterpp.auto_jump import AutoJump
from betterpp.auto_pick import AutoPick
from betterpp.collect import CollectAll
from betterpp.config import AppConfig, user_dir
from betterpp.cook import AutoCook
from betterpp.daily_runner import DailyOneDragon, FrameJob, GameIO, JobThread, LoopJob
from betterpp.flow import TASKS
from betterpp.footprint import FootprintClaim
from betterpp.game_start import GAME_EXE, AutoEnter, find_game_exe
from betterpp.monthly_card import MonthlyCard
from betterpp.music import INSTRUMENT_TEMPLATES, MusicPlayer, all_songs
from betterpp.ocr import RapidOcrReader, ocr_available
from betterpp.radiant import RadiantAlert, play_chime
from betterpp.shop import BuyAnchor
from betterpp.tea import ShareTea
from betterpp.visit import VisitPlanet, find_code

# 游戏窗口没找到时，多久重新找一次
FIND_WINDOW_INTERVAL = 2.0
# 一帧截图处理到一半，前面的功能已经占了这么久（长按 F 等），剩下的功能不再用这张旧截图
STALE_FRAME = 0.3
# 看过每日广播（今天第一次进）时，看到大世界后先等这么多秒再算进到游戏：给月卡奖励留时间弹出来，免得马上按 Esc 领足迹
CARD_AFTER_BROADCAST = 10.0
# 进到游戏以后，再留意月卡奖励这么多秒（要自己走出家门才弹的话）
CARD_WATCH_SECONDS = 120.0


@dataclass
class EngineStatus:
    """给界面显示的状态。"""

    admin: bool
    game_found: bool = False
    size: tuple[int, int] = (0, 0)
    foreground: bool = False
    # 游戏在前台时，客户区的屏幕坐标 (left, top, 宽, 高)，物理像素；不在前台 / 最小化是 None（日志浮窗跟着它放）
    window: tuple[int, int, int, int] | None = None
    dialogue_enabled: bool = False
    pick_enabled: bool = False
    catch_enabled: bool = False
    bug_enabled: bool = False
    eat_enabled: bool = False
    jump_enabled: bool = False
    broadcast_enabled: bool = False
    starting: bool = False  # 正在自动点开始界面的按钮
    claiming: bool = False  # 正在领取络米足迹
    cooking: bool = False  # 正在半自动烹饪
    fishing: bool = False  # 正在自动钓鱼
    buying: bool = False  # 正在快速购买星锚
    sharing_tea: bool = False  # 正在递茶
    playing: bool = False  # 正在自动演奏
    collecting: bool = False  # 正在一键领取
    daily: bool = False  # 正在跑每日一条龙（或者等进了游戏再跑）
    daily_task: str = ""  # 每日一条龙正在做哪一项（flow.TASKS 的键）
    daily_results: dict[str, str] = field(default_factory=dict)  # 这一遍（或上一遍）各项的结果
    patrol: str = ""  # 正在跑的边走边钓 / 砍树（PATROL_LABELS 的键），没跑是空的
    last_action: str = ""
    visiting: bool = False  # 正在拜访星空码
    banner: tuple[int, str, str] = (0, "", "")  # 彩虹横幅：(第几次, 大字, 小字)，次数变了界面就弹出来


# 自动砍树和边走边钓一样在自己的线程里跑、同时只能跑一个，共用一套开始 / 停下
TREE_LABELS = {"tree": "自动砍树", "tree_pickup": "拾取砍树掉落物"}
# 做菜、扫描、摆花（petit/jobs.py）也走这一套
PETIT_LABELS = {
    "recipe_plan": "按菜谱清单做菜",
    "recipe_one": "做选中的菜",
    "recipe_explore": "自动探索菜谱",
    "value_cook": "凑整做菜",
    "recipe_scan": "扫描菜谱",
    "bag_scan": "扫描食材库存",
    "flower_scan": "扫描花卉库存",
    "flower_place": "自动摆花",
}
PATROL_LABELS = (
    {
        "coastal": "海岸巡逻钓鱼",
        "bazaar": "星空街市绕桥钓鱼",
        "pond": "鱼塘巡逻钓鱼",
        "gift": "去好友家放礼物",
        "gift_scan": "识别好友名单",
        "water": "去好友家浇花",
    }
    | TREE_LABELS
    | PETIT_LABELS
)


class _PatrolIO:
    """把巡逻钓鱼要的 FishIO 接到游戏窗口：截图 + 前台 SendInput。"""

    def __init__(self, sink: win32.SendInputSink, grab: Callable[[], np.ndarray | None]) -> None:
        self.sink = sink
        self._grab = grab

    def grab(self) -> np.ndarray | None:
        return self._grab()

    def window_handle(self) -> int | None:
        window = self.sink._get_window()
        return window.hwnd if window is not None else None

    def press_key(self, vk: int) -> bool:
        return self.sink.press_key(vk)

    def hold_key(self, vk: int, seconds: float) -> bool:
        return self.sink.hold_key(vk, seconds)

    def key_down(self, vk: int) -> bool:
        return self.sink.key_down(vk)

    def key_up(self, vk: int) -> None:
        self.sink.key_up(vk)

    def move_relative(self, dx: int, dy: int) -> bool:
        return self.sink.move_relative(dx, dy)

    def left_down(self) -> bool:
        return self.sink.left_down()

    def left_up(self) -> None:
        self.sink.left_up()

    def right_down(self) -> bool:
        return self.sink.right_down()

    def right_up(self) -> None:
        self.sink.right_up()

    def wheel(self, delta: int) -> bool:
        return self.sink.wheel(delta)

    def cursor(self) -> tuple[int, int] | None:
        return self.sink.cursor()

    def press_cancel(self, vk: int) -> bool:
        return self.sink.press_cancel(vk)

    def click(self, x: int, y: int) -> bool:
        return self.sink.click(x, y)

    def move_to(self, x: int, y: int) -> bool:
        return self.sink.move_to(x, y)

    def ready(self) -> bool:
        return self.sink.can_send()

    def release_all(self) -> None:
        self.sink.release_all()

    def scroll(self, x: int, y: int, notches: int) -> bool:
        return self.sink.scroll(x, y, notches)

    def drag(self, x0: int, y0: int, x1: int, y1: int, seconds: float) -> bool:
        return self.sink.drag(x0, y0, x1, y1, seconds)

    def set_clipboard(self, text: str) -> bool:
        return win32.set_clipboard(text)

    def type_text(self, text: str) -> bool:
        return self.sink.type_text(text)


def _make_patrol(
    mode: str,
    config: AppConfig,
    io: _PatrolIO,
    should_stop: Callable[[], bool],
    log: Callable[[str], None],
    reader: RapidOcrReader | None,
) -> LoopJob:
    """按需才导入（要 onnxruntime 和模型文件）：没装的版本别的功能照样能用。"""
    if mode in TREE_LABELS:
        import onnxruntime  # noqa: F401 - 砍树的模型到了路上才加载，没装就在这里先说清楚

        from betterpp.tree.job import CHOP, PICKUP, TreeJob

        return TreeJob(config.tree, io, should_stop, log, reader, mode=CHOP if mode == "tree" else PICKUP)
    if mode in PETIT_LABELS:
        from betterpp.petit.jobs import PetitJob

        return PetitJob(mode, config.recipes, config.hybrid, io, should_stop, log, reader)
    if mode in ("gift", "gift_scan"):
        from betterpp.friend_gift import FrameKeeper, FriendGift

        return FriendGift(
            config.gift,
            io,
            reader,
            should_stop,
            log,
            on_given=config.save,
            scan_only=mode == "gift_scan",
            keep_frame=FrameKeeper(user_dir() / "gift"),
        )
    if mode == "water":
        from betterpp.friend_gift import FrameKeeper
        from betterpp.water_flowers import WaterFlowers

        return WaterFlowers(
            config.water,
            io,
            reader,
            should_stop,
            log,
            on_given=config.save,
            keep_frame=FrameKeeper(user_dir() / "water"),
        )
    fish = config.fish
    find_text = reader.find if reader is not None else None
    if mode == "coastal":
        from betterpp.coastal_fishing import CoastalFishing, CoastalOptions

        options = CoastalOptions(
            max_catches=fish.patrol_max_catches,
            target_quality=fish.target_quality,
            bite_timeout_s=fish.bite_timeout_s,
            reel_timeout_s=fish.reel_timeout_s,
            auto_eat=fish.auto_eat,
            coast_offset_px=fish.coast_offset_px,
            cast_strategy=fish.cast_strategy,
            no_catch_stop_min=fish.no_catch_stop_min,
            max_minutes=fish.patrol_max_minutes,
            auto_reset=fish.coast_auto_reset,
            reset_code=fish.coast_reset_code,
            pier_mode=fish.coast_pier_mode,
            always_sprint=fish.coast_always_sprint,
            record_harvest=fish.coast_record_harvest,
            claim_footprints=fish.coast_claim_footprints,
            footprints_time=fish.coast_footprints_time,
            track_friend=fish.coast_track_friend,
            track_friend_name=fish.coast_track_friend_name,
        )
        return CoastalFishing(options, io, should_stop, log, find_text=find_text, reader=reader)
    if mode == "pond":
        from betterpp.maapetit.game_audio import window_process_id
        from betterpp.pond_fishing import PondFishing, PondOptions

        pond = PondOptions(
            max_catches=fish.patrol_max_catches,
            target_quality=fish.target_quality,
            bite_timeout_s=fish.bite_timeout_s,
            reel_timeout_s=fish.reel_timeout_s,
            auto_eat=fish.auto_eat,
            cast_strategy=fish.cast_strategy,
            no_catch_stop_min=fish.no_catch_stop_min,
            max_minutes=fish.patrol_max_minutes,
            turn_at_end=fish.pond_turn_at_end,
            cross_slopes=fish.pond_cross_slopes,
            sprint=fish.pond_run_straight,
            star_scan=fish.pond_star_scan,
            knock_sound=fish.pond_knock_sound,
            knock_silence_s=fish.pond_knock_silence_s,
            record_harvest=fish.coast_record_harvest,
            claim_footprints=fish.coast_claim_footprints,
            footprints_time=fish.coast_footprints_time,
        )
        pid = window_process_id(io.window_handle()) if fish.pond_knock_sound else None
        return PondFishing(pond, io, should_stop, log, find_text=find_text, reader=reader, process_id=pid)
    from betterpp.bazaar_fishing import BazaarBridgeFishing, BazaarOptions

    options = BazaarOptions(
        max_catches=fish.patrol_max_catches,
        avoid_competition=fish.avoid_competition,
        bite_timeout_s=fish.bite_timeout_s,
        reel_timeout_s=fish.reel_timeout_s,
        auto_eat=fish.auto_eat,
        no_catch_stop_min=fish.no_catch_stop_min,
        max_minutes=fish.patrol_max_minutes,
    )
    return BazaarBridgeFishing(options, io, should_stop, log, find_text=find_text)


class Engine(threading.Thread):
    def __init__(self, config: AppConfig, log: Callable[[str], None]) -> None:
        super().__init__(daemon=True, name="engine")
        self.config = config
        self.log = log
        self.status = EngineStatus(
            admin=win32.is_admin(),
            dialogue_enabled=config.auto_dialogue.enabled,
            pick_enabled=config.auto_pick.enabled,
            catch_enabled=config.auto_catch.enabled,
            bug_enabled=config.auto_bug.enabled,
            eat_enabled=config.auto_eat.enabled,
            jump_enabled=config.auto_jump.enabled,
            broadcast_enabled=config.auto_broadcast.enabled,
        )
        self._stop = threading.Event()
        # 暂停：以管理员重启时，新旧两个进程别同时操作游戏
        self.paused = threading.Event()
        self._hwnd: int | None = None
        self._next_find = 0.0
        self._warned_ratio = False
        self._capture = win32.ScreenCapture()
        reader = RapidOcrReader() if ocr_available() else None
        self._reader = reader  # 半自动烹饪找「跳过」也用它
        # 两个功能各用各的 sink：发键前查的是各自的开关，关掉一个不会拦住另一个
        dialogue_sink = win32.SendInputSink(self._geometry, lambda: self._can_send(config.auto_dialogue.enabled))
        pick_sink = win32.SendInputSink(self._geometry, lambda: self._can_send(config.auto_pick.enabled))
        catch_sink = win32.SendInputSink(self._geometry, lambda: self._can_send(config.auto_catch.enabled))
        bug_sink = win32.SendInputSink(self._geometry, lambda: self._can_send(config.auto_bug.enabled))
        eat_sink = win32.SendInputSink(self._geometry, lambda: self._can_send(config.auto_eat.enabled))
        jump_sink = win32.SendInputSink(self._geometry, lambda: self._can_send(config.auto_jump.enabled))
        broadcast_sink = win32.SendInputSink(self._geometry, lambda: self._can_send(config.auto_broadcast.enabled))
        # 退出程序时要把这些 sink 按着的键都松开（见 shutdown）
        self._feature_sinks = [dialogue_sink, pick_sink, catch_sink, bug_sink, eat_sink, jump_sink, broadcast_sink]
        self.dialogue = AutoDialogue(config.auto_dialogue, dialogue_sink, reader=reader, log=log)
        self.pick = AutoPick(config.auto_pick, pick_sink, reader=reader, log=log)
        # 跳过气泡用的键跟「推进对话」的设置一样
        self.catch = AutoCatch(config.auto_catch, catch_sink, lambda: config.auto_dialogue.advance, log=log)
        self.bug = AutoBug(config.auto_bug, bug_sink, log=log)
        self.eat = AutoEat(config.auto_eat, eat_sink, log=log)
        self.jump = AutoJump(config.auto_jump, jump_sink, log=log)
        # 广播里万一有选项，按自动对话的规则选；用广播自己的 sink，自动对话关着也能选
        chooser = AutoDialogue(config.auto_dialogue, broadcast_sink, reader=reader, log=log)
        self.broadcast = AutoBroadcast(config.auto_broadcast, broadcast_sink, log=log, chooser=chooser)
        self.radiant = RadiantAlert(config.radiant, reader, self.alert_radiant)
        # 开关可能在热键线程里按下，状态清空交给截图线程自己做，避免和正在跑的 on_frame 抢。
        # 两个功能分开记：开关自动拾取不能顺带把自动对话的「防绕圈」记录清掉
        self._reset_dialogue = threading.Event()
        self._reset_pick = threading.Event()
        self._reset_catch = threading.Event()
        self._reset_bug = threading.Event()
        self._reset_eat = threading.Event()
        self._reset_jump = threading.Event()
        self._reset_broadcast = threading.Event()
        # 几个开关可能同时从界面线程和热键线程来
        self._toggle_lock = threading.Lock()
        # 快速启动：界面线程只发请求，启动游戏、点按钮都在截图线程里做
        # （本程序不是管理员时启动游戏会弹 UAC，那期间启动调用一直不返回，不能卡住界面）
        self._start_request = threading.Event()
        self._cancel_request = threading.Event()
        self._enter: AutoEnter | None = None
        self._enter_deadline = 0.0
        self._enter_hard_deadline = float("inf")  # 进度一直在变也最多等到这时候（_begin_start 里设）
        self._enter_saw_window = False
        self._enter_focused = False
        self._enter_sink = win32.SendInputSink(self._geometry, lambda: self._can_send(self._enter is not None))
        # 月卡奖励：从快速启动开始等，进到大世界以后再等 CARD_WATCH_SECONDS
        self._card: MonthlyCard | None = None
        self._card_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._card is not None and config.quick_start.monthly_card)
        )
        # 领取络米足迹：同样只在截图线程里跑，界面 / 热键只发请求
        self._claim_request = threading.Event()
        self._claim_cancel = threading.Event()
        self._claim: FootprintClaim | None = None
        self._claim_after_enter = False
        # 每日一条龙里没勾领络米足迹时，进游戏后要领的那次等每日一条龙跑完再领
        self._claim_after_daily = False
        self._claim_sink = win32.SendInputSink(self._geometry, lambda: self._can_send(self._claim is not None))
        # 半自动烹饪：也只在截图线程里跑。和领取络米足迹不同时跑（两个都要点界面）
        self._cook_request = threading.Event()
        self._cook_cancel = threading.Event()
        self._cook: AutoCook | None = None
        # 按了「停止烹饪」以后，这一帧剩下的点击也不发了
        self._cook_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._cook is not None and not self._cook_cancel.is_set())
        )
        # 自动钓鱼：也只在截图线程里跑，和烹饪、领足迹不同时跑。拉线那一段会在截图线程里连着截图、按住左键
        self._fish_request = threading.Event()
        self._fish_cancel = threading.Event()
        self._fish: AutoFish | None = None
        self._fish_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._fish is not None and not self._fish_cancel.is_set())
        )
        # 每日一条龙：在自己的线程里一步步跑（每一步都要等界面动画），跑的时候别的功能都停下
        self._daily_request = threading.Event()
        self._daily_cancel = threading.Event()
        self._daily: DailyOneDragon | None = None
        self._daily_thread: JobThread | None = None
        self._daily_after_enter = False  # 先快速启动，进了游戏再跑
        self._daily_next: tuple[str, list[str]] | None = None  # 刚请求的：(流程名, 要做的任务)
        self._daily_run: tuple[str, list[str]] | None = None  # 正在跑 / 等着进游戏跑的
        self._schedule_minute = ""  # 定时开始看过的那一分钟，同一分钟不重复开始
        self._daily_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._daily is not None and not self._daily_cancel.is_set())
        )
        # 海岸巡逻 / 星空街市绕桥 / 鱼塘巡逻钓鱼、自动砍树：和每日一条龙一样在自己的线程里跑，跑的时候别的功能都停下
        self._patrol_request = threading.Event()
        self._patrol_cancel = threading.Event()
        self._patrol_mode = ""  # 请求的是哪一种
        self._patrol: LoopJob | None = None
        self._patrol_thread: JobThread | None = None
        self._patrol_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._patrol is not None and not self._patrol_cancel.is_set())
        )
        # 快速购买星锚：和烹饪一样只在截图线程里跑，跑的时候别的功能都停下
        self._buy_request = threading.Event()
        self._buy_cancel = threading.Event()
        self._buy: BuyAnchor | None = None
        self._buy_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._buy is not None and not self._buy_cancel.is_set())
        )
        # 递茶：也是只在截图线程里跑，跑的时候别的功能都停下
        # 拜访星空码：界面线程放进要去的码，截图线程里做
        self._visit_code: str | None = None
        self._visit_cancel = threading.Event()
        self._visit: VisitPlanet | None = None
        self._visit_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._visit is not None and not self._visit_cancel.is_set())
        )
        self._tea_request = threading.Event()
        self._tea_cancel = threading.Event()
        self._tea: ShareTea | None = None
        self._tea_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._tea is not None and not self._tea_cancel.is_set())
        )
        # 自动演奏：在单独的线程里按时间点按键（节奏要稳），跑的时候别的功能都停下
        self._music_request = threading.Event()
        self._music_cancel = threading.Event()
        self._music: MusicPlayer | None = None
        self._music_start_at: float | None = None  # 乐队约好的开始时间（time.time()），None = 准备好就开始
        self._music_thread: JobThread | None = None
        self._music_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._music is not None and not self._music_cancel.is_set())
        )
        # 一键领取（测试中）：也是只在截图线程里跑，跑的时候别的功能都停下
        self._collect_request = threading.Event()
        self._collect_cancel = threading.Event()
        self._collect: CollectAll | None = None
        # 一键领取完了接着领的络米足迹：这时候界面上还算「正在一键领取」，按一键领取的按钮 / 热键也能停下它
        self._claim_from_collect = False
        self._collect_sink = win32.SendInputSink(
            self._geometry, lambda: self._can_send(self._collect is not None and not self._collect_cancel.is_set())
        )

    # ------------------------------------------------------------ 开关

    def toggle_dialogue(self) -> None:
        with self._toggle_lock:
            self._set(dialogue=not self.config.auto_dialogue.enabled)

    def toggle_pick(self) -> None:
        with self._toggle_lock:
            self._set(pick=not self.config.auto_pick.enabled)

    def toggle_catch(self) -> None:
        with self._toggle_lock:
            self._set(catch=not self.config.auto_catch.enabled)

    def toggle_bug(self) -> None:
        with self._toggle_lock:
            self._set(bug=not self.config.auto_bug.enabled)

    def toggle_eat(self) -> None:
        with self._toggle_lock:
            self._set(eat=not self.config.auto_eat.enabled)

    def toggle_jump(self) -> None:
        with self._toggle_lock:
            self._set(jump=not self.config.auto_jump.enabled)

    def toggle_broadcast(self) -> None:
        with self._toggle_lock:
            self._set(broadcast=not self.config.auto_broadcast.enabled)

    def toggle_all(self) -> None:
        """自动对话、自动拾取、跳过新捕获、自动吃饭、跳过每日广播：有任何一个开着就全关，都关着就全开。
        只剩跳过每日广播开着时算「都关着」：它每次启动都会自己打开，不然第一下按的总是全关。
        半自动捕虫、自动跳跃不算在里面：一打开就会按住 Tab 换捕虫网 / 跑到台阶边上就会跳。"""
        with self._toggle_lock:
            cfg = self.config
            on = not (
                cfg.auto_dialogue.enabled or cfg.auto_pick.enabled or cfg.auto_catch.enabled or cfg.auto_eat.enabled
            )
            self._set(dialogue=on, pick=on, catch=on, eat=on, broadcast=on)

    def set_enabled(
        self,
        dialogue: bool | None = None,
        pick: bool | None = None,
        catch: bool | None = None,
        bug: bool | None = None,
        eat: bool | None = None,
        broadcast: bool | None = None,
        jump: bool | None = None,
    ) -> None:
        """直接设成开 / 关（界面上的开关用）。"""
        with self._toggle_lock:
            self._set(dialogue=dialogue, pick=pick, catch=catch, bug=bug, eat=eat, broadcast=broadcast, jump=jump)

    def _set(
        self,
        dialogue: bool | None = None,
        pick: bool | None = None,
        catch: bool | None = None,
        bug: bool | None = None,
        eat: bool | None = None,
        broadcast: bool | None = None,
        jump: bool | None = None,
    ) -> None:
        if dialogue is not None and dialogue != self.config.auto_dialogue.enabled:
            self.config.auto_dialogue.enabled = dialogue
            self.status.dialogue_enabled = dialogue
            self._reset_dialogue.set()
            self.log(f"自动对话：{'开' if dialogue else '关'}")
        if pick is not None and pick != self.config.auto_pick.enabled:
            self.config.auto_pick.enabled = pick
            self.status.pick_enabled = pick
            self._reset_pick.set()
            self.log(f"自动拾取：{'开' if pick else '关'}")
        if catch is not None and catch != self.config.auto_catch.enabled:
            self.config.auto_catch.enabled = catch
            self.status.catch_enabled = catch
            self._reset_catch.set()
            self.log(f"跳过新捕获：{'开' if catch else '关'}")
        if bug is not None and bug != self.config.auto_bug.enabled:
            self.config.auto_bug.enabled = bug
            self.status.bug_enabled = bug
            self._reset_bug.set()
            self.log(f"半自动捕虫：{'开' if bug else '关'}")
        if eat is not None and eat != self.config.auto_eat.enabled:
            self.config.auto_eat.enabled = eat
            self.status.eat_enabled = eat
            self._reset_eat.set()
            self.log(f"自动吃饭：{'开' if eat else '关'}")
        if jump is not None and jump != self.config.auto_jump.enabled:
            self.config.auto_jump.enabled = jump
            self.status.jump_enabled = jump
            self._reset_jump.set()
            self.log(f"自动跳跃：{'开' if jump else '关'}")
        if broadcast is not None and broadcast != self.config.auto_broadcast.enabled:
            self.config.auto_broadcast.enabled = broadcast
            self.status.broadcast_enabled = broadcast
            self._reset_broadcast.set()
            self.log(f"跳过每日广播：{'开' if broadcast else '关'}")

    def stop(self) -> None:
        self._stop.set()

    def shutdown(self, timeout: float = 1.0) -> None:
        """退出程序时调：让后台线程停下、等一会儿，再把所有按着的键和左键松开。

        巡逻钓鱼、每日一条龙、截图线程都是守护线程，程序退出时会被直接杀掉，它们自己的 finally 不一定来得及跑：
        W、左键可能一直按着留在系统里。停下以后 _can_send 不再放行，所以这里松开以后不会再被按下去。
        """
        self._stop.set()
        self._patrol_cancel.set()
        self._daily_cancel.set()
        self._music_cancel.set()
        me = threading.current_thread()
        for t in (self._patrol_thread, self._daily_thread, self._music_thread):
            if t is not None and t.is_alive() and t is not me:
                t.join(timeout)
        if self.is_alive() and self is not me:
            self.join(timeout)  # 截图线程（定点钓鱼拉线时在这里按着左键）
        sinks = [
            *self._feature_sinks,
            self._enter_sink,
            self._card_sink,
            self._claim_sink,
            self._cook_sink,
            self._fish_sink,
            self._daily_sink,
            self._patrol_sink,
            self._buy_sink,
            self._tea_sink,
            self._visit_sink,
            self._music_sink,
            self._collect_sink,
        ]
        for sink in sinks:
            sink.release_all()

    def alert_radiant(self, text: str) -> None:
        """提醒抓到焕彩了。"""
        self.log(f"焕彩！{text}")
        self._show_banner("✦ 焕彩！✦", text)

    def _show_banner(self, title: str, text: str) -> None:
        """弹彩虹横幅（由界面画）、放提示音。"""
        self.status.banner = (self.status.banner[0] + 1, title, text)
        if self.config.radiant.sound:
            play_chime()

    def _patrol_capture(self) -> np.ndarray | None:
        """巡逻钓鱼自己截图；顺便看一眼有没有钓到焕彩（它不走 _tick 里的那些功能）。"""
        frame = self._daily_capture()
        if frame is not None:
            self.radiant.on_frame(frame)
        return frame

    def focus_game(self) -> bool:
        """把游戏窗口放到前台（收起 BetterPP 窗口时用）。没找到游戏返回 False。"""
        hwnd = self._hwnd
        return hwnd is not None and win32.bring_to_front(hwnd)

    # ------------------------------------------------------------ 快速启动

    def quick_start(self) -> None:
        """启动游戏（已经在运行就不再启动），然后自动点「开始游戏」「进入游戏」。可以从任何线程调用。"""
        self._cancel_request.clear()
        self._start_request.set()

    def cancel_start(self) -> None:
        """不再自动点开始界面的按钮（游戏不会被关掉）。"""
        self._start_request.clear()
        self._cancel_request.set()

    def _begin_start(self) -> None:
        if self._enter is not None:
            self.log("已经在自动进入游戏了")
            return
        if self._daily is not None:
            self.log("正在跑每日一条龙，跑完再启动游戏")
            return
        if self._patrol is not None:
            self.log(f"正在{self._patrol_label()}，停下再启动游戏")
            return
        if self._cook is not None:
            # 烹饪时不送帧给别的功能，自动进入游戏会一直等不到画面
            self.log("正在半自动烹饪，先停下烹饪再启动游戏")
            return
        if self._fish is not None:
            self.log("正在自动钓鱼，先停下钓鱼再启动游戏")
            return
        if self._buy is not None:
            self.log("正在快速购买星锚，买完再启动游戏")
            return
        if self._tea is not None:
            self.log("正在递茶，递完再启动游戏")
            return
        if self._visit is not None:
            self.log("正在拜访星球，到了再启动游戏")
            return
        if self._music is not None:
            self.log("正在自动演奏，停下再启动游戏")
            return
        if self._collect is not None:
            self.log("正在一键领取，领完再启动游戏")
            return
        qs = self.config.quick_start
        launched = False  # 是不是这次自己启动的游戏
        if self._hwnd or win32.process_running(GAME_EXE):
            self.log("游戏已经在运行")
        else:
            exe = find_game_exe(qs.game_path)
            if exe is None:
                self.log("没找到游戏：请在「快速启动」里选 PetitPlanet.exe")
                return
            # 不是管理员时这里会弹 UAC，一直等到点了「是 / 否」才返回。这期间界面上显示「正在启动」
            self.status.starting = True
            ok = win32.start_program(str(exe), str(exe.parent))
            # 等 UAC 那会儿又点了「启动游戏」的话，那次不算（不然点了「否」马上又弹一个 UAC）
            self._start_request.clear()
            if not ok:
                self.status.starting = False
                self.log(f"启动游戏失败（UAC 点了「否」，或者文件打不开）：{exe}")
                return
            self.log(f"已启动游戏：{exe}")
            launched = True
            self._next_find = 0.0  # 马上开始找窗口
        if not qs.auto_enter:
            self.status.starting = False
            return
        # 游戏本来就在运行：玩家可能正开着游戏里的确认框（退出游戏、删邮件、花钱），认字点「确认」「确定」的兜底不能用，
        # 等看到了开始界面的按钮再用（见 AutoEnter）
        watch_card = qs.monthly_card and self._reader is not None
        self._card = MonthlyCard(self._card_sink, self._reader, log=self.log) if watch_card else None
        self._enter = AutoEnter(
            self._enter_sink,
            log=self.log,
            reader=self._reader,
            ocr_dialogs=launched,
            after_broadcast_wait=CARD_AFTER_BROADCAST if watch_card else 0.0,
        )
        self._enter_deadline = time.monotonic() + qs.timeout_s
        # 认字有时一帧认错一个数字，会被当成进度在变：最多也只等设置时间的 6 倍
        self._enter_hard_deadline = time.monotonic() + 6 * qs.timeout_s
        self._enter_saw_window = False
        self._enter_focused = False
        self.status.starting = True
        self.log("自动进入游戏：看到「开始游戏」「进入游戏」就点")

    def _end_start(self, message: str) -> None:
        self._enter = None
        self._card = None  # 进成了的话由调用方接着等
        self._claim_after_enter = False  # 没进成游戏，等着进游戏后领的那次也不领了
        self._daily_after_enter = False  # 每日一条龙也一样（进成了的话由调用方接着开始）
        self._claim_after_daily = False  # 等每日一条龙跑完再领的也一样（进成了的话由调用方重新算）
        self.status.daily = self._daily is not None
        self.status.starting = False
        self.status.claiming = self._claim is not None
        self.log(message)

    def _check_start(self) -> None:
        """处理开始 / 取消请求，检查超时、窗口有没有被关掉。"""
        if self._cancel_request.is_set():
            self._cancel_request.clear()
            if self._enter is not None:
                self._end_start("已停止自动进入游戏")
        if self._start_request.is_set():
            self._start_request.clear()
            self._begin_start()
        if self._enter is None:
            return
        # 点了按钮、或者下载 / 加载进度在变：超时从那时重新算（更新资源可能要下很久），最多等到 _enter_hard_deadline
        deadline = max(self._enter_deadline, self._enter.progress_at + self.config.quick_start.timeout_s)
        hard = deadline >= self._enter_hard_deadline
        deadline = min(deadline, self._enter_hard_deadline)
        if time.monotonic() > deadline:
            minutes = round(self.config.quick_start.timeout_s / 60)
            if hard:
                self._end_start(
                    f"自动进入游戏已经等了 {minutes * 6} 分钟（下载 / 加载还没完），停止自动点击；下载完了再点一次「启动游戏」"
                )
            else:
                self._end_start(f"等了 {minutes} 分钟画面都没动静，还没进游戏，停止自动点击")
        elif self._hwnd is not None:
            self._enter_saw_window = True
            if not self._enter_focused:
                # 游戏窗口刚出来时放到前台一次（点按钮要游戏在前台）。只放一次，玩家切走了就不再抢
                self._enter_focused = True
                win32.bring_to_front(self._hwnd)
        elif self._enter_saw_window:
            self._end_start("游戏窗口关了，停止自动进入游戏（更新完要重启的话，再点一次「启动游戏」）")

    def _watch_card(self, frame: np.ndarray) -> str | None:
        """等月卡奖励弹出来，看到就点。点了返回 "monthly-card"。"""
        card = self._card
        if card is None or (self._enter is not None and not self._enter.title_passed):
            return None
        if not self.config.quick_start.monthly_card or (self._claim is not None and self._claim.step != "open"):
            self._card = None  # 半路关了开关，或者已经在领络米足迹了（那里的弹窗它自己关）
            return None
        action = card.on_frame(frame)
        if card.done:
            self._card = None
            if self._enter is not None:
                self._enter.after_broadcast_wait = 0.0
        return action

    # ------------------------------------------------------------ 领取络米足迹

    def claim_footprint(self) -> None:
        """领一遍络米足迹（常驻 + 每日）。可以从任何线程调用。"""
        self._claim_cancel.clear()
        self._claim_request.set()

    def cancel_claim(self) -> None:
        self._claim_request.clear()
        self._claim_cancel.set()

    def toggle_claim(self) -> None:
        """热键用：没在领就开始领，正在领就停下。"""
        if self.status.claiming or self._claim_request.is_set():
            self.cancel_claim()
        else:
            self.claim_footprint()

    def _begin_claim(self) -> None:
        if self._claim is not None:
            return
        if self._daily is not None:
            self.log("正在跑每日一条龙，跑完再领络米足迹")
            return
        if self._daily_after_enter:
            # 每日一条龙在等进游戏：进了游戏它先跑，这里不能也排在进游戏那一刻，
            # 不然两个一起开始，领络米足迹先占上，每日一条龙就被挤掉了
            if "footprint" in self._planned_daily()[1]:
                self.log("等着进游戏跑每日一条龙（里面有领络米足迹），这次不单独领")
            else:
                self._claim_after_daily = True
                self.log("等着进游戏跑每日一条龙，跑完再领络米足迹")
            return
        if self._patrol is not None:
            self.log(f"正在{self._patrol_label()}，停下再领络米足迹")
            return
        if self._cook is not None:
            self.log("正在半自动烹饪，先停下烹饪再领络米足迹")
            return
        if self._fish is not None:
            self.log("正在自动钓鱼，先停下钓鱼再领络米足迹")
            return
        if self._buy is not None:
            self.log("正在快速购买星锚，买完再领络米足迹")
            return
        if self._tea is not None:
            self.log("正在递茶，递完再领络米足迹")
            return
        if self._visit is not None:
            self.log("正在拜访星球，到了再领络米足迹")
            return
        if self._music is not None:
            self.log("正在自动演奏，停下再领络米足迹")
            return
        if self._collect is not None:
            self.log("正在一键领取，领完再领络米足迹")
            return
        if self._enter is not None:
            # 还在开始界面（或者游戏窗口还没出来）：进游戏以后再领。界面上显示「停止领取」，可以取消
            self._claim_after_enter = True
            self.status.claiming = True
            self.log("进到游戏里以后再领络米足迹")
            return
        if self._hwnd is None:
            self.log("没找到游戏窗口，领不了络米足迹")
            return
        fp = self.config.footprint
        self._claim = FootprintClaim(
            self._claim_sink,
            log=self.log,
            open_wait=fp.open_wait_s,
            card_wait=fp.card_wait_s,
            daily_wait=fp.daily_wait_s,
        )
        self.status.claiming = True
        self.log("开始领取络米足迹")
        if not win32.is_foreground(self._hwnd):
            # 多半是在本程序窗口上点的按钮：把游戏放到前台
            win32.bring_to_front(self._hwnd)

    def _end_claim(self, message: str | None = None) -> None:
        self._claim = None
        self.status.claiming = self._claim_after_enter
        if self._claim_from_collect:
            self._claim_from_collect = False
            self.status.collecting = self._collect is not None
        if message:
            self.log(message)

    def _check_claim(self) -> None:
        if self._claim_cancel.is_set():
            self._claim_cancel.clear()
            # 同一时间引擎自己发的「进游戏后领」请求也作废（取消要赢）
            self._claim_request.clear()
            pending = self._claim_after_enter
            self._claim_after_enter = False
            if self._claim is not None or pending:
                self._end_claim("已停止领取络米足迹")
        if self._claim_request.is_set():
            self._claim_request.clear()
            self._begin_claim()
        if self._claim is not None and self._hwnd is None:
            self._end_claim("游戏窗口关了，停止领取络米足迹")

    # ------------------------------------------------------------ 半自动烹饪

    def cook(self) -> None:
        """在烹饪台的菜谱界面上反复做设置里选的菜，做到做不了为止。可以从任何线程调用。"""
        self._cook_cancel.clear()
        self._cook_request.set()

    def cancel_cook(self) -> None:
        self._cook_request.clear()
        self._cook_cancel.set()

    def toggle_cook(self) -> None:
        """热键用：没在做就开始，正在做就停下。"""
        if self.status.cooking or self._cook_request.is_set():
            self.cancel_cook()
        else:
            self.cook()

    def _begin_cook(self) -> None:
        if self._cook is not None:
            return
        if self._daily is not None:
            self.log("正在跑每日一条龙，跑完再烹饪")
            return
        if self._patrol is not None:
            self.log(f"正在{self._patrol_label()}，停下再烹饪")
            return
        if self._claim is not None or self._claim_after_enter:
            self.log("正在领取络米足迹，领完再烹饪")
            return
        if self._buy is not None:
            self.log("正在快速购买星锚，买完再烹饪")
            return
        if self._tea is not None:
            self.log("正在递茶，递完再烹饪")
            return
        if self._visit is not None:
            self.log("正在拜访星球，到了再烹饪")
            return
        if self._music is not None:
            self.log("正在自动演奏，停下再烹饪")
            return
        if self._collect is not None:
            self.log("正在一键领取，领完再烹饪")
            return
        if self._enter is not None:
            self.log("还在自动进入游戏，进了游戏、打开烹饪台以后再烹饪")
            return
        if self._fish is not None:
            self.log("正在自动钓鱼，先停下钓鱼再烹饪")
            return
        if self._hwnd is None:
            self.log("没找到游戏窗口，没法烹饪")
            return
        cfg = self.config.cook
        find_text = self._reader.find if self._reader is not None else None
        self._cook = AutoCook(self._cook_sink, max_times=cfg.max_times, find_text=find_text, log=self.log)
        self.status.cooking = True
        times = f"最多 {cfg.max_times} 份" if cfg.max_times > 0 else "做到做不了为止"
        self.log(f"开始半自动烹饪（做玩家选好的菜），{times}")
        if not win32.is_foreground(self._hwnd):
            # 多半是在本程序窗口上点的按钮：把游戏放到前台
            win32.bring_to_front(self._hwnd)

    def _end_cook(self, message: str | None = None) -> None:
        self._cook = None
        self.status.cooking = False
        if message:
            self.log(message)

    def _check_cook(self) -> None:
        if self._cook_cancel.is_set():
            self._cook_cancel.clear()
            self._cook_request.clear()
            if self._cook is not None:
                self._end_cook(f"已停止半自动烹饪，一共做了 {self._cook.cooked} 份")
        if self._cook_request.is_set():
            self._cook_request.clear()
            self._begin_cook()
        if self._cook is not None and self._hwnd is None:
            self._end_cook("游戏窗口关了，停止半自动烹饪")

    # ------------------------------------------------------------ 自动钓鱼

    def fish(self) -> None:
        """站在水边拿着鱼竿：自动抛竿、等咬钩、拉线，一竿接一竿。可以从任何线程调用。"""
        self._fish_cancel.clear()
        self._fish_request.set()

    def cancel_fish(self) -> None:
        self._fish_request.clear()
        self._fish_cancel.set()

    def toggle_fish(self) -> None:
        """热键用：没在钓就开始，正在钓就停下。"""
        if self.status.fishing or self._fish_request.is_set():
            self.cancel_fish()
        else:
            self.fish()

    def _fish_capture(self) -> np.ndarray | None:
        """拉线时自己截图：游戏不在前台 / 最小化 / 窗口没了返回 None。"""
        hwnd = self._hwnd
        win = self._geometry()
        if hwnd is None or win is None or not win32.is_foreground(hwnd) or win32.is_minimized(hwnd):
            return None
        return self._capture.grab(win)

    def _begin_fish(self) -> None:
        if self._fish is not None:
            return
        if self._daily is not None:
            self.log("正在跑每日一条龙，跑完再钓鱼")
            return
        if self._patrol is not None:
            self.log(f"正在{self._patrol_label()}，停下再钓鱼")
            return
        if self._cook is not None:
            self.log("正在半自动烹饪，烹饪完再钓鱼")
            return
        if self._claim is not None or self._claim_after_enter:
            self.log("正在领取络米足迹，领完再钓鱼")
            return
        if self._buy is not None:
            self.log("正在快速购买星锚，买完再钓鱼")
            return
        if self._tea is not None:
            self.log("正在递茶，递完再钓鱼")
            return
        if self._visit is not None:
            self.log("正在拜访星球，到了再钓鱼")
            return
        if self._music is not None:
            self.log("正在自动演奏，停下再钓鱼")
            return
        if self._collect is not None:
            self.log("正在一键领取，领完再钓鱼")
            return
        if self._enter is not None:
            self.log("还在自动进入游戏，进了游戏、走到水边以后再钓鱼")
            return
        if self._hwnd is None:
            self.log("没找到游戏窗口，没法钓鱼")
            return
        cfg = self.config.fish
        find_text = self._reader.find if self._reader is not None else None
        self._fish_cancel.clear()
        self._fish = AutoFish(
            cfg,
            self._fish_sink,
            capture=self._fish_capture,
            should_stop=lambda: self._fish_cancel.is_set() or self._stop.is_set() or self.paused.is_set(),
            find_text=find_text,
            log=self.log,
        )
        self.status.fishing = True
        if self._fish.done:  # 缺图片之类，一开始就结束了
            self._end_fish()
            return
        times = f"最多 {cfg.max_casts} 竿" if cfg.max_casts > 0 else "一直钓"
        self.log(f"开始自动钓鱼（{times}）：站在水边、拿着鱼竿、面朝水面")
        if not win32.is_foreground(self._hwnd):
            # 多半是在本程序窗口上点的按钮：把游戏放到前台
            win32.bring_to_front(self._hwnd)

    def _end_fish(self, message: str | None = None) -> None:
        self._fish_sink.left_up()  # 保险：左键一定是松开的
        self._fish = None
        self.status.fishing = False
        if message:
            self.log(message)

    def _check_fish(self) -> None:
        if self._fish_cancel.is_set():
            self._fish_cancel.clear()
            self._fish_request.clear()
            if self._fish is not None:
                self._end_fish(f"已停止自动钓鱼，{self._fish.summary()}")
        if self._fish_request.is_set():
            self._fish_request.clear()
            self._begin_fish()
        if self._fish is not None and self._hwnd is None:
            self._end_fish(f"游戏窗口关了，停止自动钓鱼，{self._fish.summary()}")

    # ------------------------------------------------------------ 海岸巡逻 / 星空街市绕桥钓鱼

    def patrol(self, mode: str) -> None:
        """开始海岸巡逻（coastal）、星空街市绕桥（bazaar）、鱼塘巡逻（pond）钓鱼，自动砍树（tree）或捡掉落物（tree_pickup）。可以从任何线程调用。"""
        self._patrol_mode = mode
        self._patrol_cancel.clear()
        self._patrol_request.set()

    def cancel_patrol(self) -> None:
        self._patrol_request.clear()
        self._patrol_cancel.set()

    def toggle_patrol(self, mode: str) -> None:
        """热键用：没在跑就开始这一种，正在跑（哪一种都算）就停下。"""
        if self.status.patrol or self._patrol_request.is_set():
            self.cancel_patrol()
        else:
            self.patrol(mode)

    def _patrol_label(self) -> str:
        return PATROL_LABELS.get(self.status.patrol, "巡逻钓鱼")

    def _begin_patrol(self, mode: str) -> None:
        if self._patrol is not None:
            return
        label = PATROL_LABELS.get(mode)
        if label is None:
            self.log(f"不认识的任务：{mode}")
            return
        for job, name in (
            (self._cook, "半自动烹饪"),
            (self._fish, "定点钓鱼"),
            (self._buy, "快速购买星锚"),
            (self._tea, "递茶"),
            (self._visit, "拜访星球"),
            (self._music, "自动演奏"),
            (self._collect, "一键领取"),
            (self._daily, "每日一条龙"),
            (self._enter, "自动进入游戏"),
        ):
            if job is not None:
                self.log(f"正在{name}，先停下再{label}")
                return
        if self._claim is not None or self._claim_after_enter or self._daily_after_enter:
            self.log(f"正在领取络米足迹 / 等着跑每日一条龙，做完再{label}")
            return
        if self._hwnd is None:
            self.log(f"没找到游戏窗口，没法{label}")
            return
        try:
            job = _make_patrol(
                mode,
                self.config,
                _PatrolIO(self._patrol_sink, self._grab_for(mode)),
                self._patrol_should_stop,
                self.log,
                self._reader,
            )
        except ImportError as e:
            self.log(f"{label}要 onnxruntime（装了文字识别的版本才有），这个版本用不了：{e}")
            return
        self._patrol_cancel.clear()
        self._patrol = job
        self._patrol_thread = JobThread(job.run, mode)
        self.status.patrol = mode
        self.log(f"开始{label}")
        if not win32.is_foreground(self._hwnd):
            win32.bring_to_front(self._hwnd)
        self._patrol_thread.start()

    def _grab_for(self, mode: str) -> Callable[[], np.ndarray | None]:
        """砍树要一帧接一帧地看脚下的路，不顺便找焕彩（钓不到鱼，只会拖慢）；做菜、摆花也用不着。"""
        return self._daily_capture if mode in TREE_LABELS or mode in PETIT_LABELS else self._patrol_capture

    def _patrol_should_stop(self) -> bool:
        return self._patrol_cancel.is_set() or self._stop.is_set() or self.paused.is_set()

    def _end_patrol(self) -> None:
        job, thread, mode = self._patrol, self._patrol_thread, self.status.patrol
        self._patrol = None
        self._patrol_thread = None
        self._patrol_cancel.clear()
        self._patrol_sink.release_all()  # 保险：走路的键、左键一定都松开
        self.status.patrol = ""
        if job is None:
            return
        label = PATROL_LABELS.get(mode, "巡逻钓鱼")
        if thread is not None and thread.error is not None:
            self.log(f"{label}出错，停下了：{thread.error!r}；{job.summary()}")
        elif job.stop_reason:
            self.log(f"{label}停下了：{job.stop_reason}；{job.summary()}")
        else:
            self.log(f"已停止{label}：{job.summary()}")

    def _check_patrol(self) -> None:
        if self._patrol_cancel.is_set() and self._patrol is None:
            self._patrol_cancel.clear()
            self._patrol_request.clear()
        if self._patrol_request.is_set():
            self._patrol_request.clear()
            self._begin_patrol(self._patrol_mode)
        if self._patrol is not None:
            if self._hwnd is None and not self._patrol_cancel.is_set():
                self._patrol_cancel.set()  # 窗口没了：让线程停下
            if self._patrol_thread is None or not self._patrol_thread.is_alive():
                self._end_patrol()

    # ------------------------------------------------------------ 每日一条龙

    def daily(self, name: str | None = None, keys: list[str] | None = None) -> None:
        """跑一遍每日一条龙（没找到游戏就先快速启动）：不给参数就跑选着的那套流程里勾上的。可以从任何线程调用。"""
        flow = self.config.flows.flow
        self._daily_next = (name or flow.name, flow.keys() if keys is None else list(keys))
        self._daily_cancel.clear()
        self._daily_request.set()

    def cancel_daily(self) -> None:
        self._daily_request.clear()
        self._daily_cancel.set()

    def toggle_daily(self) -> None:
        """热键用：没在跑就开始，正在跑（或在等进游戏）就停下。"""
        if self.status.daily or self._daily_request.is_set():
            self.cancel_daily()
        else:
            self.daily()

    def _daily_capture(self) -> np.ndarray | None:
        """每日一条龙自己截图：游戏不在前台 / 最小化 / 窗口没了返回 None（它会等着）。"""
        hwnd = self._hwnd
        win = self._geometry()
        if hwnd is None or win is None or not win32.is_foreground(hwnd) or win32.is_minimized(hwnd):
            return None
        return self._capture.grab(win)

    def _daily_redeemed(self, code: str) -> None:
        """兑换码用掉了 / 失效了：记到设置里，下次不再试。"""
        codes = self.config.daily.redeemed_codes
        if code not in codes:
            codes.append(code)
            try:
                self.config.save()
            except OSError as e:
                self.log(f"记兑换码时保存设置失败：{e}")

    def _close_game(self) -> bool:
        hwnd = self._hwnd
        return hwnd is not None and win32.close_window(hwnd)

    def _planned_daily(self) -> tuple[str, list[str]]:
        """要跑的是哪套流程、哪几项。"""
        flow = self.config.flows.flow
        return self._daily_next or self._daily_run or (flow.name, flow.keys())

    def _check_schedule(self) -> None:
        """定时：到了某套流程设的时间就开始。刚打开程序的那一分钟不算，错过了（程序没开、电脑睡眠）也不补。"""
        minute = time.strftime("%H:%M")
        if minute == self._schedule_minute:
            return
        first_look = not self._schedule_minute
        self._schedule_minute = minute
        if first_look:
            return
        due = [f for f in self.config.flows.items if f.timed and f.time == minute]
        if not due:
            return
        if self.paused.is_set() or self.status.daily:
            self.log(f"到了「{due[0].name}」定的时间，可是每日一条龙已经在跑了，这次不开始")
            return
        self.log(f"到时间了，开始「{due[0].name}」")
        self.daily(due[0].name, due[0].keys())
        for other in due[1:]:
            self.log(f"「{other.name}」定的是同一个时间，这次不跑（错开一点）")

    def _daily_jobs(self) -> dict[str, Callable[[], FrameJob | LoopJob]]:
        """流程里的钓鱼、烹饪这些：和单独用时同样的设置，只是输入和停下都归每日一条龙管。"""
        cfg, sink, reader = self.config, self._daily_sink, self._reader
        find_text = reader.find if reader is not None else None

        def patrol(mode: str) -> Callable[[], LoopJob]:
            io = _PatrolIO(sink, self._grab_for(mode))
            return lambda: _make_patrol(mode, cfg, io, self._daily_should_stop, self.log, reader)

        return {
            "coastal": patrol("coastal"),
            "bazaar_fish": patrol("bazaar"),
            "pond": patrol("pond"),
            "tree": patrol("tree"),
            "tree_pickup": patrol("tree_pickup"),
            "recipe_plan": patrol("recipe_plan"),
            "value_cook": patrol("value_cook"),
            "gift": patrol("gift"),
            "water": patrol("water"),
            "fish": lambda: AutoFish(
                cfg.fish,
                sink,
                capture=self._daily_capture,
                should_stop=self._daily_should_stop,
                find_text=find_text,
                log=self.log,
            ),
            "cook": lambda: AutoCook(sink, max_times=cfg.cook.max_times, find_text=find_text, log=self.log),
            "buy_anchor": lambda: BuyAnchor(sink, count=cfg.shop.anchor_count, reader=reader, log=self.log),
            "tea": lambda: ShareTea(sink, count=cfg.tea.count, reader=reader, log=self.log),
        }

    def _daily_should_stop(self) -> bool:
        return self._daily_cancel.is_set() or self._stop.is_set() or self.paused.is_set()

    def _begin_daily(self) -> None:
        if self._daily is not None:
            self._daily_next = None
            return
        flow_name, keys = self._daily_run = self._planned_daily()
        self._daily_next = None
        if not keys:
            self.log(f"「{flow_name}」里一项都没勾，先勾几项再开始")
            return
        for job, name in (
            (self._cook, "半自动烹饪"),
            (self._fish, "自动钓鱼"),
            (self._buy, "快速购买星锚"),
            (self._tea, "递茶"),
            (self._visit, "拜访星球"),
            (self._music, "自动演奏"),
            (self._collect, "一键领取"),
            (self._patrol, self._patrol_label()),
        ):
            if job is not None:
                self.log(f"正在{name}，先停下再跑每日一条龙")
                return
        if self._claim is not None or self._claim_after_enter:
            self.log("正在领取络米足迹，领完再跑每日一条龙")
            return
        if self._enter is not None:
            self._daily_after_enter = True
            self.status.daily = True
            self.log("进到游戏里以后再跑每日一条龙")
            return
        if self._hwnd is None:
            if not self.config.daily.start_game:
                self.log("没找到游戏窗口，没法跑每日一条龙（可以在设置里打开「先启动游戏」）")
                return
            self.log("没找到游戏窗口：先启动游戏，进到游戏里再跑每日一条龙")
            self._begin_start()
            if self._enter is None:
                self.log("没能自动进入游戏（快速启动里没开「自动进入游戏」或者启动失败），进了游戏再点一次")
                return
            self._daily_after_enter = True
            self.status.daily = True
            return
        if self._reader is None:
            self.log("没有文字识别（OCR），飞件箱、活动中心、万象收藏、兑换码多半认不出来")
        self._daily_cancel.clear()
        self._daily = DailyOneDragon(
            self.config.daily,
            self.config.footprint,
            GameIO(self._daily_sink, self._patrol_capture),
            self._reader,
            self._daily_sink,
            should_stop=self._daily_should_stop,
            log=self.log,
            on_redeemed=self._daily_redeemed,
            close_game=self._close_game,
            keys=keys,
            jobs=self._daily_jobs(),
            frame_s=self.config.capture_interval_ms / 1000,
        )
        self._daily_thread = JobThread(self._daily.run, "daily")
        self.status.daily = True
        self.status.daily_results = self._daily.results
        self.log(f"开始每日一条龙「{flow_name}」：{'、'.join(TASKS[k].label for k in keys)}")
        if not win32.is_foreground(self._hwnd):
            # 多半是在本程序窗口上点的按钮：把游戏放到前台
            win32.bring_to_front(self._hwnd)
        self._daily_thread.start()

    def _end_daily(self) -> None:
        job, thread = self._daily, self._daily_thread
        self._daily = None
        self._daily_thread = None
        self._daily_cancel.clear()
        self._daily_sink.release_all()  # 保险：走路的键、左键一定都松开
        self.status.daily_task = ""
        self.status.daily = self._daily_after_enter
        if job is None:
            return
        if thread is not None and thread.error is not None:
            self.log(f"每日一条龙出错，停下了：{thread.error!r}；{job.summary()}")
        elif job.stopped:
            self.log(f"已停止每日一条龙：{job.summary()}")
        else:
            self.log(f"每日一条龙做完了：{job.summary()}")
        if self._claim_after_daily:
            self._claim_after_daily = False
            if not job.stopped and not self._claim_cancel.is_set():
                self._claim_request.set()  # 进游戏后要领的那次（每日一条龙里没勾领络米足迹）

    def _check_daily(self) -> None:
        if self._daily_cancel.is_set() and self._daily is None:
            self._daily_cancel.clear()
            self._daily_request.clear()
            if self._daily_after_enter:
                self._daily_after_enter = False
                self._claim_after_daily = False
                self.status.daily = False
                self.log("不跑每日一条龙了")
        if self._daily_request.is_set():
            self._daily_request.clear()
            self._begin_daily()
        if self._daily is not None:
            self.status.daily_task = self._daily.current
            if self._hwnd is None and not self._daily_cancel.is_set():
                self._daily_cancel.set()  # 窗口没了：让线程停下（最后一步关游戏的话线程已经跑完了）
            if self._daily_thread is None or not self._daily_thread.is_alive():
                self._end_daily()

    # ------------------------------------------------------------ 快速购买星锚

    def buy_anchor(self) -> None:
        """在售货柜旁边（或者已经打开的商城里）买设置里个数的星锚。可以从任何线程调用。"""
        self._buy_cancel.clear()
        self._buy_request.set()

    def cancel_buy(self) -> None:
        self._buy_request.clear()
        self._buy_cancel.set()

    def toggle_buy(self) -> None:
        """热键用：没在买就开始，正在买就停下。"""
        if self.status.buying or self._buy_request.is_set():
            self.cancel_buy()
        else:
            self.buy_anchor()

    def _begin_buy(self) -> None:
        if self._buy is not None:
            return
        if self._daily is not None:
            self.log("正在跑每日一条龙，跑完再买星锚")
            return
        if self._patrol is not None:
            self.log(f"正在{self._patrol_label()}，停下再买星锚")
            return
        if self._cook is not None:
            self.log("正在半自动烹饪，先停下烹饪再买星锚")
            return
        if self._claim is not None or self._claim_after_enter:
            self.log("正在领取络米足迹，领完再买星锚")
            return
        if self._collect is not None:
            self.log("正在一键领取，领完再买星锚")
            return
        if self._fish is not None:
            self.log("正在自动钓鱼，先停下钓鱼再买星锚")
            return
        if self._enter is not None:
            self.log("还在自动进入游戏，进了游戏、走到售货柜旁边以后再买")
            return
        if self._tea is not None:
            self.log("正在递茶，递完再买星锚")
            return
        if self._visit is not None:
            self.log("正在拜访星球，到了再买星锚")
            return
        if self._music is not None:
            self.log("正在自动演奏，停下再买星锚")
            return
        if self._hwnd is None:
            self.log("没找到游戏窗口，没法买星锚")
            return
        count = self.config.shop.anchor_count
        self._buy = BuyAnchor(self._buy_sink, count=count, reader=self._reader, log=self.log)
        self.status.buying = True
        self.log(f"开始快速购买星锚：买 {count} 个")
        if not win32.is_foreground(self._hwnd):
            # 多半是在本程序窗口上点的按钮：把游戏放到前台
            win32.bring_to_front(self._hwnd)

    def _end_buy(self, message: str | None = None) -> None:
        self._buy = None
        self.status.buying = False
        if message:
            self.log(message)

    def _check_buy(self) -> None:
        if self._buy_cancel.is_set():
            self._buy_cancel.clear()
            self._buy_request.clear()
            if self._buy is not None:
                self._end_buy("已停止快速购买星锚")
        if self._buy_request.is_set():
            self._buy_request.clear()
            self._begin_buy()
        if self._buy is not None and self._hwnd is None:
            self._end_buy("游戏窗口关了，停止快速购买星锚")

    # ------------------------------------------------------------ 递茶

    def share_tea(self) -> None:
        """打开背包拿上花果茶，按 T 一杯杯递出去。可以从任何线程调用。"""
        self._tea_cancel.clear()
        self._tea_request.set()

    def cancel_tea(self) -> None:
        self._tea_request.clear()
        self._tea_cancel.set()

    def toggle_tea(self) -> None:
        """热键用：没在递就开始，正在递就停下。"""
        if self.status.sharing_tea or self._tea_request.is_set():
            self.cancel_tea()
        else:
            self.share_tea()

    def _begin_tea(self) -> None:
        if self._tea is not None:
            return
        for job, name in (
            (self._daily, "每日一条龙"),
            (self._patrol, self._patrol_label()),
            (self._cook, "半自动烹饪"),
            (self._claim, "领取络米足迹"),
            (self._collect, "一键领取"),
            (self._fish, "自动钓鱼"),
            (self._buy, "快速购买星锚"),
            (self._music, "自动演奏"),
        ):
            if job is not None:
                self.log(f"正在{name}，先停下再递茶")
                return
        if self._claim_after_enter:
            self.log("正在领取络米足迹，领完再递茶")
            return
        if self._enter is not None:
            self.log("还在自动进入游戏，进了游戏以后再递茶")
            return
        if self._hwnd is None:
            self.log("没找到游戏窗口，没法递茶")
            return
        count = self.config.tea.count
        self._tea = ShareTea(self._tea_sink, count=count, reader=self._reader, log=self.log)
        self.status.sharing_tea = True
        self.log(f"开始递茶：递 {count} 杯")
        if not win32.is_foreground(self._hwnd):
            # 多半是在本程序窗口上点的按钮：把游戏放到前台
            win32.bring_to_front(self._hwnd)

    def _end_tea(self, message: str | None = None) -> None:
        self._tea = None
        self.status.sharing_tea = False
        if message:
            self.log(message)

    def _check_tea(self) -> None:
        if self._tea_cancel.is_set():
            self._tea_cancel.clear()
            self._tea_request.clear()
            if self._tea is not None:
                self._end_tea(f"已停止递茶（递出去 {self._tea.shared} 杯）")
        if self._tea_request.is_set():
            self._tea_request.clear()
            self._begin_tea()
        if self._tea is not None and self._hwnd is None:
            self._end_tea("游戏窗口关了，停止递茶")

    # ------------------------------------------------------------ 拜访星空码

    def visit(self, text: str | None) -> bool:
        """去拜访这个星空码；不是星空码返回 False。"""
        code = find_code(text)
        if code is None:
            self.log("剪贴板里不是星空码（像 USA-ABCD1234），先复制一个")
            return False
        self._visit_cancel.clear()
        self._visit_code = code
        return True

    def cancel_visit(self) -> None:
        self._visit_code = None
        self._visit_cancel.set()

    def _begin_visit(self, code: str) -> None:
        if self._visit is not None:
            self.log("已经在拜访了，这个星空码先不去")
            return
        for job, name in (
            (self._daily, "每日一条龙"),
            (self._patrol, self._patrol_label()),
            (self._cook, "半自动烹饪"),
            (self._claim, "领取络米足迹"),
            (self._collect, "一键领取"),
            (self._fish, "自动钓鱼"),
            (self._buy, "快速购买星锚"),
            (self._tea, "递茶"),
            (self._music, "自动演奏"),
            (self._enter, "自动进入游戏"),
        ):
            if job is not None:
                self.log(f"正在{name}，先停下再拜访")
                return
        if self._hwnd is None:
            self.log("没找到游戏窗口，没法拜访")
            return
        self._visit = VisitPlanet(code, self._visit_sink, win32.set_clipboard, self._reader, log=self.log)
        self.status.visiting = True
        self.log(f"开始拜访 {code}")
        self._show_banner("警报！检测到炫彩出售中，正在前往", code)
        if not win32.is_foreground(self._hwnd):
            win32.bring_to_front(self._hwnd)  # 多半刚在浏览器里复制完

    def _end_visit(self, message: str | None = None) -> None:
        self._visit = None
        self._visit_sink.release_all()  # Alt 不能一直按着
        self.status.visiting = False
        if message:
            self.log(message)

    def _check_visit(self) -> None:
        if self._visit_cancel.is_set():
            self._visit_cancel.clear()
            if self._visit is not None:
                self._end_visit("已停止拜访")
        code, self._visit_code = self._visit_code, None
        if code is not None:
            self._begin_visit(code)
        if self._visit is not None and self._hwnd is None:
            self._end_visit("游戏窗口关了，停止拜访")

    # ------------------------------------------------------------ 自动演奏

    def play_music(self, start_at: float | None = None) -> None:
        """演奏设置里选的曲子（要先拿出乐器、打开演奏界面）。可以从任何线程调用。
        start_at：乐队用，几个人约好的开始时间（电脑时钟 time.time()），马上去准备、到点按第一个音。"""
        self._music_start_at = start_at
        self._music_cancel.clear()
        self._music_request.set()

    def cancel_music(self) -> None:
        self._music_request.clear()
        self._music_cancel.set()

    def toggle_music(self) -> None:
        """热键用：没在演奏就开始，正在演奏就停下。"""
        if self.status.playing or self._music_request.is_set():
            self.cancel_music()
        else:
            self.play_music()

    def _begin_music(self) -> None:
        if self._music is not None:
            return
        for job, name in (
            (self._daily, "每日一条龙"),
            (self._patrol, self._patrol_label()),
            (self._cook, "半自动烹饪"),
            (self._claim, "领取络米足迹"),
            (self._collect, "一键领取"),
            (self._fish, "自动钓鱼"),
            (self._buy, "快速购买星锚"),
            (self._tea, "递茶"),
            (self._visit, "拜访星球"),
            (self._enter, "自动进入游戏"),
        ):
            if job is not None:
                self.log(f"正在{name}，先停下再自动演奏")
                return
        if self._claim_after_enter or self._daily_after_enter:
            self.log("等着进游戏领络米足迹 / 跑每日一条龙，做完再自动演奏")
            return
        if self._hwnd is None:
            self.log("没找到游戏窗口，没法演奏")
            return
        mc = self.config.music
        songs, errors = all_songs(mc.instrument)
        name = mc.accompaniment or mc.song  # 选了伴奏就弹伴奏
        song = songs.get(name)
        if song is None:
            for err in errors:
                self.log(f"曲子文件读不了：{err}")
            self.log(f"{mc.instrument}没有这首曲子：{name}（有：{'、'.join(songs) or '没有'}）")
            return
        templates = INSTRUMENT_TEMPLATES[mc.instrument]
        self._music_cancel.clear()
        self._music = MusicPlayer(
            self._music_sink,
            self._daily_capture,
            song,
            self._music_should_stop,
            speed=mc.speed_percent / 100,
            times=mc.repeat,
            log=self.log,
            keys_visible=lambda frame: vision.music_keys_visible(frame, templates),
            reader=self._reader,
            start_at=self._music_start_at,
        )
        self._music_start_at = None
        self._music_thread = JobThread(self._music.run, "music")
        self.status.playing = True
        if not win32.is_foreground(self._hwnd):
            win32.bring_to_front(self._hwnd)
        self._music_thread.start()

    def _music_should_stop(self) -> bool:
        return self._music_cancel.is_set() or self._stop.is_set() or self.paused.is_set()

    def _end_music(self) -> None:
        job, thread = self._music, self._music_thread
        self._music = None
        self._music_thread = None
        self._music_cancel.clear()
        self._music_sink.release_all()
        self.status.playing = False
        if job is None:
            return
        if thread is not None and thread.error is not None:
            self.log(f"自动演奏出错，停下了：{thread.error!r}；{job.summary()}")
        elif job.stop_reason:
            self.log(f"{job.stop_reason}。{job.summary()}")
        elif job.rounds >= job.times:
            self.log(f"演奏完了：{job.summary()}")
        else:
            self.log(f"已停止自动演奏：{job.summary()}")

    def _check_music(self) -> None:
        if self._music_cancel.is_set() and self._music is None:
            self._music_cancel.clear()
            self._music_request.clear()
        if self._music_request.is_set():
            self._music_request.clear()
            self._begin_music()
        if self._music is not None:
            if self._hwnd is None and not self._music_cancel.is_set():
                self._music_cancel.set()  # 窗口没了：让线程停下
            if self._music_thread is None or not self._music_thread.is_alive():
                self._end_music()

    # ------------------------------------------------------------ 一键领取（测试中）

    def collect_all(self) -> None:
        """一直点画面上的礼物角标，点不到了按 Esc 退回手机菜单。可以从任何线程调用。"""
        self._collect_cancel.clear()
        self._collect_request.set()

    def cancel_collect(self) -> None:
        self._collect_request.clear()
        self._collect_cancel.set()
        if self._claim_from_collect:
            self.cancel_claim()

    def toggle_collect(self) -> None:
        """热键用：没在领就开始，正在领就停下。"""
        if self.status.collecting or self._collect_request.is_set():
            self.cancel_collect()
        else:
            self.collect_all()

    def _begin_collect(self) -> None:
        if self._collect is not None:
            return
        if self._daily is not None:
            self.log("正在跑每日一条龙，跑完再一键领取")
            return
        if self._patrol is not None:
            self.log(f"正在{self._patrol_label()}，停下再一键领取")
            return
        if self._cook is not None:
            self.log("正在半自动烹饪，先停下烹饪再一键领取")
            return
        if self._claim is not None or self._claim_after_enter:
            self.log("正在领取络米足迹，领完再一键领取")
            return
        if self._buy is not None:
            self.log("正在快速购买星锚，买完再一键领取")
            return
        if self._tea is not None:
            self.log("正在递茶，递完再一键领取")
            return
        if self._visit is not None:
            self.log("正在拜访星球，到了再一键领取")
            return
        if self._music is not None:
            self.log("正在自动演奏，停下再一键领取")
            return
        if self._fish is not None:
            self.log("正在自动钓鱼，先停下钓鱼再一键领取")
            return
        if self._enter is not None:
            self.log("还在自动进入游戏，进了游戏以后再一键领取")
            return
        if self._hwnd is None:
            self.log("没找到游戏窗口，没法一键领取")
            return
        self._collect = CollectAll(self._collect_sink, log=self.log)
        self.status.collecting = True
        self.log("开始一键领取（测试中）：一直点礼物角标，点完按 Esc 退回手机菜单；再按一次就停下")
        if not win32.is_foreground(self._hwnd):
            # 多半是在本程序窗口上点的按钮：把游戏放到前台
            win32.bring_to_front(self._hwnd)

    def _end_collect(self, message: str | None = None) -> None:
        self._collect = None
        self.status.collecting = False
        if message:
            self.log(message)

    def _collect_done(self) -> None:
        """一键领取自己结束了。络米足迹的礼物要点卡片，一键领取不领：看到过就接着用「领取络米足迹」领。"""
        chain = self._collect is not None and self._collect.ok and self._collect.footprint_left
        self._end_collect()
        if chain and not self._collect_cancel.is_set():
            # 先标上「是一键领取接着领的」：这中间按了停下，cancel_collect 也会去停领取络米足迹
            self._claim_from_collect = True
            self.status.collecting = True
            self.log("接着领络米足迹")
            self._begin_claim()
            if self._claim is None:
                self._claim_from_collect = False
                self.status.collecting = False
            elif self._collect_cancel.is_set():
                self.cancel_claim()

    def _check_collect(self) -> None:
        if self._collect_cancel.is_set():
            self._collect_cancel.clear()
            self._collect_request.clear()
            if self._collect is not None:
                self._end_collect(f"已停止一键领取（一共点了 {self._collect.clicks} 下）")
        if self._collect_request.is_set():
            self._collect_request.clear()
            self._begin_collect()
        if self._collect is not None and self._hwnd is None:
            self._end_collect("游戏窗口关了，停止一键领取")

    # ------------------------------------------------------------ 循环

    def _can_send(self, feature_enabled: bool) -> bool:
        """真正发按键 / 点击前的最后检查：这个功能还开着、游戏还在前台没最小化、程序没在退出。"""
        hwnd = self._hwnd
        return (
            feature_enabled
            and not self._stop.is_set()
            and not self.paused.is_set()
            and hwnd is not None
            and win32.is_foreground(hwnd)
            and not win32.is_minimized(hwnd)
        )

    def _geometry(self) -> win32.GameWindow | None:
        return win32.window_geometry(self._hwnd) if self._hwnd else None

    def _refresh_window(self) -> None:
        if self._hwnd and not win32.user32.IsWindow(self._hwnd):
            self._hwnd = None
            self.log("游戏窗口已关闭")
        if self._hwnd is None and time.monotonic() >= self._next_find:
            self._next_find = time.monotonic() + FIND_WINDOW_INTERVAL
            self._hwnd = win32.find_game_window(self.config.window_titles)
            if self._hwnd:
                self.log("找到游戏窗口")

    def run(self) -> None:
        interval = max(10, self.config.capture_interval_ms) / 1000
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001 - 一帧出错不退出循环
                self.log(f"出错：{e!r}")
                time.sleep(1)
            self._stop.wait(max(0.0, interval - (time.monotonic() - started)))

    def _tick(self) -> None:
        if self._reset_dialogue.is_set():
            self._reset_dialogue.clear()
            self.dialogue.reset()
        if self._reset_pick.is_set():
            self._reset_pick.clear()
            self.pick.reset()
        if self._reset_catch.is_set():
            self._reset_catch.clear()
            self.catch.reset()
        if self._reset_bug.is_set():
            self._reset_bug.clear()
            self.bug.reset()
        if self._reset_eat.is_set():
            self._reset_eat.clear()
            self.eat.reset()
        if self._reset_jump.is_set():
            self._reset_jump.clear()
            self.jump.reset()
        if self._reset_broadcast.is_set():
            self._reset_broadcast.clear()
            self.broadcast.reset()
        self._refresh_window()
        self._check_start()
        self._check_claim()
        self._check_cook()
        self._check_fish()
        self._check_buy()
        self._check_tea()
        self._check_visit()
        self._check_music()
        self._check_collect()
        self._check_schedule()
        self._check_daily()
        self._check_patrol()
        st = self.status
        hwnd = self._hwnd
        st.game_found = hwnd is not None
        dialogue_on = st.dialogue_enabled = self.config.auto_dialogue.enabled
        pick_on = st.pick_enabled = self.config.auto_pick.enabled
        catch_on = st.catch_enabled = self.config.auto_catch.enabled
        bug_on = st.bug_enabled = self.config.auto_bug.enabled
        eat_on = st.eat_enabled = self.config.auto_eat.enabled
        jump_on = st.jump_enabled = self.config.auto_jump.enabled
        broadcast_on = st.broadcast_enabled = self.config.auto_broadcast.enabled
        if hwnd is None:
            st.foreground = False
            st.window = None
            return
        win = self._geometry()
        # 输入用的是前台 SendInput：游戏不在前台就不截图也不操作。
        # 先算前台状态再判断窗口大小：最小化时客户区是 0x0，不然界面会一直显示「在前台」。
        st.foreground = win is not None and win32.is_foreground(hwnd) and not win32.is_minimized(hwnd)
        if win is None or win.width < 320 or win.height < 180:
            st.window = None
            return
        st.window = (win.left, win.top, win.width, win.height) if st.foreground else None
        st.size = (win.width, win.height)
        if not self._warned_ratio and abs(win.width / win.height - 16 / 9) > 0.02:
            self._warned_ratio = True
            self.log(f"游戏窗口是 {win.width}x{win.height}，不是 16:9，识别可能不准")
        if self._daily is not None or self._patrol is not None or self._music is not None:
            return  # 每日一条龙 / 巡逻钓鱼 / 自动演奏自己截图、自己按键；别的功能先停下，免得空格 / F 打乱它
        entering = self._enter is not None
        claiming = self._claim is not None
        cooking = self._cook is not None
        fishing = self._fish is not None
        buying = self._buy is not None
        sharing_tea = self._tea is not None
        visiting = self._visit is not None
        collecting = self._collect is not None
        if (
            not (
                dialogue_on
                or pick_on
                or catch_on
                or bug_on
                or eat_on
                or jump_on
                or broadcast_on
                or self.config.radiant.enabled
                or entering
                or self._card is not None
                or claiming
                or cooking
                or buying
                or sharing_tea
                or visiting
                or collecting
                or fishing
            )
            or not st.foreground
            or self.paused.is_set()
        ):
            return
        frame = self._capture.grab(win)
        # 看有没有抓到焕彩：只看画面不按键，钓鱼、捕虫时都看。放最前面，免得气泡先被跳过了
        if self.radiant.on_frame(frame):
            st.last_action = "radiant"
        grabbed = time.monotonic()
        if self._cook is not None:
            # 烹饪的时候别的功能都停下：F、空格、左键都会打乱点菜谱
            try:
                action = self._cook.on_frame(frame)
            except Exception as e:  # noqa: BLE001 - 出错就停下，别一直挡着别的功能
                self._end_cook(f"半自动烹饪出错，停下了：{e!r}")
                return
            if action:
                st.last_action = action
            if self._cook.done:
                self._end_cook()
            return
        if self._fish is not None:
            # 钓鱼的时候别的功能都停下：空格、F、左键都会打乱抛竿拉线（关气泡、吃东西它自己做）
            try:
                action = self._fish.on_frame(frame)
            except Exception as e:  # noqa: BLE001 - 出错就停下，别一直挡着别的功能
                self._end_fish(f"自动钓鱼出错，停下了：{e!r}")
                return
            if action:
                st.last_action = action
            if self._fish.done:
                self._end_fish()
            return
        if self._buy is not None:
            # 买东西的时候别的功能都停下：拾取的 F、对话的空格、捕虫的左键都会打乱点商城
            try:
                action = self._buy.on_frame(frame)
            except Exception as e:  # noqa: BLE001 - 出错就停下，别一直挡着别的功能
                self._end_buy(f"快速购买星锚出错，停下了：{e!r}")
                return
            if action:
                st.last_action = action
            if self._buy.done:
                self._end_buy()
            return
        if self._tea is not None:
            # 递茶的时候别的功能都停下：对话的空格、拾取的 F 会打乱开背包和按 T
            try:
                action = self._tea.on_frame(frame)
            except Exception as e:  # noqa: BLE001 - 出错就停下，别一直挡着别的功能
                self._end_tea(f"递茶出错，停下了：{e!r}")
                return
            if action:
                st.last_action = action
            if self._tea.done:
                self._end_tea()
            return
        if self._visit is not None:
            # 拜访的时候别的功能都停下，免得打乱点菜单
            try:
                action = self._visit.on_frame(frame)
            except Exception as e:  # noqa: BLE001 - 出错就停下，别一直挡着别的功能
                self._end_visit(f"拜访出错，停下了：{e!r}")
                return
            if action:
                st.last_action = action
            if self._visit.done:
                self._end_visit()
            return
        if self._collect is not None:
            # 一键领取的时候别的功能都停下：对话的空格、拾取的 F 会打乱点礼物和 Esc
            try:
                action = self._collect.on_frame(frame)
            except Exception as e:  # noqa: BLE001 - 出错就停下，别一直挡着别的功能
                self._end_collect(f"一键领取出错，停下了：{e!r}")
                return
            if action:
                st.last_action = action
            if self._collect.done:
                self._collect_done()
            return
        action = self._watch_card(frame)
        if action:
            st.last_action = action
            return
        if self._claim is not None:
            # 领足迹的时候别的功能都停一下：它们按的空格 / F 会打乱打开手机、点卡片。
            # 只有还没开始操作、在等对话之类的画面结束时（waiting），让它们照常处理这一帧，帮着把对话推完
            try:
                action = self._claim.on_frame(frame)
            except Exception as e:  # noqa: BLE001 - 出错就停下领取，别一直挡着别的功能
                self._end_claim(f"领取络米足迹出错，停下了：{e!r}")
                return
            if action:
                st.last_action = action
            if self._claim.done:
                self._end_claim()
            elif not self._claim.waiting:
                return
        if self._enter is not None:
            action = self._enter.on_frame(frame)
            if action:
                st.last_action = action
            if self._enter.done:
                # 设置里的「进游戏后自动领」只在真的点过开始界面按钮时才领：
                # 点「启动游戏」时游戏本来就在大世界里的话，不要突然打开手机
                claim = (
                    self._claim_after_enter
                    or self._claim_after_daily
                    or (self.config.footprint.after_enter and self._enter.clicks > 0)
                )
                daily = self._daily_after_enter and not self._daily_cancel.is_set()
                # 月卡可能要走出家门才弹，进到大世界后再等一阵；没点过开始界面（游戏本来就开着）就不等
                card = self._card if self._enter.clicks > 0 else None
                self._end_start("已进入游戏")
                if card is not None:
                    card.deadline = time.monotonic() + CARD_WATCH_SECONDS
                    self._card = card
                if daily:
                    # 每日一条龙优先。两个一起排上的话领络米足迹先开始，每日一条龙看到它在跑就不跑了，
                    # 也没人再把它排上。每日一条龙里勾了领络米足迹就不另外领；没勾就等它跑完再领
                    self._daily_request.set()
                    if claim and "footprint" not in self._planned_daily()[1] and not self._claim_cancel.is_set():
                        self._claim_after_daily = True
                elif claim and not self._claim_cancel.is_set():
                    # 不用 claim_footprint()：它会清掉同时按下的「停止领取」
                    self._claim_request.set()
        # 自动拾取、自动对话照常跑：开始界面上没有对话框和「F」提示，它们不会乱按；
        # 进游戏后没认出来（比如一进来是没有界面的过场）也不会耽误它们
        # 拾取提示只在大世界出现，对话框要有名字牌，新捕获气泡没有名字牌：三个看的画面不重叠，都跑，互不影响
        # 捕虫只在大世界里、看到虫子头上的黄色标记才点左键，和上面几个看的画面也不重叠
        # 吃饭排最前面：只看画面上方那条「没有力气」提示，按一下 Z 很快；没力气时捕虫挥网也没用，先吃上
        # 跳跃紧跟着吃饭：跑着时提示一闪就过，不能等长按 F；它自己看有没有对话框
        # 每日广播的对话框是深橄榄色、没有名字牌，和普通对话框（米色、有名字牌）、大世界画面都不重叠
        features = (
            (self.eat, eat_on),
            (self.jump, jump_on),
            (self.pick, pick_on),
            (self.catch, catch_on),
            (self.bug, bug_on),
            # 正在翻每日广播时白色对话框归它翻，两个一起按会乱
            (self.dialogue, dialogue_on and not (broadcast_on and self.broadcast.active)),
            (self.broadcast, broadcast_on),
        )
        for feature, on in features:
            # 前面的功能按住了一会儿键（长按 F、换捕虫网）：这张截图已经过时了，剩下的等下一帧
            if time.monotonic() - grabbed > STALE_FRAME:
                break
            if on:
                action = feature.on_frame(frame)
                if action:
                    st.last_action = action
