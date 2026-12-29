"""快速启动：开始界面按钮识别、自动点按钮的流程、找游戏路径、引擎里的开始 / 取消。"""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import game_start, vision
from betterpp.config import AppConfig
from betterpp.engine import Engine
from betterpp.game_start import GAME_EXE, RETRY_SECONDS, AutoEnter, find_game_exe

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


START = load("title_start_game")
LOADING = load("title_loading")
ENTER = load("title_enter_game")
DIALOGUE = load("dialogue_plain")
WORLD = load("world_prompt_pick_grass")
BLACK = load("black_screen")


def big(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_CUBIC)


# ------------------------------------------------------------ 识别


@pytest.mark.parametrize("frame", [START, big(START)], ids=["720p", "1080p"])
def test_finds_start_button(frame: np.ndarray) -> None:
    button = vision.find_title_button(frame)
    assert button is not None and button.text == "开始游戏"
    # 点的是屏幕底部中间
    s = vision.scale_of(frame)
    cx, cy = button.rect.center
    assert abs(cx - 1280 * s) < 10 * s and abs(cy - 1175 * s) < 10 * s


@pytest.mark.parametrize("frame", [ENTER, big(ENTER)], ids=["720p", "1080p"])
def test_finds_enter_button(frame: np.ndarray) -> None:
    button = vision.find_title_button(frame)
    assert button is not None and button.text == "进入游戏"


@pytest.mark.parametrize(
    "name",
    [
        "title_loading",
        "black_screen",
        "world_beach",
        "world_prompt_pick_grass",
        "world_inventory",
        "dialogue_plain",
        "dialogue_two_options",
        "catch_popup",
        "chapter_banner",
    ],
)
def test_no_button_elsewhere(name: str) -> None:
    assert vision.find_title_button(load(name)) is None


@pytest.mark.parametrize("frame", [START, ENTER], ids=["start", "enter"])
@pytest.mark.parametrize("dim", [0.5, 0.3, 0.08])
def test_darkened_button_is_not_clickable(frame: np.ndarray, dim: float) -> None:
    """弹窗的半透明黑底压着、或者正在淡入：模板分数照样很高，但不能点。"""
    dark = (frame.astype(np.float32) * dim).astype(np.uint8)
    assert vision.find_title_button(dark) is None
    grey = (frame.astype(np.float32) * 0.4 + 40).astype(np.uint8)
    assert vision.find_title_button(grey) is None


@pytest.mark.parametrize("name", ["dialogue_plain", "world_prompt_pick_grass", "world_after_pick", "chapter_banner"])
def test_in_game(name: str) -> None:
    assert vision.in_game(load(name))


@pytest.mark.parametrize("name", ["title_start_game", "title_loading", "title_enter_game", "black_screen"])
def test_not_in_game(name: str) -> None:
    assert not vision.in_game(load(name))


# ------------------------------------------------------------ 自动点按钮


class FakeSink:
    def __init__(self) -> None:
        self.clicks: list[tuple[int, int]] = []
        self.allow = True

    def click(self, x: int, y: int) -> bool:
        if not self.allow:
            return False
        self.clicks.append((x, y))
        return True


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make() -> tuple[AutoEnter, FakeSink, Clock]:
    sink, clock = FakeSink(), Clock()
    return AutoEnter(sink, clock=clock), sink, clock


def test_full_startup_clicks_both_buttons() -> None:
    """开始游戏 → 数据加载 → 进入游戏 → 进到对话：两个按钮各点一次，然后结束。"""
    enter, sink, clock = make()
    assert enter.on_frame(START) is None  # 第一帧先不点（按钮可能正在淡入）
    assert enter.on_frame(START) == "enter-click"
    for _ in range(5):
        clock.t += 0.05
        assert enter.on_frame(START) is None  # 点完按钮还在：先等等
    for _ in range(10):
        clock.t += 0.05
        assert enter.on_frame(LOADING) is None
    assert enter.on_frame(ENTER) is None
    assert enter.on_frame(ENTER) == "enter-click"  # 换了个按钮，马上点
    for _ in range(5):
        clock.t += 0.05
        assert enter.on_frame(BLACK) is None
    assert enter.on_frame(DIALOGUE) is None
    assert enter.on_frame(DIALOGUE) is None
    assert enter.on_frame(DIALOGUE) == "entered"
    assert enter.done and enter.clicks == 2 and len(sink.clicks) == 2
    assert enter.on_frame(START) is None  # 结束以后什么都不做


def test_retries_same_button_after_a_while() -> None:
    """点了按钮却还在（没点上，或者「进入游戏」要点两次）：隔一会儿再点。"""
    enter, sink, clock = make()
    enter.on_frame(ENTER)
    assert enter.on_frame(ENTER) == "enter-click"
    clock.t += RETRY_SECONDS - 0.1
    assert enter.on_frame(ENTER) is None
    clock.t += 0.2
    assert enter.on_frame(ENTER) == "enter-click"
    assert len(sink.clicks) == 2


def test_retry_after_button_disappears_and_comes_back() -> None:
    """「进入游戏」点了以后开始下载、按钮消失，下完又出来：再点一次。"""
    enter, sink, clock = make()
    enter.on_frame(ENTER)
    enter.on_frame(ENTER)
    for _ in range(200):
        clock.t += 0.05
        enter.on_frame(LOADING)
    assert enter.on_frame(ENTER) is None
    assert enter.on_frame(ENTER) == "enter-click"
    assert len(sink.clicks) == 2


def test_waits_when_click_cannot_be_sent() -> None:
    """游戏不在前台点不了：不算点过，回到前台马上点。"""
    enter, sink, _ = make()
    sink.allow = False
    for _ in range(3):
        assert enter.on_frame(START) is None
    sink.allow = True
    assert enter.on_frame(START) == "enter-click"


def test_world_without_hud_is_not_entered_but_clicks_nothing() -> None:
    enter, sink, _ = make()
    for _ in range(10):
        assert enter.on_frame(load("world_beach")) is None
    assert not enter.done and sink.clicks == []


def test_flicker_resets_in_game_count() -> None:
    enter, _, _ = make()
    enter.on_frame(DIALOGUE)
    enter.on_frame(DIALOGUE)
    enter.on_frame(BLACK)
    enter.on_frame(DIALOGUE)
    assert not enter.done


# ------------------------------------------------------------ 找游戏


def test_find_exe_prefers_configured(tmp_path: Path) -> None:
    exe = tmp_path / "custom" / GAME_EXE
    exe.parent.mkdir()
    exe.write_bytes(b"")
    reg = tmp_path / "reg"
    reg.mkdir()
    (reg / GAME_EXE).write_bytes(b"")
    assert find_game_exe(str(exe), registry=lambda: [reg]) == exe
    # 填的是文件夹、带引号也行
    assert find_game_exe(f'"{exe.parent}"', registry=lambda: [reg]) == exe


def test_find_exe_falls_back_to_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(game_start, "DEFAULT_GAME_DIRS", [])
    (tmp_path / GAME_EXE).write_bytes(b"")
    # 设置里的路径不存在 → 用注册表里的
    assert find_game_exe(str(tmp_path / "gone" / GAME_EXE), registry=lambda: [tmp_path]) == tmp_path / GAME_EXE
    assert find_game_exe("", registry=lambda: [tmp_path / "gone"]) is None


def test_registry_lookup_does_not_crash() -> None:
    assert all(isinstance(p, Path) for p in game_start.registry_install_dirs())


# ------------------------------------------------------------ 引擎


def make_engine(monkeypatch: pytest.MonkeyPatch, running: bool, exe: Path | None = Path("C:/g/PetitPlanet.exe")):
    from betterpp import engine as engine_mod

    started: list[tuple[str, str]] = []
    monkeypatch.setattr(engine_mod.win32, "process_running", lambda _name: running)
    monkeypatch.setattr(engine_mod.win32, "start_program", lambda p, d: started.append((p, d)) or True)
    monkeypatch.setattr(engine_mod, "find_game_exe", lambda _configured: exe)
    cfg = AppConfig()
    logs: list[str] = []
    return Engine(cfg, logs.append), cfg, logs, started


def test_quick_start_launches_and_waits_for_buttons(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, started = make_engine(monkeypatch, running=False)
    engine.quick_start()
    engine._check_start()
    assert started == [(str(Path("C:/g/PetitPlanet.exe")), str(Path("C:/g")))]
    assert engine.status.starting and engine._enter is not None
    # 再点一次：不会再启动一个
    engine.quick_start()
    engine._check_start()
    assert len(started) == 1 and logs[-1] == "已经在自动进入游戏了"
    engine.cancel_start()
    engine._check_start()
    assert not engine.status.starting and engine._enter is None


def test_quick_start_does_not_relaunch_running_game(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, started = make_engine(monkeypatch, running=True)
    engine.quick_start()
    engine._check_start()
    assert started == [] and "游戏已经在运行" in logs
    assert engine.status.starting  # 停在开始界面的话照样帮着点


def test_quick_start_without_game(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, started = make_engine(monkeypatch, running=False, exe=None)
    engine.quick_start()
    engine._check_start()
    assert started == [] and not engine.status.starting
    assert logs[-1].startswith("没找到游戏")


def test_quick_start_auto_enter_off(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, cfg, _, started = make_engine(monkeypatch, running=False)
    cfg.quick_start.auto_enter = False
    engine.quick_start()
    engine._check_start()
    assert len(started) == 1 and not engine.status.starting


def test_declined_uac_does_not_retry_queued_click(monkeypatch: pytest.MonkeyPatch) -> None:
    """UAC 弹着的时候又点了一次「启动游戏」，UAC 点「否」以后不会马上再弹一个。"""
    from betterpp import engine as engine_mod

    engine, _, logs, _ = make_engine(monkeypatch, running=False)
    calls: list[str] = []

    def declined(path: str, _directory: str) -> bool:
        calls.append(path)
        engine.quick_start()  # 等 UAC 时又点了一次
        assert engine.status.starting  # 界面上显示正在启动
        return False

    monkeypatch.setattr(engine_mod.win32, "start_program", declined)
    engine.quick_start()
    engine._check_start()
    engine._check_start()
    assert len(calls) == 1 and not engine.status.starting
    assert logs[-1].startswith("启动游戏失败")


def test_quick_start_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, _ = make_engine(monkeypatch, running=False)
    engine.quick_start()
    engine._check_start()
    engine._enter_deadline = 0.0
    engine._enter.progress_at = -1e9  # 一直没动静
    engine._check_start()
    assert not engine.status.starting and "还没进游戏" in logs[-1]


def test_quick_start_waits_while_downloading(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, _, _ = make_engine(monkeypatch, running=False)
    engine.quick_start()
    engine._check_start()
    engine._enter_deadline = 0.0  # 最初的 10 分钟过了
    engine._enter.progress_at = time.monotonic()  # 但刚刚还看到下载进度
    engine._check_start()
    assert engine.status.starting


def test_quick_start_stops_when_window_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    from betterpp import engine as engine_mod

    monkeypatch.setattr(engine_mod.win32, "bring_to_front", lambda _hwnd: True)
    engine, _, logs, _ = make_engine(monkeypatch, running=False)
    engine.quick_start()
    engine._check_start()
    engine._hwnd = 1234
    engine._check_start()
    assert engine.status.starting
    engine._hwnd = None
    engine._check_start()
    assert not engine.status.starting and "窗口关了" in logs[-1]


class FakeReader:
    """按截出来的区域大小（1280x720 下各区域大小都不一样）返回事先写好的字。"""

    def __init__(self) -> None:
        self.dialog: list[tuple[str, tuple[int, int, int, int]]] = []
        self.enter: list[tuple[str, tuple[int, int, int, int]]] = []
        self.progress: list[tuple[str, tuple[int, int, int, int]]] = []

    def lines(self, crop: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        h, w = crop.shape[:2]
        return {
            (640, 380): self.dialog,
            (320, 95): self.enter,
            (1280, 240): self.progress,
        }.get((w, h), [])


DARK = np.zeros((720, 1280, 3), np.uint8)  # 被弹窗压暗、认不出黄字按钮的画面


def make_reading() -> tuple[AutoEnter, FakeSink, Clock, FakeReader, list[str]]:
    sink, clock, reader, logs = FakeSink(), Clock(), FakeReader(), []
    return AutoEnter(sink, clock=clock, log=logs.append, reader=reader), sink, clock, reader, logs


def test_download_dialog_is_confirmed_by_text() -> None:
    enter, sink, clock, reader, logs = make_reading()
    # 弹窗：标题「下载资源」不是按钮，「取消」不点，点「确认」
    reader.dialog = [("下载资源", (280, 20, 80, 24)), ("取消", (150, 300, 40, 24)), ("确认", (450, 300, 40, 24))]
    assert enter.on_frame(DARK) == "enter-click"
    assert sink.clicks == [(320 + 470, 180 + 312)]
    assert "确认" in logs[-1]
    # 刚点过的「确认」还在：先不重复点，也不去点标题和「取消」
    clock.t += 1.5
    assert enter.on_frame(DARK) is None
    assert len(sink.clicks) == 1


def test_enter_button_found_by_text_after_download() -> None:
    enter, sink, clock, reader, _ = make_reading()
    reader.enter = [("进入游戏", (120, 30, 80, 30))]
    assert enter.on_frame(DARK) == "enter-click"
    assert sink.clicks == [(480 + 160, 545 + 45)]
    clock.t += 0.3
    assert enter.on_frame(DARK) is None  # 认字一秒才看一次


def test_download_progress_keeps_waiting() -> None:
    enter, sink, clock, reader, logs = make_reading()
    reader.progress = [("正在下载资源 37%", (400, 180, 300, 24))]
    clock.t += 500
    assert enter.on_frame(DARK) is None
    assert enter.progress_at == clock.t and not sink.clicks
    assert logs[-1].startswith("还在下载 / 加载")


def test_never_clicks_cancel_or_exit() -> None:
    enter, sink, _, reader, _ = make_reading()
    reader.dialog = [("取消下载", (100, 300, 80, 24)), ("退出游戏", (400, 300, 80, 24))]
    assert enter.on_frame(DARK) is None
    assert not sink.clicks


def test_no_reader_means_no_text_fallback() -> None:
    enter, sink, _ = make()
    assert enter.on_frame(DARK) is None and not sink.clicks


def test_game_already_running_does_not_click_popup_confirm() -> None:
    """游戏本来就在运行（ocr_dialogs=False）：画面中间的「确定」多半是游戏里的确认框（退出游戏、删邮件），不点。"""
    sink, clock, reader, logs = FakeSink(), Clock(), FakeReader(), []
    enter = AutoEnter(sink, clock=clock, log=logs.append, reader=reader, ocr_dialogs=False)
    reader.dialog = [("确定退出游戏？", (200, 20, 200, 24)), ("取消", (150, 300, 40, 24)), ("确定", (450, 300, 40, 24))]
    assert enter.on_frame(DARK) is None
    assert not sink.clicks
    # 底部出现「进入游戏」：确认是开始界面了，之后的弹窗（更新提示）可以点
    reader.dialog = []
    reader.enter = [("进入游戏", (120, 30, 80, 30))]
    clock.t += 1.5
    assert enter.on_frame(DARK) == "enter-click"
    reader.enter = []
    reader.dialog = [("确认", (450, 300, 40, 24))]
    clock.t += 1.5
    assert enter.on_frame(DARK) == "enter-click"
    assert "确认" in logs[-1]


def test_no_popup_clicks_after_seeing_the_game(monkeypatch: pytest.MonkeyPatch) -> None:
    """进过游戏画面（大世界 / 对话）以后又打开了菜单：菜单里的确认框不点。"""
    enter, sink, clock, reader, _ = make_reading()
    monkeypatch.setattr(vision, "in_game", lambda _f: True)
    assert enter.on_frame(DARK) is None  # 看到一帧游戏画面（还不够结束）
    monkeypatch.setattr(vision, "in_game", lambda _f: False)
    reader.dialog = [("确定", (450, 300, 40, 24))]
    clock.t += 1.5
    assert enter.on_frame(DARK) is None
    assert not sink.clicks


def test_progress_text_that_never_changes_does_not_keep_waiting() -> None:
    """卡在同一个百分比（或者一直挂着的「资源版本」）：不算有进展，超时照样算。"""
    enter, _, clock, reader, _ = make_reading()
    reader.progress = [("数据加载中 10%", (400, 180, 300, 24))]
    assert enter.on_frame(DARK) is None
    first = enter.progress_at
    for _ in range(5):
        clock.t += 1.5
        enter.on_frame(DARK)
    assert enter.progress_at == first
    reader.progress = [("数据加载中 11%", (400, 180, 300, 24))]
    clock.t += 1.5
    enter.on_frame(DARK)
    assert enter.progress_at == clock.t


def test_quick_start_with_game_running_skips_popup_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, _, _ = make_engine(monkeypatch, running=True)
    engine.quick_start()
    engine._check_start()
    assert engine._enter is not None and not engine._enter._ocr_dialogs


def test_quick_start_stops_after_six_timeouts_even_if_progress_flickers(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs, _ = make_engine(monkeypatch, running=False)
    engine.quick_start()
    engine._check_start()
    engine._enter_deadline = 0.0
    engine._enter_hard_deadline = 0.0  # 设置时间的 6 倍也过了
    engine._enter.progress_at = time.monotonic()  # 认字一直认出「在变」的进度
    engine._check_start()
    assert not engine.status.starting and "下载 / 加载还没完" in logs[-1]


# ------------------------------------------------------------ 刚进游戏的每日广播


class SlowReader(FakeReader):
    """认一次字要一秒多（2560 画面实测 1.3 秒）。"""

    def __init__(self, clock: Clock) -> None:
        super().__init__()
        self.clock = clock
        self.calls = 0

    def lines(self, crop: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        self.calls += 1
        self.clock.t += 0.65
        return []


def test_slow_ocr_does_not_run_on_every_frame() -> None:
    """认字比间隔还慢时，也要认完再歇一秒：不然每一帧都在认字，别的功能一直轮不到。"""
    clock = Clock()
    reader = SlowReader(clock)
    enter = AutoEnter(FakeSink(), clock=clock, reader=reader, ocr_dialogs=False)
    enter.on_frame(DARK)
    calls = reader.calls
    assert calls == 2
    clock.t += 0.9
    enter.on_frame(DARK)
    assert reader.calls == calls
    clock.t += 0.2
    enter.on_frame(DARK)
    assert reader.calls > calls


def start_with_fake_screen(monkeypatch: pytest.MonkeyPatch, card: bool, reader_of):
    """自动对话等都关着，从「自动进入游戏」开始跑引擎；返回 (引擎, 日志, 时钟, 当前画面, 发出去的操作, 认字器)。"""
    from betterpp import engine as engine_mod

    engine, cfg, logs, _ = make_engine(monkeypatch, running=True)
    cfg.quick_start.monthly_card = card
    for section in (cfg.auto_dialogue, cfg.auto_pick, cfg.auto_catch, cfg.auto_eat):
        section.enabled = False
    clock, screen, sent = Clock(), [load("broadcast")], []

    class Sink:
        def click(self, x: int, y: int) -> bool:
            sent.append((x, y))
            return True

        def press_key(self, vk: int) -> bool:
            sent.append(vk)
            return True

    monkeypatch.setattr(engine_mod.time, "monotonic", clock)
    monkeypatch.setattr(engine_mod.win32, "is_foreground", lambda _h: True)
    monkeypatch.setattr(engine_mod.win32, "is_minimized", lambda _h: False)
    monkeypatch.setattr(engine_mod.win32, "bring_to_front", lambda _h: True)
    monkeypatch.setattr(engine, "_refresh_window", lambda: None)
    monkeypatch.setattr(engine, "_geometry", lambda: engine_mod.win32.GameWindow(1, 0, 0, 1280, 720))
    monkeypatch.setattr(engine._capture, "grab", lambda _win: screen[0])
    engine._hwnd = 1
    engine.broadcast.sink = Sink()
    engine.broadcast.clock = clock
    engine._card_sink = Sink()
    reader = reader_of(clock)
    engine._reader = reader
    engine.quick_start()
    engine._check_start()
    assert engine._enter is not None
    engine._enter.clock = clock
    if engine._card is not None:
        engine._card.clock = clock
    return engine, logs, clock, screen, sent, reader


def run(engine: Engine, clock: Clock, seconds: float) -> None:
    end = clock.t + seconds
    while clock.t < end:
        engine._tick()
        clock.t += 0.05


def test_broadcast_after_entering_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """还在「自动进入游戏」、认字又慢的时候碰到每日广播：照样翻；不算已经进到大世界，翻完也不再认字。"""
    engine, _, clock, screen, sent, reader = start_with_fake_screen(monkeypatch, False, SlowReader)
    for _ in range(20):
        engine._tick()
        clock.t += 0.05
    assert sent[:2] == [(640, 610), 0x20] and len(sent) >= 3
    assert engine._enter is not None and reader.calls == 0
    screen[0] = BLACK
    engine._tick()
    assert reader.calls == 0
    screen[0] = WORLD
    for _ in range(3):
        engine._tick()
    assert engine._enter is None


def test_first_login_of_the_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """今天第一次进：广播深色框 → 白色框（自动对话关着也接着翻，不算进到游戏）→ 大世界 → 月卡 → 才算进到游戏。"""

    class CardReader(FakeReader):
        def __init__(self, _clock: Clock) -> None:
            super().__init__()
            self.card: list[tuple[str, tuple[int, int, int, int]]] = []

        def lines(self, crop: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
            return self.card if crop.shape[:2] == (650, 800) else super().lines(crop)

    engine, logs, clock, screen, sent, reader = start_with_fake_screen(monkeypatch, True, CardReader)
    engine._enter.clicks = 2
    run(engine, clock, 1)
    screen[0] = DIALOGUE
    sent.clear()
    run(engine, clock, 3)
    assert sent[:4] == [(640, 610), 0x46, 0x20, (640, 610)] and len(sent) >= 8
    assert engine._enter is not None

    screen[0] = WORLD
    sent.clear()
    run(engine, clock, 3)
    assert engine._enter is not None and sent == []  # 等月卡弹出来
    reader.card = [("种星月卡每日福利", (270, 82, 260, 40)), ("点击任意位置继续", (320, 570, 160, 26))]
    run(engine, clock, 1.2)
    assert sent == [(240 + 400, 60 + 583)]
    reader.card = []
    run(engine, clock, 6)
    assert engine._enter is None and engine._card is None
    assert "月卡奖励领完了" in logs and "已进入游戏" in logs


def test_no_monthly_card_still_enters(monkeypatch: pytest.MonkeyPatch) -> None:
    """没有月卡：看到大世界后多等一阵就算进到游戏；之后再留意一会儿就不看了。"""
    engine, _, clock, screen, sent, _ = start_with_fake_screen(monkeypatch, True, lambda _c: FakeReader())
    engine._enter.clicks = 2
    run(engine, clock, 1)
    screen[0] = WORLD
    sent.clear()
    run(engine, clock, 8)
    assert engine._enter is not None
    run(engine, clock, 3)
    assert engine._enter is None and engine._card is not None
    clock.t += 130
    run(engine, clock, 1)
    assert engine._card is None and sent == []
