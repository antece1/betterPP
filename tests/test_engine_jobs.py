"""引擎里跑在自己线程里的两种活：每日一条龙、海岸巡逻 / 绕桥钓鱼。用假的活，只测开始、互斥、停下、收尾。"""

import threading
import time
from types import SimpleNamespace
from typing import ClassVar

import pytest

from betterpp import engine as engine_mod
from betterpp import win32
from betterpp.config import AppConfig
from betterpp.engine import Engine
from betterpp.flow import TASKS


def make_engine(monkeypatch: pytest.MonkeyPatch) -> tuple[Engine, AppConfig, list[str]]:
    cfg = AppConfig()
    cfg.auto_dialogue.enabled = cfg.auto_pick.enabled = cfg.auto_catch.enabled = False
    logs: list[str] = []
    engine = Engine(cfg, logs.append)
    monkeypatch.setattr(engine_mod.win32, "is_foreground", lambda _h: True)
    monkeypatch.setattr(engine_mod.win32, "is_minimized", lambda _h: False)
    monkeypatch.setattr(engine_mod.win32, "bring_to_front", lambda _h: True)
    monkeypatch.setattr(
        engine_mod.win32, "window_geometry", lambda h: win32.GameWindow(h, 0, 0, 1280, 720) if h else None
    )
    monkeypatch.setattr(engine, "_refresh_window", lambda: None)
    monkeypatch.setattr(cfg, "save", lambda path=None: None)
    return engine, cfg, logs


def finished(thread) -> bool:
    """后台线程跑完了（跑得快的话引擎在同一次检查里就已经收尾、把线程清掉了）。"""
    return thread is None or not thread.is_alive()


def wait_until(check, timeout: float = 3.0) -> None:
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "等太久了"
        time.sleep(0.01)


class FakeDaily:
    """代替 DailyOneDragon：记下参数；hold 为 True 时一直跑到 should_stop。"""

    hold = False
    made: ClassVar[list["FakeDaily"]] = []

    def __init__(
        self, config, footprint_config, io, reader, sink, should_stop, log, on_redeemed, close_game, keys, jobs, frame_s
    ):
        self.keys, self.jobs, self.current = keys, jobs, keys[0]
        self.should_stop = should_stop
        self.on_redeemed = on_redeemed
        self.stopped = False
        self.results: dict[str, str] = {}
        self.started = threading.Event()
        FakeDaily.made.append(self)

    def run(self) -> dict[str, str]:
        self.started.set()
        while FakeDaily.hold:
            if self.should_stop():
                self.stopped = True
                return self.results
            time.sleep(0.01)
        self.on_redeemed("CODE1")
        self.results = {"飞件箱": "完成"}
        return self.results

    def summary(self) -> str:
        return "，".join(f"{k} {v}" for k, v in self.results.items()) or "什么都没做"


@pytest.fixture
def fake_daily(monkeypatch: pytest.MonkeyPatch):
    FakeDaily.hold = False
    FakeDaily.made = []
    monkeypatch.setattr(engine_mod, "DailyOneDragon", FakeDaily)
    return FakeDaily


def test_daily_runs_and_reports(monkeypatch: pytest.MonkeyPatch, fake_daily) -> None:
    engine, cfg, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    fake_daily.hold = True
    engine.daily()
    engine._check_daily()
    assert engine.status.daily and logs[-1].startswith("开始每日一条龙「日常领奖」：飞件箱、活动中心")
    fake_daily.made[0].started.wait(2)
    fake_daily.hold = False  # 让它做完
    wait_until(lambda: finished(engine._daily_thread))
    engine._check_daily()
    assert not engine.status.daily
    assert logs[-1] == "每日一条龙做完了：飞件箱 完成"
    assert cfg.daily.redeemed_codes == ["CODE1"]  # 用掉的兑换码记下来


def test_daily_can_be_stopped(monkeypatch: pytest.MonkeyPatch, fake_daily) -> None:
    engine, _, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    fake_daily.hold = True
    engine.daily()
    engine._check_daily()
    fake_daily.made[0].started.wait(2)
    engine.toggle_daily()  # 正在跑：再按一次停下
    wait_until(lambda: finished(engine._daily_thread))
    engine._check_daily()
    assert not engine.status.daily
    assert logs[-1].startswith("已停止每日一条龙")


def test_daily_blocks_other_jobs(monkeypatch: pytest.MonkeyPatch, fake_daily) -> None:
    engine, _, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    fake_daily.hold = True
    engine.daily()
    engine._check_daily()
    engine._begin_fish()
    assert engine._fish is None and logs[-1] == "正在跑每日一条龙，跑完再钓鱼"
    engine._begin_patrol("coastal")
    assert engine._patrol is None and "每日一条龙" in logs[-1]
    engine.cancel_daily()
    wait_until(lambda: finished(engine._daily_thread))
    engine._check_daily()


def test_daily_refused_while_cooking(monkeypatch: pytest.MonkeyPatch, fake_daily) -> None:
    engine, _, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    engine._cook = object()  # type: ignore[assignment]
    engine._begin_daily()
    assert engine._daily is None and logs[-1] == "正在半自动烹饪，先停下再跑每日一条龙"


def test_daily_without_game(monkeypatch: pytest.MonkeyPatch, fake_daily) -> None:
    engine, cfg, logs = make_engine(monkeypatch)
    cfg.daily.start_game = False
    engine._begin_daily()
    assert engine._daily is None and logs[-1].startswith("没找到游戏窗口，没法跑每日一条龙")


def test_daily_waits_for_quick_start(monkeypatch: pytest.MonkeyPatch, fake_daily) -> None:
    engine, _, _ = make_engine(monkeypatch)

    def start() -> None:
        engine._enter = object()  # type: ignore[assignment]

    monkeypatch.setattr(engine, "_begin_start", start)
    engine._begin_daily()
    assert engine._daily_after_enter and engine.status.daily and engine._daily is None
    # 没进成游戏：等着的那次也不跑了
    engine._end_start("没进成")
    assert not engine._daily_after_enter and not engine.status.daily


def test_daily_cancel_while_waiting_for_game(monkeypatch: pytest.MonkeyPatch, fake_daily) -> None:
    engine, _, logs = make_engine(monkeypatch)
    monkeypatch.setattr(engine, "_begin_start", lambda: setattr(engine, "_enter", object()))
    engine._begin_daily()
    engine.cancel_daily()
    engine._check_daily()
    assert not engine._daily_after_enter and not engine.status.daily and logs[-1] == "不跑每日一条龙了"


class FakePatrol:
    hold = True

    def __init__(self, should_stop) -> None:
        self.should_stop = should_stop
        self.stop_reason = ""
        self.started = threading.Event()

    def run(self) -> None:
        self.started.set()
        while FakePatrol.hold and not self.should_stop():
            time.sleep(0.01)
        if not FakePatrol.hold:
            self.stop_reason = "背包满了"

    def summary(self) -> str:
        return "钓到 3 条"


def test_patrol_runs_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    made: list[FakePatrol] = []

    def make(mode, config, io, should_stop, log, reader):
        made.append(FakePatrol(should_stop))
        return made[-1]

    monkeypatch.setattr(engine_mod, "_make_patrol", make)
    released: list[bool] = []
    monkeypatch.setattr(engine._patrol_sink, "release_all", lambda: released.append(True))
    FakePatrol.hold = True
    engine.patrol("coastal")
    engine._check_patrol()
    assert engine.status.patrol == "coastal" and logs[-1] == "开始海岸巡逻钓鱼"
    made[0].started.wait(2)
    engine._begin_daily()
    assert engine._daily is None and logs[-1] == "正在海岸巡逻钓鱼，先停下再跑每日一条龙"
    engine.toggle_patrol("bazaar")  # 正在跑：哪种热键都是停下
    wait_until(lambda: finished(engine._patrol_thread))
    engine._check_patrol()
    assert engine.status.patrol == "" and released
    assert logs[-1] == "已停止海岸巡逻钓鱼：钓到 3 条"


def test_patrol_reports_its_own_stop_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    monkeypatch.setattr(engine_mod, "_make_patrol", lambda mode, c, io, stop, log, r: FakePatrol(stop))
    FakePatrol.hold = False
    engine.patrol("bazaar")
    engine._check_patrol()
    wait_until(lambda: finished(engine._patrol_thread))
    engine._check_patrol()
    assert logs[-1] == "星空街市绕桥钓鱼停下了：背包满了；钓到 3 条"


def test_patrol_without_onnxruntime(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs = make_engine(monkeypatch)
    engine._hwnd = 42

    def missing(*_args):
        raise ImportError("No module named 'onnxruntime'")

    monkeypatch.setattr(engine_mod, "_make_patrol", missing)
    engine._begin_patrol("coastal")
    assert engine._patrol is None and "onnxruntime" in logs[-1]


def test_patrol_unknown_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    engine._begin_patrol("lake")
    assert engine._patrol is None and logs[-1] == "不认识的任务：lake"


@pytest.mark.parametrize("mode", ["coastal", "bazaar", "pond"])
def test_patrol_options_come_from_config(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """界面上的设置都传到了对应的巡逻钓鱼里。"""
    engine, _, _ = make_engine(monkeypatch)
    fish = engine.config.fish
    fish.patrol_max_catches, fish.no_catch_stop_min, fish.patrol_max_minutes = 7, 15, 90
    fish.cast_strategy, fish.target_quality, fish.pond_turn_at_end = "flick_cast", "gold_only", False
    fish.coast_auto_reset, fish.coast_reset_code = True, "USA-ABCD1234"
    fish.pond_cross_slopes, fish.pond_knock_sound, fish.pond_knock_silence_s = False, True, 6
    fish.pond_run_straight, fish.pond_star_scan = True, False
    io = SimpleNamespace(window_handle=lambda: None)
    job = engine_mod._make_patrol(mode, engine.config, io, lambda: True, lambda _m: None, None)  # type: ignore[arg-type]
    o = job.options  # type: ignore[attr-defined]
    assert (o.max_catches, o.no_catch_stop_min, o.max_minutes) == (7, 15, 90)
    if mode != "bazaar":
        assert job.strategy.key == "flick_cast" and o.target_quality == "gold_only"  # type: ignore[attr-defined]
    if mode == "pond":
        assert not o.turn_at_end and not o.cross_slopes and o.knock_sound and o.knock_silence_s == 6
        assert o.sprint and not o.star_scan
    if mode == "coastal":
        assert o.auto_reset and o.reset_code == "USA-ABCD1234"


@pytest.mark.parametrize(("mode", "label"), [("tree", "自动砍树"), ("tree_pickup", "拾取砍树掉落物")])
def test_tree_job_runs_in_the_patrol_slot(monkeypatch: pytest.MonkeyPatch, mode: str, label: str) -> None:
    """砍树和巡逻钓鱼共用一套开始 / 停下：拿到自己的设置，和别的互斥，提示里写的是砍树。"""
    engine, cfg, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    job = engine_mod._make_patrol(mode, cfg, object(), lambda: True, lambda _m: None, None)  # type: ignore[arg-type]
    assert job.config is cfg.tree and job.mode == ("chop" if mode == "tree" else "pickup")  # type: ignore[attr-defined]
    monkeypatch.setattr(engine_mod, "_make_patrol", lambda m, c, io, stop, log, r: FakePatrol(stop))
    FakePatrol.hold = True
    engine._fish = object()  # type: ignore[assignment]
    engine._begin_patrol(mode)
    assert engine._patrol is None and logs[-1] == f"正在定点钓鱼，先停下再{label}"
    engine._fish = None
    engine.patrol(mode)
    engine._check_patrol()
    assert engine.status.patrol == mode and logs[-1] == f"开始{label}"
    engine._begin_cook()
    assert engine._cook is None and logs[-1].startswith(f"正在{label}，")
    engine.toggle_patrol("coastal")
    wait_until(lambda: finished(engine._patrol_thread))
    engine._check_patrol()
    assert engine.status.patrol == "" and logs[-1].startswith(f"已停止{label}")


@pytest.mark.parametrize(("mode", "label"), list(engine_mod.PETIT_LABELS.items()))
def test_cooking_and_flower_jobs_run_in_the_patrol_slot(monkeypatch: pytest.MonkeyPatch, mode: str, label: str) -> None:
    """做菜、扫描、摆花也走这一套：拿到自己的设置，和别的互斥，停下时松开所有按键。"""
    engine, cfg, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    job = engine_mod._make_patrol(mode, cfg, object(), lambda: True, lambda _m: None, None)  # type: ignore[arg-type]
    assert job.mode == mode and job.recipes is cfg.recipes and job.hybrid is cfg.hybrid  # type: ignore[attr-defined]
    assert engine._grab_for(mode) == engine._daily_capture
    monkeypatch.setattr(engine_mod, "_make_patrol", lambda m, c, io, stop, log, r: FakePatrol(stop))
    released: list[bool] = []
    monkeypatch.setattr(engine._patrol_sink, "release_all", lambda: released.append(True))
    FakePatrol.hold = True
    engine._cook = object()  # type: ignore[assignment]
    engine._begin_patrol(mode)
    assert engine._patrol is None and logs[-1] == f"正在半自动烹饪，先停下再{label}"
    engine._cook = None
    engine.patrol(mode)
    engine._check_patrol()
    assert engine.status.patrol == mode and logs[-1] == f"开始{label}"
    engine._begin_cook()
    assert engine._cook is None and logs[-1].startswith(f"正在{label}，")
    engine.toggle_patrol(mode)
    wait_until(lambda: finished(engine._patrol_thread))
    engine._check_patrol()
    assert engine.status.patrol == "" and logs[-1].startswith(f"已停止{label}") and released


# ------------------------------------------------------------ 流程：跑哪几项、定时


def test_daily_runs_given_tasks(monkeypatch: pytest.MonkeyPatch, fake_daily) -> None:
    engine, _, logs = make_engine(monkeypatch)
    engine._hwnd = 42
    engine.daily("海岸巡逻钓鱼", ["coastal"])
    engine._check_daily()
    assert fake_daily.made[0].keys == ["coastal"] and "开始每日一条龙「海岸巡逻钓鱼」：海岸巡逻钓鱼" in logs
    wait_until(lambda: finished(engine._daily_thread))
    engine._check_daily()
    engine.daily("空的", [])
    engine._check_daily()
    assert len(fake_daily.made) == 1 and "一项都没勾" in logs[-1]


def test_daily_keeps_tasks_while_waiting_for_game(monkeypatch: pytest.MonkeyPatch, fake_daily) -> None:
    """先启动游戏再跑：进了游戏跑的还是当时要的那几项，不是选着的那套。"""
    engine, _, _ = make_engine(monkeypatch)
    monkeypatch.setattr(engine, "_begin_start", lambda: setattr(engine, "_enter", object()))
    engine.daily("定时的", ["events", "close_game"])
    engine._check_daily()
    assert engine._daily_after_enter and not fake_daily.made
    engine._enter, engine._daily_after_enter, engine._hwnd = None, False, 42
    engine._daily_request.set()
    engine._check_daily()
    assert fake_daily.made[0].keys == ["events", "close_game"]


def test_daily_jobs_use_their_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, cfg, _ = make_engine(monkeypatch)
    cfg.cook.max_times, cfg.shop.anchor_count, cfg.tea.count = 3, 4, 5
    modes: list[str] = []
    monkeypatch.setattr(engine_mod, "_make_patrol", lambda mode, *_a: modes.append(mode))
    jobs = engine._daily_jobs()
    assert jobs["cook"]().max_times == 3 and jobs["buy_anchor"]().count == 4 and jobs["tea"]().count == 5
    assert jobs["fish"]().config is cfg.fish
    for key in ("coastal", "bazaar_fish", "pond", "gift", "water", "tree", "tree_pickup", "recipe_plan", "value_cook"):
        jobs[key]()
    assert modes == ["coastal", "bazaar", "pond", "gift", "water", "tree", "tree_pickup", "recipe_plan", "value_cook"]
    claims = {"mail", "events", "footprint", "encyclopedia", "bazaar", "redeem", "close_game"}
    assert set(jobs) | claims == set(TASKS)  # 每个任务都有人做


def test_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, cfg, logs = make_engine(monkeypatch)
    now = ["06:00"]
    monkeypatch.setattr(engine_mod.time, "strftime", lambda _f: now[0])
    asked: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(engine, "daily", lambda name, keys: asked.append((name, keys)))
    flow = cfg.flows.items[1]
    flow.timed = True
    engine._check_schedule()  # 刚打开的那一分钟不算
    assert not asked
    for minute in ("05:59", "06:00", "06:00", "06:01"):
        now[0] = minute
        engine._check_schedule()
    assert asked == [("海岸巡逻钓鱼", ["coastal"])]  # 一分钟里只开始一次
    engine.status.daily = True
    now[0] = "06:00"
    engine._check_schedule()
    assert len(asked) == 1 and "已经在跑" in logs[-1]
