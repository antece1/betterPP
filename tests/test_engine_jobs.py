"""引擎里跑在自己线程里的两种活：每日一条龙、海岸巡逻 / 绕桥钓鱼。用假的活，只测开始、互斥、停下、收尾。"""

import threading
import time
from typing import ClassVar

import pytest

from betterpp import engine as engine_mod
from betterpp import win32
from betterpp.config import AppConfig
from betterpp.engine import Engine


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

    def __init__(self, config, footprint_config, io, reader, footprint_sink, should_stop, log, on_redeemed, close_game):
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
    assert engine.status.daily and "开始每日一条龙" in logs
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
    assert engine._daily is None and logs[-1] == "正在巡逻钓鱼，先停下再跑每日一条龙"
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
    assert engine._patrol is None and logs[-1] == "不认识的钓鱼方式：lake"


@pytest.mark.parametrize("mode", ["coastal", "bazaar", "pond"])
def test_patrol_options_come_from_config(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """界面上的设置都传到了对应的巡逻钓鱼里。"""
    engine, _, _ = make_engine(monkeypatch)
    fish = engine.config.fish
    fish.patrol_max_catches, fish.no_catch_stop_min, fish.patrol_max_minutes = 7, 15, 90
    fish.cast_strategy, fish.target_quality, fish.pond_turn_at_end = "flick_cast", "gold_only", False
    job = engine_mod._make_patrol(mode, engine.config, object(), lambda: True, lambda _m: None, None)  # type: ignore[arg-type]
    o = job.options  # type: ignore[attr-defined]
    assert (o.max_catches, o.no_catch_stop_min, o.max_minutes) == (7, 15, 90)
    if mode != "bazaar":
        assert job.strategy.key == "flick_cast" and o.target_quality == "gold_only"  # type: ignore[attr-defined]
    if mode == "pond":
        assert not o.turn_at_end
