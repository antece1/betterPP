"""流程的设置读写，和按流程一项项跑的执行器（daily_runner.DailyOneDragon）。"""

import json
from pathlib import Path

import numpy as np
import pytest

from betterpp import daily
from betterpp.config import AppConfig, DailyConfig, FootprintConfig
from betterpp.daily_runner import DailyOneDragon
from betterpp.flow import PRESETS, TASKS, Flow, FlowTask, load_flows, preset


def test_presets_are_valid() -> None:
    for name, _ in PRESETS:
        keys = [t.key for t in preset(name).tasks]
        assert set(keys) <= set(TASKS) and len(keys) == len(set(keys))


def test_old_daily_settings_move_into_first_flow(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    old = {"mail": False, "redeem": True, "close_game": True, "custom_codes": "ABC"}
    path.write_text(json.dumps({"hotkey_version": 2, "daily": old}), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert cfg.flows.flow.keys() == ["events", "footprint", "encyclopedia", "redeem", "close_game"]
    assert cfg.daily.custom_codes == "ABC"
    # 存一遍再读：顺序、勾选、定时、选着哪套都在
    cfg.flows.items.append(Flow("我的", [FlowTask("cook"), FlowTask("mail", False)], True, "23:30"))
    cfg.flows.current = len(cfg.flows.items) - 1
    cfg.save(path)
    assert AppConfig.load(path).flows == cfg.flows


def test_load_drops_bad_data() -> None:
    raw = {
        "items": [
            "x",
            {"name": " "},
            {
                "name": "A",
                "tasks": [{"key": "mail"}, {"key": "mail"}, {"key": "nope"}, {"key": ["mail"]}, 3],
                "time": "25:00",
                "timed": 1,
            },
        ],
        "current": 9,
    }
    flows = load_flows(raw, None)
    assert flows.items == [Flow("A", [FlowTask("mail", True)])] and flows.current == 0
    assert load_flows({"items": []}, None).flow.name == "日常领奖"


def test_gift_is_added_once_before_endless_tasks() -> None:
    """以前存的「日常领奖」补上送礼：不勾，排在钓不停的前面；去掉以后不再加回来。"""
    tasks = [{"key": "mail"}, {"key": "coastal"}, {"key": "close_game"}]
    raw = {"items": [{"name": "日常领奖", "tasks": tasks}, {"name": "B", "tasks": tasks}]}
    first, other = load_flows(raw, None).items
    assert [(t.key, t.on) for t in first.tasks][:3] == [("mail", True), ("gift", False), ("coastal", True)]
    assert other.find("gift") is None
    assert load_flows({**raw, "gift_added": True}, None).flow.find("gift") is None


def test_keys_from_here_down() -> None:
    flow = Flow("x", [FlowTask("mail"), FlowTask("events", False), FlowTask("cook")])
    assert flow.keys() == ["mail", "cook"] and flow.keys("events") == ["cook"]


class FakeIO:
    def grab(self) -> np.ndarray:
        return np.zeros((720, 1280, 3), np.uint8)

    def restore_clipboard(self) -> None:
        pass


class FakeSink:
    released = 0

    def release_all(self) -> None:
        self.released += 1


class FrameFake:
    """喂 3 帧就做完。"""

    def __init__(self, ok: bool = True) -> None:
        self.done, self.ok, self.frames = False, ok, 0

    def on_frame(self, _frame: np.ndarray) -> None:
        self.frames += 1
        self.done = self.frames >= 3


class LoopFake:
    stop_reason = "背包满了"

    def run(self) -> None: ...

    def summary(self) -> str:
        return "钓到 3 条"


@pytest.fixture
def order(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """领奖的几项换成记顺序的假货。"""
    done: list[str] = []

    def fake(name: str, result: str):
        def claim(self: daily.DailyRoutine) -> bool:
            done.append(name)
            self.last_result = result
            return result == "完成"

        return claim

    monkeypatch.setattr(daily.DailyRoutine, "claim_mail", fake("mail", "完成"))
    monkeypatch.setattr(daily.DailyRoutine, "claim_bazaar_daily", fake("bazaar", "跳过：不在星空街市"))
    monkeypatch.setattr(daily.DailyRoutine, "back_to_world", lambda self: done.append("world") or True)
    return done


def make(keys: list[str], jobs: dict, order: list[str], stop=lambda: False) -> DailyOneDragon:
    return DailyOneDragon(
        DailyConfig(),
        FootprintConfig(),
        FakeIO(),  # type: ignore[arg-type]
        None,
        FakeSink(),  # type: ignore[arg-type]
        should_stop=stop,
        log=lambda _m: None,
        on_redeemed=lambda _c: None,
        close_game=lambda: order.append("close") or True,
        keys=keys,
        jobs=jobs,
        frame_s=0,
    )


def test_runs_in_order_and_closes_game_last(order: list[str]) -> None:
    jobs = {"cook": lambda: FrameFake(), "coastal": lambda: LoopFake(), "tea": lambda: FrameFake(ok=False)}
    run = make(["cook", "close_game", "coastal", "bazaar", "mail", "tea"], jobs, order)
    assert run.run() == {
        "半自动烹饪": "完成",
        "海岸巡逻钓鱼": "结束：背包满了；钓到 3 条",
        "星空街市每日交游": "跳过：不在星空街市",
        "飞件箱": "完成",
        "递茶": "失败：没走完，看上面的日志",
        "关游戏": "完成",
    }
    # 第一项不用回大世界；钓鱼、递茶之前先把前面留下的页面关掉；关游戏最后
    assert order == ["world", "bazaar", "mail", "world", "close"]
    assert run.current == "" and run.sink.released  # type: ignore[attr-defined]


def test_broken_task_does_not_stop_the_rest(order: list[str]) -> None:
    def broken() -> None:
        raise ImportError("onnxruntime")

    results = make(["pond", "mail"], {"pond": broken}, order).run()
    assert results["鱼塘巡逻钓鱼"].startswith("失败：") and results["飞件箱"] == "完成"


def test_stop_in_the_middle(order: list[str]) -> None:
    job = FrameFake()
    run = make(["cook", "mail", "close_game"], {"cook": lambda: job}, order, stop=lambda: job.frames >= 2)
    run.run()
    assert run.stopped and run.results == {} and order == []  # 后面的不做，也不关游戏
