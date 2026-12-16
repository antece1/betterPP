"""开关：几个功能各开各的，开关一个不影响另一个的状态。"""

from betterpp.config import AppConfig
from betterpp.engine import Engine


def make() -> tuple[Engine, AppConfig, list[str]]:
    cfg = AppConfig()
    logs: list[str] = []
    return Engine(cfg, logs.append), cfg, logs


def test_toggle_all() -> None:
    engine, cfg, _ = make()
    engine.toggle_all()  # 有开着的 → 全关
    assert (cfg.auto_dialogue.enabled, cfg.auto_pick.enabled) == (False, False)
    engine.toggle_all()  # 都关着 → 全开
    assert (cfg.auto_dialogue.enabled, cfg.auto_pick.enabled) == (True, True)
    engine.toggle_pick()
    engine.toggle_all()  # 只开着一个 → 全关
    assert (cfg.auto_dialogue.enabled, cfg.auto_pick.enabled) == (False, False)


def test_toggle_pick_does_not_reset_dialogue() -> None:
    engine, _, logs = make()
    engine.toggle_pick()
    assert logs == ["自动拾取：关"]
    assert engine._reset_pick.is_set()
    assert not engine._reset_dialogue.is_set()


def test_toggle_all_only_resets_what_changed() -> None:
    engine, cfg, logs = make()
    cfg.auto_pick.enabled = False
    cfg.auto_catch.enabled = False
    cfg.auto_eat.enabled = False
    cfg.auto_broadcast.enabled = False
    engine.toggle_all()  # 自动对话开着 → 全关：只有自动对话变了
    assert logs == ["自动对话：关"]
    assert engine._reset_dialogue.is_set()
    assert not engine._reset_pick.is_set()


def test_toggle_all_includes_catch() -> None:
    engine, cfg, logs = make()
    engine.toggle_all()  # 全关
    assert not cfg.auto_catch.enabled and engine._reset_catch.is_set()
    engine.toggle_catch()  # 只开跳过新捕获
    engine.toggle_all()  # 有开着的 → 全关
    assert (cfg.auto_dialogue.enabled, cfg.auto_pick.enabled, cfg.auto_catch.enabled) == (False, False, False)
    engine.set_enabled(pick=True)
    assert cfg.auto_pick.enabled and logs[-1] == "自动拾取：开"


def test_shutdown_releases_held_keys_and_left_button(monkeypatch) -> None:
    """退出程序：巡逻钓鱼按着的 W、定点钓鱼按着的左键都要松开（守护线程来不及跑自己的 finally）。"""
    import threading

    from betterpp import win32

    sent: list[object] = []
    monkeypatch.setattr(win32, "_send", lambda *inputs: sent.append(inputs))
    engine = Engine(AppConfig(), lambda _m: None)
    engine._patrol_sink._keys_held.add(0x57)
    engine._fish_sink._left_held = True
    finished = threading.Event()

    class Job(threading.Thread):
        def run(self) -> None:
            engine._patrol_cancel.wait(5)
            finished.set()

    job = Job(daemon=True)
    job.start()
    engine._patrol_thread = job  # type: ignore[assignment]
    engine.shutdown(timeout=2.0)
    assert finished.is_set()  # 等了巡逻线程停下
    assert not engine._patrol_sink._keys_held and not engine._fish_sink._left_held
    assert len(sent) == 2  # 松开 W、松开左键
    assert not engine._patrol_sink._can_send()  # 停下以后不会再按下去
