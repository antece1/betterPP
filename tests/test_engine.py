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
    engine.toggle_all()  # 自动对话开着 → 全关：只有自动对话变了
    assert logs == ["自动对话：关"]
    assert engine._reset_dialogue.is_set()
    assert not engine._reset_pick.is_set()
