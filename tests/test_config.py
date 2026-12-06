from pathlib import Path

from betterpp import win32
from betterpp.config import OPTION_FIRST, AppConfig


def test_defaults_pick_first_option() -> None:
    assert AppConfig().auto_dialogue.option_mode == OPTION_FIRST


def test_roundtrip_and_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.auto_dialogue.priority_keywords = ["想看"]
    cfg.save(path)
    text = path.read_text(encoding="utf-8").replace('"toggle_hotkey"', '"old_field": 1, "toggle_hotkey"')
    path.write_text(text, encoding="utf-8")
    loaded = AppConfig.load(path)
    assert loaded.auto_dialogue.priority_keywords == ["想看"]


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    assert AppConfig.load(tmp_path / "nope.json") == AppConfig()


def test_parse_hotkey() -> None:
    assert win32.parse_hotkey("F10") == (0, 0x79)
    assert win32.parse_hotkey("Ctrl+Alt+K") == (0x3, ord("K"))


def test_bad_file_is_backed_up_and_defaults_used(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"toggle_hotkey": "F9",', encoding="utf-8")
    cfg, can_save = AppConfig.load_checked(path)
    assert cfg == AppConfig()
    assert can_save  # 已经备份走了，可以保存
    assert len(list(tmp_path.glob("config.json.bad-*"))) == 1
    assert not path.exists()


def test_bom_and_wrong_types(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    text = (
        '{"toggle_hotkey": "F9", "capture_interval_ms": "50", '
        '"auto_dialogue": {"advance": "jump", "option_mode": "last", "before_advance_delay_ms": 99999, '
        '"ocr_enabled": 1}}'
    )
    path.write_text("\ufeff" + text, encoding="utf-8")
    cfg = AppConfig.load(path)
    assert cfg.toggle_hotkey == "F9"
    assert cfg.capture_interval_ms == 50  # 字符串 "50" 不认，用默认值
    assert cfg.auto_dialogue.advance == "space"  # 不认识的取值用默认值
    assert cfg.auto_dialogue.option_mode == "last"
    assert cfg.auto_dialogue.before_advance_delay_ms == 3000  # 夹到上限
    assert cfg.auto_dialogue.ocr_enabled is True  # 1 不是 bool，用默认值


def test_null_section(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"auto_dialogue": null}', encoding="utf-8")
    assert AppConfig.load(path) == AppConfig()


def test_relaunch_params_use_module() -> None:
    venv_script = r"C:\x\.venv\Scripts\betterpp"
    assert win32.relaunch_params([venv_script]) == "-m betterpp"
    assert win32.relaunch_params([venv_script, "--nogui"]) == "-m betterpp --nogui"
    assert win32.relaunch_params(["a", "C:\\with space\\"]) == '-m betterpp "C:\\with space\\\\"'
