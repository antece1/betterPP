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
