import json
import sys
from pathlib import Path

import pytest

from betterpp import win32
from betterpp.config import OPTION_FIRST, AppConfig


def test_defaults_pick_first_option() -> None:
    assert AppConfig().auto_dialogue.option_mode == OPTION_FIRST


def test_roundtrip_and_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.auto_dialogue.priority_keywords = ["想看"]
    cfg.save(path)
    text = path.read_text(encoding="utf-8").replace('"window_titles"', '"old_field": 1, "window_titles"')
    path.write_text(text, encoding="utf-8")
    loaded = AppConfig.load(path)
    assert loaded.auto_dialogue.priority_keywords == ["想看"]


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    assert AppConfig.load(tmp_path / "nope.json") == AppConfig()


def test_bad_file_is_backed_up_and_defaults_used(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"capture_interval_ms": 30,', encoding="utf-8")
    cfg, can_save = AppConfig.load_checked(path)
    assert cfg == AppConfig()
    assert can_save  # 已经备份走了，可以保存
    assert len(list(tmp_path.glob("config.json.bad-*"))) == 1
    assert not path.exists()


def test_bom_and_wrong_types(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    text = (
        '{"hotkeys": {"toggle_pick": "F9", "toggle_all": 5}, "capture_interval_ms": "50", '
        '"auto_dialogue": {"advance": "jump", "option_mode": "last", "before_advance_delay_ms": 99999, '
        '"ocr_enabled": 1}}'
    )
    path.write_text("\ufeff" + text, encoding="utf-8")
    cfg = AppConfig.load(path)
    assert cfg.hotkeys.toggle_pick == "F9"
    assert cfg.hotkeys.toggle_all == "F11"  # 5 不是字符串，用默认值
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
    # 打包成 exe 时程序本身就是 sys.executable，只带后面的参数
    assert win32.relaunch_params([r"C:\BetterPP\BetterPP.exe"], frozen=True) == ""
    assert win32.relaunch_params([r"C:\BetterPP\BetterPP.exe", "--start"], frozen=True) == "--start"


def test_user_dir_next_to_exe_when_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    """打包成 exe 时设置放在 exe 旁边；源码运行时放在仓库根目录。"""
    from betterpp import config

    assert config.user_dir() == Path(config.__file__).resolve().parents[2] / "user"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\Apps\BetterPP\BetterPP.exe")
    assert config.user_dir() == Path(r"C:\Apps\BetterPP\user")


def test_defaults_pick_on_with_hotkeys() -> None:
    cfg = AppConfig()
    assert cfg.auto_pick.enabled
    assert cfg.hotkeys.toggle_dialogue == "F10"
    assert cfg.hotkeys.toggle_pick == "F8"
    assert cfg.hotkeys.toggle_all == "F11"
    assert cfg.hotkeys.show_window == "F12"


def test_old_toggle_hotkey_moves_to_dialogue(tmp_path: Path) -> None:
    # 旧版设置只有 toggle_hotkey（开关自动对话）
    path = tmp_path / "config.json"
    path.write_text('{"toggle_hotkey": "Ctrl+F7", "auto_dialogue": {"enabled": false}}', encoding="utf-8")
    cfg = AppConfig.load(path)
    assert cfg.hotkeys.toggle_dialogue == "Ctrl+F7"
    assert cfg.hotkeys.toggle_pick == "F8"
    assert not cfg.auto_dialogue.enabled
    cfg.save(path)
    assert "toggle_hotkey" not in path.read_text(encoding="utf-8")


def test_new_hotkeys_win_over_old_field(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"toggle_hotkey": "F9", "hotkeys": {"toggle_dialogue": ""}}', encoding="utf-8")
    assert AppConfig.load(path).hotkeys.toggle_dialogue == ""


def test_auto_pick_section(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        '{"auto_pick": {"enabled": false, "repress_ms": 1, "blacklist": ["拾取雪球", "拾取石头"]}}', encoding="utf-8"
    )
    cfg = AppConfig.load(path).auto_pick
    assert not cfg.enabled
    assert cfg.repress_ms == 100  # 夹到下限
    assert cfg.blacklist == ["拾取雪球", "拾取石头"]


def test_old_f8_hotkey_does_not_clash_with_pick(tmp_path: Path) -> None:
    # 旧版把自动对话设成了 F8，正好是新版自动拾取的默认热键
    path = tmp_path / "config.json"
    path.write_text('{"toggle_hotkey": "f8"}', encoding="utf-8")
    hk = AppConfig.load(path).hotkeys
    assert (hk.toggle_dialogue, hk.toggle_pick) == ("f8", "")


def test_hotkey_thread_reports_problems_with_labels() -> None:
    # 只构造不启动：不会真的注册热键
    t = win32.HotkeyThread(
        {
            "toggle_dialogue": ("F7", lambda: None),
            "toggle_pick": ("f7", lambda: None),
            "toggle_all": ("K", lambda: None),
            "unused": ("", lambda: None),
        },
        labels={"toggle_dialogue": "自动对话开关"},
    )
    assert t.failures["toggle_pick"] == "和「自动对话开关」的热键重复"
    assert "Ctrl" in t.failures["toggle_all"]
    assert "unused" not in t.failures


def test_stop_unstarted_hotkey_thread_returns() -> None:
    win32.HotkeyThread({"a": ("F7", lambda: None)}).stop()


def test_quick_start_section(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"quick_start": {"game_path": "D:/PP/PetitPlanet.exe", "timeout_s": 5, "on_launch": "yes"}}),
        encoding="utf-8",
    )
    cfg = AppConfig.load(path)
    assert cfg.quick_start.game_path == "D:/PP/PetitPlanet.exe"
    assert cfg.quick_start.timeout_s == 60  # 夹到下限
    assert cfg.quick_start.on_launch is False  # 类型不对用默认值
    assert cfg.quick_start.auto_enter is True


def test_footprint_section(tmp_path: Path) -> None:
    assert AppConfig().footprint.after_enter is False
    assert AppConfig().hotkeys.claim_footprint == ""
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"footprint": {"after_enter": True}, "hotkeys": {"claim_footprint": "F7"}}), encoding="utf-8"
    )
    cfg = AppConfig.load(path)
    assert cfg.footprint.after_enter is True
    assert cfg.hotkeys.claim_footprint == "F7"
    cfg.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["footprint"] == {
        "after_enter": True,
        "open_wait_s": 2,
        "card_wait_s": 3,
        "daily_wait_s": 5,
    }


def test_footprint_waits(tmp_path: Path) -> None:
    fp = AppConfig().footprint
    assert (fp.open_wait_s, fp.card_wait_s, fp.daily_wait_s) == (2, 3, 5)
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"footprint": {"open_wait_s": 4, "card_wait_s": 0, "daily_wait_s": 99}}), encoding="utf-8"
    )
    fp = AppConfig.load(path).footprint
    assert (fp.open_wait_s, fp.card_wait_s, fp.daily_wait_s) == (4, 1, 30)  # 超范围的夹到 1~30 秒


def test_log_section(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert (cfg.log.overlay, cfg.log.file, cfg.log.keep_days) == (True, True, 7)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"log": {"overlay": False, "keep_days": 9999}}), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert (cfg.log.overlay, cfg.log.file, cfg.log.keep_days) == (False, True, 365)


def test_pick_long_press(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert (cfg.auto_pick.long_press, cfg.auto_pick.hold_ms) == (True, 1000)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"auto_pick": {"long_press": False, "hold_ms": 50}}), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert (cfg.auto_pick.long_press, cfg.auto_pick.hold_ms) == (False, 200)


def test_cook_section(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert (cfg.cook.max_times, cfg.hotkeys.cook) == (0, "")
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"cook": {"recipe": "tea", "max_times": 5000}}), encoding="utf-8"
    )  # 旧设置里的 recipe 忽略
    cfg = AppConfig.load(path)
    assert cfg.cook.max_times == 999


def test_auto_eat_section(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert (cfg.auto_eat.enabled, cfg.auto_eat.stable_checks, cfg.auto_eat.cooldown_ms) == (True, 2, 3000)
    assert cfg.hotkeys.toggle_eat == ""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"auto_eat": {"enabled": False, "cooldown_ms": 1}}), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert (cfg.auto_eat.enabled, cfg.auto_eat.cooldown_ms) == (False, 500)


def test_auto_broadcast_section(tmp_path: Path) -> None:
    cfg = AppConfig()
    bc = cfg.auto_broadcast
    assert (bc.enabled, bc.stable_checks, bc.interval_ms) == (True, 2, 300)
    assert cfg.hotkeys.toggle_broadcast == ""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"auto_broadcast": {"enabled": False, "interval_ms": 1}}), encoding="utf-8")
    bc = AppConfig.load(path).auto_broadcast
    assert (bc.enabled, bc.interval_ms) == (False, 50)


def test_shop_section(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert cfg.shop.anchor_count == 3 and cfg.hotkeys.buy_anchor == ""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"shop": {"anchor_count": 500}}), encoding="utf-8")
    assert AppConfig.load(path).shop.anchor_count == 99


def test_old_empty_toggle_all_becomes_f11(tmp_path: Path) -> None:
    """0.6.0 及以前存下来的「全部开关」是空的：读的时候改成新默认 F11，存一次以后就不再改（之后清空的就一直空着）。"""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"hotkeys": {"toggle_all": "", "toggle_pick": "F8"}}), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert cfg.hotkeys.toggle_all == "F11" and cfg.hotkeys.show_window == "F12" and cfg.hotkey_version == 2
    cfg.hotkeys.toggle_all = ""  # 用户自己清空
    cfg.save(path)
    assert AppConfig.load(path).hotkeys.toggle_all == ""


def test_old_config_keeps_f11_used_elsewhere(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"hotkeys": {"toggle_all": "", "cook": "F11"}}), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert cfg.hotkeys.toggle_all == "" and cfg.hotkeys.cook == "F11"


@pytest.mark.parametrize(
    "hotkeys",
    [{"toggle_pick": "F11"}, {"toggle_all": 5, "cook": "F11"}],
    ids=["missing", "wrong-type"],
)
def test_old_config_without_toggle_all_does_not_double_f11(tmp_path: Path, hotkeys: dict) -> None:
    """旧设置文件里没有「全部开关」（或者不是字符串）、F11 又给了别的热键：全部开关空着，不跟它撞。"""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"hotkeys": hotkeys}), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert cfg.hotkeys.toggle_all == ""
    assert [k for k, v in vars(cfg.hotkeys).items() if v.upper() == "F11"] != ["toggle_all"]


def test_show_window_left_empty_when_f12_taken(tmp_path: Path) -> None:
    """设置文件里没有「显示 / 收起窗口」、F12 已经给了别的热键：先空着；自己设过的 F12 照旧。"""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"hotkeys": {"cook": "F12"}}), encoding="utf-8")
    assert AppConfig.load(path).hotkeys.show_window == ""
    path.write_text(json.dumps({"toggle_hotkey": "F12"}), encoding="utf-8")  # 最老的设置文件
    cfg = AppConfig.load(path)
    assert (cfg.hotkeys.toggle_dialogue, cfg.hotkeys.show_window) == ("F12", "")
    path.write_text(json.dumps({"hotkeys": {"show_window": "F12"}}), encoding="utf-8")
    assert AppConfig.load(path).hotkeys.show_window == "F12"


def test_overlay_style_section(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert (cfg.log.overlay_background, cfg.log.overlay_font_px) == (True, 16)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"log": {"overlay_background": False, "overlay_font_px": 99}}), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert (cfg.log.overlay_background, cfg.log.overlay_font_px) == (False, 40)


def test_legacy_f11_hotkey_does_not_clash_with_toggle_all(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"toggle_hotkey": "F11"}), encoding="utf-8")
    hk = AppConfig.load(path).hotkeys
    assert hk.toggle_dialogue == "F11" and hk.toggle_all == ""


def test_fish_section(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    cfg = AppConfig.load(path)
    fish = cfg.fish
    assert (fish.max_casts, fish.cast_hold_ms, fish.bite_timeout_s, fish.reel_timeout_s) == (0, 350, 18, 45)
    assert (fish.auto_eat, fish.hdr_safe, cfg.hotkeys.fish) == (True, False, "")
    path.write_text(
        json.dumps({"fish": {"max_casts": -3, "cast_hold_ms": 9000, "bite_timeout_s": 1, "hdr_safe": "yes"}}),
        encoding="utf-8",
    )
    fish = AppConfig.load(path).fish
    assert (fish.max_casts, fish.cast_hold_ms, fish.bite_timeout_s, fish.hdr_safe) == (0, 1500, 8, False)


def test_tea_section(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert cfg.tea.count == 10 and cfg.hotkeys.share_tea == ""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"tea": {"count": 500}}), encoding="utf-8")
    assert AppConfig.load(path).tea.count == 99
    path.write_text(json.dumps({"tea": {"count": 0}}), encoding="utf-8")
    assert AppConfig.load(path).tea.count == 1


def test_music_section(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert (cfg.music.song, cfg.music.speed_percent, cfg.music.repeat) == ("小星星", 100, 1)
    assert cfg.hotkeys.play_music == ""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"music": {"speed_percent": 1000, "repeat": 0}}), encoding="utf-8")
    music = AppConfig.load(path).music
    assert (music.speed_percent, music.repeat) == (300, 1)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("卡农（和弦）", "卡农（和弦长完全版）"),
        ("卡农（长版）", "卡农（和弦长完全版）"),
        ("欢乐颂", "欢乐颂（和弦长完全版）"),
        ("欢乐颂（和弦）", "欢乐颂（和弦长完全版）"),
    ],
)
def test_merged_song_names_move_to_full_version(tmp_path: Path, old: str, new: str) -> None:
    """合并掉的内置曲子：设置里存着旧名字的，读出来就是新名字（不然点演奏会说没有这首）。"""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"music": {"song": old}}, ensure_ascii=False), encoding="utf-8")
    assert AppConfig.load(path).music.song == new


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("We Will Rock You（吉他伴奏）", "We Will Rock You（完全版·吉他伴奏）"),
        ("We Will Rock You（测试慢速完全版·沙锤伴奏）", "We Will Rock You（慢速测试·沙锤伴奏）"),
        ("We Will Rock You（慢速测试完全版·架子鼓伴奏）", "We Will Rock You（慢速测试·架子鼓伴奏）"),
    ],
)
def test_merged_accompaniment_names_move_but_own_song_stays(tmp_path: Path, old: str, new: str) -> None:
    """合并掉的内置伴奏换成新名字；玩家自己放的竖笛曲子名字不动。"""
    path = tmp_path / "config.json"
    raw = {"music": {"song": "We Will Rock You", "accompaniment": old}}
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    music = AppConfig.load(path).music
    assert (music.song, music.accompaniment) == ("We Will Rock You", new)


def test_toggle_log_gets_f11_when_free(tmp_path: Path) -> None:
    """「日志开关」是新加的：设置文件里没有这一项、F11 没被别的热键用就给 F11；被用了就空着；自己设过的照旧。"""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"hotkey_version": 2, "hotkeys": {"toggle_all": "PageUp"}}), encoding="utf-8")
    assert AppConfig.load(path).hotkeys.toggle_log == "F11"
    path.write_text(json.dumps({"hotkey_version": 2, "hotkeys": {"toggle_all": "F11"}}), encoding="utf-8")
    assert AppConfig.load(path).hotkeys.toggle_log == ""
    path.write_text(
        json.dumps({"hotkey_version": 2, "hotkeys": {"toggle_all": "", "toggle_log": ""}}), encoding="utf-8"
    )
    assert AppConfig.load(path).hotkeys.toggle_log == ""


def test_every_instrument_is_remembered(tmp_path) -> None:
    from betterpp.config import AppConfig
    from betterpp.music import INSTRUMENTS

    for name in INSTRUMENTS:
        config = AppConfig()
        config.music.instrument = name
        config.save(tmp_path / "config.json")
        assert AppConfig.load(tmp_path / "config.json").music.instrument == name


def test_tree_settings_round_trip_and_clamp(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.tree.route, cfg.tree.chop_hold_s, cfg.tree.pitch_u = "side_left", 4.25, 0.4
    cfg.save(path)
    assert AppConfig.load(path) == cfg
    path.write_text(
        '{"tree": {"route": "orchard", "chop_hold_s": 99, "pitch_u": 1, "blind_rows": 0, "blind_chop_hold_s": NaN,'
        ' "max_trees": 2.5, "sunrise": "06:00"}}',
        encoding="utf-8",
    )
    tree = AppConfig.load(path).tree
    assert (tree.route, tree.chop_hold_s, tree.pitch_u, tree.blind_rows) == ("forward", 15.0, 1.0, 1)
    assert isinstance(tree.pitch_u, float) and tree.blind_chop_hold_s == 1.5
    assert tree.max_trees == 0 and tree.sunrise == "06:00"


def test_tree_hotkeys_default_empty() -> None:
    hk = AppConfig().hotkeys
    assert hk.chop_trees == "" and hk.pickup_drops == ""


def test_recipe_and_hybrid_settings_round_trip_and_clamp(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.recipes.plan, cfg.recipes.value_fruit, cfg.recipes.max_stars = "天然沙拉*5\n时鱼汤*0", "bred", 2
    cfg.hybrid.layout, cfg.hybrid.layout_rows, cfg.hybrid.layout_cols = ["粉月季", "", "#", ""], 2, 2
    cfg.save(path)
    loaded = AppConfig.load(path)
    assert loaded.recipes == cfg.recipes and loaded.hybrid == cfg.hybrid
    path.write_text(
        '{"recipes": {"max_quality": "rainbow", "max_stars": 9, "plan": 3}, "hybrid": {"rows": 99, "model": "m9"}}',
        encoding="utf-8",
    )
    loaded = AppConfig.load(path)
    assert (loaded.recipes.max_quality, loaded.recipes.max_stars, loaded.recipes.plan) == ("blue", 3, "")
    assert (loaded.hybrid.rows, loaded.hybrid.model) == (15, "m3")


def test_recipe_and_hybrid_hotkeys_default_empty() -> None:
    hk = AppConfig().hotkeys
    assert hk.recipe_plan == hk.value_cook == hk.flower_place == ""
