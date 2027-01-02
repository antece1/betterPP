"""所有测试共用：日志一律写到临时文件夹，渔获统计也是，不碰真的 user 文件夹。"""

import pytest

from betterpp import coastal_watch, gui, logfile


@pytest.fixture(autouse=True)
def _temp_log_dir(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    folder = tmp_path_factory.mktemp("logs")
    monkeypatch.setattr(logfile, "LOG_DIR", folder)
    monkeypatch.setattr(gui, "LOG_DIR", folder)
    monkeypatch.setattr(coastal_watch, "user_dir", lambda: folder / "user")  # 渔获统计
