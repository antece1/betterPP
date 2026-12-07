"""所有测试共用：日志一律写到临时文件夹，不碰真的 user/logs。"""

import pytest

from betterpp import gui, logfile


@pytest.fixture(autouse=True)
def _temp_log_dir(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    folder = tmp_path_factory.mktemp("logs")
    monkeypatch.setattr(logfile, "LOG_DIR", folder)
    monkeypatch.setattr(gui, "LOG_DIR", folder)
