"""搬来的测试共用：记录写到临时文件夹，不碰真的 user 文件夹。

和上游原文比改了什么：包名；读 resource 的地方换成 betterpp/assets/petit；去掉了要 MaaFramework、网页客户端、
多语言才能跑的那些。
"""

from __future__ import annotations

import os

import pytest

from betterpp import config


@pytest.fixture(scope="session", autouse=True)
def _no_fsync():
    """测试写很多小文件，用完就扔，不用等它们真的落到硬盘上。"""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "fsync", lambda descriptor: None)
        yield


@pytest.fixture(autouse=True)
def _temp_user_dir(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    folder = tmp_path_factory.mktemp("user")
    monkeypatch.setattr("betterpp.petit.runtime_paths.user_dir", lambda: folder)
    assert config.user_dir() != folder
