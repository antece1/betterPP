# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""记录和缓存放哪：都在 BetterPP 的 user 文件夹里。"""

from __future__ import annotations

from pathlib import Path

from betterpp.config import user_dir


def data_directory(root: Path | None = None) -> Path:
    del root  # 上游把记录放在程序旁边；这里程序自带的数据是只读的，记录另放
    return user_dir() / "petit"


def cache_path(*parts: str) -> Path:
    return data_directory().joinpath("cache", *parts)
