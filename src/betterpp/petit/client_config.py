# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# 同名文件，里面的实现是 BetterPP 自己的。
"""界面语言和任务参数。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def parse_custom_param(payload: Any, label: str = "参数") -> dict[str, Any]:
    value = json.loads(payload or "{}") if isinstance(payload, str) else payload
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label}必须是对象。")
    return value


def node_action_params(context: Any, name: str) -> dict[str, Any]:
    del context, name  # 画面比例从截图里认，不用另外设置
    return {}


def mxu_config(root: Path) -> dict[str, Any] | None:
    del root
    return {"settings": {"language": "zh-CN"}}  # BetterPP 只有中文界面
