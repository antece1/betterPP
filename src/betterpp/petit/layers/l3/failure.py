# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only），改动见 petit/__init__.py。
"""How a macro ends short of its goal."""

from __future__ import annotations


class MacroFailed(RuntimeError):
    """A macro stopped short. The message says why, for the task log."""
