# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only），改动见 petit/__init__.py。
"""L1 basic operations: observations, operators and commands.

This package exports the protocol (``BasicOps``) and the values crossing it. The adapter
over ``Runtime`` is in ``runtime_adapter``. In a feature's package only its ``wiring`` constructs it.
"""

from .ops import NOT_SENT, REPEAT_INTERVAL, STALE, BasicOps, Command, Observation, Sent, TextHit

__all__ = ["NOT_SENT", "REPEAT_INTERVAL", "STALE", "BasicOps", "Command", "Observation", "Sent",
           "TextHit"]
