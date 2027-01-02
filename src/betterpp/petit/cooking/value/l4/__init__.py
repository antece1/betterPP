# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only），改动见 petit/__init__.py。
"""性价比做饭: one dish from the ingredients whose sale price rounds up the most. ``value_plan`` is the arithmetic, which knows nothing of the
game; ``value_cook`` the task around it: what the bag holds of what may go in, one combination after the other at the stove
(``stove.l4``), and what came of it. What may be used of an ingredient is ``plans.l4.limits``, as in 自动做菜."""
