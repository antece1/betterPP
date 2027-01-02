# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/daily/catalog.py 里用到的部分。代码没改，只把 import 换成了 BetterPP 的。
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

# StarExpress resident recipients (slot 640) & Rider daily limits (slot 598)
STAR_EXPRESS_NPCS: tuple[str, ...] = (
    "蛮蛮",
    "绵朵莉",
    "热贝尔",
    "伊佐奇",
    "云果",
    "多杰朗",
    "萨飞里",
    "纳蕾娜",
    "哈佩诺",
    "缇卡",
    "鹤玉",
)
# Verified resident OCR variant aliases (bidirectional lookup).
# Factual character-name / common OCR typo cross-check only; no external code copied.
# Canonical names match STAR_EXPRESS_NPCS & NPC_GIFT_PREFERENCES above; typo variants
# were cross-checked against public community name lists (dsk1D2A/planet-plugin, Xeraikexier/XerPLANETBot).
RESIDENT_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "萨飞里": ("萨菲里",),
    "绵朵莉": ("棉朵莉",),
    "缇卡": ("媞卡",),
    "热贝尔": ("热贝儿",),
}
# 对话气泡左上肩部说话人名牌胶囊 ROI（1280x720 基准，y=488..540 位于气泡正文 y=535 上沿之上）。
DIALOGUE_SPEAKER_ROI: tuple[int, int, int, int] = (330, 488, 250, 52)
_CJK_SPEAKER_RE = re.compile(r"^[\u4e00-\u9fff]{2,5}$")
_SPEAKER_SENTENCE_PUNCT = frozenset("。！？!?，,、；;…")
_NON_SPEAKER_LABELS = frozenset(
    {
        "请输入",
        "取消",
        "确认",
        "确定",
        "跳过",
        "继续",
        "对话",
        "提示",
        "自动",
        "历史",
        "关闭",
        "返回",
    }
)
KNOWN_RESIDENT_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *STAR_EXPRESS_NPCS,
            "幻雪",
            "巴彦",
            "艾莎莎尼",
            "莫白",
            "格连",
            "墨尔斯",
            "西薇",
            "阿莱",
            "谷多曼",
            *RESIDENT_NAME_ALIASES.keys(),
            *(alias for aliases in RESIDENT_NAME_ALIASES.values() for alias in aliases),
        )
    )
)


def _compact_resident_text(text: str) -> str:
    return "".join(str(text or "").split())


def resident_name_matches_text(text: str, candidate: str) -> bool:
    """Match an OCR label against a resident name candidate (exact substring or >=3-char edge slice)."""
    compact = _compact_resident_text(text)
    target = _compact_resident_text(candidate)
    if not compact or not target:
        return False
    if target.casefold() in compact.casefold():
        return True
    if len(target) >= 3:
        return target[:2] in compact or target[-2:] in compact
    return False


def dialogue_speaker_roi(
    runtime: Any = None,
    *,
    vertical_scale: float | None = None,
    horizontal_scale: float | None = None,
) -> tuple[int, int, int, int]:
    """Return the speaker nameplate ROI adapted to non-16:9 vertical/horizontal capture scales."""
    raw_v = getattr(runtime, "capture_vertical_scale", 1.0) if vertical_scale is None else vertical_scale
    raw_h = getattr(runtime, "capture_horizontal_scale", 1.0) if horizontal_scale is None else horizontal_scale
    try:
        v_scale = max(0.5, min(1.5, float(raw_v)))
    except (TypeError, ValueError):
        v_scale = 1.0
    try:
        h_scale = min(1.0, max(0.4, float(raw_h)))
    except (TypeError, ValueError):
        h_scale = 1.0

    x, y, w, h = DIALOGUE_SPEAKER_ROI
    # 16:9 基准下保持精确常量，避免不必要的坐标抖动。
    if abs(v_scale - 1.0) >= 1e-4:
        pad = 4
        y0 = max(0, min(719, round(720 + (y - 720) * v_scale) - pad))
        y1 = max(y0 + 1, min(720, round(720 + (y + h - 720) * v_scale) + pad))
        y, h = y0, y1 - y0
    if h_scale < 0.999:
        centre = 640.0
        left = max(0, min(1279, round(centre + (x - centre) * h_scale)))
        right = max(left + 1, min(1280, round(centre + (x + w - centre) * h_scale)))
        x, w = left, right - left
    return (x, y, w, h)


def check_dialogue_speaker(
    runtime: Any,
    frame: Any,
    candidates: Sequence[str],
    *,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[Literal["match", "other", "unknown"], str]:
    """校验已开对话气泡左上肩部名牌：明确识别为非目标友邻返回 `other`，OCR 为空/无名牌返回 `unknown`。"""
    ocr_fn = getattr(runtime, "ocr", None)
    if not callable(ocr_fn) or not candidates:
        return ("unknown", "")
    speaker_roi = DIALOGUE_SPEAKER_ROI if roi is None and runtime is None else (roi or dialogue_speaker_roi(runtime))
    hits = ocr_fn(roi=speaker_roi, frame=frame)
    texts = [str(getattr(h, "text", "")).strip() for h in (hits or ()) if str(getattr(h, "text", "")).strip()]
    if not texts:
        return ("unknown", "")
    for text in texts:
        for cand in candidates:
            if resident_name_matches_text(text, cand):
                return ("match", text)
    target_set = {_compact_resident_text(c) for c in candidates if _compact_resident_text(c)}
    for text in texts:
        compact = _compact_resident_text(text)
        for known in KNOWN_RESIDENT_NAMES:
            if known not in target_set and known in compact:
                return ("other", known)
    for text in texts:
        compact = _compact_resident_text(text)
        if any(ch in _SPEAKER_SENTENCE_PUNCT for ch in compact):
            continue
        cleaned = compact.strip("[]【】()（）·:：-—「」『』")
        if cleaned not in _NON_SPEAKER_LABELS and _CJK_SPEAKER_RE.match(cleaned):
            return ("other", cleaned)
    return ("unknown", "")
