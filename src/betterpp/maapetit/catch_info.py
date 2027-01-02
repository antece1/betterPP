# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/fishing_vision.py 里用到的部分。代码没改，只把 import 换成了 BetterPP 的。
from __future__ import annotations

import re
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

import cv2
import numpy as np

from betterpp.maapetit.fish_rarity import (
    ALL_KNOWN_FISH_NAMES,
    CHINESE_FISH_ALIASES,
    ENGLISH_FISH_ALIASES,
    FISH_SPECIES_CHARS,
    normalize_english_ocr_text,
    normalize_fish_lookup_name,
    resolve_truncated_fish_name,
)
from betterpp.maapetit.game_view import scale_bottom_anchored_roi
from betterpp.maapetit.shims import (
    Frame,
    OCRHit,
    app_root,
    capture_original_frame,
    save_image,
)

if TYPE_CHECKING:
    from betterpp.maapetit.daily.exploration import DialogueHit
    from betterpp.maapetit.shims import (
        FishingVisionProtocol,
    )


class _OcrRuntime(Protocol):
    def ocr(
        self,
        *,
        roi: Sequence[int] = ...,
        frame: Frame | None = None,
    ) -> Sequence[OCRHit]: ...


class _CatchOcrRuntime(_OcrRuntime, Protocol):
    @property
    def capture_vertical_scale(self) -> float: ...
    def capture(self) -> Frame: ...
    def log(self, text: str) -> None: ...


class _DialogueSettleRuntime(Protocol):
    @property
    def capture_vertical_scale(self) -> float: ...
    @property
    def stopped(self) -> bool: ...
    def sleep(self, seconds: float) -> None: ...
    def capture(self) -> Frame: ...


class _FinishCatchDialogueRuntime(_CatchOcrRuntime, _DialogueSettleRuntime, Protocol):
    def press_key(self, target: str | int, *, post_delay: float = ...) -> bool: ...


# Left-side item gain toast (1280x720 verified on real catch recordings):
# Circular fish icon sits at x=22..62, y=390..432; bold white fish name starts at x≈69, y≈400.
# Long English names extend farther right than the original Chinese crop.
CATCH_TOAST_ROI = (64, 386, 450, 52)
# Stacked-toast fallback when another gain banner pushes the fish row upward.
CATCH_TOAST_STACK_ROI = (64, 326, 450, 128)
# Cream dialogue text body for first-time / special catch announcements.
DIALOGUE_TEXT_ROI = (370, 540, 530, 128)
CATCH_TOAST_MIN_OCR_SCORE = 0.72
DIALOGUE_CATCH_MIN_OCR_SCORE = 0.65
_BRACKET_NAME_RE = re.compile(r"[「『【《]([^」』】》\s]{2,12})[」』】》]")
_LEADING_PREFIX_RE = re.compile(r"^(?:恭喜)?(?:获得了?|钓到了?|钓上了?|捕获了?|[+＋]\s*\d+)\s*")
_TRAILING_QTY_RE = re.compile(r"\s*(?:[xX×*＋+]\s*\d+|\d+\s*[条尾个只份])+$")
_RADIANT_SUFFIX_RE = re.compile(r"(?:的?焕彩个体|[（(\[【·•\s]+焕彩[）)\]】]?|的?焕彩$).*$")
_SENTENCE_END_RE = re.compile(r"[。！？!][\"'”’」』】》）)]*$")
_CATCH_CLAUSE_CUE_RE = re.compile(r"(?:第一次钓到了|钓到了|钓上了|捕获了|竟然是少见的|是少见的|上钩了|……是)")
_DIALOGUE_TAIL_NAME_RE = re.compile(
    r"(?:第一次钓到了|钓到了|钓上了|捕获了|竟然是少见的|是少见的|……是)[^。！？!\n]{0,32}(?:的|是)([\u4e00-\u9fff]{2,10})[。！？!]"
)
_DIALOGUE_TAIL_NAME_RADIANT_RE = re.compile(
    r"(?:第一次钓到了|钓到了|钓上了|捕获了|竟然是少见的|是少见的|……是)[^。！？!\n]{0,32}(?:的|是)([\u4e00-\u9fff]{2,10})$"
)
_NON_NAME_CHARS_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9·•\-]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_RADIANT_KEYWORDS = ("焕彩个体", "焕发了新光彩", "焕彩")
_SAFE_LONG_CHINESE_ALIASES: dict[str, str] = {
    alias: target for alias, target in CHINESE_FISH_ALIASES.items() if len(alias) >= 3
}
_ENGLISH_NAMES_PATTERN = "|".join(re.escape(name) for name in sorted(ENGLISH_FISH_ALIASES, key=len, reverse=True))
_ENGLISH_CATCH_NAME_RE = re.compile(
    r"\b(?:my first|caught a radiant variant of|i(?:ve)? (?:just )?caught|"
    r"(?:what a catch|a catch|got you)(?: its)?|its (?:my|the) \d+(?:st|nd|rd|th)) "
    r"(?:(?:a|an|the|\d+) )?(?:rare )?"
    rf"(?P<name>{_ENGLISH_NAMES_PATTERN})\b"
)
_ENGLISH_RADIANT_CATCH_RE = re.compile(r"\b(?:radiant variant|new radiant glow)\b")
_ENGLISH_GAIN_PREFIX_RE = re.compile(r"^(?:obtained|received)\s*:?\s+", re.IGNORECASE)
_ENGLISH_RADIANT_LABEL_RE = re.compile(r"\s*[\[(（]\s*radiant\s*[\])）]\s*$", re.IGNORECASE)
_HARVEST_IGNORE_SUBSTRINGS = (
    "点击",
    "继续",
    "屏幕",
    "空白",
    "背包",
    "力气",
    "工具",
    "食物",
    "烹饪",
    "摇树",
    "新纪录",
    "新记录",
    "尺寸",
    "厘米",
    "图鉴",
    "足迹",
    "经验",
    "首次",
    "第一次",
    "任务",
    "培育",
    "鲜花",
    "焕彩",
    "显示",
    "布景",
    "提示",
    "前往",
    "进度",
    "追踪",
    "委托",
    "广场",
    "商店",
    "对话",
    "聊天",
    "采访",
    "收集",
    "放置",
    "建造",
    "装饰",
)


@dataclass(frozen=True)
class CatchOcrResult:
    """Structured result of fish-catch OCR (species name + radiant `焕彩` flag)."""

    name: str | None = None
    is_radiant: bool = False


def is_radiant_catch_text(texts: Iterable[str]) -> bool:
    """Return True when catch OCR lines indicate a radiant (`焕彩`) individual."""
    lines = list(texts)
    joined = "".join("".join(lines).split()).replace("煥", "焕").replace("發", "发")
    if any(kw in joined for kw in _RADIANT_KEYWORDS):
        return True
    if _ENGLISH_RADIANT_CATCH_RE.search(normalize_english_ocr_text(" ".join(lines))):
        return True
    return any(_ENGLISH_RADIANT_LABEL_RE.search(_TRAILING_QTY_RE.sub("", line)) for line in lines)


def _is_known_fish_name(name: str | None) -> bool:
    return bool(name) and normalize_fish_lookup_name(name) in ALL_KNOWN_FISH_NAMES


def _pick_better_catch_name(current: str | None, candidate: str | None) -> str | None:
    """Prefer a known catalog species over an unverified fallback across pages/frames."""
    if not candidate:
        return current
    if not current:
        return candidate
    if _is_known_fish_name(candidate) and not _is_known_fish_name(current):
        return candidate
    return current


def _match_known_fish_at_tail(text: str) -> str | None:
    """Match an official fish name (or Chinese/OCR/zh-TW alias) anchored at the tail of `text`."""
    body = text.rstrip("。！？!…，,、 \t\r\n\"'”’」』】》）)")
    if len(body) < 2:
        return None
    max_len = min(10, len(body))
    for length in range(max_len, 1, -1):
        norm = normalize_fish_lookup_name(body[-length:])
        if norm in ALL_KNOWN_FISH_NAMES:
            return norm
    return None


def _match_known_fish_in_text(text: str, *, prefer_rightmost: bool = True) -> str | None:
    """Match an official 《星布谷地》 fish name inside `text` (rightmost & longest wins)."""
    if not text:
        return None
    if prefer_rightmost:
        tail_hit = _match_known_fish_at_tail(text)
        if tail_hit is not None:
            return tail_hit
    normalized = normalize_fish_lookup_name(text) if len(text) <= 12 else text
    if normalized in ALL_KNOWN_FISH_NAMES:
        return normalized
    best: tuple[int, int, str] | None = None
    for candidate in ALL_KNOWN_FISH_NAMES:
        pos = text.rfind(candidate) if prefer_rightmost else text.find(candidate)
        if pos < 0:
            continue
        end_pos = pos + len(candidate)
        score = (end_pos, len(candidate), candidate) if prefer_rightmost else (len(candidate), -pos, candidate)
        if best is None or score > best:
            best = score
    for alias, target in _SAFE_LONG_CHINESE_ALIASES.items():
        pos = text.rfind(alias) if prefer_rightmost else text.find(alias)
        if pos < 0:
            continue
        end_pos = pos + len(alias)
        score = (end_pos, len(alias), target) if prefer_rightmost else (len(alias), -pos, target)
        if best is None or score > best:
            best = score
    return best[2] if best is not None else None


def extract_catch_info(
    texts: Iterable[str],
    *,
    dialogue_only: bool = False,
    observed_rarity: str | None = None,
) -> CatchOcrResult:
    """Extract fish species name and radiant (`焕彩`) flag from dialogue or toast OCR lines."""
    lines = [t.strip() for t in texts if t.strip()]
    if not lines:
        return CatchOcrResult()

    is_radiant = is_radiant_catch_text(lines)
    joined = "".join(lines)
    joined_spaced = " ".join(lines)

    if dialogue_only:
        english_match = _ENGLISH_CATCH_NAME_RE.search(normalize_english_ocr_text(joined_spaced))
        if english_match:
            return CatchOcrResult(ENGLISH_FISH_ALIASES[english_match["name"]], is_radiant)

        compact_joined = "".join(joined.split()).replace("煥", "焕").replace("發", "发")
        has_radiant_suffix = _RADIANT_SUFFIX_RE.search(compact_joined) is not None
        core = _RADIANT_SUFFIX_RE.sub("", compact_joined)

        cue_matches = list(_CATCH_CLAUSE_CUE_RE.finditer(compact_joined))
        catch_clause_raw = compact_joined[cue_matches[-1].start() :] if cue_matches else compact_joined
        catch_clause_core = _RADIANT_SUFFIX_RE.sub("", catch_clause_raw)
        has_terminal_punct = bool(_SENTENCE_END_RE.search(catch_clause_raw))
        clause_complete = has_radiant_suffix or has_terminal_punct

        # 1. Bracketed fallback (explicitly delimited, e.g. 「红鲤鱼」).
        bracket_match = _BRACKET_NAME_RE.search(joined_spaced)
        if bracket_match:
            candidate = _NON_NAME_CHARS_RE.sub("", bracket_match.group(1))
            if 2 <= len(candidate) <= 10 and _CJK_RE.search(candidate):
                if not any(bad in candidate for bad in _HARVEST_IGNORE_SUBSTRINGS):
                    return CatchOcrResult(name=normalize_fish_lookup_name(candidate), is_radiant=is_radiant)

        # Mid-typing radiant dialogues already show line 1 ("焕发了新光彩！") while line 2 is still
        # revealing descriptive modifiers ("钓到了难得一见的" / "钓到了会发生" / "钓到了尾巴亮黄色的蓝唐").
        # Wait until the radiant suffix or terminal punctuation appears rather than misreading the prefix.
        if is_radiant and not clause_complete:
            return CatchOcrResult(name=None, is_radiant=True)

        # 2. Exact catalog match on real 《星布谷地》 catch dialogues (handles descriptive modifiers
        #    like "第一次钓到了和海里的鲷鱼有点像的罗非鱼" and "……草鱼的焕彩个体").
        has_catch_cue = bool(cue_matches) or has_radiant_suffix
        if has_catch_cue:
            tail_known = _match_known_fish_at_tail(catch_clause_core)
            if tail_known:
                return CatchOcrResult(name=tail_known, is_radiant=is_radiant)
            if clause_complete:
                known = _match_known_fish_in_text(catch_clause_core, prefer_rightmost=True)
                if known:
                    return CatchOcrResult(name=known, is_radiant=is_radiant)

        if not clause_complete:
            return CatchOcrResult(name=None, is_radiant=is_radiant)

        # 3. Future-species clause-tail fallback for complete descriptive sentences not yet in catalog.
        tail_pattern = _DIALOGUE_TAIL_NAME_RADIANT_RE if has_radiant_suffix else _DIALOGUE_TAIL_NAME_RE
        tail_source = core if has_radiant_suffix else compact_joined
        tail_match = tail_pattern.search(tail_source)
        if tail_match:
            candidate = _NON_NAME_CHARS_RE.sub("", tail_match.group(1))
            if (
                2 <= len(candidate) <= 10
                and _CJK_RE.search(candidate)
                and "的" not in candidate
                and "是" not in candidate
                and not any(bad in candidate for bad in _HARVEST_IGNORE_SUBSTRINGS)
            ):
                return CatchOcrResult(name=normalize_fish_lookup_name(candidate), is_radiant=is_radiant)

        # 4. Short prefix-stripped fallback for complete bare catch sentences without "的/是".
        for raw in lines:
            compact_raw = "".join(raw.split()).replace("煥", "焕").replace("發", "发")
            if _LEADING_PREFIX_RE.search(compact_raw) is None:
                continue
            line_has_radiant_suffix = _RADIANT_SUFFIX_RE.search(compact_raw) is not None
            if not (line_has_radiant_suffix or _SENTENCE_END_RE.search(compact_raw)):
                continue
            cleaned = _RADIANT_SUFFIX_RE.sub("", compact_raw)
            cleaned = _LEADING_PREFIX_RE.sub("", cleaned)
            cleaned = _TRAILING_QTY_RE.sub("", cleaned)
            cleaned = _NON_NAME_CHARS_RE.sub("", cleaned)
            if (
                2 <= len(cleaned) <= 10
                and _CJK_RE.search(cleaned)
                and "的" not in cleaned
                and "是" not in cleaned
                and not any(bad in cleaned for bad in _HARVEST_IGNORE_SUBSTRINGS)
            ):
                return CatchOcrResult(name=normalize_fish_lookup_name(cleaned), is_radiant=is_radiant)
        return CatchOcrResult(name=None, is_radiant=is_radiant)

    # Non-dialogue (left-side gain toast):
    # 1. Exact catalog & alias match across all toast lines (Chinese, zh-TW, English, OCR/wiki aliases).
    cleaned_lines: list[tuple[str, str]] = []
    for raw in lines:
        cleaned = _RADIANT_SUFFIX_RE.sub("", raw)
        cleaned = _LEADING_PREFIX_RE.sub("", cleaned)
        cleaned = _TRAILING_QTY_RE.sub("", cleaned)
        cleaned = _ENGLISH_RADIANT_LABEL_RE.sub("", cleaned)
        cleaned = _ENGLISH_GAIN_PREFIX_RE.sub("", cleaned)
        name = normalize_fish_lookup_name(cleaned)
        if name in ALL_KNOWN_FISH_NAMES:
            return CatchOcrResult(name=name, is_radiant=is_radiant)

        compact = _NON_NAME_CHARS_RE.sub("", cleaned)
        if compact and _CJK_RE.search(compact):
            name = normalize_fish_lookup_name(compact)
            if name in ALL_KNOWN_FISH_NAMES:
                return CatchOcrResult(name=name, is_radiant=is_radiant)
            cleaned_lines.append((raw, compact))

    # 2. Unique truncated catalog match for left/right-clipped toast OCR (e.g. 口鱼 -> 马口鱼, 衫鱼 -> 红衫鱼).
    for raw, cleaned in cleaned_lines:
        if "%" in raw or "％" in raw or any(ch.isdigit() for ch in cleaned):
            continue
        if any(bad in cleaned for bad in _HARVEST_IGNORE_SUBSTRINGS):
            continue
        resolved = resolve_truncated_fish_name(cleaned, observed_rarity=observed_rarity)
        if resolved is not None:
            return CatchOcrResult(name=resolved, is_radiant=is_radiant)

    # 3. Bracketed name fallback (explicitly delimited).
    bracket_match = _BRACKET_NAME_RE.search(joined_spaced)
    if bracket_match:
        candidate = _NON_NAME_CHARS_RE.sub("", bracket_match.group(1))
        if 2 <= len(candidate) <= 10 and _CJK_RE.search(candidate):
            if not any(bad in candidate for bad in _HARVEST_IGNORE_SUBSTRINGS):
                return CatchOcrResult(name=normalize_fish_lookup_name(candidate), is_radiant=is_radiant)

    # 4. Future unlisted aquatic species with explicit quantity suffix (e.g. "花鳉 ×1"),
    #    matching the English catalog-gated policy so stray player/HUD labels ("怪猫柒柒", "睡小觉")
    #    without catalog membership are rejected instead of polluting harvest stats.
    for raw, cleaned in cleaned_lines:
        if "%" in raw or "％" in raw or any(ch.isdigit() for ch in cleaned):
            continue
        if _TRAILING_QTY_RE.search(raw) is None:
            continue
        if not (2 <= len(cleaned) <= 10) or not _CJK_RE.search(cleaned):
            continue
        if not any(ch in FISH_SPECIES_CHARS for ch in cleaned):
            continue
        if any(bad in cleaned for bad in _HARVEST_IGNORE_SUBSTRINGS):
            continue
        return CatchOcrResult(name=normalize_fish_lookup_name(cleaned), is_radiant=is_radiant)
    return CatchOcrResult(name=None, is_radiant=is_radiant)


def score_catch_toast_frame(frame: Frame) -> float:
    """Fast (<0.1ms), rarity-color-invariant score for the left-side fish gain toast (1280x720).

    The toast appears right as the fish is lifted out of the water (~1.7–2.1s *before*
    the bottom-right idle `Tab` HUD returns) and lasts ~0.85–0.95s, so capturing it
    during `run_reel_loop` is essential for reliable fish-name OCR.
    """
    if frame.ndim != 3:
        return 0.0
    h, w = frame.shape[:2]
    if w != 1280 or h != 720:
        return 0.0

    # 1. Crisp left-aligned white text inside the toast text band (x=68..220, y=396..426).
    inner = frame[396:426, 68:220]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    white_mask = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 205)
    white_px = int(white_mask.sum())
    if white_px < 55 or white_px > 2600:
        return 0.0
    if int(white_mask[:, :60].sum()) < 45:
        return 0.0

    # 2. Dark translucent pill behind the text (either darker than above/below, or dark night bg).
    pill_v = cv2.cvtColor(frame[388:434, 66:220], cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    above_v = float(cv2.cvtColor(frame[364:384, 66:220], cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    below_v = float(cv2.cvtColor(frame[438:458, 66:220], cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    pill_bg_v = float(np.percentile(pill_v, 45))
    dark_drop = max(0.0, 0.5 * (above_v + below_v) - pill_bg_v)
    if dark_drop < 10.0 and pill_bg_v > 75.0:
        return 0.0

    # 3. Sharp circular fish-icon badge edge at x=22..64, y=390..432 (rarity-color-invariant).
    icon_gray = cv2.cvtColor(frame[390:432, 22:64], cv2.COLOR_BGR2GRAY)
    edge_px = int((cv2.Canny(icon_gray, 50, 140) > 0).sum())
    if edge_px < 60:
        return 0.0

    return float(min(white_px, 600)) * (1.0 + min(dark_drop, 80.0) / 40.0) + min(edge_px, 250) * 0.5


# Circular fish-icon badge in the left-side gain toast (x=22..64, y=390..432 in 1280x720).
_TOAST_BADGE_CX = 43
_TOAST_BADGE_CY = 411
_TOAST_BADGE_R = 21
_TOAST_BADGE_GY, _TOAST_BADGE_GX = np.ogrid[
    -_TOAST_BADGE_R : _TOAST_BADGE_R + 1,
    -_TOAST_BADGE_R : _TOAST_BADGE_R + 1,
]
_TOAST_BADGE_DIST = np.hypot(_TOAST_BADGE_GX, _TOAST_BADGE_GY)
# Sample the outer badge background annulus (r=14..19), avoiding the inner fish sprite and white border.
_TOAST_BADGE_RING_MASK = (_TOAST_BADGE_DIST >= 14.0) & (_TOAST_BADGE_DIST <= 19.0)


def classify_catch_toast_rarity(
    frame: Frame,
    *,
    center_y: int = _TOAST_BADGE_CY,
) -> tuple[str, tuple[int, int, int] | None]:
    """Classify the left-side fish gain toast badge color into a rarity tier.

    Returns `(rarity, median_bgr)` where `rarity` is one of
    `"gold" | "purple" | "blue" | "green" | "normal" | "unknown"` (fail-closed)
    and `median_bgr` is the `(B, G, R)` median of the badge background annulus
    for offline telemetry verification.
    """
    if frame.ndim != 3:
        return ("unknown", None)
    h, w = frame.shape[:2]
    if w != 1280 or h != 720:
        return ("unknown", None)
    cy = int(center_y)
    cx = _TOAST_BADGE_CX
    r = _TOAST_BADGE_R
    if cy - r < 0 or cy + r >= h or cx - r < 0 or cx + r >= w:
        return ("unknown", None)

    patch = frame[cy - r : cy + r + 1, cx - r : cx + r + 1]
    pts = patch[_TOAST_BADGE_RING_MASK].astype(np.float32)
    if pts.size == 0:
        return ("unknown", None)

    med_b, med_g, med_r = (
        int(round(float(np.median(pts[:, 0])))),
        int(round(float(np.median(pts[:, 1])))),
        int(round(float(np.median(pts[:, 2])))),
    )
    med_bgr = (med_b, med_g, med_r)

    b = pts[:, 0]
    g = pts[:, 1]
    red = pts[:, 2]
    max_c = np.maximum(np.maximum(b, g), red)
    min_c = np.minimum(np.minimum(b, g), red)

    # Consistent with Petit Planet's circular item rarity palette (see `cooking_vision.py`):
    # gold (warm amber/yellow), purple (violet/magenta), blue (sky/azure), green (emerald), normal (neutral grey).
    is_gold = (red - b >= 70.0) & (g - b >= 45.0) & (red >= 150.0) & (g >= 115.0) & (b <= 125.0)
    is_purple = (b - g >= 16.0) & (red - g >= 14.0) & (max_c >= 95.0) & (max_c <= 235.0)
    is_blue = (~is_purple) & (b - red >= 35.0) & (b >= 120.0) & (g >= 80.0) & (b - g >= 8.0)
    is_green = (~is_gold) & (g - red >= 22.0) & (g - b >= 18.0) & (g >= 105.0)
    is_normal = (
        (~is_gold)
        & (~is_purple)
        & (~is_blue)
        & (~is_green)
        & ((max_c - min_c) <= 22.0)
        & (max_c >= 140.0)
        & (max_c <= 238.0)
    )

    ratios = (
        ("gold", float(is_gold.mean())),
        ("purple", float(is_purple.mean())),
        ("blue", float(is_blue.mean())),
        ("green", float(is_green.mean())),
        ("normal", float(is_normal.mean())),
    )
    best_name, best_ratio = max(ratios, key=lambda item: item[1])
    min_req = 0.25 if best_name in ("gold", "purple") else 0.35
    if best_ratio >= min_req:
        return (best_name, med_bgr)
    return ("unknown", med_bgr)


def inspect_catch_toast_rarity(
    toast_frames: Sequence[Frame] = (),
) -> tuple[str | None, tuple[int, int, int] | None]:
    """Return `(rarity, median_bgr)` from the highest-scoring buffered catch toast frame."""
    best_frame: Frame | None = None
    best_score = 0.0
    for frame in toast_frames:
        sc = score_catch_toast_frame(frame)
        if sc > best_score:
            best_score = sc
            best_frame = frame
    if best_frame is None:
        return (None, None)
    return classify_catch_toast_rarity(best_frame)


def filter_catch_ocr_hits(
    hits: Sequence[OCRHit],
    *,
    roi: tuple[int, int, int, int],
    min_score: float = CATCH_TOAST_MIN_OCR_SCORE,
    single_line: bool = True,
) -> list[str]:
    """Filter OCR hits by confidence and text-box geometry, rejecting full-ROI fallback noise."""
    rx, _, rw, rh = roi
    if single_line:
        accepted_single: list[tuple[float, str]] = []
        for hit in hits:
            text = hit.text.strip()
            if not text:
                continue
            score = float(hit.score)
            if score < min_score:
                continue
            bx, _by, bw, bh = hit.box
            # MaaFramework PaddleOCR returns box == full ROI when text detection finds nothing.
            if abs(bw - rw) <= 4 and abs(bh - rh) <= 4 and bh >= 44:
                continue
            if bh < 10 or bh > 46:
                continue
            # Left-side gain toast text is anchored right beside the circular fish icon (x≈67..78);
            # reject mid-screen player/world labels captured by the widened English toast ROI.
            if rw >= 120 and bx > rx + 44:
                continue
            accepted_single.append((score, text))
        accepted_single.sort(key=lambda item: item[0], reverse=True)
        return [text for _, text in accepted_single]

    # Dialogue lines may wrap or split horizontally across color highlights (e.g. teal fish name
    # + brown prose on the same line with 1-3px box jitter). Group into visual rows by vertical
    # center, then sort left-to-right within each row.
    accepted_dialogue: list[tuple[float, int, int, str]] = []
    for hit in hits:
        text = hit.text.strip()
        if not text:
            continue
        score = float(hit.score)
        if score < min_score:
            continue
        bx, by, bw, bh = hit.box
        if abs(bw - rw) <= 4 and abs(bh - rh) <= 4 and bh >= 44:
            continue
        cy = by + bh * 0.5
        accepted_dialogue.append((cy, bx, max(bh, 12), text))

    accepted_dialogue.sort(key=lambda item: (item[0], item[1]))
    rows: list[list[tuple[float, int, int, str]]] = []
    for item in accepted_dialogue:
        cy, _bx, bh, _txt = item
        if rows:
            row_cy = sum(elem[0] for elem in rows[-1]) / len(rows[-1])
            row_tol = max(14.0, 0.6 * min(bh, min(elem[2] for elem in rows[-1])))
            if abs(cy - row_cy) <= row_tol:
                rows[-1].append(item)
                continue
        rows.append([item])

    ordered: list[str] = []
    for row in rows:
        row.sort(key=lambda elem: elem[1])
        ordered.extend(elem[3] for elem in row)
    return ordered


def _read_catch_dialogue(runtime: _CatchOcrRuntime, frame: Frame) -> CatchOcrResult:
    roi = scale_bottom_anchored_roi(
        DIALOGUE_TEXT_ROI,
        runtime.capture_vertical_scale,
        pad_y=4,
    )
    texts = filter_catch_ocr_hits(
        runtime.ocr(roi=roi, frame=frame),
        roi=roi,
        min_score=DIALOGUE_CATCH_MIN_OCR_SCORE,
        single_line=False,
    )
    return extract_catch_info(texts, dialogue_only=True)


DEFAULT_RADIANT_SCREENSHOT_DIR = Path("config/fishing_screenshots")


def radiant_screenshot_dir(value: object) -> Path:
    from betterpp.maapetit.shims import data_directory

    configured = value.strip() if isinstance(value, str) else ""
    directory = Path(configured).expanduser() if configured else DEFAULT_RADIANT_SCREENSHOT_DIR
    return directory if directory.is_absolute() else data_directory(app_root()) / directory


def _save_radiant_screenshot(
    runtime: _CatchOcrRuntime,
    frame: Frame | None,
    directory: Path,
    *,
    mask_uid: bool = True,
    toast: bool = False,
) -> None:
    """Prefer the original game resolution while preserving the matching OCR frame as a fallback."""
    if not isinstance(frame, np.ndarray) or not frame.size:
        return
    controller = None if getattr(runtime, "stopped", False) else getattr(runtime, "controller", None)
    raw = capture_original_frame(controller, frame)
    if raw is not None:
        # Reeling buffers short-lived toasts. By the time OCR runs, the
        # live screen may already show the idle HUD without the catch.
        if not toast or score_catch_toast_frame(cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_AREA)) > 0:
            frame = raw
    try:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = directory / f"{stamp}-{uuid4().hex[:8]}.png"
        save_image(path, frame, full_frame=mask_uid)
    except Exception as exc:
        runtime.log(f"焕彩截图保存失败，继续钓鱼（{type(exc).__name__}）。")
    else:
        runtime.log(f"已保存焕彩截图：{path.name}")


def recognize_catch_info(
    runtime: _CatchOcrRuntime,
    *,
    dialogue_frame: Frame | None = None,
    toast_frames: Sequence[Frame] = (),
    live_fallback: bool = True,
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
) -> CatchOcrResult:
    """Recognize catch text, optionally saving the first frame with a radiant marker."""
    is_radiant = False

    def note_radiant(info: CatchOcrResult, frame: Frame | None, *, toast: bool = False) -> None:
        nonlocal is_radiant
        if info.is_radiant and not is_radiant:
            is_radiant = True
            if screenshot_dir is not None:
                _save_radiant_screenshot(runtime, frame, screenshot_dir, mask_uid=mask_screenshot_uid, toast=toast)

    dialogue_info = _read_catch_dialogue(runtime, dialogue_frame) if dialogue_frame is not None else CatchOcrResult()
    best_name = dialogue_info.name
    note_radiant(dialogue_info, dialogue_frame)
    if _is_known_fish_name(best_name) and (screenshot_dir is None or is_radiant):
        return CatchOcrResult(name=best_name, is_radiant=is_radiant)

    for frame in toast_frames:
        frame_rarity: str | None = None
        if score_catch_toast_frame(frame) > 0.0:
            rarity, _ = classify_catch_toast_rarity(frame)
            if rarity in ("gold", "purple", "normal"):
                frame_rarity = rarity
        t_hits = runtime.ocr(roi=CATCH_TOAST_ROI, frame=frame)
        t_texts = filter_catch_ocr_hits(
            t_hits,
            roi=CATCH_TOAST_ROI,
            min_score=CATCH_TOAST_MIN_OCR_SCORE,
            single_line=True,
        )
        info = extract_catch_info(t_texts, observed_rarity=frame_rarity)
        note_radiant(info, frame, toast=True)
        best_name = _pick_better_catch_name(best_name, info.name)
        if _is_known_fish_name(best_name) and (screenshot_dir is None or is_radiant):
            return CatchOcrResult(name=best_name, is_radiant=is_radiant)

    # Secondary check on wider stacked-toast ROI (top buffered frame only) in case a 2nd item
    # shifted the fish toast upward.
    if toast_frames:
        s_hits = runtime.ocr(roi=CATCH_TOAST_STACK_ROI, frame=toast_frames[0])
        s_texts = filter_catch_ocr_hits(
            s_hits,
            roi=CATCH_TOAST_STACK_ROI,
            min_score=CATCH_TOAST_MIN_OCR_SCORE,
            single_line=True,
        )
        info = extract_catch_info(s_texts)
        note_radiant(info, toast_frames[0], toast=True)
        best_name = _pick_better_catch_name(best_name, info.name)
        if _is_known_fish_name(best_name) and (screenshot_dir is None or is_radiant):
            return CatchOcrResult(name=best_name, is_radiant=is_radiant)

    if live_fallback and best_name is None:
        live = runtime.capture()
        l_hits = runtime.ocr(roi=CATCH_TOAST_ROI, frame=live)
        l_texts = filter_catch_ocr_hits(
            l_hits,
            roi=CATCH_TOAST_ROI,
            min_score=CATCH_TOAST_MIN_OCR_SCORE,
            single_line=True,
        )
        info = extract_catch_info(l_texts)
        note_radiant(info, live, toast=True)
        if _is_known_fish_name(info.name):
            return CatchOcrResult(name=info.name, is_radiant=is_radiant)
    return CatchOcrResult(name=best_name, is_radiant=is_radiant)


def _dialogue_text_changed(
    prev_frame: Frame,
    curr_frame: Frame,
    vertical_scale: float = 1.0,
) -> bool | None:
    """Return True/False when comparing real dialogue ROI pixels, or None for mismatched shapes."""
    if prev_frame.ndim != 3 or curr_frame.ndim != 3 or prev_frame.shape != curr_frame.shape:
        return None
    x, y, w, h = scale_bottom_anchored_roi(DIALOGUE_TEXT_ROI, vertical_scale, pad_y=4)
    fh, fw = curr_frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    diff = np.abs(prev_frame[y0:y1, x0:x1].astype(np.int16) - curr_frame[y0:y1, x0:x1].astype(np.int16))
    return float((diff.max(axis=2) >= 18).mean()) >= 0.0004


def wait_for_catch_dialogue_settle(
    runtime: _DialogueSettleRuntime,
    detect_dialogue: Callable[[Frame], DialogueHit | None],
    frame: Frame,
    hit: DialogueHit | None = None,
    *,
    max_polls: int = 12,
    poll_s: float = 0.18,
) -> tuple[Frame, DialogueHit | None]:
    """Wait until a catch/radiant dialogue finishes typewriter animation before OCRing it."""
    if hit is None:
        hit = detect_dialogue(frame)
    v_scale = runtime.capture_vertical_scale
    stable_streak = 0
    for poll_idx in range(max_polls):
        if hit is None or hit.kind != "typing" or runtime.stopped:
            break
        runtime.sleep(poll_s)
        newer = runtime.capture()
        newer_hit = detect_dialogue(newer)
        if newer_hit is None:
            # Dialogue vanished while waiting (e.g. user dismissed it); keep the last bubble frame.
            hit = None
            break
        changed = _dialogue_text_changed(frame, newer, vertical_scale=v_scale)
        frame, hit = newer, newer_hit
        if hit.kind != "typing":
            break
        if changed is False:
            stable_streak += 1
            if poll_idx >= 2 and stable_streak >= 3:
                break
        elif changed is True:
            stable_streak = 0
    return frame, hit


def finish_catch_dialogue(
    runtime: _FinishCatchDialogueRuntime,
    vision: FishingVisionProtocol,
    detect_dialogue: Callable[[Frame], DialogueHit | None],
    *,
    dialogue_frame: Frame | None = None,
    toast_frames: Sequence[Frame] = (),
    recognize_name: bool = False,
    detect_radiant: bool = False,
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
) -> CatchOcrResult:
    """Read every catch page before dismissing it and return a single catch result without mutating external counters."""
    frame = dialogue_frame if dialogue_frame is not None else runtime.capture()
    hit = detect_dialogue(frame)
    name = None
    radiant = False
    for _ in range(8):
        if runtime.stopped:
            break
        # Wait for two-line catch/radiant typewriter animation to finish (up to ~2.16s).
        frame, hit = wait_for_catch_dialogue_settle(runtime, detect_dialogue, frame, hit)
        if runtime.stopped:
            break
        info = _read_catch_dialogue(runtime, frame)
        name = _pick_better_catch_name(name, info.name)
        if info.is_radiant and not radiant:
            radiant = True
            if screenshot_dir is not None:
                _save_radiant_screenshot(runtime, frame, screenshot_dir, mask_uid=mask_screenshot_uid)

        runtime.press_key("skip", post_delay=0.45)
        if runtime.stopped:
            break
        frame = runtime.capture()
        hit = detect_dialogue(frame)
        if hit is None and not is_idle_hud(vision, frame):
            runtime.sleep(0.35)
            frame = runtime.capture()
            hit = detect_dialogue(frame)
        if hit is None:
            break

    needs_name = recognize_name and (name is None or (bool(toast_frames) and not _is_known_fish_name(name)))
    needs_radiant = (screenshot_dir is not None or detect_radiant) and not radiant and bool(toast_frames)
    if not runtime.stopped and (needs_name or needs_radiant):
        fallback = recognize_catch_info(
            runtime,
            toast_frames=toast_frames,
            live_fallback=(needs_name and name is None),
            screenshot_dir=None if radiant else screenshot_dir,
            mask_screenshot_uid=mask_screenshot_uid,
        )
        name = _pick_better_catch_name(name, fallback.name)
        radiant |= fallback.is_radiant
    if not recognize_name:
        return CatchOcrResult(is_radiant=radiant)
    return CatchOcrResult(name=name, is_radiant=radiant)


def format_harvest_summary(
    counts: Counter[str],
    total_catches: int,
    fish_rarity: dict[str, str] | None = None,
) -> str:
    """Format caught fish counts into a concise human-readable log summary, marking purple/gold fish."""
    if not counts:
        return ""
    from betterpp.maapetit.fish_rarity import resolve_fish_rarity

    rarity_hints = fish_rarity or {}

    def _sort_key(item: tuple[str, int]) -> tuple[int, int]:
        name, cnt = item
        tier = resolve_fish_rarity(name, rarity_hints.get(name))
        rank = 0 if tier == "gold" else (1 if tier == "purple" else 2)
        return (rank, -cnt)

    parts: list[str] = []
    for name, cnt in sorted(counts.items(), key=_sort_key):
        tier = resolve_fish_rarity(name, rarity_hints.get(name))
        badge = "[金]" if tier == "gold" else ("[紫]" if tier == "purple" else "")
        parts.append(f"{name}{badge} ×{cnt}")
    body = "、".join(parts)
    named_total = sum(counts.values())
    if total_catches > named_total:
        return f"{body}（未识别名称 ×{total_catches - named_total}）"
    return body


def is_idle_hud(vision: FishingVisionProtocol, frame: Frame) -> bool:
    """Return True when the bottom-right HUD shows the player is back in idle (not cast/reeling)."""
    if vision.tool_tab_ready and vision.is_tool_visible(frame):
        return True
    if vision.rod_action_ready and vision.is_fishing_rod_equipped(frame):
        return True
    return False


class _ReelToastBuffer:
    """Buffer candidate fish-gain toast frames during the landing animation."""

    def __init__(self, reel_start: float):
        self._reel_start = reel_start
        self._scored: deque[tuple[float, float, Frame]] = deque()
        self._recent: deque[tuple[float, Frame]] = deque()
        self._last_scan_at = -1e9
        self._last_recent_at = -1e9

    @property
    def detected(self) -> bool:
        return bool(self._scored)

    def observe(self, img: Frame, ts: float) -> None:
        if (ts - self._reel_start) < 0.35:
            return
        if (ts - self._last_scan_at) >= 0.14:
            self._last_scan_at = ts
            cutoff = ts - 4.5
            while self._scored and self._scored[0][0] < cutoff:
                self._scored.popleft()
            sc = score_catch_toast_frame(img)
            if sc > 0.0:
                self._scored.append((ts, sc, img))
        if (ts - self._last_recent_at) >= 0.35:
            self._last_recent_at = ts
            cutoff_recent = ts - 3.8
            while self._recent and self._recent[0][0] < cutoff_recent:
                self._recent.popleft()
            self._recent.append((ts, img))

    def select(self, end_ts: float) -> tuple[Frame, ...]:
        if self._scored:
            ranked = sorted(self._scored, key=lambda item: item[1], reverse=True)
            chosen: list[tuple[float, Frame]] = [(ranked[0][0], ranked[0][2])]
            for ts_c, _, fr_c in ranked[1:]:
                if abs(ts_c - chosen[0][0]) >= 0.30:
                    chosen.append((ts_c, fr_c))
                    break
            return tuple(fr for _, fr in chosen)
        if self._recent:
            # Fallback if toast was shifted out of primary row: pick frames near -2.0s and -1.3s.
            chosen_fb: list[Frame] = []
            used_ts: list[float] = []
            for target_dt in (2.0, 1.3):
                target_ts = end_ts - target_dt
                best_ts, best_fr = min(self._recent, key=lambda item: abs(item[0] - target_ts))
                if all(abs(best_ts - prev_t) >= 0.25 for prev_t in used_ts):
                    used_ts.append(best_ts)
                    chosen_fb.append(best_fr)
            return tuple(chosen_fb)
        return ()
