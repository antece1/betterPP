# SPDX-License-Identifier: AGPL-3.0-only
# ruff: noqa: SIM102
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/coastal_vision.py 的 CoastalAdaptiveTracker、segment_open_ocean / detect_fish_shadows 的非模型识别。
# 甩狙倍率那一半在 cast_aim.AimTracker，这里只接着加识鱼灵敏度和海面颜色。
"""海岸巡逻识鱼的在线自适应，和模型用不了时的备用识别（纯 OpenCV）。

灵敏度：很久没看到鱼就把门槛放低一点；瞄准后发现不是鱼、换角度确认不了就收紧，都限制在很小的范围里。
备用识别：海面按颜色分几档认，光线过渡时跟着上一帧的颜色走；鱼影按和周围水的明暗、色相差来找。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import cv2
import numpy as np

from betterpp.cast_aim import AimTracker
from betterpp.fish_aim import PLAYER_SCREEN_CENTER, AimResult, FishShadow

Frame = np.ndarray
MaskBool = np.ndarray

ADAPTIVE_FISH_BRANCHES: tuple[str, ...] = (
    "primary",
    "day_neutral",
    "gold",
    "dusk_chroma",
    "night_rim",
    "ai_fish",
    "ai_gold",
)


@dataclass(frozen=True)
class _CalibBaseline:
    """Coupled ocean-lighting baseline `(v, rb)` used to decay stale sensitivity biases."""

    v: float
    rb: float


@dataclass(frozen=True)
class _VerifyRejectStreak:
    """Consecutive multi-angle verification rejections attributed to a single branch."""

    source: str
    count: int


@dataclass
class _OceanEmaState:
    """Internal cross-frame ocean appearance EMA and static-confirmed anchor envelope."""

    confirmed_frames: int = 0
    ema_b: float = 0.0
    ema_g: float = 0.0
    ema_r: float = 0.0
    ema_v: float = 0.0
    ema_s: float = 0.0
    ema_bg: float = 0.0
    ema_rb: float = 0.0
    ema_b_std: float = 10.0
    ema_g_std: float = 10.0
    ema_r_std: float = 10.0
    ema_v_std: float = 10.0
    ema_bg_std: float = 8.0
    ema_rb_std: float = 10.0
    anchor_v: float = 0.0
    anchor_bg: float = 0.0
    anchor_rb: float = 0.0
    fallback_streak: int = 0
    lost_frames: int = 0
    ema_rescues: int = 0
    last_ocean_mode: str = "init"


class CoastalAdaptiveTracker(AimTracker):
    """Session-scoped online adaptation complementing static coastal optical rules.

    Two strictly bounded closed-loop mechanisms:
    1. **Cross-frame EMA ocean appearance tracking**: Learns the calm interior color
       statistics (BGR, V, B-G, R-B and robust MAD spreads) from statically confirmed
       deep-ocean frames. Only activates as a transitional fallback when all static
       tiers collapse (`area < 20000`), while preserving hard physical rejections
       against glowing blue/pink surf foam, saturated red sand, green reefs/grass,
       and beige inland plazas, and staying bounded within an anchor drift envelope.
    2. **Reticle `hit / miss` closed-loop per-branch sensitivity**: Scales contrast
       thresholds per detection branch within tight safety bounds (`[0.78, 1.35]`,
       `[0.85, 1.35]` for `"gold"`) without ever loosening geometric, hue, surf, or
       shore-attachment guards:
       - Confirmed `on_target_miss` (reticle stayed dashed on candidate) tightens ONLY
         the offending branch and reels back any over-relaxed dry-spell probe.
       - Confirmed `hit_cast` (solid reticle on real fish) gently relaxes prior
         penalties and retains a working loosened probe under dim/low-contrast scenes.
       - Prolonged zero-candidate patrol over confirmed deep ocean gently lowers
         contrast thresholds step-by-step to recover faint fish shadows.
       - Significant lighting transitions automatically decay stale branch biases
         halfway back toward neutral `1.0`.
    """

    MIN_CONFIRM_FRAMES = 3
    MIN_SCALE = 0.78
    GOLD_MIN_SCALE = 0.85
    MAX_SCALE = 1.35

    def __init__(self, calibration_dir: Path | None = None, *, global_scale: float = 1.0) -> None:
        super().__init__(calibration_dir)
        self._ocean = _OceanEmaState()
        self._global_scale: float = float(max(self.MIN_SCALE, min(self.MAX_SCALE, global_scale)))
        self._branch_bias: dict[str, float] = {b: 1.0 for b in ADAPTIVE_FISH_BRANCHES}
        self._hit_count: int = 0
        self._false_positive_count: int = 0
        self.px_per_deg: float | None = None
        self._verify_reject: _VerifyRejectStreak | None = None
        self._last_activity_at: float | None = None
        self._last_relax_at: float | None = None
        self._calib_baseline: _CalibBaseline | None = None

    @property
    def ocean_ready(self) -> bool:
        return self._ocean.confirmed_frames >= self.MIN_CONFIRM_FRAMES

    @property
    def ema_v(self) -> float:
        return self._ocean.ema_v

    @property
    def fallback_streak(self) -> int:
        return self._ocean.fallback_streak

    @property
    def last_ocean_mode(self) -> str:
        return self._ocean.last_ocean_mode

    @property
    def global_scale(self) -> float:
        return self._global_scale

    @property
    def branch_bias(self) -> Mapping[str, float]:
        return MappingProxyType(self._branch_bias)

    @property
    def hit_count(self) -> int:
        return self._hit_count

    @property
    def false_positive_count(self) -> int:
        return self._false_positive_count

    @property
    def verify_reject_streak(self) -> int:
        return self._verify_reject.count if self._verify_reject is not None else 0

    def observe_ai_ocean(self, *, has_ocean: bool) -> None:
        """Record the active AI segmentation ocean mode."""
        self._ocean.last_ocean_mode = "ai_seg" if has_ocean else "ai_lost"

    @staticmethod
    def _robust_stats(arr: Frame) -> tuple[float, float]:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        return med, max(3.0, 1.4826 * mad)

    def _decay_biases_on_lighting_shift(self) -> None:
        ocean = self._ocean
        baseline = self._calib_baseline
        if baseline is None:
            self._calib_baseline = _CalibBaseline(v=ocean.ema_v, rb=ocean.ema_rb)
            return
        if abs(ocean.ema_v - baseline.v) >= 18.0 or abs(ocean.ema_rb - baseline.rb) >= 24.0:
            self._global_scale = round(1.0 + 0.5 * (self._global_scale - 1.0), 4)
            for name in list(self._branch_bias):
                self._branch_bias[name] = round(1.0 + 0.5 * (self._branch_bias[name] - 1.0), 4)
            self._calib_baseline = _CalibBaseline(v=ocean.ema_v, rb=ocean.ema_rb)

    def observe_static_ocean(
        self,
        b: Frame,
        g: Frame,
        r: Frame,
        ss: Frame,
        vv: Frame,
        ocean_mask: Frame,
    ) -> None:
        """Update ocean EMA and reset anchor from a statically confirmed ocean mask."""
        mask_s = ocean_mask[::8, ::8] > 0
        if int(np.count_nonzero(mask_s)) < 300:
            return
        bs = b[::8, ::8][mask_s]
        gs = g[::8, ::8][mask_s]
        rs = r[::8, ::8][mask_s]
        ss_s = ss[::8, ::8][mask_s].astype(np.float32)
        vs = vv[::8, ::8][mask_s].astype(np.float32)
        bgs = bs - gs
        rbs = rs - bs

        med_v, std_v = self._robust_stats(vs)
        if std_v > 32.0:
            return
        med_b, std_b = self._robust_stats(bs)
        med_g, std_g = self._robust_stats(gs)
        med_r, std_r = self._robust_stats(rs)
        med_s = float(np.median(ss_s))
        med_bg, std_bg = self._robust_stats(bgs)
        med_rb, std_rb = self._robust_stats(rbs)

        ocean = self._ocean
        alpha = 1.0 if ocean.confirmed_frames == 0 else max(0.35, 1.0 / float(ocean.confirmed_frames + 1))
        ocean.ema_b = (1.0 - alpha) * ocean.ema_b + alpha * med_b
        ocean.ema_g = (1.0 - alpha) * ocean.ema_g + alpha * med_g
        ocean.ema_r = (1.0 - alpha) * ocean.ema_r + alpha * med_r
        ocean.ema_v = (1.0 - alpha) * ocean.ema_v + alpha * med_v
        ocean.ema_s = (1.0 - alpha) * ocean.ema_s + alpha * med_s
        ocean.ema_bg = (1.0 - alpha) * ocean.ema_bg + alpha * med_bg
        ocean.ema_rb = (1.0 - alpha) * ocean.ema_rb + alpha * med_rb

        ocean.ema_b_std = (1.0 - alpha) * ocean.ema_b_std + alpha * min(24.0, std_b)
        ocean.ema_g_std = (1.0 - alpha) * ocean.ema_g_std + alpha * min(24.0, std_g)
        ocean.ema_r_std = (1.0 - alpha) * ocean.ema_r_std + alpha * min(24.0, std_r)
        ocean.ema_v_std = (1.0 - alpha) * ocean.ema_v_std + alpha * min(24.0, std_v)
        ocean.ema_bg_std = (1.0 - alpha) * ocean.ema_bg_std + alpha * min(18.0, std_bg)
        ocean.ema_rb_std = (1.0 - alpha) * ocean.ema_rb_std + alpha * min(22.0, std_rb)

        ocean.anchor_v = med_v
        ocean.anchor_bg = med_bg
        ocean.anchor_rb = med_rb
        ocean.confirmed_frames += 1
        ocean.fallback_streak = 0
        ocean.lost_frames = 0
        ocean.last_ocean_mode = "static"
        self._decay_biases_on_lighting_shift()

    def observe_ema_ocean(
        self,
        med_b: float,
        med_g: float,
        med_r: float,
        med_v: float,
        med_s: float,
        med_bg: float,
        med_rb: float,
    ) -> None:
        """Gently blend ocean EMA on a validated transitional fallback frame."""
        ocean = self._ocean
        alpha = 0.12
        ocean.ema_b = (1.0 - alpha) * ocean.ema_b + alpha * med_b
        ocean.ema_g = (1.0 - alpha) * ocean.ema_g + alpha * med_g
        ocean.ema_r = (1.0 - alpha) * ocean.ema_r + alpha * med_r
        ocean.ema_v = (1.0 - alpha) * ocean.ema_v + alpha * med_v
        ocean.ema_s = (1.0 - alpha) * ocean.ema_s + alpha * med_s
        ocean.ema_bg = (1.0 - alpha) * ocean.ema_bg + alpha * med_bg
        ocean.ema_rb = (1.0 - alpha) * ocean.ema_rb + alpha * med_rb
        ocean.fallback_streak += 1
        ocean.lost_frames = 0
        ocean.ema_rescues += 1
        ocean.last_ocean_mode = "ema_tracked"
        self._decay_biases_on_lighting_shift()

    def observe_ocean_lost(self) -> None:
        """Record a frame with no valid ocean; reset stale EMA if ocean disappears for long."""
        ocean = self._ocean
        ocean.lost_frames += 1
        ocean.last_ocean_mode = "lost"
        if ocean.lost_frames >= 12:
            ocean.confirmed_frames = 0
            ocean.fallback_streak = 0

    def branch_scale(self, branch: str) -> float:
        """Return effective contrast threshold multiplier for `branch`."""
        raw = self._global_scale * self._branch_bias.get(branch, 1.0)
        lo = self.GOLD_MIN_SCALE if branch == "gold" else self.MIN_SCALE
        return float(max(lo, min(self.MAX_SCALE, raw)))

    def record_patrol_tick(
        self,
        now: float,
        *,
        ocean_ratio: float,
        had_candidates: bool,
    ) -> str | None:
        """Gently relax contrast thresholds after prolonged zero-fish patrol over open ocean."""
        if self._last_activity_at is None:
            self._last_activity_at = now
        if had_candidates or ocean_ratio < 0.06:
            self._last_activity_at = now
            self._last_relax_at = None
            return None
        elapsed = now - self._last_activity_at
        if elapsed < 22.0:
            return None
        if self._last_relax_at is not None and (now - self._last_relax_at) < 14.0:
            return None
        self._last_relax_at = now
        prev = self._global_scale
        changed = False
        if self._global_scale > self.MIN_SCALE + 1e-6:
            self._global_scale = max(self.MIN_SCALE, round(self._global_scale - 0.06, 4))
            changed = True
        for name, bias in list(self._branch_bias.items()):
            if bias > 1.0 + 1e-6:
                self._branch_bias[name] = max(1.0, round(bias - 0.03, 4))
                changed = True
        if changed:
            return (
                f"连续巡逻 {int(elapsed)}s 暂未发现鱼影（海面占比 {ocean_ratio * 100:.0f}%），"
                f"在线自适应微调识鱼灵敏度系数（{prev:.2f} -> {self._global_scale:.2f}）。"
            )
        return None

    def record_verify_result(
        self,
        *,
        verified: bool,
        candidate: FishShadow,
        now: float,
    ) -> str | None:
        """Slightly tighten a branch if multi-angle verification rejects 3 candidates in a row."""
        if verified:
            self._verify_reject = None
            self._last_activity_at = now
            return None
        src = candidate.source
        streak = self._verify_reject
        next_count = streak.count + 1 if streak is not None and streak.source == src else 1
        if next_count < 3:
            self._verify_reject = _VerifyRejectStreak(source=src, count=next_count)
            return None
        self._verify_reject = None
        prev = self.branch_scale(src)
        cur_bias = self._branch_bias.get(src, 1.0)
        self._branch_bias[src] = min(1.30, round(cur_bias + 0.04, 4))
        after = self.branch_scale(src)
        if abs(after - prev) >= 0.01:
            return (
                f"连续 3 次换视角二次确认未命中（疑似水面反光），"
                f"温和收紧 {src} 分支阈值系数（{prev:.2f} -> {after:.2f}）。"
            )
        return None

    def record_aim_outcome(
        self,
        aim_res: AimResult,
        *,
        candidate: FishShadow | None = None,
        now: float,
    ) -> str | None:
        """Update per-branch sensitivity from ground-truth reticle `hit_cast` / `on_target_miss`."""
        notes: list[str] = []
        for r_src in aim_res.rejected_sources:
            self._false_positive_count += 1
            prev_r = self.branch_scale(r_src)
            self._branch_bias[r_src] = min(self.MAX_SCALE, round(self._branch_bias.get(r_src, 1.0) + 0.08, 4))
            after_r = self.branch_scale(r_src)
            if abs(after_r - prev_r) >= 0.01:
                notes.append(f"{r_src}({prev_r:.2f}->{after_r:.2f})")

        src = aim_res.target_source or (candidate.source if candidate is not None else "primary")
        if aim_res.status == "hit_cast":
            self._hit_count += 1
            self._verify_reject = None
            self._last_activity_at = now
            self._last_relax_at = None
            cur_bias = self._branch_bias.get(src, 1.0)
            if cur_bias > 1.0:
                self._branch_bias[src] = max(1.0, round(cur_bias - 0.04, 4))
            if self._global_scale > 1.0:
                self._global_scale = max(1.0, round(self._global_scale - 0.04, 4))
            if notes:
                return f"瞄准过程中剔除误检分支并自动收紧：{', '.join(notes)}。"
            return None

        if aim_res.status == "cancelled" and aim_res.cancel_reason == "on_target_miss":
            self._false_positive_count += 1
            prev = self.branch_scale(src)
            cur_bias = self._branch_bias.get(src, 1.0)
            self._branch_bias[src] = min(self.MAX_SCALE, round(cur_bias + 0.09, 4))
            if self._global_scale < 1.0:
                self._global_scale = min(1.0, round(self._global_scale + 0.05, 4))
            after = self.branch_scale(src)
            if abs(after - prev) >= 0.01:
                return (
                    f"浮标覆盖目标但未亮实心环（确认非真鱼），"
                    f"在线收紧 {src} 分支阈值系数（{prev:.2f} -> {after:.2f}）。"
                )
        return None

    def diagnostic_tag(self) -> str:
        """Compact diagnostic suffix for patrol logs when online adaptation is active."""
        parts: list[str] = []
        if self._ocean.last_ocean_mode == "ema_tracked":
            parts.append(f"EMA海面追踪中(V≈{self._ocean.ema_v:.0f})")
        if abs(self._global_scale - 1.0) >= 0.01:
            parts.append(f"灵敏度系数 {self._global_scale:.2f}")
        if self._hit_count > 0 or self._false_positive_count > 0:
            parts.append(f"闭环命中/误检 {self._hit_count}/{self._false_positive_count}")
        return "，".join(parts)


def _fast_morph_close(mask: Frame, ksize: int) -> Frame:
    """Run large elliptical MORPH_CLOSE at 0.5x resolution (~8x faster than full 720p)."""
    h, w = mask.shape[:2]
    if h < 120 or w < 120 or ksize < 15:
        return cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)),
        )
    hk = max(3, (ksize // 2) | 1)
    small = cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    closed = cv2.morphologyEx(
        small,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hk, hk)),
    )
    return cv2.resize(closed, (w, h), interpolation=cv2.INTER_NEAREST)


def _segment_open_ocean_static(
    b: Frame,
    g: Frame,
    r: Frame,
    hh: Frame,
    ss: Frame,
    vv: Frame,
    r_ratio: Frame,
    fh: int,
    fw: int,
) -> Frame:
    """Static multi-tier coastal ocean segmentation (strict / muted / dusk / bright-dusk / plum)."""

    def _extract_ocean(seed_mask: MaskBool, s_min: int, r_cap: float) -> Frame:
        bg = b - g
        seed_vs = vv[seed_mask]
        seed_bgs = bg[seed_mask]
        if seed_vs.size >= 3000:
            med_v = float(np.median(seed_vs))
            med_bg = float(np.median(seed_bgs))
            v_floor = max(32.0, min(95.0, med_v * 0.65))
            # Reject glowing bioluminescent/electric-blue breaking surf crests that are
            # simultaneously much brighter and far more blue-excessive than calm deep ocean.
            glow_surf = (hh >= 95) & (hh <= 118) & (ss >= 140) & (vv >= med_v + 38.0) & (bg >= med_bg + 16.0)
        else:
            v_floor = 48.0
            glow_surf = np.zeros((fh, fw), dtype=bool)

        if int(np.count_nonzero(glow_surf)) >= 400:
            # Strip tiny 2-6px floating fireflies/starlight dots and isolated bright-rim fish
            # highlights before dilating real glowing surf ribbons (large continuous bands).
            surf_clean = cv2.morphologyEx(
                glow_surf.astype(np.uint8) * 255,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            n_sf, lbl_sf, st_sf, _ = cv2.connectedComponentsWithStats(surf_clean)
            surf_bands = np.zeros_like(surf_clean)
            for s_lbl in range(1, n_sf):
                if st_sf[s_lbl, cv2.CC_STAT_AREA] >= 250:
                    surf_bands[lbl_sf == s_lbl] = 255
            if np.any(surf_bands):
                surf_u8 = cv2.dilate(
                    surf_bands,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                )
                not_surf = surf_u8 == 0
            else:
                not_surf = np.ones((fh, fw), dtype=bool)
        else:
            not_surf = np.ones((fh, fw), dtype=bool)

        core = (
            (hh >= 92) & (hh <= 122) & (ss >= s_min) & (vv >= v_floor) & (r_ratio <= r_cap) & (bg >= 10.0) & not_surf
        ).astype(np.uint8) * 255

        core = cv2.morphologyEx(core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        num, labels, stats, _ = cv2.connectedComponentsWithStats(core)
        ocean = np.zeros_like(core)
        for lbl in range(1, num):
            if stats[lbl, cv2.CC_STAT_AREA] >= 8000:
                ocean[labels == lbl] = 255

        if not np.any(ocean):
            return ocean

        ocean = _fast_morph_close(ocean, 31)
        # Never let MORPH_CLOSE bridge back across glowing surf foam ribbons.
        ocean[~not_surf] = 0

        # Fill enclosed interior holes (fish shadows, reticles, small wave foam / moon spots),
        # but never swallow dark lacy pockets enclosed by glowing surf bands.
        inv = cv2.bitwise_not(ocean)
        num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv)
        for lbl in range(1, num_h):
            if st_h[lbl, cv2.CC_STAT_AREA] <= 28000:
                x, y, bw, bh, _ = st_h[lbl]
                if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                    if float(np.mean(~not_surf[lbl_h == lbl])) < 0.25:
                        ocean[lbl_h == lbl] = 255

        # Reject moonlit teal-blue inland grass (H ~ 94, B-G ~ 11..18, S ~ 198..223 reflecting
        # ambient moonlight red, textured grass blades) under cool night ambient lighting (no
        # sunlit warm sand or sunlit green grass in the surrounding scene), while keeping
        # daytime sunlit turquoise ocean (surrounded by warm golden sand/green grass), genuine
        # deep-blue night ocean (H >= 98, B-G >= 24), and shallow underwater night seagrass
        # (water absorbs red light so S >= 235, R/B <= 0.08).
        num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(ocean)
        suspicious: list[int] = []
        for c_lbl in range(1, num_c):
            if st_c[c_lbl, cv2.CC_STAT_AREA] < 8000:
                continue
            cm = lbl_c == c_lbl
            if float(np.median(hh[cm])) < 98.0 and float(np.median(bg[cm])) < 20.0 and float(np.median(ss[cm])) < 230.0:
                suspicious.append(c_lbl)
        if suspicious:
            hud_m = build_hud_mask(fh, fw)
            non_oc = (ocean == 0) & (hud_m == 0)
            non_oc_n = int(np.count_nonzero(non_oc))
            if non_oc_n >= 120000:
                day_land = non_oc & (((r > b + 15.0) & (vv >= 70.0)) | ((g > b + 15.0) & (vv >= 70.0)))
                if (float(np.count_nonzero(day_land)) / float(non_oc_n)) < 0.25:
                    lap_v = np.abs(cv2.Laplacian(vv, cv2.CV_32F, ksize=3))
                    er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                    for c_lbl in suspicious:
                        cm_u8 = (lbl_c == c_lbl).astype(np.uint8) * 255
                        er = cv2.erode(cm_u8, er_k) > 0
                        if int(np.count_nonzero(er)) >= 500 and float(np.median(lap_v[er])) >= 2.5:
                            ocean[lbl_c == c_lbl] = 0
        return ocean

    # Clear/sunlit/night ocean has high blue purity (R/B <= 0.24, S >= 165). Under snow,
    # overcast mist, or deep-navy twilight, atmospheric haze lifts open-ocean R/B to
    # ~0.27..0.38; fall back to the adaptive muted-ocean pass whenever the strict pass fails
    # to produce a full open-ocean component (avoiding the case where a small 3k-7k px strip
    # satisfied strict_seed yet got discarded by the 8k component filter).
    strict_seed = (hh >= 93) & (hh <= 122) & (ss >= 165) & (vv >= 32) & (r_ratio <= 0.24) & ((b - g) >= 14.0)
    ocean = (
        _extract_ocean(strict_seed, 165, 0.24)
        if int(np.count_nonzero(strict_seed)) >= 3000
        else np.zeros((fh, fw), dtype=np.uint8)
    )
    strict_area = int(np.count_nonzero(ocean))

    # Bright sunlit ocean (median V > 125) has R/B <= 0.24 everywhere in deep water;
    # returning early avoids creeping into bright turquoise shallow reefs (R/B ~ 0.25..0.32).
    # In dark night/overcast ocean (median V <= 125), atmospheric horizon haze often lifts
    # outer deep ocean R/B from ~0.23 nearshore to ~0.26..0.32 offshore while nearshore strict
    # water still exceeds 20k px; allow the muted pass to recover the full deep ocean when it
    # expands the ocean area by >= 2x.
    def _extend_sunlit_teal_shelf(base_ocean: Frame) -> Frame:
        """Geodesically extend bright sunlit open ocean (median V >= 150) into adjacent smooth
        turquoise/cyan-teal nearshore water where daytime coastal fish swim, stopping cleanly
        before surf foam, sand, grass, and darker overcast/night seagrass reefs."""
        if int(np.count_nonzero(base_ocean)) < 12000:
            return base_ocean
        if float(np.median(vv[base_ocean > 0])) < 150.0:
            return base_ocean
        white_foam = ((ss <= 52.0) & (vv >= 168.0)).astype(np.uint8) * 255
        white_foam = cv2.morphologyEx(white_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        not_foam = white_foam == 0
        rg_ratio = r / np.maximum(g, 1.0)
        shelf = (
            (hh >= 78.0)
            & (hh <= 97.0)
            & (ss >= 145.0)
            & (vv >= 118.0)
            & (vv <= 235.0)
            & (r_ratio <= 0.42)
            & (rg_ratio <= 0.37)
            & ((b - g) >= -32.0)
            & ((b - g) <= 22.0)
            & not_foam
        ).astype(np.uint8) * 255
        shelf = cv2.morphologyEx(shelf, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        if int(np.count_nonzero(shelf)) < 4000:
            return base_ocean
        merged = _fast_morph_close(cv2.bitwise_or(base_ocean, shelf), 21)
        merged[~not_foam] = 0
        merged_anchor = cv2.bitwise_or(base_ocean, merged)
        num_s, lbl_s, _, _ = cv2.connectedComponentsWithStats(merged_anchor)
        ext = np.zeros_like(base_ocean)
        for s_lbl in range(1, num_s):
            cm = lbl_s == s_lbl
            if np.any(base_ocean[cm] > 0):
                ext[cm] = 255
        added = (ext > 0) & (base_ocean == 0)
        if int(np.count_nonzero(added)) < 4000:
            return base_ocean
        vv_f = vv.astype(np.float32)
        vv_hf_s = np.abs(vv_f - cv2.GaussianBlur(vv_f, (0, 0), 2.0))
        if float(np.median(vv_hf_s[added])) > 1.45 or float(np.median(vv_f[added])) < 128.0:
            return base_ocean
        inv_s = cv2.bitwise_not(ext)
        nh_s, lh_s, sh_s, _ = cv2.connectedComponentsWithStats(inv_s)
        for h_lbl in range(1, nh_s):
            if sh_s[h_lbl, cv2.CC_STAT_AREA] <= 28000:
                x, y, bw, bh, _ = sh_s[h_lbl]
                if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                    if float(np.mean(~not_foam[lh_s == h_lbl])) < 0.30:
                        ext[lh_s == h_lbl] = 255
        return ext

    strict_med_v = float(np.median(vv[strict_seed])) if strict_area >= 20000 else 0.0
    if strict_area >= 20000 and strict_med_v > 125.0:
        return _extend_sunlit_teal_shelf(ocean)

    muted_seed = (hh >= 93) & (hh <= 122) & (ss >= 140) & (vv >= 32) & (r_ratio <= 0.42) & ((b - g) >= 14.0)
    muted_seed_count = int(np.count_nonzero(muted_seed))
    if muted_seed_count >= max(3000, int(strict_area * 1.6)):
        s_min = max(135, int(np.percentile(ss[muted_seed], 10)) - 10)
        r_cap = min(0.44, float(np.median(r_ratio[muted_seed])) + 0.09)
        muted_ocean = _extract_ocean(muted_seed, s_min, r_cap)
        if int(np.count_nonzero(muted_ocean)) >= max(20000, strict_area * 2):
            return _extend_sunlit_teal_shelf(muted_ocean)
        if strict_area == 0:
            return _extend_sunlit_teal_shelf(muted_ocean)

    # When a dark night/overcast ocean already covers >= 50% of visible water in strict_seed,
    # muted_ocean cannot reach 2x area even if 25-45% of the offshore deep-navy ocean is sliced
    # off by horizon haze (R/B ~ 0.24..0.34). Recover connected dark deep-navy water
    # (V <= strict_med_v + 10) without pulling in brighter nearshore surf/shallow shelves.
    if strict_area >= 20000 and strict_med_v <= 125.0:
        dark_haze_ext = (
            (ocean == 0)
            & (hh >= 100)
            & (hh <= 122)
            & (ss >= 165)
            & (vv >= 32)
            & (vv <= min(105.0, strict_med_v + 10.0))
            & (r_ratio <= 0.34)
            & ((b - g) >= 20.0)
        )
        if int(np.count_nonzero(dark_haze_ext)) >= 25000:
            merged_seed = strict_seed | dark_haze_ext
            r_cap_dh = min(0.36, max(0.30, float(np.median(r_ratio[merged_seed])) + 0.08))
            dh_ocean = _extract_ocean(merged_seed, 165, r_cap_dh)
            if int(np.count_nonzero(dh_ocean)) >= max(strict_area + 25000, int(strict_area * 1.25)):
                return dh_ocean

    # Sunset/dusk fallback: warm magenta/amber sky reflection lifts ocean R/B to 0.60..1.15
    # and drops saturation to 18..110 while deep water remains cool-slate relative to green
    # (B - G >= 4, H >= 95, V in [30, 108]), cleanly separated from red sunset sand (R >> B,
    # B < G), green shallow reef/grass (G >= B), and bright pink/white sunset surf foam.
    if strict_area < 20000:
        dusk_core = (
            (hh >= 95) & (ss >= 14) & (ss <= 155) & (vv >= 30.0) & (vv <= 108.0) & ((b - g) >= 4.0) & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        dusk_foam = ((vv >= 106.0) & (ss <= 135) & ((b - g) >= 0.0)).astype(np.uint8) * 255
        # Remove tiny 2-4px floating firefly/petal specks before dilating real surf foam bands.
        dusk_foam = cv2.morphologyEx(dusk_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        if int(np.count_nonzero(dusk_foam)) >= 200:
            dusk_foam = cv2.dilate(dusk_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            dusk_core[dusk_foam > 0] = 0
        dusk_core = cv2.morphologyEx(dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        num_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dusk_core)
        dusk_ocean = np.zeros_like(dusk_core)
        for lbl in range(1, num_d):
            if st_d[lbl, cv2.CC_STAT_AREA] >= 12000:
                cm = lbl_d == lbl
                # True sunset/dusk water stays distinctly cooler than neutral night sand
                # (median B - G >= 7.5 vs ~6.0 on dark moonlit sand beaches).
                if float(np.median((b - g)[cm])) >= 7.5:
                    dusk_ocean[cm] = 255
        if int(np.count_nonzero(dusk_ocean)) >= max(20000, strict_area * 2):
            dusk_ocean = cv2.morphologyEx(
                dusk_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            dusk_ocean[dusk_foam > 0] = 0
            inv_d = cv2.bitwise_not(dusk_ocean)
            nh_d, lh_d, sh_d, _ = cv2.connectedComponentsWithStats(inv_d)
            for lbl in range(1, nh_d):
                if sh_d[lbl, cv2.CC_STAT_AREA] <= 20000:
                    x, y, bw, bh, _ = sh_d[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(dusk_foam[lh_d == lbl] > 0)) < 0.25:
                            dusk_ocean[lh_d == lbl] = 255
            return dusk_ocean

        # Brighter cool-slate sunset ocean fallback (V up to 128, edge-touching large water body).
        bright_dusk_core = (
            (hh >= 95) & (ss >= 14) & (ss <= 155) & (vv >= 30.0) & (vv <= 128.0) & ((b - g) >= 4.0) & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        bright_foam = ((vv >= 132.0) & (ss <= 125) & ((b - g) >= -4.0)).astype(np.uint8) * 255
        bright_foam = cv2.morphologyEx(
            bright_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(bright_foam)) >= 200:
            bright_foam = cv2.dilate(bright_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            bright_dusk_core[bright_foam > 0] = 0
        bright_dusk_core = cv2.morphologyEx(
            bright_dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_bd, lbl_bd, st_bd, _ = cv2.connectedComponentsWithStats(bright_dusk_core)
        bright_dusk_ocean = np.zeros_like(bright_dusk_core)
        for lbl in range(1, num_bd):
            x, y, bw, bh, area = st_bd[lbl]
            if area >= 20000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
                cm = lbl_bd == lbl
                if float(np.median((b - g)[cm])) >= 7.5:
                    bright_dusk_ocean[cm] = 255
        if int(np.count_nonzero(bright_dusk_ocean)) >= max(25000, strict_area * 2):
            bright_dusk_ocean = cv2.morphologyEx(
                bright_dusk_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            bright_dusk_ocean[bright_foam > 0] = 0
            return bright_dusk_ocean

        # Peak crimson/plum sunset reflection fallback: intense warm sky reflection turns
        # calm deep ocean into muted low-saturation plum/mauve (S in [18, 105], V in [40, 122],
        # |B - G| <= 10, R - B in [-5, 38], R - G in [8, 35], low spatial variance), staying
        # separated from saturated red sunset sand (S >= 120, R - B >= 50), green grass (G > R),
        # and beige inland plazas (G - B >= 15).
        plum_core = (
            (ss >= 18)
            & (ss <= 105)
            & (vv >= 40.0)
            & (vv <= 122.0)
            & ((g - b) <= 10.0)
            & ((b - g) >= -10.0)
            & ((r - b) >= -5.0)
            & ((r - b) <= 38.0)
            & ((r - g) >= 8.0)
            & ((r - g) <= 35.0)
        ).astype(np.uint8) * 255
        plum_foam = ((vv >= 125.0) & (ss <= 120)).astype(np.uint8) * 255
        plum_foam = cv2.morphologyEx(plum_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        if int(np.count_nonzero(plum_foam)) >= 200:
            plum_foam = cv2.dilate(plum_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            plum_core[plum_foam > 0] = 0
        plum_core = cv2.morphologyEx(plum_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        num_p, lbl_p, st_p, _ = cv2.connectedComponentsWithStats(plum_core)
        plum_ocean = np.zeros_like(plum_core)
        for lbl in range(1, num_p):
            x, y, bw, bh, area = st_p[lbl]
            if area >= 25000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
                sub_mask = lbl_p == lbl
                if float(np.std(vv[sub_mask])) <= 22.0:
                    plum_ocean[sub_mask] = 255
        if int(np.count_nonzero(plum_ocean)) >= max(30000, strict_area * 2):
            plum_ocean = cv2.morphologyEx(
                plum_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            plum_ocean[plum_foam > 0] = 0
            inv_p = cv2.bitwise_not(plum_ocean)
            nh_p, lh_p, sh_p, _ = cv2.connectedComponentsWithStats(inv_p)
            for lbl in range(1, nh_p):
                if sh_p[lbl, cv2.CC_STAT_AREA] <= 20000:
                    x, y, bw, bh, _ = sh_p[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(plum_foam[lh_p == lbl] > 0)) < 0.25:
                            plum_ocean[lh_p == lbl] = 255
            return plum_ocean

        # Sunlit morning / shallow tropical-teal coastal ocean fallback: under dawn or
        # tropical coastal lighting, open ocean shifts from deep royal blue (B - G >= 10)
        # into bright turquoise/emerald-teal (H in [78, 96], S >= 140, B - G in [-36, +16])
        # while remaining strongly red-absorbed (R/B <= 0.46, R/G <= 0.43), optically smooth,
        # and bordered by sunlit beach sand and white breaking surf foam — separating true
        # tropical beaches from textured moonlit grass, sunlit lawns, and inland town plazas.
        teal_seed = (
            (hh >= 75.0)
            & (hh <= 96.0)
            & (ss >= 140.0)
            & (vv >= 85.0)
            & (vv <= 235.0)
            & (r_ratio <= 0.48)
            & ((r / np.maximum(g, 1.0)) <= 0.43)
            & ((b - g) >= -38.0)
            & ((b - g) <= 18.0)
        ).astype(np.uint8) * 255
        teal_seed = cv2.morphologyEx(teal_seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        num_t, lbl_t, st_t, _ = cv2.connectedComponentsWithStats(teal_seed)
        if num_t > 1:
            teal_ocean = np.zeros_like(teal_seed)
            vv_hf: Frame | None = None
            beach_masks: tuple[MaskBool, MaskBool, Frame] | None = None
            for lbl in range(1, num_t):
                if st_t[lbl, cv2.CC_STAT_AREA] < 18000:
                    continue
                cm = lbl_t == lbl
                cm_v = vv[cm]
                med_v = float(np.median(cm_v))
                p90_v = float(np.percentile(cm_v, 90))
                if med_v < 100.0 or p90_v < 110.0:
                    continue
                if vv_hf is None:
                    vv_f_t = vv.astype(np.float32)
                    vv_hf = np.abs(vv_f_t - cv2.GaussianBlur(vv_f_t, (0, 0), 2.0))
                med_hf = float(np.median(vv_hf[cm]))
                if beach_masks is None:
                    beach_masks = (
                        (hh >= 6.0) & (hh <= 35.0) & (vv >= 55.0) & ((r - b) >= 15.0),
                        (ss <= 55.0) & (vv >= 160.0),
                        build_hud_mask(fh, fw),
                    )
                wet_sand_all, white_foam_all, hud_t = beach_masks
                cm_u8 = cm.astype(np.uint8) * 255
                border_raw = (cv2.dilate(cm_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0) & (~cm)
                if not np.any(border_raw):
                    continue
                if med_v < 120.0 or p90_v < 134.0:
                    # Lower-luminance warm-morning teal beach requires genuine non-HUD beach sand
                    # and breaking surf foam directly along its border so shaded inland meadows
                    # near corner HUD buttons can never pass.
                    border_clean = border_raw & (hud_t == 0)
                    if int(np.count_nonzero(border_clean)) < 400:
                        continue
                    sand_r = float(np.mean(wet_sand_all[border_clean]))
                    foam_r = float(np.mean(white_foam_all[border_clean]))
                    if sand_r < 0.09 or foam_r < 0.08 or med_hf > 0.70:
                        continue
                else:
                    sand_r = float(np.mean(wet_sand_all[border_raw]))
                    foam_r = float(np.mean(white_foam_all[border_raw]))
                    if sand_r < 0.06 or foam_r < 0.04:
                        continue
                    hf_cap = 1.05 if (sand_r >= 0.12 and foam_r >= 0.08) else 0.78
                    if med_hf > hf_cap:
                        continue
                teal_ocean[cm] = 255
            if int(np.count_nonzero(teal_ocean)) >= 18000:
                teal_ocean = _fast_morph_close(teal_ocean, 31)
                inv_t = cv2.bitwise_not(teal_ocean)
                nh_t, lh_t, sh_t, _ = cv2.connectedComponentsWithStats(inv_t)
                for lbl in range(1, nh_t):
                    if sh_t[lbl, cv2.CC_STAT_AREA] <= 28000:
                        x, y, bw, bh, _ = sh_t[lbl]
                        if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                            teal_ocean[lh_t == lbl] = 255
                return teal_ocean
    return _extend_sunlit_teal_shelf(ocean)


def _extract_ema_tracked_ocean(
    b: Frame,
    g: Frame,
    r: Frame,
    hh: Frame,
    ss: Frame,
    vv: Frame,
    tracker: CoastalAdaptiveTracker,
    *,
    min_area: int = 22000,
) -> Frame | None:
    """Continuity fallback using the session's confirmed ocean EMA during lighting transitions.

    Never overrides successful static tiers; enforces hard anti-surf/anti-sand/anti-grass/
    anti-plaza guardrails, edge-touching large-body calm uniformity, and a bounded anchor
    drift envelope so EMA tracking can bridge dusk/midnight gaps without drifting onto land.
    """
    if not tracker.ocean_ready:
        return None
    ocean = tracker._ocean
    fh, fw = b.shape[:2]
    vf = vv.astype(np.float32)
    bg = b - g
    rb = r - b

    # Hard anti-surf & anti-land physical guardrails (never relaxed by EMA).
    glow_surf = (hh >= 95) & (hh <= 118) & (ss >= 140) & (vf >= ocean.ema_v + 38.0) & (bg >= ocean.ema_bg + 16.0)
    bright_foam = (vf >= max(ocean.ema_v + 34.0, 118.0)) & (ss <= 135)
    foam_u8 = (glow_surf | bright_foam).astype(np.uint8) * 255
    foam_u8 = cv2.morphologyEx(foam_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if int(np.count_nonzero(foam_u8)) >= 200:
        foam_u8 = cv2.dilate(foam_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        not_foam = foam_u8 == 0
    else:
        not_foam = np.ones((fh, fw), dtype=bool)

    not_red_sand = ~((ss >= 115) & (rb >= 40.0))
    not_green_land = (g - b) < 12.0
    not_beige_plaza = ~(((g - b) >= 10.0) & ((r - g) >= 8.0))

    tol_b = max(22.0, min(36.0, 3.2 * ocean.ema_b_std))
    tol_g = max(22.0, min(36.0, 3.2 * ocean.ema_g_std))
    tol_r = max(22.0, min(36.0, 3.2 * ocean.ema_r_std))
    tol_bg = max(16.0, min(28.0, 2.8 * ocean.ema_bg_std))
    tol_rb = max(24.0, min(36.0, 3.0 * ocean.ema_rb_std))

    ema_core = (
        (np.abs(b - ocean.ema_b) <= tol_b)
        & (np.abs(g - ocean.ema_g) <= tol_g)
        & (np.abs(r - ocean.ema_r) <= tol_r)
        & (np.abs(bg - ocean.ema_bg) <= tol_bg)
        & (np.abs(rb - ocean.ema_rb) <= tol_rb)
        & (vf >= max(14.0, ocean.ema_v - 30.0))
        & (vf <= min(235.0, ocean.ema_v + 30.0))
        & not_foam
        & not_red_sand
        & not_green_land
        & not_beige_plaza
    ).astype(np.uint8) * 255

    ema_core = cv2.morphologyEx(ema_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    num_e, lbl_e, st_e, _ = cv2.connectedComponentsWithStats(ema_core)
    ema_ocean = np.zeros_like(ema_core)
    lap_vf: Frame | None = None
    for lbl in range(1, num_e):
        x, y, bw, bh, area = st_e[lbl]
        if area >= 22000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
            sub_mask = lbl_e == lbl
            if float(np.std(vf[sub_mask])) <= 24.0 and float(np.std(bg[sub_mask])) <= 18.0:
                # Reject high-frequency tufted night grass blades under tree/cliff shadows
                # (median |Laplacian(V)| ~ 4.0 vs smooth calm twilight/night water <= 2.0).
                if lap_vf is None:
                    lap_vf = np.abs(cv2.Laplacian(vf, cv2.CV_32F, ksize=3))
                if float(np.median(lap_vf[sub_mask])) <= 3.0:
                    ema_ocean[sub_mask] = 255

    if int(np.count_nonzero(ema_ocean)) < min_area:
        return None

    ema_ocean = cv2.morphologyEx(ema_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    ema_ocean[~not_foam] = 0
    inv_e = cv2.bitwise_not(ema_ocean)
    nh_e, lh_e, sh_e, _ = cv2.connectedComponentsWithStats(inv_e)
    for lbl in range(1, nh_e):
        if sh_e[lbl, cv2.CC_STAT_AREA] <= 22000:
            x, y, bw, bh, _ = sh_e[lbl]
            if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                if float(np.mean(~not_foam[lh_e == lbl])) < 0.25:
                    ema_ocean[lh_e == lbl] = 255

    mask_s = ema_ocean[::8, ::8] > 0
    if int(np.count_nonzero(mask_s)) < 300:
        return None
    new_b = float(np.median(b[::8, ::8][mask_s]))
    new_g = float(np.median(g[::8, ::8][mask_s]))
    new_r = float(np.median(r[::8, ::8][mask_s]))
    new_v = float(np.median(vf[::8, ::8][mask_s]))
    new_s = float(np.median(ss[::8, ::8][mask_s]))
    new_bg = new_b - new_g
    new_rb = new_r - new_b

    # Enforce bounded drift envelope relative to the last static-confirmed ocean anchor.
    if (
        abs(new_v - ocean.anchor_v) > 45.0
        or abs(new_bg - ocean.anchor_bg) > 28.0
        or abs(new_rb - ocean.anchor_rb) > 45.0
    ):
        return None

    tracker.observe_ema_ocean(new_b, new_g, new_r, new_v, new_s, new_bg, new_rb)
    return ema_ocean


def segment_open_ocean_cv(bgr: Frame, *, tracker: CoastalAdaptiveTracker | None = None) -> Frame:
    """Multi-tier OpenCV optical rules + cross-frame EMA tracking（海面分割模型用不了时的备用识别）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    r_ratio = r / np.maximum(b, 1.0)
    fh, fw = bgr.shape[:2]

    ocean = _segment_open_ocean_static(b, g, r, hh, ss, vv, r_ratio, fh, fw)
    if tracker is None:
        return ocean

    static_area = int(np.count_nonzero(ocean))
    if static_area >= 20000:
        tracker.observe_static_ocean(b, g, r, ss, vv, ocean)
        return ocean

    ema_ocean = _extract_ema_tracked_ocean(b, g, r, hh, ss, vv, tracker, min_area=max(22000, static_area * 2))
    if ema_ocean is not None:
        return ema_ocean

    tracker.observe_ocean_lost()
    return ocean


def _masked_local_means(
    fields: tuple[Frame, ...],
    weight: Frame,
    *,
    sigma: float = 30.0,
    scale: int = 4,
) -> tuple[Frame, ...]:
    """Compute smooth masked local Gaussian means for multiple fields sharing one weight mask."""
    h, w = weight.shape[:2]
    sw = max(8, w // scale)
    sh = max(8, h // scale)
    s_small = sigma / float(scale)
    w_small = cv2.resize(weight, (sw, sh), interpolation=cv2.INTER_AREA)
    den = cv2.GaussianBlur(w_small, (0, 0), sigmaX=s_small, sigmaY=s_small)
    den_up = cv2.resize(den, (w, h), interpolation=cv2.INTER_LINEAR)
    valid = den_up > 0.05
    inv_den = np.where(valid, 1.0 / np.maximum(den_up, 1e-4), 0.0)
    results: list[Frame] = []
    for field in fields:
        f_small = cv2.resize(field * weight, (sw, sh), interpolation=cv2.INTER_AREA)
        num = cv2.GaussianBlur(f_small, (0, 0), sigmaX=s_small, sigmaY=s_small)
        num_up = cv2.resize(num, (w, h), interpolation=cv2.INTER_LINEAR)
        results.append(np.where(valid, num_up * inv_den, field))
    return tuple(results)


def _masked_local_mean(
    field: Frame,
    weight: Frame,
    *,
    sigma: float = 30.0,
    scale: int = 4,
) -> Frame:
    """Compute a smooth masked local Gaussian mean via 1/scale downsampling (~10x faster)."""
    return _masked_local_means((field,), weight, sigma=sigma, scale=scale)[0]


_BEACON_THETAS = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
_BEACON_COS = np.cos(_BEACON_THETAS)
_BEACON_SIN = np.sin(_BEACON_THETAS)


def build_hud_mask(h: int, w: int) -> np.ndarray:
    """挡住 1280x720 下不动的界面：顶栏、左上任务追踪、左下 Q/C/Enter、右下 Z/Tab。"""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:90, :] = 255
    hud[:272, :420] = 255
    hud[272:318, :245] = 255
    hud[615:, :215] = 255
    hud[520:, 960:] = 255
    return hud


def _cast_hud_mask(h: int, w: int) -> np.ndarray:
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:90, :] = 255
    hud[633:, :192] = 255
    hud[515:, 1150:] = 255
    return hud


def fish_hud_mask(bgr: np.ndarray) -> np.ndarray:
    """识鱼时挡住的界面：按钮 + 左上任务追踪的暖色字（字是叠在画面上的，字以外的水照常看）。"""
    hud = _cast_hud_mask(*bgr.shape[:2])
    quest = bgr[90:318, :420]
    if quest.size:
        hsv = cv2.cvtColor(quest, cv2.COLOR_BGR2HSV)
        glyphs = cv2.inRange(hsv, (13, 30, 155), (45, 255, 255))
        glyphs[182:, 245:] = 0
        hud[90:318, :420] = cv2.dilate(glyphs, np.ones((5, 7), dtype=np.uint8))
    return hud


def has_nearby_bullseye_beacon(
    hh: np.ndarray,
    ss: np.ndarray,
    vv: np.ndarray,
    cx: float,
    cy: float,
    *,
    search_radius: int = 68,
    min_max_dist: float = 36.0,
    dist_scale: float = 2.45,
) -> bool:
    """(cx, cy) 旁边有没有「寻找友邻」的青色靶心标记（◎）：白点 → 深色圈 → 亮青色外圈。

    靶心旁边带一个黄色小箭头，模型会把它认成金边鱼，用这个把它去掉。
    """
    h, w = vv.shape[:2]
    x0 = max(0, round(cx) - search_radius)
    x1 = min(w, round(cx) + search_radius + 1)
    y0 = max(0, round(cy) - search_radius)
    y1 = min(h, round(cy) + search_radius + 1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return False
    ph = hh[y0:y1, x0:x1]
    ps = ss[y0:y1, x0:x1]
    pv = vv[y0:y1, x0:x1]
    dk = ((pv <= 105.0) & (ps <= 95.0)).astype(np.uint8)
    if int(np.count_nonzero(dk)) < 25:
        return False
    n, _, stats, _ = cv2.connectedComponentsWithStats(dk)
    pw, ph_h = pv.shape[1], pv.shape[0]
    for lbl in range(1, n):
        bx, by, bw, bh, area = (int(v) for v in stats[lbl])
        if area < 35 or area > 480 or bw < 8 or bh < 8 or bw > 28 or bh > 28:
            continue
        if max(bw, bh) / max(1, min(bw, bh)) > 1.45:
            continue
        pcx = bx + bw * 0.5
        pcy = by + bh * 0.5
        pr = max(bw, bh) * 0.5
        beacon_r = pr * 1.85
        if math.hypot((x0 + pcx) - cx, (y0 + pcy) - cy) > max(min_max_dist, beacon_r * dist_scale):
            continue
        cx_i, cy_i = round(pcx), round(pcy)
        center_v = float(np.max(pv[max(0, cy_i - 2) : min(ph_h, cy_i + 3), max(0, cx_i - 2) : min(pw, cx_i + 3)]))
        if center_v < 155.0:
            continue
        rd = max(3.0, pr * 0.68)
        rxd = np.round(pcx + rd * _BEACON_COS).astype(int)
        ryd = np.round(pcy + rd * _BEACON_SIN).astype(int)
        okd = (rxd >= 0) & (rxd < pw) & (ryd >= 0) & (ryd < ph_h)
        if int(okd.sum()) < 14:
            continue
        if float(np.mean((pv[ryd[okd], rxd[okd]] <= 115.0) & (ps[ryd[okd], rxd[okd]] <= 105.0))) < 0.75:
            continue
        for sc in (1.32, 1.50):
            rc = max(6.5, pr * sc)
            rxc = np.round(pcx + rc * _BEACON_COS).astype(int)
            ryc = np.round(pcy + rc * _BEACON_SIN).astype(int)
            okc = (rxc >= 0) & (rxc < pw) & (ryc >= 0) & (ryc < ph_h)
            if int(okc.sum()) < 14:
                continue
            frac = float(
                np.mean(
                    (ph[ryc[okc], rxc[okc]] >= 80.0)
                    & (ph[ryc[okc], rxc[okc]] <= 108.0)
                    & (ps[ryc[okc], rxc[okc]] >= 90.0)
                    & (pv[ryc[okc], rxc[okc]] >= 195.0)
                )
            )
            if frac >= 0.80:
                return True
    return False


def detect_fish_shadows_cv(
    bgr: Frame,
    *,
    ocean: Frame,
    hud: Frame,
    max_y: int = 575,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    tracker: CoastalAdaptiveTracker,
    exclude_xy: tuple[float, float] | None = None,
) -> list[FishShadow]:
    """Legacy multi-branch OpenCV contrast/hue heuristics（鱼影模型用不了时的备用识别）。"""
    h, w = bgr.shape[:2]
    s_pri = tracker.branch_scale("primary")
    s_day = tracker.branch_scale("day_neutral")
    s_gold = tracker.branch_scale("gold")
    s_dusk = tracker.branch_scale("dusk_chroma")
    s_rim = tracker.branch_scale("night_rim")
    if exclude_xy is not None:
        # Mask the active cast reticle & its outer glow halo during aiming so the bright
        # aiming ring on dark night water is never self-detected as a moving fish shadow.
        cv2.ellipse(
            hud,
            (round(exclude_xy[0]), round(exclude_xy[1])),
            (78, 54),
            0.0,
            0.0,
            360.0,
            (255,),
            -1,
        )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0].astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    vv = hsv[:, :, 2].astype(np.float32)

    # Only treat desaturated pixels outside the segmented ocean as shore sand;
    # otherwise emissive pale-gold fish outlines in deep water self-mask as sand.
    sand_like = ((ocean == 0) & (ss <= 85.0) & (vv <= 220.0)).astype(np.uint8) * 255
    sand_like = cv2.morphologyEx(sand_like, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    dist_from_shore = cv2.distanceTransform(ocean, cv2.DIST_L2, 5)
    dist_from_sand = cv2.distanceTransform(cv2.bitwise_not(sand_like), cv2.DIST_L2, 5)

    search = (dist_from_shore >= 8.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search[:105, :] = False
    if max_y < h:
        search[max_y:, :] = False

    # Adaptive local water baseline covering dark night through bright sunlit/moonlit/overcast water.
    r_ratio = r / np.maximum(b, 1.0)
    bg_diff = b - g
    ocean_px = ocean > 0
    ocean_px_s = ocean[::4, ::4] > 0
    if np.any(ocean_px_s):
        ocean_r_med = float(np.median(r_ratio[::4, ::4][ocean_px_s]))
        ocean_v_med = float(np.median(vv[::4, ::4][ocean_px_s]))
        ocean_h_med = float(np.median(hh[::4, ::4][ocean_px_s]))
        ocean_bg_med = float(np.median(bg_diff[::4, ::4][ocean_px_s]))
    else:
        ocean_r_med = float(np.median(r_ratio[ocean_px])) if np.any(ocean_px) else 0.12
        ocean_v_med = float(np.median(vv[ocean_px])) if np.any(ocean_px) else 120.0
        ocean_h_med = float(np.median(hh[ocean_px])) if np.any(ocean_px) else 98.0
        ocean_bg_med = float(np.median(bg_diff[ocean_px])) if np.any(ocean_px) else 20.0
    is_tropical_teal = ocean_h_med < 92.0 and ocean_v_med >= 120.0
    w_r_cap = max(0.20, min(0.46, ocean_r_med + 0.08))
    w_h_min = max(78.0, ocean_h_med - 5.0) if is_tropical_teal else 89.0
    w_f = (ocean_px & (vv >= 28.0) & (vv <= 220.0) & (r_ratio <= w_r_cap) & (hh >= w_h_min) & (hh <= 118.0)).astype(
        np.float32
    )
    if int(np.count_nonzero(w_f)) < 2000 and np.any(ocean_px):
        w_f = ocean_px.astype(np.float32)
    bg_g, bg_v, bg_h = _masked_local_means((g, vv, hh), w_f, sigma=30.0)

    # Bioluminescent / bright cyan breaking surf strips used to reject dark cavities
    # sandwiched inside glowing surf ribbons without harming open-water fish shadows
    # or calm shallow shelves.
    glow_surf_mask = (
        (hh >= 92.0) & (hh <= 122.0) & (ss >= 120.0) & (vv >= max(ocean_v_med + 42.0, 135.0)) & (bg_diff >= 22.0)
    )
    has_glow_surf = ocean_v_med >= 70.0 and int(np.count_nonzero(glow_surf_mask)) >= 300
    glow_ray_thetas = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
    glow_ray_rs = np.arange(8.0, 61.0, 4.0, dtype=np.float32)
    glow_ray_dx = np.outer(np.cos(glow_ray_thetas), glow_ray_rs)
    glow_ray_dy = np.outer(np.sin(glow_ray_thetas), glow_ray_rs)

    def _glow_surf_enclosure(cx_f: float, cy_f: float, bx: int, by: int, bbw: int, bbh: int) -> tuple[float, int]:
        if not has_glow_surf:
            return 0.0, 0
        ex0, ey0 = max(0, bx - 24), max(0, by - 24)
        ex1, ey1 = min(w, bx + bbw + 24), min(h, by + bbh + 24)
        near_ratio = float(np.mean(glow_surf_mask[ey0:ey1, ex0:ex1]))
        if near_ratio < 0.025:
            return near_ratio, 0
        rxs_g = np.clip(np.round(cx_f + glow_ray_dx).astype(int), 0, w - 1)
        rys_g = np.clip(np.round(cy_f + glow_ray_dy).astype(int), 0, h - 1)
        dirs = int(np.count_nonzero(np.any(glow_surf_mask[rys_g, rxs_g], axis=1)))
        return near_ratio, dirs

    g_drop = bg_g - g
    g_rel_drop = g_drop / np.maximum(bg_g, 1.0)
    v_drop = bg_v - vv
    h_shift = hh - bg_h
    dark_scale = float(np.clip(ocean_v_med / 110.0, 0.55, 1.0))
    min_bg_diff = np.maximum(10.0 * dark_scale, 0.17 * bg_v)

    fish_px = (
        search
        & (g_drop >= 8.5 * dark_scale * s_pri)
        & (g_rel_drop >= 0.17 * s_pri)
        & (v_drop >= 7.0 * dark_scale * s_pri)
        & (h_shift >= 2.2)
        & (hh >= 99.0)
        & (hh <= 130.0)
        & ((b - g) >= min_bg_diff)
        & (r >= 2.0)
        & (r_ratio <= 0.44)
    ).astype(np.uint8) * 255

    fish_px = cv2.morphologyEx(fish_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    grouped = cv2.dilate(fish_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)

    # Compute unclipped dark silhouettes across the entire ocean (without shore-distance
    # cropping) so shadows cast from curbs, lampposts, planters, piers, or boulders remain
    # visibly attached to the water boundary instead of getting severed into fake "fish".
    # Use a 16-unit drop threshold and query the candidate's own pixels (`sub_raw`) so gentle
    # reef drop-off brightness gradients near glowing surf don't falsely merge offshore fish.
    unclipped_dark = ocean_px & ((v_drop >= 16.0) | (g_drop >= 16.0))
    _, dark_labels, _, _ = cv2.connectedComponentsWithStats(unclipped_dark.astype(np.uint8))
    shore_edge_mask = dist_from_shore <= 3.0
    shore_touch_cache: dict[int, bool] = {}

    def _is_shore_attached_shadow(
        bx: int,
        by: int,
        bbw: int,
        bbh: int,
        raw_mask: MaskBool,
    ) -> bool:
        patch = dark_labels[by : by + bbh, bx : bx + bbw]
        nonzero = patch[raw_mask & (patch > 0)]
        if nonzero.size == 0:
            return False
        u_lbls, counts = np.unique(nonzero, return_counts=True)
        dom = int(u_lbls[int(np.argmax(counts))])
        cached = shore_touch_cache.get(dom)
        if cached is not None:
            return cached
        attached = int(np.count_nonzero((dark_labels == dom) & shore_edge_mask)) >= 12
        shore_touch_cache[dom] = attached
        return attached

    px0, py0 = player_xy
    ring_thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False, dtype=np.float32)
    ring_cos = np.cos(ring_thetas)
    ring_sin = np.sin(ring_thetas)
    candidates: list[FishShadow] = []
    for lbl in range(1, num):
        x, y, bw, bh, _ = stats[lbl]
        if max(bw, bh) > 200:
            continue
        sub_lbl = labels[y : y + bh, x : x + bw] == lbl
        sub_raw = (fish_px[y : y + bh, x : x + bw] > 0) & sub_lbl
        raw_px = int(np.sum(sub_raw))
        if raw_px < 75 or raw_px > 4500:
            continue
        if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
            continue
        ys, xs = np.nonzero(sub_raw)
        cx = x + float(np.mean(xs))
        cy = y + float(np.mean(ys))
        peak_dg = float(np.percentile(g_drop[y + ys, x + xs], 90))
        peak_rel = float(np.percentile(g_rel_drop[y + ys, x + xs], 90))
        med_dh = float(np.median(h_shift[y + ys, x + xs]))
        if peak_dg < 11.0 * dark_scale * s_pri or peak_rel < 0.22 * s_pri or med_dh < 3.0:
            continue
        # A dark aquatic silhouette cannot sit inside a glowing surf/shallow pocket far
        # brighter than the open ocean itself.
        body_v_vals = vv[y + ys, x + xs]
        body_g_vals = g[y + ys, x + xs]
        body_v_med = float(np.median(body_v_vals))
        if body_v_med > ocean_v_med + 25.0:
            continue
        shore_d = float(dist_from_shore[round(cy), round(cx)])
        if shore_d < 18.0 and med_dh < 4.2:
            continue
        pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
        rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
        rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
        oc_ring = ocean[rys, rxs] > 0
        if float(np.mean(oc_ring)) < 0.50:
            continue
        # True 2D dark-island check against the 360-deg surrounding ocean ring: rejects
        # 1D bright-shallow-to-dark-deep reef drop-off steps and diffuse dark wave troughs
        # where the seaward side of the ring is just as dark or bluer than the candidate.
        ring_v_p25 = float(np.percentile(vv[rys[oc_ring], rxs[oc_ring]], 25))
        ring_g_p25 = float(np.percentile(g[rys[oc_ring], rxs[oc_ring]], 25))
        ring_h_p75 = float(np.percentile(hh[rys[oc_ring], rxs[oc_ring]], 75))
        body_v_dark = float(np.percentile(body_v_vals, 15))
        body_g_dark = float(np.percentile(body_g_vals, 15))
        body_h_med = float(np.median(hh[y + ys, x + xs]))
        if (
            (ring_v_p25 - body_v_med) < 3.5 * s_pri
            or (ring_v_p25 - body_v_dark) < 7.5 * s_pri
            or (ring_g_p25 - body_g_dark) < 6.0 * s_pri
            or (body_h_med - ring_h_p75) < -0.5
        ):
            continue
        # Reject bright-pocket "dark" cavities sandwiched between glowing cyan surf ribbons:
        # a surf trough only appears darker relative to blinding adjacent surf foam (V~160..210),
        # while its own luminance stays at or above calm open ocean (or washed out in saturation),
        # whereas genuine submerged dark fish shadows remain darker than the open ocean itself.
        if has_glow_surf:
            near_glow, glow_dirs = _glow_surf_enclosure(cx, cy, int(x), int(y), int(bw), int(bh))
            if near_glow >= 0.025 and glow_dirs >= 4:
                if body_v_med >= ocean_v_med + 2.0 or (
                    body_v_med >= ocean_v_med - 4.0 and float(np.median(ss[y + ys, x + xs])) < 216.0
                ):
                    continue
        dist = float(np.hypot(cx - px0, cy - py0))
        candidates.append(
            FishShadow(
                cx=cx,
                cy=cy,
                area_px=raw_px,
                peak_contrast=peak_dg,
                box=(int(x), int(y), int(bw), int(bh)),
                dist_to_player=dist,
                source="primary",
            )
        )

    # Secondary branch A: neutral-hue / daytime dark aquatic silhouettes surrounded 360deg
    # by brighter open ocean (including morning/shallow tropical-teal beaches where fish
    # retain the water's turquoise hue while dropping sharply in luminance).
    # Requiring the 25th percentile of the 24-point surrounding ocean ring to remain clearly
    # brighter than the fish body separates real fish islands from wave troughs & shore edges.
    v_rel_drop = v_drop / np.maximum(bg_v, 1.0)
    search_day = (dist_from_shore >= 12.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search_day[:105, :] = False
    if max_y < h:
        search_day[max_y:, :] = False
    dn_h_min = max(78.0, ocean_h_med - 5.0) if is_tropical_teal else 85.0
    dn_bg_min = min(2.0, ocean_bg_med - 14.0) if is_tropical_teal else 2.0
    day_px = (
        search_day
        & (v_drop >= 16.0 * dark_scale * s_day)
        & (v_rel_drop >= 0.15 * s_day)
        & (g_drop >= 10.0 * dark_scale * s_day)
        & (g_rel_drop >= 0.14 * s_day)
        & (hh >= dn_h_min)
        & (hh <= 130.0)
        & (bg_diff >= dn_bg_min)
        & (r_ratio <= 0.48)
    ).astype(np.uint8) * 255
    day_px = cv2.morphologyEx(day_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if int(np.count_nonzero(day_px)) >= 95:
        day_grouped = cv2.dilate(day_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
        d_num, d_labels, d_stats, _ = cv2.connectedComponentsWithStats(day_grouped)
        for lbl in range(1, d_num):
            x, y, bw, bh, _ = d_stats[lbl]
            if max(bw, bh) > 220:
                continue
            sub_lbl = d_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (day_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 95 or raw_px > 5000:
                continue
            if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            body_v = float(np.median(vv[y + ys, x + xs]))
            body_g = float(np.median(g[y + ys, x + xs]))
            pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.65:
                continue
            # Reject shoreline boulders and surf-edge dark pockets enclosed by bright cyan surf.
            if has_glow_surf:
                near_glow_d, glow_dirs_d = _glow_surf_enclosure(cx, cy, int(x), int(y), int(bw), int(bh))
                if near_glow_d >= 0.03 and glow_dirs_d >= 4:
                    continue
            ring_v_p25 = float(np.percentile(vv[rys, rxs], 25))
            ring_g_p25 = float(np.percentile(g[rys, rxs], 25))
            dv25 = ring_v_p25 - body_v
            dg25 = ring_g_p25 - body_g
            min_dg25 = min(20.0 * dark_scale, max(8.0, 0.17 * ring_g_p25)) * s_day
            if (
                dv25 < 22.0 * dark_scale * s_day
                or dg25 < min_dg25
                or (dv25 / max(ring_v_p25, 1.0)) < 0.19 * s_day
                or (dg25 / max(ring_g_p25, 1.0)) < 0.17 * s_day
            ):
                continue
            if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                continue
            dist = float(np.hypot(cx - px0, cy - py0))
            candidates.append(
                FishShadow(
                    cx=cx,
                    cy=cy,
                    area_px=raw_px,
                    peak_contrast=dv25,
                    box=(int(x), int(y), int(bw), int(bh)),
                    dist_to_player=dist,
                    source="day_neutral",
                )
            )

    # Secondary branch B: gold-rimmed high-quality fish silhouettes inside cool deep ocean.
    # Open ocean has B > G >> R (r - b << 0), while an emissive golden rim blended over cool
    # cyan-blue water produces a yellow/chartreuse-gold outline (H in [24, 60], S in [42, 98]
    # median, G >= R) rather than desaturated white sun-glint ripples (S ~ 26..33), red-orange
    # bobber floats (H ~ 13..20, R >> G), or hyper-saturated opaque UI waypoint/buff icons
    # (S > 105, R > G).
    search_gold = (dist_from_shore >= 10.0) & (dist_from_sand >= 50.0) & (hud == 0)
    search_gold[:105, :] = False
    if max_y < h:
        search_gold[max_y:, :] = False
    # Exclude the player's own body and floating yellow overhead nameplate/title directly
    # above player_xy (default (640, 420); nameplate sits around y ~ 285..310) when wading
    # into shallow underwater seagrass surrounded by ocean_mask.
    px_i, py_i = round(px0), round(py0)
    search_gold[
        max(0, py_i - 145) : min(h, py_i + 45),
        max(0, px_i - 48) : min(w, px_i + 48),
    ] = False
    rb_diff = r - b
    gb_diff = g - b
    gold_px = (
        search_gold
        & (
            (
                (hh >= 24.0)
                & (hh <= 60.0)
                & (ss >= 34.0)
                & (vv >= np.maximum(bg_v + 24.0 * s_gold, 115.0))
                & (rb_diff >= 4.0 * s_gold)
                & (gb_diff >= 18.0 * s_gold)
            )
            | (
                (hh >= 45.0)
                & (hh <= 67.0)
                & (ss >= 32.0)
                & (vv >= np.maximum(bg_v + 65.0 * s_gold, 200.0))
                & (rb_diff >= 1.5 * s_gold)
                & (gb_diff >= 28.0 * s_gold)
            )
        )
    ).astype(np.uint8) * 255

    if int(np.count_nonzero(gold_px)) >= 12:
        gold_grouped = cv2.dilate(gold_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
        g_num, g_labels, g_stats, _ = cv2.connectedComponentsWithStats(gold_grouped)
        for lbl in range(1, g_num):
            x, y, bw, bh, _ = g_stats[lbl]
            if max(bw, bh) > 210:
                continue
            sub_lbl = g_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (gold_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 12 or raw_px > 4500:
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            # Player nameplates & shore-edge sparkles sit within ~35px of non-ocean shore/avatar.
            if float(dist_from_shore[round(cy), round(cx)]) < 38.0:
                continue
            med_s = float(np.median(ss[y + ys, x + xs]))
            p90_s = float(np.percentile(ss[y + ys, x + xs], 90))
            if med_s < 35.0 or med_s > 98.0 or p90_s < 46.0:
                continue
            peak_gold = float(np.percentile(rb_diff[y + ys, x + xs], 90))
            peak_gb = float(np.percentile(gb_diff[y + ys, x + xs], 90))
            peak_v = float(np.percentile(vv[y + ys, x + xs], 90))
            ok_classic = peak_gold >= 6.0 * s_gold and peak_gb >= 40.0 * s_gold
            ok_bright_chartreuse = peak_v >= 210.0 and peak_gold >= 2.5 * s_gold and peak_gb >= 32.0 * s_gold
            if not (ok_classic or ok_bright_chartreuse) or peak_gb < peak_gold - 6.0:
                continue
            raw_span = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            if raw_px <= 280 and raw_span <= 38 and has_nearby_bullseye_beacon(hh, ss, vv, cx, cy):
                continue
            pad_r = max(30, int(max(bw, bh) * 0.58) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.85:
                continue
            # Ensure the surrounding ring is genuinely cool blue/cyan water, not warm sunset shore/sand.
            if float(np.median(rb_diff[rys, rxs])) > -18.0:
                continue

            # Merge with an overlapping dark-body fish shadow if both interior and gold rim matched.
            merged = False
            for idx, existing in enumerate(candidates):
                if float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 55.0:
                    ex0, ey0, ebw, ebh = existing.box
                    nx0 = min(ex0, int(x))
                    ny0 = min(ey0, int(y))
                    nx1 = max(ex0 + ebw, int(x + bw))
                    ny1 = max(ey0 + ebh, int(y + bh))
                    candidates[idx] = FishShadow(
                        cx=existing.cx,
                        cy=existing.cy,
                        area_px=existing.area_px + raw_px,
                        peak_contrast=max(existing.peak_contrast, peak_gold),
                        box=(nx0, ny0, nx1 - nx0, ny1 - ny0),
                        dist_to_player=existing.dist_to_player,
                        is_gold=True,
                        source=existing.source,
                    )
                    merged = True
                    break
            if not merged:
                if raw_px < 40:
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=peak_gold,
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        is_gold=True,
                        source="gold",
                    )
                )

    # Secondary branch C: dusk/sunset cool-chroma & plum-contrast fish silhouettes in warm-reflected water.
    # Under dusk/sunset lighting, red/magenta sky reflection mutes the ocean surface
    # (ocean R/B >= 0.48, S ~ 30..95), while underwater fish silhouettes suppress sky glare
    # and stand out as noticeably more saturated, cooler steel-blue islands (`S - bg_S`,
    # `(B - R) - bg_(B - R)`) or darkened cool-contrast shapes against crimson-plum water.
    if ocean_r_med >= 0.48 and int(np.count_nonzero(ocean_px)) >= 15000:
        br = b - r
        w_dusk = (ocean_px & (vv >= 30.0) & (vv <= 125.0)).astype(np.float32)
        if int(np.count_nonzero(w_dusk)) < 2000:
            w_dusk = ocean_px.astype(np.float32)
        bg_s_d = _masked_local_mean(ss, w_dusk, sigma=30.0)
        bg_br_d = _masked_local_mean(br, w_dusk, sigma=30.0)
        s_boost = ss - bg_s_d
        br_boost = br - bg_br_d
        dusk_v_cap = max(105.0, min(160.0, ocean_v_med + 12.0))

        search_dusk = (dist_from_shore >= 10.0) & (hud == 0)
        search_dusk[:95, :] = False
        if max_y < h:
            search_dusk[max_y:, :] = False
        dusk_cool_px = (
            search_dusk
            & (hh >= 97.0)
            & (hh <= 118.0)
            & (ss >= 58.0)
            & (vv >= 40.0)
            & (vv <= dusk_v_cap)
            & (s_boost >= 16.0 * s_dusk)
            & (br_boost >= 7.0 * s_dusk)
            & ((b - g) >= 11.0)
        )
        dusk_dark_px = (
            search_dusk
            & (ocean_r_med >= 0.68)
            & (v_drop >= 10.0 * s_dusk)
            & ((br_boost >= 10.0 * s_dusk) | (v_drop >= 16.0 * s_dusk))
            & (vv >= 30.0)
            & (vv <= 95.0)
            & ((r - b) <= 18.0)
        )
        dusk_px = (dusk_cool_px | dusk_dark_px).astype(np.uint8) * 255
        dusk_px = cv2.morphologyEx(dusk_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if int(np.count_nonzero(dusk_px)) >= 75:
            dusk_grouped = cv2.dilate(dusk_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
            dk_num, dk_labels, dk_stats, _ = cv2.connectedComponentsWithStats(dusk_grouped)
            for lbl in range(1, dk_num):
                x, y, bw, bh, _ = dk_stats[lbl]
                if max(bw, bh) > 200:
                    continue
                sub_raw = (dusk_px[y : y + bh, x : x + bw] > 0) & (dk_labels[y : y + bh, x : x + bw] == lbl)
                raw_px = int(np.sum(sub_raw))
                if raw_px < 75 or raw_px > 4500:
                    continue
                ys, xs = np.nonzero(sub_raw)
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                peak_s = float(np.percentile(s_boost[y + ys, x + xs], 90))
                peak_br = float(np.percentile(br_boost[y + ys, x + xs], 90))
                peak_dv = float(np.percentile(v_drop[y + ys, x + xs], 90))
                if not (
                    (peak_s >= 24.0 * s_dusk and peak_br >= 10.0 * s_dusk)
                    or (ocean_r_med >= 0.90 and peak_br >= 14.0 * s_dusk and peak_dv >= 12.0 * s_dusk)
                    or (ocean_r_med >= 0.68 and peak_dv >= 18.0 * s_dusk)
                ):
                    continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.70:
                    continue
                body_s = float(np.median(ss[y + ys, x + xs]))
                body_br = float(np.median(br[y + ys, x + xs]))
                body_v = float(np.median(vv[y + ys, x + xs]))
                ring_s_p75 = float(np.percentile(ss[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_br_p75 = float(np.percentile(br[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_v_p25 = float(np.percentile(vv[rys[oc_ring_mask], rxs[oc_ring_mask]], 25))
                ok_cool = (body_s - ring_s_p75) >= 14.0 * s_dusk and (body_br - ring_br_p75) >= 6.0 * s_dusk
                ok_plum = (
                    ocean_r_med >= 0.90
                    and (body_br - ring_br_p75) >= 10.0 * s_dusk
                    and (ring_v_p25 - body_v) >= 8.0 * s_dusk
                )
                ok_slate_dark = ocean_r_med >= 0.68 and (
                    ((ring_v_p25 - body_v) >= 15.0 * s_dusk and (body_br - ring_br_p75) >= 2.0)
                    or (ring_v_p25 - body_v) >= 20.0 * s_dusk
                )
                if not (ok_cool or ok_plum or ok_slate_dark):
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=max(peak_s, peak_br),
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        source="dusk_chroma",
                    )
                )

    # Secondary branch D: dark blue-hour / night bright-rim fish & fish schools.
    # In deep dark night or blue-hour ocean (ocean_v_med <= 88, ocean R/B < 0.72), underwater
    # fish lose dark-shadow contrast and instead appear via a crisp pale-cyan/blue Fresnel rim
    # (+6..+42 V above local dark water). Underwater Fresnel rims stay neutral or slightly
    # cyan-shifted (`H - bg_H <= +1.0`) with sharp silhouette gradients (`Sobel grad p90 >= 26`),
    # cleanly separating real fish from purple-indigo moonlight surf foam (`H - bg_H >= +1.8`)
    # and smooth rolling wave swells (`grad p90 < 22`).
    if ocean_v_med <= 88.0 and ocean_r_med < 0.72 and int(np.count_nonzero(ocean_px)) >= 15000:
        if int(np.count_nonzero(w_f)) < int(np.count_nonzero(ocean_px)) // 2:
            w_rim = ocean_px.astype(np.float32)
            bg_v_rim, bg_b_rim, bg_h_rim = _masked_local_means((vv, b, hh), w_rim, sigma=30.0)
        else:
            bg_v_rim = bg_v
            bg_b_rim = _masked_local_mean(b, w_f, sigma=30.0)
            bg_h_rim = bg_h
        v_boost = vv - bg_v_rim
        b_boost = b - bg_b_rim
        h_shift_rim = hh - bg_h_rim
        gx = cv2.Sobel(vv, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(vv, cv2.CV_32F, 0, 1, ksize=3)
        v_grad = np.hypot(gx, gy)
        rim_r_cap = max(0.48, ocean_r_med + 0.08)
        search_rim = (dist_from_shore >= 20.0) & (dist_from_sand >= 46.0) & (hud == 0)
        search_rim[:95, :] = False
        if max_y < h:
            search_rim[max_y:, :] = False
        rim_px = (
            search_rim
            & (v_boost >= 6.0 * s_rim)
            & (b_boost >= 6.0 * s_rim)
            & (v_boost <= 42.0)
            & (vv <= 124.0)
            & (h_shift_rim <= 1.2)
            & (h_shift_rim >= -4.5)
            & (hh >= 95.0)
            & (hh <= 112.0)
            & (ss >= 95.0)
            & (ss <= 215.0)
            & ((b - g) >= 8.0)
            & (r_ratio <= rim_r_cap)
        ).astype(np.uint8) * 255
        rim_px = cv2.morphologyEx(rim_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if int(np.count_nonzero(rim_px)) >= 45:
            rim_grouped = cv2.dilate(rim_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
            rm_num, rm_labels, rm_stats, _ = cv2.connectedComponentsWithStats(rim_grouped)
            for lbl in range(1, rm_num):
                x, y, bw, bh, _ = rm_stats[lbl]
                if max(bw, bh) > 190:
                    continue
                sub_raw = (rim_px[y : y + bh, x : x + bw] > 0) & (rm_labels[y : y + bh, x : x + bw] == lbl)
                raw_px = int(np.sum(sub_raw))
                if raw_px < 45 or raw_px > 3800:
                    continue
                ys, xs = np.nonzero(sub_raw)
                span_x = float(xs.max() - xs.min() + 1)
                span_y = float(ys.max() - ys.min() + 1)
                aspect = max(span_x, span_y) / max(min(span_x, span_y), 1.0)
                if aspect > 4.0:
                    continue
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                if cx < 40.0 or cx > w - 40.0:
                    continue
                peak_dv = float(np.percentile(v_boost[y + ys, x + xs], 90))
                peak_db = float(np.percentile(b_boost[y + ys, x + xs], 90))
                if peak_dv < 10.0 * s_rim or peak_db < 10.0 * s_rim:
                    continue
                # Keep gradient floor strictly above smooth wave swells (< 22) even when loosened;
                # sparse thin wave-ripple streaks (< 6% fill inside the dilated box) also lack the
                # crisp Fresnel silhouette edge (>= 56) of a thin-rim underwater fish.
                grad_p90 = float(np.percentile(v_grad[y + ys, x + xs], 90))
                if grad_p90 < 26.0 * max(0.86, s_rim):
                    continue
                if (raw_px / max(float(bw * bh), 1.0)) < 0.06 and grad_p90 < 56.0:
                    continue
                # Underwater fish Fresnel rims shift cyan/neutral (H - bg_H <= +0.05), whereas
                # moonlight-lit surface wave lace & swells reflect indigo sky (H - bg_H >= +0.07).
                if float(np.median(h_shift_rim[y + ys, x + xs])) > 0.05:
                    continue
                if float(np.median(ss[y + ys, x + xs])) < 105.0:
                    continue
                # Reject smooth diffuse swells and tiny bobber/ripple specks on brighter moonlit
                # night water (ocean_v_med >= 70) that lack the area, deep-indigo hue, and crisp
                # high-pass rim contrast of an underwater fish silhouette.
                if ocean_v_med >= 70.0:
                    if ocean_v_med > 72.0 and raw_px < 110:
                        continue
                    sub_vg_box = v_grad[y : y + bh, x : x + bw]
                    if float(np.percentile(sub_vg_box, 95)) < 35.0 * s_rim:
                        continue
                    py0_b, py1_b = max(0, y - 8), min(h, y + bh + 8)
                    px0_b, px1_b = max(0, x - 8), min(w, x + bw + 8)
                    v_blur = cv2.GaussianBlur(vv[py0_b:py1_b, px0_b:px1_b], (0, 0), 3.0)
                    v_hp = vv[y : y + bh, x : x + bw] - v_blur[y - py0_b : y - py0_b + bh, x - px0_b : x - px0_b + bw]
                    if float(np.percentile(v_hp, 98)) < 7.0 * s_rim:
                        continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.80:
                    continue
                ring_v = vv[rys[oc_ring_mask], rxs[oc_ring_mask]]
                ring_v_p75 = float(np.percentile(ring_v, 75))
                body_v_p90 = float(np.percentile(vv[y + ys, x + xs], 90))
                body_v_p50 = float(np.percentile(vv[y + ys, x + xs], 50))
                if ring_v_p75 > ocean_v_med + 16.0:
                    continue
                if (body_v_p90 - ring_v_p75) < 8.5 * s_rim or (body_v_p50 - float(np.median(ring_v))) < 4.5 * s_rim:
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=peak_dv,
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        source="night_rim",
                    )
                )

    # Prefer closer, well-positioned targets within castable range.
    candidates.sort(key=lambda c: c.dist_to_player - min(c.area_px, 1800) * 0.04)
    return candidates
