# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit v0.2.6（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/action/coastal_fishing.py 主循环里的弹窗 / 来电 / 饥饿 / 领足迹 / 渔获统计几段，agent/fishing_shared.py 的
# wait_for_bite（弹窗那段）、settle_catch_outcome。
"""海岸巡逻、鱼塘巡逻钓鱼时顺带照看的事：关弹窗、挂来电、看饥饿条吃东西、记渔获、顺手领足迹。

真正的识别和处理在 betterpp.maapetit（照搬），这里只管什么时候做。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from betterpp import fishing_vision as fv
from betterpp.config import user_dir
from betterpp.daily import TextReader
from betterpp.fish_aim import VK_M, CastOutcome, FishCtx
from betterpp.maapetit import catch_info, ui_overlays
from betterpp.maapetit.claim_assist import (
    CollectionAssistVision,
    HudFootprintsClaimState,
    is_scheduled_footprints_claim_due,
    maybe_claim_hud_footprints,
)
from betterpp.maapetit.fishing_stats import FishingSessionTracker
from betterpp.maapetit.map_session import is_map_blocking
from betterpp.maapetit.runtime import FishRuntime, fishing_policy
from betterpp.maapetit.stamina import EatMetrics, FoodVision, StaminaService, dismiss_overeat_confirm
from betterpp.maapetit.stamina.models import StaminaExhausted, StaminaOutcome
from betterpp.map_return import MAP_CLOSE_PT


class CoastalWatch:
    def __init__(
        self,
        ctx: FishCtx,
        reader: TextReader | None,
        *,
        auto_eat: bool = True,
        record_harvest: bool = True,
        footprints: bool = False,
        footprints_time: str = "",
        stats_root: Path | None = None,
        label: str = "海岸巡逻钓鱼",
        mode: str = "coastal",
    ) -> None:
        self.ctx = ctx
        self.label = label
        self.runtime = FishRuntime(ctx, reader)
        self.can_read = reader is not None
        self.metrics = EatMetrics()
        self.food = FoodVision(runtime=self.runtime)
        self.stamina = StaminaService(self.runtime, self.food, auto_eat=auto_eat, metrics=self.metrics)
        self.footprints = CollectionAssistVision() if footprints and self.can_read else None
        self.footprints_state = HudFootprintsClaimState.from_params(
            {"auto_claim_footprints_mode": "scheduled", "auto_claim_footprints_time": footprints_time}
            if footprints_time.strip()
            else {"auto_claim_footprints_mode": "realtime"}
        )
        self.stats_root = stats_root or user_dir()
        self.stats: FishingSessionTracker | None = (
            FishingSessionTracker(mode, root=self.stats_root, clock=ctx.clock) if record_harvest else None
        )
        self.harvest: Counter[str] = Counter()
        self.radiant = 0
        self.last_call_check = 0.0
        self.next_popup_check = -1e9
        self._toasts: catch_info._ReelToastBuffer | None = None
        self._next_reel_popup = -1e9
        self._reel_start = 0.0

    # ------------------------------------------------------------ 弹窗、来电

    def close_stuck_map(self, frame: np.ndarray) -> bool:
        """M 地图意外开着：先按 M 关，再认一次还开着才点关闭。"""
        if not ui_overlays.is_map_overlay_frame(frame) or not is_map_blocking(self.runtime, frame):
            return False
        self.ctx.log("地图开着没关，先关掉再接着走")
        self.runtime.press_key(VK_M, post_delay=0.38)
        if is_map_blocking(self.runtime, self.runtime.capture()):
            self.runtime.click(*MAP_CLOSE_PT, post_delay=0.32)
        return True

    def popup_cue(self, frame: np.ndarray) -> bool:
        return self.ctx.clock() >= self.next_popup_check and ui_overlays.has_blocking_popup_cue(frame)

    def popup_missed(self) -> None:
        """看着像弹窗但没关成：5 秒内不再为它停下来认字。"""
        self.next_popup_check = self.ctx.clock() + 5.0

    def dismiss_popup(self, frame: np.ndarray, *, defer_card: bool = False) -> tuple[bool, np.ndarray]:
        if not self.can_read:
            return False, frame
        return ui_overlays.dismiss_blocking_popup(self.runtime, frame, defer_monthly_card_with_skip=defer_card)

    def dismiss_overeat(self, frame: np.ndarray) -> bool:
        return self.can_read and dismiss_overeat_confirm(self.runtime, frame)

    def incoming_call(self, frame: np.ndarray) -> tuple[int, int] | None:
        now = self.ctx.clock()
        if now - self.last_call_check < 1.5:
            return None
        self.last_call_check = now
        return ui_overlays.detect_incoming_call_popup(frame)

    def hang_up(self, point: tuple[int, int]) -> None:
        self.ctx.log("右上角有好友来电，挂断接着钓")
        self.runtime.click(*point, post_delay=0.45, hold_alt=True)

    def recover_unknown(self, frame: np.ndarray) -> bool:
        """右下角工具栏一直被不认识的界面挡着：只点认得出来的安全按钮（跳过、继续、点击空白处关闭）。"""
        return self.can_read and ui_overlays.recover_unknown_fishing_overlay(
            self.runtime,
            frame,
            is_blocked=lambda img: not (self.ctx.is_idle_hud(img) or self.ctx.is_cast_line_active(img)),
        )

    # ------------------------------------------------------------ 饿了

    def ensure_stamina(self, frame: np.ndarray, release: Callable[[], None]) -> StaminaOutcome:
        return self.stamina.ensure(frame, policy=fishing_policy(self.ctx, self.label, release))

    def eat_now(self, frame: np.ndarray, attempts: int, release: Callable[[], None]) -> StaminaOutcome:
        """抛竿时提示没有力气：不管饥饿条认没认出来都吃。"""

        def retract(img: np.ndarray) -> np.ndarray:
            if self.ctx.is_cast_line_active(img):
                self.ctx.retract_cast_and_wait()
                return self.ctx.capture()
            return img

        return self.stamina.fallback_eat(
            frame, attempts=attempts, policy=fishing_policy(self.ctx, self.label, release), prepare=retract
        )

    # ------------------------------------------------------------ 等咬钩、收线时（finish_cast_and_reel 里调用）

    def bite_wait_popup(self, frame: np.ndarray) -> bool:
        return ui_overlays.has_blocking_popup_cue(frame) and self.dismiss_popup(frame)[0]

    def reel_started(self) -> None:
        self._reel_start = self.ctx.clock()
        self._toasts = catch_info._ReelToastBuffer(self._reel_start)
        self._next_reel_popup = -1e9

    def reel_frame(self, frame: np.ndarray, left_up: Callable[[], None]) -> bool:
        """收线时每一帧都看：记下「获得 xx」提示；好友总结之类挡住水面就松开左键关掉。关掉了返回 True（要重新截图）。"""
        base = fv.to_base(frame)
        now = self.ctx.clock()
        if self._toasts is not None:
            self._toasts.observe(base, now)
        if now - self._reel_start < 0.60 or now < self._next_reel_popup:
            return False
        self._next_reel_popup = now + 1.0
        if not self.can_read or not ui_overlays.has_blocking_popup_cue(base):
            return False
        left_up()
        cleared, _ = self.dismiss_popup(base)
        self._next_reel_popup = self.ctx.clock() + (1.0 if cleared else 5.0)
        return cleared

    def settle(self, *, bubble: bool) -> CastOutcome:
        """钓上来以后认鱼名、稀有度、是不是焕彩；有气泡就逐页读完关掉。"""
        toasts = self._toasts.select(self.ctx.clock()) if self._toasts is not None else ()
        self._toasts = None
        if self.stats is None or not self.can_read:
            if bubble:
                self.ctx.dismiss_bubble()
            return CastOutcome("caught", is_new=bubble)
        rarity, _ = catch_info.inspect_catch_toast_rarity(toasts)
        if bubble:
            info = catch_info.finish_catch_dialogue(
                self.runtime,
                SimpleNamespace(
                    tool_tab_ready=True,
                    rod_action_ready=False,
                    is_tool_visible=self.ctx.is_idle_hud,
                ),
                self._bubble_hit,
                toast_frames=toasts,
                recognize_name=True,
                detect_radiant=True,
            )
        else:
            if not toasts:
                self.ctx.wait(0.25)
            info = catch_info.recognize_catch_info(self.runtime, toast_frames=toasts, live_fallback=not toasts)
        return CastOutcome("caught", name=info.name, rarity=rarity, is_radiant=info.is_radiant, is_new=bubble)

    def _bubble_hit(self, frame: np.ndarray) -> SimpleNamespace | None:
        # typing = 字可能还在一个个出来，等字不变了再认
        return SimpleNamespace(kind="typing") if self.ctx.catch_bubble(frame) else None

    # ------------------------------------------------------------ 渔获统计

    def note_cast(self, res: CastOutcome, **counts: int) -> None:
        stats = self.stats
        if stats is None:
            return
        if res.outcome == "caught":
            if res.name:
                self.harvest[res.name] += 1
            stats.note_catch_rarity(res.name, res.rarity)
            if res.is_radiant:
                self.radiant += 1
                stats.note_catch_radiant(res.name)
            if res.is_new:
                stats.note_new_catch()
            stats.note_last_catch(res.name, rarity=res.rarity, is_radiant=res.is_radiant, cast_no=counts.get("casts"))
        if self.can_read:
            stats.try_detect_account(self.runtime)  # 换了账号就分开记，只存在本机
        stats.sync(fish=self.harvest, **counts)
        stats.flush(force=True)

    def finish_stats(self, *, stopped: bool, reason: str, **counts: int) -> None:
        if self.stats is not None and counts.get("casts"):
            self.stats.finish(
                status="stopped" if stopped else "completed",
                stop_reason=reason or ("手动停止" if stopped else ""),
                fish=self.harvest,
                **counts,
            )

    def summary(self, catches: int) -> str:
        parts = []
        if self.footprints_state.total_claimed:
            parts.append(f"顺手领足迹 {self.footprints_state.total_claimed} 项")
        if self.radiant:
            parts.append(f"焕彩 {self.radiant} 条")
        if self.stats is not None:
            harvest = catch_info.format_harvest_summary(self.harvest, catches, fish_rarity=self.stats.fish_rarity)
            if harvest:
                parts.append(f"渔获：{harvest}")
        return "；".join(parts)

    # ------------------------------------------------------------ 领足迹

    def footprints_due(self) -> bool:
        """定时领：到点了、今天还没领。"""
        return self.footprints is not None and is_scheduled_footprints_claim_due(
            self.footprints_state, now_fn=self.ctx.clock, state_root=self.stats_root
        )

    def claim_footprints(self, release: Callable[[], None]) -> bool:
        """右上角「络米足迹」有礼物角标（或到了定时的点）就打开领掉。打开过返回 True（视角要重新压下去）。"""
        if self.footprints is None:
            return False
        return maybe_claim_hud_footprints(
            self.runtime,
            self.runtime.capture(),
            self.footprints,
            self.footprints_state,
            adapter=SimpleNamespace(release=release),
            now_fn=self.ctx.clock,
            state_root=self.stats_root,
        ).triggered


__all__ = ["CoastalWatch", "StaminaExhausted"]
