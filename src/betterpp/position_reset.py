# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）v0.2.6 的 agent/action/auto_recovery.py、agent/visit_status.py、agent/star_visit.py
# （原作者 architect9331 及贡献者，AGPL-3.0-only）。
# 只去掉了独立任务的自定义移动步骤；星空码面板的操作改用 BetterPP 的拜访功能。
"""复位钓鱼位置：去一趟好友（或指定星空码）的星球再回家，人会落在自己家码头的固定位置，走下码头、面向海岸。"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from statistics import median
from typing import Literal

import cv2
import numpy as np

from betterpp.daily import FULL_ROI, VK_ESCAPE, TextLine
from betterpp.maa_runtime import MaaRuntime
from betterpp.visit import VK_ALT, VisitPlanet

# Coordinates in normalized 1280x720 game frames. Only scan the phone's app grid.
_PHONE_GRID_ROI = (118, 169, 367, 397)
_PHONE_APP_ANCHORS = frozenset(
    ("奇物商城", "星海唤舟", "活动中心", "络米足迹", "星湾", "问田", "星订单", "备忘录", "小街角")
)
_FRIEND_APP_LABEL = "友呼"
_FRIEND_ICON_OFFSET_Y = 48
_FRIENDS_TAB_ROI = (227, 10, 216, 69)
_ENTRY_UI_ROI = (118, 10, 367, 556)
_FRIEND_INTERACT_ROI = (1035, 628, 223, 67)
_VISIT_PLANET_ROI = (1015, 280, 260, 340)
_VISIT_REQUEST_SENT = "访问请求已发出"
_VISIT_RESULT_TIMEOUT_S = 90.0
_VISIT_WARNING_INTERVAL_S = 0.30
_VISIT_WARNING_CLEAR_CHECKS = 14
_RETURN_HOME_ROI = (740, 43, 155, 57)
_RETURN_HOME_ICON_OFFSET_Y = 30
_HOME_DIALOG_ROI = (388, 180, 504, 310)
_HOME_DIALOG_CONFIRM_ROI = (645, 420, 215, 60)
_HOME_BUTTON_TIMEOUT_S = 20.0
_HOME_DIALOG_TIMEOUT_S = 8.0
_HOME_LOAD_TIMEOUT_S = 30.0
_HOME_POLL_INTERVAL_S = 0.35
_HOME_READY_FRAMES = 2
_HOME_READY_SETTLE_S = 1.0
_DEFAULT_HOME_MOVEMENTS = (("backward", 2.0), ("right", 0.7), ("backward", 2.5), ("right", 2.0))
# Six visible friend cards, top to bottom, on the reference screen. Exclude the
# tabs and the separate "好友申请" entry directly below the list.
_FRIEND_CARD_CENTERS_Y = (135, 229, 323, 417, 511, 605)
_FRIEND_CARD_CLICK_X = 200
_FRIEND_CARD_TEXT_X = 115
_FRIEND_CARD_TEXT_WIDTH = 246
_FRIEND_CARD_HALF_HEIGHT = 39
_FRIEND_PITCH = _FRIEND_CARD_CENTERS_Y[1] - _FRIEND_CARD_CENTERS_Y[0]
_FRIEND_LIST_ROI = (_FRIEND_CARD_TEXT_X, 96, _FRIEND_CARD_TEXT_WIDTH, 548)
_MAX_FRIEND_SCROLLS = 120
_MAX_VISIT_ATTEMPTS = 30


def _no_deadline() -> bool:
    return False


def _read_labels(runtime: MaaRuntime, roi: tuple[int, int, int, int], *, frame=None) -> list[tuple[str, TextLine]]:
    if frame is None:
        frame = runtime.capture()
    return [("".join(hit.text.split()), hit) for hit in runtime.ocr(roi=roi, frame=frame) if _hit_in_roi(hit, roi)]


def _hit_in_roi(hit: TextLine, roi: tuple[int, int, int, int]) -> bool:
    x, y, w, h = roi
    cx, cy = hit.center
    return x <= cx < x + w and y <= cy < y + h


def _phone_grid_matches(labels: list[tuple[str, TextLine]]) -> tuple[bool, TextLine | None]:
    labels = [(label, hit) for label, hit in labels if _hit_in_roi(hit, _PHONE_GRID_ROI)]
    phone_open = len({label for label, _ in labels} & _PHONE_APP_ANCHORS) >= 2
    matches = [hit for label, hit in labels if label == _FRIEND_APP_LABEL]
    return phone_open, matches[0] if phone_open and len(matches) == 1 else None


def open_recovery_friend_list(runtime: MaaRuntime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    if expired() or runtime.stopped:
        return False
    frame = runtime.capture()
    labels = _read_labels(runtime, _ENTRY_UI_ROI, frame=frame)
    if expired() or runtime.stopped:
        return False
    if any(label == "星空好友" and _hit_in_roi(hit, _FRIENDS_TAB_ROI) for label, hit in labels):
        runtime.log("自动复位：好友栏已打开，直接继续。")
        return True
    phone_open, hit = _phone_grid_matches(labels)
    if not phone_open:
        if not runtime.is_main_hud(frame) or expired() or runtime.stopped:
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：未确认当前界面可打开手机，未按 Esc。")
            return False
        if not runtime.press_key(VK_ESCAPE, post_delay=0.65):
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：未能按 Esc 打开手机菜单。")
            return False

    for attempt in range(6):
        if expired() or runtime.stopped:
            return False
        if attempt > 0 or not phone_open:
            phone_open, hit = _phone_grid_matches(_read_labels(runtime, _PHONE_GRID_ROI))
        if expired() or runtime.stopped:
            return False
        if hit is not None:
            x, y = hit.center
            icon_y = y - _FRIEND_ICON_OFFSET_Y
            if icon_y >= _PHONE_GRID_ROI[1]:
                if runtime.click(x, icon_y, post_delay=0.65) and not runtime.stopped:
                    runtime.log("自动复位：已点击手机菜单中的友呼图标。")
                    return True
                if not expired() and not runtime.stopped:
                    runtime.log("自动复位：点击友呼图标失败。")
                return False
        if attempt < 5:
            runtime.sleep(0.4)

    if not expired() and not runtime.stopped:
        runtime.log("自动复位：未能确认手机菜单中的唯一友呼入口，未执行点击。")
    return False


def _click_friend_ui_label(
    runtime: MaaRuntime,
    label: str,
    roi: tuple[int, int, int, int],
    *,
    post_delay: float = 0.65,
    expired: Callable[[], bool] = _no_deadline,
) -> bool:
    """Locate a unique, exact label before clicking; wait for the page to settle."""
    for attempt in range(6):
        if expired() or runtime.stopped:
            return False
        hits = [hit for text, hit in _read_labels(runtime, roi) if text == label]
        if expired() or runtime.stopped:
            return False
        if len(hits) == 1:
            clicked = runtime.click(*hits[0].center, post_delay=post_delay)
            if expired() or runtime.stopped:
                return False
            verb = "已点击" if clicked else "未能点击"
            runtime.log(f"自动复位：{verb}「{label}」。")
            return clicked
        if attempt < 5:
            runtime.sleep(0.4)
    if not expired() and not runtime.stopped:
        runtime.log(f"自动复位：未识别到唯一的「{label}」，停止本次操作。")
    return False


def _wait_for_visit_result(
    runtime: MaaRuntime,
    *,
    expired: Callable[[], bool] = _no_deadline,
) -> tuple[Literal["arrived", "rejected", "timeout", "stopped"], str | None]:
    deadline = runtime.now() + _VISIT_RESULT_TIMEOUT_S
    request_logged = False
    while not expired() and not runtime.stopped:
        labels = _read_labels(runtime, FULL_ROI)
        if expired() or runtime.stopped:
            break
        text = _visit_status_text(labels)
        rejection = _visit_rejection(text)
        if rejection is not None:
            return "rejected", rejection
        if _has_visit_skip_prompt(labels):
            return "arrived", None
        if not request_logged and _VISIT_REQUEST_SENT in text:
            request_logged = True
            runtime.log("自动复位：访问请求已发出，正在等待回应或到达提示。")
        remaining = deadline - runtime.now()
        if remaining <= 0:
            return "timeout", None
        runtime.sleep(min(remaining, _VISIT_WARNING_INTERVAL_S))
    return "stopped", None


def _wait_for_visit_rejection_to_clear(runtime: MaaRuntime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    for _ in range(_VISIT_WARNING_CLEAR_CHECKS):
        if expired() or runtime.stopped:
            return False
        runtime.sleep(_VISIT_WARNING_INTERVAL_S)
        if expired() or runtime.stopped:
            return False
        rejected = _visit_rejection(_visit_status_text(_read_labels(runtime, FULL_ROI)))
        if expired() or runtime.stopped:
            return False
        if rejected is None:
            return True
    return False


def _friend_page(runtime: MaaRuntime, expired: Callable[[], bool]) -> list[tuple[str, int]]:
    """Read the tab and card text from one frame. Never include the requests footer."""
    if expired() or runtime.stopped:
        return []
    frame = runtime.capture()
    tabs = _read_labels(runtime, _FRIENDS_TAB_ROI, frame=frame)
    if expired() or runtime.stopped or sum(label == "星空好友" for label, _ in tabs) != 1:
        return []
    labels = _read_labels(runtime, _FRIEND_LIST_ROI, frame=frame)
    if expired() or runtime.stopped:
        return []
    return [(label, hit.center[1]) for label, hit in labels if label and "好友申请" not in label]


def _page_shift(before: list[tuple[str, int]], after: list[tuple[str, int]]) -> int | None:
    # Only unique labels can anchor an overlap. Status labels like “在线” may
    # repeat in many rows. Don't infer movement from the requested swipe length.
    def unique(page: list[tuple[str, int]]) -> dict[str, int]:
        counts = Counter(label for label, _ in page)
        return {label: y for label, y in page if counts[label] == 1}

    old, new = unique(before), unique(after)
    deltas = [old[key] - new[key] for key in old.keys() & new.keys()]
    if not deltas:
        return None
    shift = round(median(deltas))
    if not -6 <= shift <= 4 * _FRIEND_PITCH + 10:
        return None
    if sum(abs(delta - shift) <= 6 for delta in deltas) * 2 <= len(deltas):
        return None
    return 0 if abs(shift) <= 6 else shift


def _scroll_friends(
    runtime: MaaRuntime,
    before: list[tuple[str, int]],
    expired: Callable[[], bool],
    *,
    rewind: bool = False,
) -> tuple[list[tuple[str, int]], int] | None:
    # Keep half a page of overlap; end hold reduces inertial overscroll.
    if not before or expired() or runtime.stopped:
        return None
    start = 220 if rewind else 550
    end = start + (3 if rewind else -3) * _FRIEND_PITCH
    if not runtime.swipe(
        _FRIEND_CARD_CLICK_X,
        start,
        _FRIEND_CARD_CLICK_X,
        end,
        duration_ms=480,
        post_delay=0.35,
    ):
        return None
    previous = None
    for attempt in range(4):
        if expired() or runtime.stopped:
            return None
        if attempt:
            runtime.sleep(0.18)
        after = _friend_page(runtime, expired)
        if expired() or runtime.stopped:
            return None
        shift = _page_shift(after, before) if rewind else _page_shift(before, after)
        if shift is not None and previous is not None and abs(shift - previous) <= 4:
            return after, shift
        previous = shift
    return None


def _rewind_friends(runtime: MaaRuntime, expired: Callable[[], bool]) -> bool:
    """The game remembers its scroll position. Require two stationary drags at the top."""
    runtime.log("自动复位：正在将好友列表滚回顶部。")
    still = 0
    for _ in range(_MAX_FRIEND_SCROLLS):
        before = _friend_page(runtime, expired)
        result = _scroll_friends(runtime, before, expired, rewind=True)
        if expired() or runtime.stopped:
            return False
        if result is None:
            runtime.log("自动复位：无法确认好友列表回顶，未发送拜访请求。")
            return False
        _, shift = result
        still = still + 1 if shift == 0 else 0
        if still == 2:
            return True
    runtime.log("自动复位：达到回顶滚动上限，未发送拜访请求。")
    return False


def _click_friend_card(
    runtime: MaaRuntime,
    center_y: int,
    *,
    expired: Callable[[], bool] = _no_deadline,
    page: list[tuple[str, int]] | None = None,
) -> bool:
    """Confirm the tab, row and (after scrolling) its expected text before clicking."""
    if expired() or runtime.stopped:
        return False
    frame = runtime.capture()
    tabs = [label for label, _ in _read_labels(runtime, _FRIENDS_TAB_ROI, frame=frame)]
    if expired() or runtime.stopped or tabs.count("星空好友") != 1:
        return False
    roi = (
        _FRIEND_CARD_TEXT_X,
        center_y - _FRIEND_CARD_HALF_HEIGHT,
        _FRIEND_CARD_TEXT_WIDTH,
        _FRIEND_CARD_HALF_HEIGHT * 2,
    )
    texts = {label for label, _ in _read_labels(runtime, roi, frame=frame) if label}
    if expired() or runtime.stopped or not texts or any("好友申请" in label for label in texts):
        return False
    if page is not None and not any(
        label in texts and abs(y - center_y) < _FRIEND_CARD_HALF_HEIGHT for label, y in page
    ):
        # Re-read the entire list rather than comparing two different OCR crop sizes.
        fresh = _friend_page(runtime, expired)
        if expired() or runtime.stopped or _page_shift(page, fresh) != 0:
            return False
        if not any(abs(y - center_y) <= 33 for _, y in fresh):
            return False

    return runtime.click(_FRIEND_CARD_CLICK_X, center_y, post_delay=0.65) and not runtime.stopped


def _selected_y(frame: np.ndarray) -> int | None:
    """Find the light selected-card background, ignoring icons, text and the footer."""
    # MaaRuntime.capture normalizes the game viewport to 1280x720.
    # Both white and cyan selection styles have a small yellow marker left of the portrait.
    marker = cv2.cvtColor(frame[96:644, 12:40, :3], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(marker, np.array([12, 90, 140], np.uint8), np.array([40, 255, 255], np.uint8))
    blobs = cv2.connectedComponentsWithStats(mask)[2][1:]
    rows = [96 + int(y) + int(h) // 2 for x, y, w, h, n in blobs if 6 <= w <= 24 and 11 <= h <= 30 and 55 <= n <= 480]
    if len(rows) == 1:
        return rows[0]
    if rows:
        return None
    area = frame[96:644, 130:325, :3]
    cream = (area.min(axis=2) > 135) & (area.mean(axis=2) > 170)
    cyan = (area[:, :, 0] > 145) & (area[:, :, 1] > 140) & (area[:, :, 2] > 72)
    light = (cream | cyan).mean(axis=1) > 0.48
    # Close small holes where dark lettering covers a scanline.
    mask = cv2.morphologyEx(light.astype(np.uint8).reshape(-1, 1), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    edges = np.flatnonzero(np.diff(np.pad(mask[:, 0].astype(int), 1)))
    rows = [(int(a) + int(b)) // 2 + 96 for a, b in zip(edges[::2], edges[1::2], strict=True) if 46 <= b - a <= 102]
    return rows[0] if len(rows) == 1 else None


def _select_visible_friend(
    runtime: MaaRuntime,
    center_y: int,
    page: list[tuple[str, int]] | None,
    expired: Callable[[], bool],
) -> int | None:
    # A successful controller click need not change the game selection. Retry
    # the card only, never the interaction or the actual visit request.
    if not 112 <= center_y <= _FRIEND_CARD_CENTERS_Y[-1] + 6:
        return None
    for _ in range(2):
        if not _click_friend_card(runtime, center_y, expired=expired, page=page):
            return None
        for poll in range(3):
            if poll:
                runtime.sleep(0.15)
            if expired() or runtime.stopped:
                return None
            selected = _selected_y(runtime.capture())
            if expired() or runtime.stopped:
                return None
            if selected is not None and abs(selected - center_y) <= _FRIEND_CARD_HALF_HEIGHT:
                return selected
    return None


def request_recovery_planet_visit(runtime: MaaRuntime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    if not open_recovery_friend_list(runtime, expired=expired):
        return False
    if not _click_friend_ui_label(runtime, "星空好友", _FRIENDS_TAB_ROI, expired=expired):
        return False
    if not _rewind_friends(runtime, expired):
        return False
    page = None
    scrolls = 0
    # Keep the next unvisited card's center in viewport coordinates. A partial
    # last page need not move by an integral number of rows.
    next_y = _FRIEND_CARD_CENTERS_Y[0]
    for index in range(_MAX_VISIT_ATTEMPTS):
        while next_y > _FRIEND_CARD_CENTERS_Y[-1] + 6:
            if expired() or runtime.stopped:
                return False
            if scrolls >= _MAX_FRIEND_SCROLLS:
                runtime.log("自动复位：已达到好友列表滚动上限，停止拜访。")
                return False
            before = _friend_page(runtime, expired)
            if page is not None and _page_shift(page, before) != 0:
                runtime.log("自动复位：好友列表位置已变化，停止拜访。")
                return False
            result_page = _scroll_friends(runtime, before, expired)
            if expired() or runtime.stopped:
                return False
            if result_page is None:
                runtime.log("自动复位：滚动失败或无法确认好友列表位置，停止拜访。")
                return False
            page, shift = result_page
            if not shift:
                runtime.log("自动复位：已尝试所有可见好友，列表已到底或未滚动。")
                return False
            scrolls += 1
            next_y -= shift
            # A visible previous selection is a second, independent anchor.
            previous = _selected_y(runtime.capture())
            if expired() or runtime.stopped:
                return False
            if previous is not None:
                if abs(previous + _FRIEND_PITCH - next_y) > 32:
                    runtime.log("自动复位：选中位置与滚动距离不符，停止拜访。")
                    return False
                next_y = previous + _FRIEND_PITCH
            runtime.log(f"自动复位：好友列表第 {scrolls} 次下翻，实测移动 {shift}px。")
        selected = _select_visible_friend(runtime, next_y, page, expired)
        if selected is None:
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：无法确认下一个可见好友，停止本次操作。")
            return False
        runtime.log(f"自动复位：已确认选中第 {index + 1} 位好友，尝试拜访。")
        if not _click_friend_ui_label(runtime, "互动", _FRIEND_INTERACT_ROI, expired=expired):
            return False
        if not _click_friend_ui_label(runtime, "拜访星球", _VISIT_PLANET_ROI, post_delay=0.0, expired=expired):
            return False
        result, reason = _wait_for_visit_result(runtime, expired=expired)
        if result == "stopped" or expired() or runtime.stopped:
            return False
        if result == "arrived":
            if not runtime.press_key(VK_ESCAPE, post_delay=0.65) or runtime.stopped:
                if not expired() and not runtime.stopped:
                    runtime.log("自动复位：已确认拜访成功，但按 Esc 跳过失败。")
                return False
            runtime.log("自动复位：已确认拜访成功，已按 Esc 跳过。")
            return True
        if result == "timeout":
            runtime.log("自动复位：等待拜访结果超时，未确认到达，不重复发送拜访请求。")
            return False
        runtime.log(f"自动复位：拜访失败（{reason}）。")
        if index + 1 == _MAX_VISIT_ATTEMPTS:
            runtime.log("自动复位：已达到好友拜访次数上限，停止拜访。")
            return False
        if not _wait_for_visit_rejection_to_clear(runtime, expired=expired):
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：拜访失败提示持续未消失，停止本次操作。")
            return False
        next_y = selected + _FRIEND_PITCH
    return False


def _find_home_button(runtime: MaaRuntime) -> tuple[int, int] | None:
    hits = [hit for label, hit in _read_labels(runtime, _RETURN_HOME_ROI) if label == "回家"]
    if len(hits) != 1:
        return None
    x, y = hits[0].center
    # The HUD label sits below the door icon in normalized game coordinates.
    return x, y - _RETURN_HOME_ICON_OFFSET_Y


def _find_home_confirmation(runtime: MaaRuntime) -> tuple[int, int] | None:
    labels = _read_labels(runtime, _HOME_DIALOG_ROI)
    # Require the question and an exact Confirm button in the same frame.
    # Never act on a generic Confirm button in a different modal.
    if not _has_home_confirmation(labels):
        return None
    x, y, w, h = _HOME_DIALOG_CONFIRM_ROI
    matches = [
        hit.center
        for label, hit in labels
        if label == "确认" and x <= hit.center[0] < x + w and y <= hit.center[1] < y + h
    ]
    return matches[0] if len(matches) == 1 else None


def _has_home_confirmation(labels: list[tuple[str, TextLine]]) -> bool:
    return any(label.rstrip("?？") == "确认回家吗" for label, _ in labels)


def _click_return_step(
    runtime: MaaRuntime,
    locate: Callable[[MaaRuntime], tuple[int, int] | None],
    label: str,
    *,
    timeout: float,
    hold_alt: bool = False,
    expired: Callable[[], bool] = _no_deadline,
) -> bool:
    deadline = runtime.now() + timeout
    while not expired() and not runtime.stopped:
        point = locate(runtime)
        if expired() or runtime.stopped:
            return False
        if point is not None:
            if runtime.click(*point, post_delay=0.65, hold_alt=hold_alt) and not runtime.stopped:
                return True
            if not expired() and not runtime.stopped:
                runtime.log(f"自动复位：未能点击「{label}」。")
            return False
        remaining = deadline - runtime.now()
        if remaining <= 0:
            runtime.log(f"自动复位：等待「{label}」超时，未执行点击。")
            return False
        runtime.sleep(min(remaining, _HOME_POLL_INTERVAL_S))
    return False


def return_to_own_planet(runtime: MaaRuntime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    if not _click_return_step(
        runtime, _find_home_button, "回家", timeout=_HOME_BUTTON_TIMEOUT_S, hold_alt=True, expired=expired
    ):
        return False
    if not _click_return_step(
        runtime, _find_home_confirmation, "确认回家", timeout=_HOME_DIALOG_TIMEOUT_S, expired=expired
    ):
        return False
    runtime.log("自动复位：已点击确认回家，等待加载完成。")
    return _wait_for_home_loaded(runtime, expired=expired)


def _wait_for_home_loaded(runtime: MaaRuntime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    deadline = runtime.now() + _HOME_LOAD_TIMEOUT_S
    ready_frames = 0
    ready_since: float | None = None
    while not expired() and not runtime.stopped and runtime.now() < deadline:
        frame = runtime.capture()
        # The old planet has a main HUD too, while a loading screen can hide
        # the Return Home label without restoring the playable HUD.
        ready = (
            frame is not None
            and not runtime.stopped
            and runtime.is_main_hud(frame)
            and not runtime.stopped
            and not _has_home_confirmation(_read_labels(runtime, _HOME_DIALOG_ROI, frame=frame))
            and not runtime.stopped
            and not any(label == "回家" for label, _ in _read_labels(runtime, _RETURN_HOME_ROI, frame=frame))
        )
        if expired() or runtime.stopped:
            return False
        now = runtime.now()
        remaining = deadline - now
        if remaining <= 0:
            break
        if not ready:
            ready_since = None
            ready_frames = 0
        else:
            if ready_since is None:
                ready_since = now
            ready_frames += 1
            if ready_frames >= _HOME_READY_FRAMES and now - ready_since >= _HOME_READY_SETTLE_S:
                runtime.log("自动复位：回家后的主界面已稳定。")
                return True
        runtime.sleep(min(remaining, _HOME_POLL_INTERVAL_S))
    if not expired() and not runtime.stopped:
        runtime.log("自动复位：未确认回家加载完成，停止任务。")
    return False


def _move_after_return(
    runtime: MaaRuntime,
    steps: tuple[tuple[str, float], ...],
    *,
    expired: Callable[[], bool] = _no_deadline,
) -> bool:
    for direction, seconds in steps:
        if expired() or runtime.stopped:
            return False
        if direction == "wait":
            runtime.sleep(seconds)
        elif not runtime.hold_key(direction, seconds):
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：回家后移动失败，停止任务。")
            return False
    if expired() or runtime.stopped:
        return False
    runtime.log("自动复位：已完成回家后的移动。" if steps else "自动复位：已回家，留在落地点。")
    return True


def _face_coast(runtime: MaaRuntime, expired: Callable[[], bool]) -> bool:
    # 离开码头后沿画面正前方再走一步，仅在钓鱼联动时调整站位和视角。
    if expired() or runtime.stopped or not runtime.hold_key("forward", 1.0):
        return False
    # 与海岸巡逻的 12 步环视一致，正向 3 步约为向右 90°。
    for _ in range(3):
        if expired() or runtime.stopped:
            return False
        if not runtime.camera(240, 0):
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：向右转动视角失败，停止任务。")
            return False
        runtime.sleep(0.06)
    if expired() or runtime.stopped:
        return False
    runtime.log("自动复位：已向前走 1 秒，视角右转约 90°。")
    return True


_VISIT_SKIP_ROI = (920, 0, 360, 180)
_VISIT_REJECTIONS = (
    (re.compile("该星球正在建设中暂时无法拜访"), "星球正在建设中"),
    (re.compile("目标星球主人.{0,40}?正忙没有回应拜访请求"), "目标星球主人正忙，没有回应拜访请求"),
    (re.compile("对方已关闭访问权限"), "对方已关闭访问权限"),
    (re.compile("联机玩家客户端版本不一致无法进行多人游戏"), "联机玩家客户端版本不一致"),
)


def _visit_status_text(labels: list[tuple[str, TextLine]]) -> str:
    # Ignore punctuation and OCR line splits in the displayed toast.
    return "".join(ch for label, _ in labels for ch in label if ch.isalnum())


def _visit_rejection(text: str) -> str | None:
    return next((reason for pattern, reason in _VISIT_REJECTIONS if pattern.search(text)), None)


def _has_visit_skip_prompt(labels: list[tuple[str, TextLine]]) -> bool:
    x, y, w, h = _VISIT_SKIP_ROI
    escape_keys = []
    skip_labels = []
    for label, hit in labels:
        cx, cy = hit.center
        if not (x <= cx < x + w and y <= cy < y + h):
            continue
        token = "".join(ch for ch in label.casefold() if ch.isalnum())
        if token == "esc跳过":
            return True
        if token == "esc":
            escape_keys.append((cx, cy))
        elif token == "跳过":
            skip_labels.append((cx, cy))
    return any(0 < sx - ex <= 140 and abs(sy - ey) <= 24 for ex, ey in escape_keys for sx, sy in skip_labels)


# Additional Star Code variants are intentionally scoped to this flow. Never
# switch the recovery task to a different friend based on speculative wording.
_CODE_REJECTIONS = (
    (re.compile(r"星[空旅]码错误"), "当前星空码错误，请重新输入"),
    (
        re.compile(r"星[空旅]码(?:(?:已)?(?:无效|失效|过期|不存在)|不正确|不可用)|无效的星[空旅]码"),
        "星空码无效或已过期",
    ),
    (re.compile(r"星球(?:正在|还在|仍在)?建设中"), "星球正在建设中"),
    (
        re.compile(
            r"(?:已关闭|未开启|未开放|关闭了)(?:外来)?(?:访问|拜访)(?:权限)?|(?:不允许|禁止)(?:他人)?(?:访问|拜访)"
        ),
        "目标未开放访问",
    ),
    (
        re.compile(
            r"(?:未|没有|未能)(?:及时)?(?:回应|响应|回复)(?:你的|您的)?(?:访问|拜访)请求|(?:访问|拜访)请求(?:已)?超时"
        ),
        "拜访请求未获回应",
    ),
    (re.compile(r"拒绝(?:了)?(?:你的|您的)?(?:拜访|访问)|(?:拜访|访问)请求(?:已)?被拒绝"), "拜访请求被拒绝"),
    (re.compile(r"(?:星球|访客|拜访|访问|联机)人数(?:已满|已达上限)|星球(?:已)?满员"), "目标星球人数已满"),
    (re.compile(r"(?:对方|星球主人|主人|玩家|好友)(?:当前|正在|正)?(?:忙碌|忙|不在线|已离线)"), "对方正忙或不在线"),
    (re.compile(r"(?:暂时|当前)?无法(?:访问|拜访)|(?:访问|拜访)失败"), "当前无法拜访"),
)


def _star_visit_rejection(text: str) -> str | None:
    return _visit_rejection(text) or next(
        (reason for pattern, reason in _CODE_REJECTIONS if pattern.search(text)), None
    )


def visit_by_star_code(
    runtime: MaaRuntime,
    code: str,
    *,
    expired: Callable[[], bool] = _no_deadline,
) -> bool:
    """提交一次星空码拜访（开面板、粘贴、点「前往拜访」用 BetterPP 的拜访功能），再照 MaaPetit 的办法等到达。"""
    visit = VisitPlanet(code, runtime.io, runtime.io.set_clipboard, runtime.screen.reader, runtime.now, runtime.log)
    try:
        while not visit.done and not expired():
            runtime.capture()  # 游戏不在前台时在这里等
            frame = runtime.io.grab()
            if frame is not None:
                visit.on_frame(frame)
            runtime.sleep(0.2)
    finally:
        runtime.io.key_up(VK_ALT)
    return visit.ok and _wait_for_arrival(runtime, expired=expired)


def _wait_for_arrival(
    runtime: MaaRuntime,
    *,
    timeout: float = 90.0,
    expired: Callable[[], bool] = _no_deadline,
) -> bool:
    """Observe the one submitted request. Never resend or confirm unknown dialogs."""
    deadline = runtime.now() + timeout
    home_frames = 0
    while not expired() and not runtime.stopped:
        labels = _read_labels(runtime, FULL_ROI)
        reason = _star_visit_rejection(_visit_status_text(labels))
        if reason:
            runtime.log(f"星空码拜访失败：{reason}，不重复请求。")
            return False
        if _has_visit_skip_prompt(labels):
            if not runtime.press_key(VK_ESCAPE, post_delay=0.65):
                return False
            runtime.log("星空码拜访：已识别到达动画并跳过。")
            return True
        # Some visits may go straight to the destination without a visible cutscene.
        home = any(label == "回家" and _hit_in_roi(hit, _RETURN_HOME_ROI) for label, hit in labels)
        home_frames = home_frames + 1 if home else 0
        if home_frames >= 2:
            runtime.log("星空码拜访：已连续识别到回家入口。")
            return True
        remaining = deadline - runtime.now()
        if remaining <= 0:
            runtime.log("星空码拜访：等待结果超时，未确认到达。请检查游戏提示，不重复请求。")
            return False
        runtime.sleep(min(0.30, remaining))
    return False


def recover_position(
    runtime: MaaRuntime,
    *,
    expired: Callable[[], bool] = _no_deadline,
    for_fishing: bool = False,
    star_code: str | None = None,
) -> bool:
    arrived = (
        visit_by_star_code(runtime, star_code, expired=expired)
        if star_code is not None
        else request_recovery_planet_visit(runtime, expired=expired)
    )
    return (
        arrived
        and return_to_own_planet(runtime, expired=expired)
        and _move_after_return(runtime, _DEFAULT_HOME_MOVEMENTS, expired=expired)
        and (not for_fishing or _face_coast(runtime, expired))
    )
