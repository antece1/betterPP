"""自动砍树的总入口：按设置选一条路线跑完，要的话再沿路往回捡一遍掉落物。

路线本身（认路、走位、挥斧）在同一个目录的其他文件里，都是从 MaaPetit 移植的，这里只管选哪条、传设置、报进度。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from betterpp.config import TreeConfig
from betterpp.tree import blind, drop_pickup, line, line_walk, low_angle_walk, side_walk
from betterpp.tree import chopping as tc
from betterpp.tree.host import NavigationError, Runtime, TaskStopped, TextLines, TreeIO, tree_counter
from betterpp.tree.pickup_prompt import PickupDetector
from betterpp.tree.vision import TreeChoppingVision

CHOP = "chop"
PICKUP = "pickup"

# 这些原因停下时，人还站在路上，接着往回捡是有意义的
PICKUP_AFTER = ("route_end", "no_stamina", "max_trees_reached", "vitality_exhausted")

STOP_ZH = {
    "route_end": "走到路线终点了",
    "max_trees_reached": "砍够设定的棵数了",
    "vitality_exhausted": "联机生机值用完了",
    "no_stamina": "没有力气了，也没有可吃的食物",
    "eat_blocked": "没有力气了，开着对话框没法吃东西",
    "axe_equip_failed": "没能换上斧头",
    "no_start_line": "脚下没认出白线",
    "corner_needs_camera": "白线在这里拐弯，没法转镜头",
    "no_white_line": "附近没找到白线",
    "no_more_trees": "走了很远没再看到砍树点",
    "nothing_ahead": "前面没有路了",
    "steps_without_tree": "走了很多步都没遇到树（多半被挡住了）",
    "detector_unavailable": "识别模型加载不了",
    "line_lost": "看不到脚下的白线了",
    "empty_frame": "没拿到游戏画面",
    "model_unavailable": "识别模型加载不了",
    "blind_stopped": "盲砍没走完就停了",
    "unsupported_aspect": "画面不是 16:9 / 16:10",
}


def route_params(config: TreeConfig) -> dict[str, Any]:
    """设置 → 上游那套参数名（盲砍、捡掉落物都从这里拿）。"""
    params: dict[str, Any] = {
        "sunrise": config.sunrise,
        "sunset": config.sunset,
        "pitch_u": config.pitch_u,
        "auto_pickup": config.auto_pickup,
        "pickup_on_move": config.pickup_on_move,
        "auto_eat": config.auto_eat,
    }
    if config.route in ("side_left", "side_right"):
        params |= {"route_style": "line", "line_walk": "side", "tree_side": config.route.removeprefix("side_")}
    elif config.route == "forward":
        params |= {"route_style": "line", "line_walk": "forward"}
    elif config.route == "low_angle":
        params["route_style"] = tc.ROUTE_STYLE_LOW_ANGLE_BACKWARD
    else:
        params |= {
            "route_style": "blind",
            "side": config.blind_side,
            "rows": config.blind_rows,
            "columns": config.blind_columns,
            "spacing": config.blind_spacing,
            "across": config.blind_across,
            "bridge": config.blind_bridge,
            "up_ms": config.blind_up_ms,
            "down_ms": config.blind_down_ms,
            "side_ms": config.blind_side_ms,
            "turn_ms": config.blind_turn_ms,
            "turn_wait_ms": config.blind_turn_wait_ms,
            "face_wait_ms": config.blind_face_wait_ms,
            "pickup_ms": config.blind_pickup_ms,
            "pickup_wait_ms": config.blind_pickup_wait_ms,
            "blind_chop_hold_s": config.blind_chop_hold_s,
        }
    return params


class TreeJob:
    """一趟自动砍树（mode=CHOP）或者只捡掉落物（mode=PICKUP）。run() 在自己的线程里跑，跑完所有键都松开。"""

    def __init__(
        self,
        config: TreeConfig,
        io: TreeIO,
        should_stop: Callable[[], bool],
        log: Callable[[str], None],
        reader: TextLines | None = None,
        *,
        mode: str = CHOP,
        verbose: bool = False,
    ) -> None:
        self.config = config
        self.mode = mode
        self.should_stop = should_stop
        self.log = log
        self.runtime = Runtime(io, should_stop, log, reader, verbose=verbose)
        self.trees = 0
        self.pickups = 0
        self.code = ""  # 为什么停的（STOP_ZH / drop_pickup.ENDS 的键），还没停是空的

    def progress(self) -> str:
        """状态栏上显示的进度。"""
        return f"捡了 {self.pickups} 次" if self.mode == PICKUP else f"砍了 {self.trees} 棵"

    @property
    def stop_reason(self) -> str:
        """为什么停的，写给人看的；手动停下的是空的（和巡逻钓鱼一样）。"""
        if self.code == "stopped":
            return ""
        return STOP_ZH.get(self.code) or drop_pickup.ENDS.get(self.code) or self.code

    def summary(self) -> str:
        if self.mode == CHOP and self.pickups:
            return f"{self.progress()}，往回捡了 {self.pickups} 次"
        return self.progress()

    def run(self) -> bool:
        """跑完返回 True；中途停止、走丢、发不出按键返回 False，原因在 stop_reason。"""
        tree_counter.on_count = self._count
        try:
            if self.mode == PICKUP:
                return self._pickup(back=False)
            ok = self._chop()
            if self.config.collect_after and self.code in PICKUP_AFTER and not self.should_stop():
                self._collect_back()
            return ok
        except TaskStopped:
            self.code = "stopped"
            return False
        except NavigationError as e:
            self.code = "stopped" if self.should_stop() else str(e)
            return False
        finally:
            tree_counter.on_count = None
            self.runtime._foreground_input().release()

    def _count(self, count: int) -> None:
        self.trees = count

    def _chop(self) -> bool:
        config, runtime = self.config, self.runtime
        params = route_params(config)
        if config.route == "blind":
            ok = blind.run_blind_tree_route(runtime, blind.BlindLayout.parse(params))
            self.code = "stopped" if self.should_stop() else ("route_end" if ok else "blind_stopped")
            return ok
        common: dict[str, Any] = {
            "chop_hold_s": config.chop_hold_s,
            "pickup_hold_s": tc.DEFAULT_PICKUP_HOLD_S if config.auto_pickup else None,
            "pickup_on_move": config.auto_pickup and config.pickup_on_move,
            "auto_eat": config.auto_eat,
            "max_trees": config.max_trees,
        }
        adapter = runtime._foreground_input()
        vision = TreeChoppingVision()
        if config.route == "low_angle":
            result = low_angle_walk.run_low_angle_backward_route(
                runtime,
                adapter,
                vision,
                pitch_u=low_angle_walk.parse_low_angle_pitch_u(config.pitch_u),
                **common,
            )
        elif config.route == "forward":
            sunrise, sunset, ok = line.parse_sun_hours(config.sunrise, config.sunset)
            if not ok:
                self.log("日出日落设置不对（日落要晚于日出，白天和夜里都至少 6 小时），先按 07:00 / 16:00 算")
            result = line_walk.run_line_route(runtime, adapter, vision, sunrise_h=sunrise, sunset_h=sunset, **common)
        else:
            result = side_walk.run_side_route(
                runtime, adapter, vision, tree_side=config.route.removeprefix("side_"), **common
            )
        self.trees = result.trees_chopped
        self.code = "stopped" if self.should_stop() else result.stop_reason
        return result.succeeded

    def _collect_back(self) -> None:
        if self.config.route == "blind":
            self.log("盲砍不认路，没法沿路往回捡")
            return
        chopped = self.code
        self.log("砍完了，掉头沿路往回捡掉落物")
        self._pickup(back=True)
        if self.code != "stopped":
            self.code = chopped  # 汇总里写的是砍树为什么结束，捡的那一趟自己写了日志

    def _pickup(self, *, back: bool) -> bool:
        runtime = self.runtime
        result = drop_pickup.run_pickup(
            runtime,
            runtime._foreground_input(),
            TreeChoppingVision(),
            PickupDetector(horizontal_scale_fn=lambda: runtime.capture_horizontal_scale),
            route_params(self.config),
            back=back,
        )
        self.pickups = result.holds
        self.code = result.stop_reason
        return result.succeeded
