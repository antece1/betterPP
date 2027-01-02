"""每日一条龙的流程：一套流程 = 一串排好顺序的任务，勾上的从上到下做。可以存好几套，各自定时。

这里只有数据（有哪些任务、内置的几套、从设置文件里读）；怎么做在 daily_runner.py，界面在 flow_gui.py。
任务自己的设置（钓几条、等几秒）所有流程共用，不跟着流程存。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskInfo:
    label: str  # 日志、结果里的名字
    title: str  # 界面上的名字
    note: str  # 界面上的说明


TASKS: dict[str, TaskInfo] = {
    "mail": TaskInfo("飞件箱", "领取飞件箱", "打开手机里的飞件箱，「日常飞件」「系统飞件」各点一次「领取全部」"),
    "events": TaskInfo(
        "活动中心", "活动中心签到与领奖", "七盏茶签到一天，带红点的活动页点「领取」（不点购买、充值、前往）"
    ),
    "footprint": TaskInfo("络米足迹", "领取络米足迹", "和启动页的「领取络米足迹」一样：常驻和每日都领"),
    "encyclopedia": TaskInfo("万象收藏", "领取万象收藏", "带礼物角标的分类、收集度、收藏值一个个领"),
    "bazaar": TaskInfo(
        "星空街市每日交游", "星空街市每日交游", "要已经站在星空街市里（还不会自己走过去）：打开街市导览领每日交游"
    ),
    "redeem": TaskInfo("兑换码", "兑换码", "手机 → 设置 → 账号 → 前往兑换，一个个试；用过的、失效的记下来下次不再试"),
    "gift": TaskInfo(
        "去好友家放礼物",
        "去好友家放礼物（测试）",
        "在大世界里：拜访好友，在赠礼台放友情惊喜礼盒，送完回家。人会换地方，要站好位置的任务（比如钓鱼）排在后面要留意",
    ),
    "water": TaskInfo(
        "去好友家浇花",
        "去好友家浇花（测试）",
        "在大世界里：拜访好友，看着地图走到花田，用洒水桶浇完再回家。人会换地方，要站好位置的任务排在后面要留意",
    ),
    "coastal": TaskInfo("海岸巡逻钓鱼", "海岸巡逻钓鱼", "要站在海边沙滩上：沿海岸线走着找鱼影钓，停下来以后再做下一项"),
    "bazaar_fish": TaskInfo(
        "星空街市绕桥钓鱼", "星空街市绕桥钓鱼", "要站在星空街市拱桥附近：在四个桥角之间来回钓，停下来以后再做下一项"
    ),
    "pond": TaskInfo("鱼塘巡逻钓鱼", "鱼塘巡逻钓鱼", "要站在鱼塘边的白线上：沿白线走着找鱼影钓，停下来以后再做下一项"),
    "tree": TaskInfo(
        "自动砍树", "自动砍树", "要站在铺好的白线起点上（盲砍站在第一个砍树点下面一格）：沿路砍到头，再做下一项"
    ),
    "tree_pickup": TaskInfo(
        "拾取砍树掉落物", "拾取砍树掉落物", "要站在砍树的白线上：沿路走一趟捡掉落物，路线和「自动砍树」的设置一样"
    ),
    "fish": TaskInfo("定点钓鱼", "定点钓鱼", "要站在水边、拿着鱼竿、面朝水面：一竿接一竿，停下来以后再做下一项"),
    "cook": TaskInfo(
        "半自动烹饪", "半自动烹饪", "要已经打开烹饪台、点好菜，所以放在最前面：反复做到材料用完或者做够份数"
    ),
    "recipe_plan": TaskInfo(
        "按菜谱清单做菜", "按菜谱清单做菜", "要已经打开烹饪台，所以放在最前面：照「食谱」页的清单一道道找到菜、做够份数"
    ),
    "value_cook": TaskInfo(
        "凑整做菜", "凑整做菜", "要已经打开烹饪台、选中一道「完美」熟练度的菜：挑四舍五入后多卖钱的食材搭配来做"
    ),
    "buy_anchor": TaskInfo("快速购买星锚", "快速购买星锚", "要站在售货柜旁边：打开商城买设置里个数的星锚"),
    "tea": TaskInfo("递茶", "递茶（测试）", "在大世界里：背包里拿上和煦花果茶，按 T 一杯杯递出去"),
    "close_game": TaskInfo("关游戏", "关闭游戏", "关掉游戏窗口。不管排在哪里，都等别的做完最后才关"),
}
# 一直做到停下为止的：设置里没限制的话，排在后面的要等很久
ENDLESS = ("coastal", "bazaar_fish", "pond", "fish")

# 内置的几套：(名字, 任务和勾没勾)
PRESETS: list[tuple[str, tuple[tuple[str, bool], ...]]] = [
    (
        "日常领奖",
        (
            ("mail", True),
            ("events", True),
            ("footprint", True),
            ("encyclopedia", True),
            ("bazaar", False),
            ("redeem", False),
            ("gift", False),
            ("water", False),
            ("close_game", False),
        ),
    ),
    ("海岸巡逻钓鱼", (("coastal", True), ("close_game", False))),
    ("星空街市绕桥钓鱼", (("bazaar_fish", True), ("close_game", False))),
    ("鱼塘巡逻钓鱼", (("pond", True), ("close_game", False))),
    ("自动砍树", (("tree", True), ("tree_pickup", False), ("close_game", False))),
    ("半自动烹饪", (("cook", True), ("close_game", False))),
]


@dataclass
class FlowTask:
    key: str
    on: bool = True


@dataclass
class Flow:
    name: str
    tasks: list[FlowTask] = field(default_factory=list)
    timed: bool = False  # 每天到 time 自动开始（BetterPP 要开着）
    time: str = "06:00"

    def keys(self, start: str | None = None) -> list[str]:
        """勾上的任务，按顺序；start = 从这一项开始往下。"""
        names = [t.key for t in self.tasks]
        first = names.index(start) if start in names else 0
        return [t.key for t in self.tasks[first:] if t.on]

    def find(self, key: str) -> FlowTask | None:
        return next((t for t in self.tasks if t.key == key), None)


def preset(name: str) -> Flow:
    return Flow(name, [FlowTask(k, on) for k, on in dict(PRESETS)[name]])


@dataclass
class FlowsConfig:
    items: list[Flow] = field(default_factory=lambda: [preset(name) for name, _ in PRESETS[:3]])
    current: int = 0
    gift_added: bool = True  # 已经把「去好友家放礼物」补进以前存的流程了（只补一次，去掉了不再加回来）

    @property
    def flow(self) -> Flow:
        """现在选着的那一套。"""
        return self.items[min(max(self.current, 0), len(self.items) - 1)]

    def unique_name(self, name: str) -> str:
        used = {f.name for f in self.items}
        if name not in used:
            return name
        n = 2
        while f"{name} {n}" in used:
            n += 1
        return f"{name} {n}"


def _add_gift(items: list[Flow]) -> None:
    """以前存的「日常领奖」里补上送礼，不勾。插在一直做不停的任务和关游戏前面，不然轮不到它。"""
    flow = next((f for f in items if f.name == PRESETS[0][0]), None)
    if flow is None or flow.find("gift") is not None:
        return
    late = (*ENDLESS, "close_game")
    at = next((i for i, t in enumerate(flow.tasks) if t.key in late), len(flow.tasks))
    flow.tasks.insert(at, FlowTask("gift", False))


def load_flows(raw: object, old_daily: object) -> FlowsConfig:
    """读设置里的 flows；没有就用内置的，再把旧版「每日一条龙」勾的几项（old_daily）搬进第一套。不认识的任务丢掉。"""
    items: list[Flow] = []
    source = raw.get("items") if isinstance(raw, dict) else None
    for f in source if isinstance(source, list) else []:
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"].strip():
            continue
        flow = Flow(f["name"].strip())
        tasks = f.get("tasks")
        for t in tasks if isinstance(tasks, list) else []:
            key = t.get("key") if isinstance(t, dict) else None
            if isinstance(key, str) and key in TASKS and flow.find(key) is None:
                flow.tasks.append(FlowTask(key, t.get("on") is not False))
        flow.timed = f.get("timed") is True
        if isinstance(f.get("time"), str) and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", f["time"]):
            flow.time = f["time"]
        items.append(flow)
    if items:
        if isinstance(raw, dict) and raw.get("gift_added") is not True:
            _add_gift(items)
        current = raw.get("current") if isinstance(raw, dict) else 0
        valid = isinstance(current, int) and not isinstance(current, bool) and 0 <= current < len(items)
        return FlowsConfig(items, current if valid else 0)
    flows = FlowsConfig()
    if isinstance(old_daily, dict):
        for task in flows.items[0].tasks:
            if isinstance(old_daily.get(task.key), bool):
                task.on = old_daily[task.key]
    return flows
