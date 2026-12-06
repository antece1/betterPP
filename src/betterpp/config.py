"""BetterPP 设置，存成 user/config.json。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[2] / "user" / "config.json"

# 推进对话的方式
ADVANCE_SPACE = "space"
ADVANCE_F = "f"
ADVANCE_CLICK = "click"

# 有选项时选哪个
OPTION_FIRST = "first"
OPTION_LAST = "last"
OPTION_RANDOM = "random"
OPTION_NONE = "none"

# 星布谷地邻居 / 商店菜单里常见的选项：选了会进别的界面或绕回同一个菜单，碰到就停下等人选。
# 只有装了 OCR（能读出选项文字）时才生效。
DEFAULT_PAUSE_KEYWORDS = [
    "聊一聊",
    "送礼",
    "友邻服饰",
    "搬家",
    "星海旅行",
    "星空街市",
    "商店",
    "购买",
    "出售",
    "再见",
    "没什么事",
    "继续食用",
]


@dataclass
class AutoDialogueConfig:
    """自动对话设置。"""

    enabled: bool = True
    # 推进对话：space（默认，按空格）/ f / click（点对话框）
    advance: str = ADVANCE_SPACE
    # 两次操作之间的最短间隔（默认 200ms）
    interval_ms: int = 200
    # 每次推进前额外等多久
    before_advance_delay_ms: int = 0
    # 有选项时选哪个：first（默认）/ last / random / none
    option_mode: str = OPTION_FIRST
    # 选项要连续几次识别结果一致才点（选项是一个个弹出来的，防止只看到一半就点）
    option_stable_checks: int = 2
    # 点完选项后多久内不再操作
    after_option_delay_ms: int = 600
    # 同一组选项在 60 秒内点了这么多次还在 → 多半是绕回同一个菜单，停下等人选
    option_loop_limit: int = 3
    # 用 OCR 读选项文字（需要装 ocr 可选依赖）
    ocr_enabled: bool = True
    # 优先选：选项里含这些词就直接选它
    priority_keywords: list[str] = field(default_factory=list)
    # 暂停：选项里含这些词就不自动选，等人选
    pause_keywords: list[str] = field(default_factory=lambda: list(DEFAULT_PAUSE_KEYWORDS))
    # 对话结束 10 秒内碰到黑屏就点一下。星布谷地里有没有这种黑屏旁白还不确定，默认关。
    click_black_screen: bool = False


@dataclass
class AppConfig:
    """整个程序的设置。"""

    # 开关自动对话的全局热键
    toggle_hotkey: str = "F10"
    # 游戏窗口标题（任一匹配即可）
    window_titles: list[str] = field(default_factory=lambda: ["PetitPlanet", "星布谷地", "Petit Planet"])
    # 截图间隔
    capture_interval_ms: int = 50
    auto_dialogue: AutoDialogueConfig = field(default_factory=AutoDialogueConfig)

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> AppConfig:
        """读设置；文件不存在或字段缺失时用默认值，多余字段忽略。"""
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        dialogue_raw = raw.get("auto_dialogue", {})
        dialogue = AutoDialogueConfig(**_known(AutoDialogueConfig, dialogue_raw))
        top = _known(cls, raw)
        top.pop("auto_dialogue", None)
        return cls(**top, auto_dialogue=dialogue)


def _known(klass: type, raw: dict) -> dict:
    names = {f.name for f in fields(klass)}
    return {k: v for k, v in raw.items() if k in names}
