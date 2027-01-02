"""BetterPP 设置，存成 user/config.json。"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from betterpp.flow import FlowsConfig, load_flows


def user_dir() -> Path:
    """设置 / 日志放哪：打包成 BetterPP.exe 时放在 exe 旁边的 user 文件夹，源码运行时放在仓库根目录的 user 文件夹。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "user"
    return Path(__file__).resolve().parents[2] / "user"


CONFIG_PATH = user_dir() / "config.json"

# 推进对话的方式
ADVANCE_SPACE = "space"
ADVANCE_F = "f"
ADVANCE_CLICK = "click"

# 有选项时选哪个
OPTION_FIRST = "first"
OPTION_LAST = "last"
OPTION_RANDOM = "random"
OPTION_NONE = "none"

# 窗口主题
THEME_DARK = "dark"
THEME_LIGHT = "light"
THEME_AUTO = "auto"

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
class AutoPickConfig:
    """自动拾取设置：出现「F 拾取」提示就按 F。"""

    enabled: bool = True
    # 提示要连续几帧都是「拾取」才按（提示刚弹出 / 正在消失的那一帧不按）
    stable_checks: int = 2
    # 长按 F：游戏里长按 F 会把附近能捡的一起捡起来（大范围拾取）。关掉 = 点一下 F，只捡选中的那一个
    long_press: bool = True
    # 长按多久
    hold_ms: int = 1000
    # 按完以后提示还在（比如一堆东西叠在一起），隔多久再按一次
    repress_ms: int = 400
    # 不拾取：提示文字含这些词就不按。只对「拾取」后面还带字的提示有用（要装 OCR 才读得出来）
    blacklist: list[str] = field(default_factory=lambda: ["拾取雪球"])


@dataclass
class AutoCatchConfig:
    """自动跳过新捕获提示（「抓到了！」「上钩了！」「网到了！」这种没有名字牌的气泡，自言自语的气泡也算）。"""

    enabled: bool = True
    # 字出来以后要连续几帧都看到气泡才按
    stable_checks: int = 2
    # 按完以后气泡还在（第一下只是把字补完），隔多久再按
    interval_ms: int = 500


@dataclass
class AutoBugConfig:
    """半自动捕虫：自己用 WASD 走到虫子旁边，虫子头上出现黄色标记就自动点左键挥网。"""

    enabled: bool = False
    # 打开时先按住 Tab 在工具轮盘上选好捕虫网
    equip_net: bool = True
    # 黄色标记要连续几帧都在才挥网
    stable_checks: int = 2
    # 挥完一次网标记还在（没抓到 / 虫子还没飞走），隔多久再挥
    interval_ms: int = 1200


@dataclass
class AutoEatConfig:
    """自动吃饭：弹出「没有力气时无法使用工具…」的提示时按一下 Z，吃快捷栏里的食物。"""

    enabled: bool = True
    # 提示要连续几帧都在才按
    stable_checks: int = 2
    # 两次按 Z 至少隔多久（吃东西有动画，提示可能又弹一次）
    cooldown_ms: int = 3000


@dataclass
class AutoJumpConfig:
    """自动跳跃：画面右边弹出黄色跳跃提示时按一下空格，翻过台阶 / 木栏 / 草丛。"""

    enabled: bool = False


@dataclass
class AutoBroadcastConfig:
    """跳过每日广播：看到每日广播的深橄榄色对话框就开始，一直翻到广播放完（后面的白色对话框也翻）。"""

    enabled: bool = True
    # 对话框要连续几帧都在才开始按
    stable_checks: int = 2
    # 两次点击 / 按空格至少隔多久（打字中按一下补完这句，再按一下下一句）
    interval_ms: int = 300


@dataclass
class RadiantConfig:
    """焕彩提醒：抓到 / 钓到 / 网到焕彩个体时，游戏上方弹出彩虹横幅。要装了文字识别的版本才能用。"""

    enabled: bool = False
    # 横幅弹出时放一声提示音（拜访星空码的横幅也用这个）
    sound: bool = True


@dataclass
class QuickStartConfig:
    """快速启动：启动游戏，并自动点「开始游戏」「进入游戏」。"""

    # PetitPlanet.exe 的完整路径；空 = 自动找（启动器写的注册表，再找默认安装位置）
    game_path: str = ""
    # 启动后自动点开始界面的按钮，直到进入游戏
    auto_enter: bool = True
    # 自动点按钮最多等多久（秒）。第一次点「开始游戏」可能要下载更新，留长一点
    timeout_s: int = 600
    # 打开 BetterPP 时顺便启动游戏
    on_launch: bool = False
    # 进游戏后弹出月卡奖励（「点击任意位置继续」）就自动点掉
    monthly_card: bool = True


@dataclass
class FootprintConfig:
    """自动领取络米足迹（常驻页的卡片 + 每日页的气泡奖励）。"""

    # 快速启动进到游戏里以后，自动领一次
    after_enter: bool = False
    # 等待间隔（秒）：打开 / 关掉页面和跳转以后、点完一张卡片以后、点完「每日」标签以后
    open_wait_s: int = 2
    card_wait_s: int = 3
    daily_wait_s: int = 5


@dataclass
class ShopConfig:
    """快速购买星锚：在售货柜旁边打开「洛米电视购」，买星锚。"""

    # 买几个（今天库存不够就买到库存那么多）
    anchor_count: int = 3


@dataclass
class MusicConfig:
    """自动演奏：拿起乐器、打开演奏界面后按简谱按音符键。"""

    # 用哪种乐器：竖笛（7 个音）/ 吉他（7 个和弦）；曲子按乐器分开
    instrument: str = "竖笛"
    # 演奏哪首（曲子名字，见 music.SONGS 和 user/songs/<乐器>）
    song: str = "小星星"
    # 伴奏：名字里有「伴奏」的曲子，选了就弹它、不弹上面的曲子；空 = 不弹伴奏
    accompaniment: str = ""
    # 速度：原速的百分之几
    speed_percent: int = 100
    # 演奏几遍
    repeat: int = 1
    # 乐队：我这边比约好的时间推后多少毫秒开始（负数 = 提前）；别人听着你慢了就往负的调
    band_offset_ms: int = 0
    # 乐队：我的 ping（游戏里显示的网络延迟，毫秒）；按它的一半提前开始，按下的音和别人的同时到服务器
    band_ping_ms: int = 0


# 合并掉的曲子和伴奏：旧名字 → 新名字
_MERGED_SONGS = {
    "卡农（和弦）": "卡农（和弦长完全版）",
    "卡农（长版）": "卡农（和弦长完全版）",
    "欢乐颂": "欢乐颂（和弦长完全版）",
    "欢乐颂（和弦）": "欢乐颂（和弦长完全版）",
    # 竖笛旋律是玩家自己放的文件，名字不改，只改内置的伴奏
    "We Will Rock You（吉他伴奏）": "We Will Rock You（完全版·吉他伴奏）",
    "We Will Rock You（测试慢速完全版·吉他伴奏）": "We Will Rock You（慢速测试·吉他伴奏）",
    "We Will Rock You（慢速测试完全版·吉他伴奏）": "We Will Rock You（慢速测试·吉他伴奏）",
    "We Will Rock You（沙锤伴奏）": "We Will Rock You（完全版·沙锤伴奏）",
    "We Will Rock You（测试慢速完全版·沙锤伴奏）": "We Will Rock You（慢速测试·沙锤伴奏）",
    "We Will Rock You（慢速测试完全版·沙锤伴奏）": "We Will Rock You（慢速测试·沙锤伴奏）",
    "We Will Rock You（架子鼓伴奏）": "We Will Rock You（完全版·架子鼓伴奏）",
    "We Will Rock You（测试慢速完全版·架子鼓伴奏）": "We Will Rock You（慢速测试·架子鼓伴奏）",
    "We Will Rock You（慢速测试完全版·架子鼓伴奏）": "We Will Rock You（慢速测试·架子鼓伴奏）",
}


@dataclass
class VisitConfig:
    """拜访星空码：复制好星空码以后自动去那个星球。"""

    # 剪贴板里一出现星空码就自动去（关着时要点按钮）
    auto: bool = False


@dataclass
class GiftConfig:
    """去好友家放礼物：手机 → 友呼 → 拜访星球，在赠礼台放友情惊喜礼盒。"""

    # 一次最多送几位（指定了好友时不看这个）
    max_friends: int = 1
    # 只送这些好友：名字或名单上第几位（1，2，3），逗号、顿号隔开；空着 = 从名单最上面开始
    names: str = ""
    # 从码头落地的地方走到赠礼台（先拉高视角）：方向键 + 按住几秒
    route: str = "W0.6 A2"
    # 送完回自己家
    return_home: bool = True
    # 今天（早上 6 点换天）送过的，不再去
    given_day: str = ""
    given_names: list[str] = field(default_factory=list)
    # 上次识别到的好友名单，从上往下
    known: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.route == "W0.8 A0.8 W1.5":  # 最早的默认值，走不到赠礼台
            self.route = GiftConfig.route


@dataclass
class WaterConfig:
    """去好友家浇花：拜访好友，开地图走到方形花田，换洒水桶一列列浇。"""

    # 给谁浇：名字或名单上第几位，逗号、顿号隔开
    names: str = ""
    # 每位家里有几块花田要浇（地图上最大的几块方形棕色地）
    fields: int = 2
    # 一块花田分几列走
    lanes: int = 7
    # 从落地的地方走下码头：方向键 + 按住几秒。后面看着地图走
    route: str = "W2 A0.7 W2.5"
    # 浇完回自己家
    return_home: bool = True
    # 今天（早上 6 点换天）浇过的，不再去
    given_day: str = ""
    given_names: list[str] = field(default_factory=list)
    # 上次识别到的好友名单，从上往下
    known: list[str] = field(default_factory=list)


@dataclass
class TeaConfig:
    """递茶：背包里拿上和煦花果茶，按 T 分享，一杯被接走了再递下一杯。"""

    # 递几杯
    count: int = 10


@dataclass
class CookConfig:
    """半自动烹饪：玩家自己选好菜，反复「跳过动画 → 开始烹饪」做同一道菜。"""

    # 最多做几份，0 = 做到做不了为止
    max_times: int = 0


@dataclass
class RecipeConfig:
    """食谱：按清单做菜、探索新菜、凑整做菜（petit/jobs.py）。"""

    # 菜谱清单，一行一道：「天然沙拉*5」「时鱼汤*3（鲑鱼，自动）」。份数 0 = 做到食材用完
    plan: str = ""
    # 要探索（还没学会）的菜，顿号或换行隔开
    explore: str = ""
    # 留着不用的食材：「鲑鱼*6；香菇*3」
    reserve: str = ""
    # 最高用到哪种品质、几星的食材
    max_quality: str = "blue"
    max_stars: int = 3
    # 清单里没写份数的菜、做选中的菜时做几份，0 = 做到食材用完
    max_portions: int = 0
    # 每轮自动把份数加到最多
    auto_max_batch: bool = True
    # 当天熟练度加满了就换下一道
    stop_when_daily_full: bool = False
    # 凑整做菜：四舍五入后每份至少多卖多少才做（best = 0.4、good = 0.2、even = 不少卖就行）
    value_least: str = "best"
    value_portions: int = 0
    # 凑整做菜：每类食材最难得的用到哪一档
    value_fruit: str = "tree"
    value_vegetable: str = "crop"
    value_fish: str = "home"
    value_flower: str = "shop"
    value_quality: str = "white"
    value_stars: int = 2
    # 每种食材每个星级留几个
    value_keep: int = 0
    # 只算搭配写进日志，不做菜
    value_preview: bool = False


@dataclass
class HybridConfig:
    """杂交：想要的花色、花田多大、排好的花阵、自动摆花（petit/hybrid、petit/jobs.py）。"""

    # 想配的花：花系:花色（petit/hybrid/data.py）
    target: str = "daisy:pastel_pink"
    rows: int = 7
    cols: int = 7
    # 花田四周是空草地，苗可以出到外面
    open_grass: bool = True
    # 好友、友邻来浇了几次水（0~4）
    guest_water: int = 0
    npc_water: int = 0
    # 没成功时锁定谁：m3 = 只锁自己，m1 = 两株都锁
    model: str = "m3"
    avoid_byproducts: bool = False
    # 手头有几株：「粉月季*5；蓝月季*3」。空的 = 用扫描到的
    stock: str = ""
    # 排好的花阵，从左上角一行行排：花的名字、空字符串 = 空着、# = 障碍物
    layout: list[str] = field(default_factory=list)
    layout_rows: int = 0
    layout_cols: int = 0
    # 摆花时每种花至少留几株在包里
    keep_parents: int = 1
    # 摆花：new = 新摆、resume = 接着上次没摆完的、restart = 清空场地重摆
    place_mode: str = "new"


@dataclass
class DailyConfig:
    """每日一条龙里几项任务自己的设置。做哪几项、什么顺序在 flows 里（见 flow.py）。"""

    # 没找到游戏窗口时先快速启动、进到游戏里再开始
    start_game: bool = True
    # 领完飞件后删掉已读的（删了找不回来）
    delete_read_mail: bool = False
    # 兑换码：用内置的公测兑换码 + 自己填的（空格或逗号隔开）
    builtin_codes: bool = True
    custom_codes: str = ""
    # 兑换过 / 已经失效的码，下次不再试
    redeemed_codes: list[str] = field(default_factory=list)


@dataclass
class FishConfig:
    """自动钓鱼（定点）：站在水边拿着鱼竿，自动抛竿、等咬钩、拉线（线太紧会松开一下）。"""

    # 最多钓几竿，0 = 一直钓
    max_casts: int = 0
    # 抛竿时按住左键多久（越久抛得越远）
    cast_hold_ms: int = 350
    # 抛出去以后等多久还没咬钩就收竿重抛
    bite_timeout_s: int = 18
    # 咬钩以后最多拉多久
    reel_timeout_s: int = 45
    # 弹出「没有力气」时按 Z 吃快捷栏里的食物；关掉 = 没力气就停下
    auto_eat: bool = True
    # 开了 Windows HDR 画面发白、红线认不出来时打开：拉线时每 0.48 秒松开一下，不会一直按着把线拉断（会拉得慢一点）
    hdr_safe: bool = False
    # 海岸巡逻 / 星空街市绕桥 / 鱼塘巡逻：最多钓几条，0 = 一直钓
    patrol_max_catches: int = 0
    # 巡逻钓鱼连续几分钟没钓到就停、最多钓几分钟，0 = 不限
    no_catch_stop_min: int = 0
    patrol_max_minutes: int = 0
    # 海岸巡逻 / 鱼塘巡逻怎么瞄准：center_recheck 落点复核微调 / flick_cast 甩狙（第一下直接甩过去，远处的鱼更快）
    cast_strategy: str = "center_recheck"
    # 海岸巡逻 / 鱼塘巡逻钓哪些鱼影：all 全部 / gold_priority 金边优先 / gold_only 只钓金边
    target_quality: str = "all"
    # 海岸巡逻：沿着离海岸线多远的地方走（1280x720 下的像素，越大离水越远）
    coast_offset_px: int = 45
    # 海岸巡逻走丢了（找不到海、太久没钓到）就去一趟别人的星球再回来，从家里的码头重新开始；钓到鱼之前只做一次
    coast_auto_reset: bool = False
    # 复位去哪：填了星空码（像 USA-ABCD1234）就去那个星球，空着 = 从好友名单最上面往下试
    coast_reset_code: str = ""
    # 海岸巡逻碰到码头：contour 贴着外圈绕 / pose 认出码头的准确位置，照固定路线从内陆绕
    coast_pier_mode: str = "contour"
    # 海岸巡逻：全程冲刺走
    coast_always_sprint: bool = False
    # 海岸巡逻：认鱼名和稀有度，记渔获
    coast_record_harvest: bool = True
    # 海岸巡逻：络米足迹有礼物就顺手领；填了时间（HH:MM）就改成每天到点领一次
    coast_claim_footprints: bool = False
    coast_footprints_time: str = ""
    # 海岸巡逻走丢了、地图上也找不到近处的海时，追踪这位友邻走回海边（友邻可能在内陆，默认关）
    coast_track_friend: bool = False
    coast_track_friend_name: str = "艾莎莎尼"
    # 星空街市绕桥：同一个桥角有别的玩家在钓就去下一个
    avoid_competition: bool = True
    # 鱼塘巡逻：白线到头掉头往回走；关掉 = 到头就停
    pond_turn_at_end: bool = True
    # 鱼塘巡逻：白线被斜坡隔断时走过去接上
    pond_cross_slopes: bool = True
    # 鱼塘巡逻：直道上按着 W 一直跑（默认关 = 走一步、松开 W 看清楚、再走下一步，不容易漏鱼）
    pond_run_straight: bool = False
    # 鱼塘巡逻：拐角贴了粉色星星就停下，原地转 180 度再转回来找鱼影
    pond_star_scan: bool = True
    # 鱼塘巡逻：听鱼碰钩的声音，落水后连着这么多秒没听到就收竿重抛（默认关，要录游戏的声音）
    pond_knock_sound: bool = False
    pond_knock_silence_s: int = 8


@dataclass
class TreeConfig:
    """自动砍树：沿着铺好的白线走，在标好的砍树点砍两边的树；也可以不铺路按格数盲砍。"""

    # 怎么走：forward 镜头朝前 / side_left 侧向平移、树在左边 / side_right 树在右边 / low_angle 低俯角倒走 / blind 盲砍
    route: str = "forward"
    # 游戏里「气象钟 → 日照」设的日出、日落：天暗了路的颜色会变，认路按它换算
    sunrise: str = "07:00"
    sunset: str = "16:00"
    # 低俯角倒走时镜头抬多高：0 = 不动镜头，1 = 最仰视
    pitch_u: float = 0.55
    # 砍完长按 F 捡掉落物；走路时碰到也停下来捡
    auto_pickup: bool = True
    pickup_on_move: bool = False
    # 没力气时按 Z 吃快捷栏里的食物；关掉 = 没力气就停下
    auto_eat: bool = True
    # 每棵树按住左键挥斧多少秒
    chop_hold_s: float = 3.5
    # 最多砍几棵，0 = 走到头为止（盲砍按行列数，不看这个）
    max_trees: int = 0
    # 砍完以后沿白线往回走一趟，捡漏掉的掉落物
    collect_after: bool = False
    # 盲砍：第一列树在哪边、每列几棵、几列、同列两棵树之间空几格、列和列之间隔几格（顶上 / 底下，两头都算）
    blind_side: str = "right"
    blind_rows: int = 4
    blind_columns: int = 4
    blind_spacing: int = 1
    blind_across: int = 5
    blind_bridge: int = 2
    # 盲砍：走一格按多久、转身按多久、转身后 / 面向树后 / 挥完斧等多久、长按拾取多久（毫秒）
    blind_up_ms: int = 240
    blind_down_ms: int = 240
    blind_side_ms: int = 240
    blind_turn_ms: int = 20
    blind_turn_wait_ms: int = 500
    blind_face_wait_ms: int = 500
    blind_pickup_ms: int = 1000
    blind_pickup_wait_ms: int = 1000
    blind_chop_hold_s: float = 1.5


@dataclass
class LogConfig:
    """日志：游戏里左下角的日志浮窗、每天一个的日志文件。"""

    # 游戏画面左下角显示最近的操作（每一次点击 / 按键点了哪、为什么、几点几分几秒）
    overlay: bool = True
    # 日志存到 user/logs/betterpp-日期.log
    file: bool = True
    # 日志文件留几天
    keep_days: int = 7
    # 浮窗的半透明深色底；关掉 = 透明，只有字（字带描边，浅色画面上也看得清）
    overlay_background: bool = True
    # 浮窗字号（游戏画面 1440 高时的像素，画面小了按比例缩）
    overlay_font_px: int = 16


@dataclass
class HotkeyConfig:
    """全局热键，空字符串 = 不设。格式如 F10、Ctrl+Alt+K。"""

    # 自动对话、自动拾取、跳过新捕获、自动吃饭一起开关（有任何一个开着就全关，都关着就全开）
    toggle_all: str = "F11"
    # 显示 / 收起 BetterPP 窗口。F12 注册不了全局热键（Windows 留给调试器），是直接看按键状态的，游戏照样收得到 F12
    show_window: str = "F12"
    # 游戏里的日志浮窗开关（默认空着：「全部开关」默认用了 F11；旧设置里 F11 没人用就给它 F11）
    toggle_log: str = ""
    toggle_dialogue: str = "F10"
    toggle_pick: str = "F8"
    toggle_catch: str = ""
    # 半自动捕虫开关（不算在「全部开关」里）
    toggle_bug: str = ""
    # 自动吃饭开关（「全部开关」也管它）
    toggle_eat: str = ""
    # 自动跳跃开关（不算在「全部开关」里）
    toggle_jump: str = "F9"
    # 跳过每日广播开关（「全部开关」也管它）
    toggle_broadcast: str = ""
    # 领取络米足迹（正在领的时候再按一次 = 停下）
    claim_footprint: str = ""
    # 半自动烹饪（正在做的时候再按一次 = 停下）
    cook: str = ""
    # 自动钓鱼（正在钓的时候再按一次 = 停下）
    fish: str = ""
    daily: str = ""
    fish_coastal: str = ""
    fish_bazaar: str = ""
    fish_pond: str = ""
    # 自动砍树、只捡砍树的掉落物（正在跑的时候再按一次 = 停下）
    chop_trees: str = ""
    pickup_drops: str = ""
    # 按菜谱清单做菜、凑整做菜、自动摆花（正在跑的时候再按一次 = 停下）
    recipe_plan: str = ""
    value_cook: str = ""
    flower_place: str = ""
    # 去好友家放礼物（正在送的时候再按一次 = 停下）
    friend_gift: str = ""
    # 去好友家浇花（正在浇的时候再按一次 = 停下）
    water_flowers: str = ""
    # 快速购买星锚（正在买的时候再按一次 = 停下）
    buy_anchor: str = ""
    # 一键领取（测试中；正在领的时候再按一次 = 停下）
    collect_all: str = ""
    # 递茶（正在递的时候再按一次 = 停下）
    share_tea: str = ""
    # 自动演奏（正在演奏的时候再按一次 = 停下）
    play_music: str = ""


@dataclass
class AppConfig:
    """整个程序的设置。"""

    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)
    # 游戏窗口标题（任一匹配即可）
    window_titles: list[str] = field(default_factory=lambda: ["PetitPlanet", "星布谷地", "Petit Planet"])
    # 截图间隔
    capture_interval_ms: int = 50
    # 热键默认值的版本：2 起「全部开关」默认 F11（旧设置文件里存的空热键要改过来）
    hotkey_version: int = 2
    # 窗口主题：dark（默认）/ light / auto（跟随系统）
    ui_theme: str = THEME_DARK
    auto_dialogue: AutoDialogueConfig = field(default_factory=AutoDialogueConfig)
    auto_pick: AutoPickConfig = field(default_factory=AutoPickConfig)
    auto_catch: AutoCatchConfig = field(default_factory=AutoCatchConfig)
    auto_bug: AutoBugConfig = field(default_factory=AutoBugConfig)
    auto_eat: AutoEatConfig = field(default_factory=AutoEatConfig)
    auto_jump: AutoJumpConfig = field(default_factory=AutoJumpConfig)
    auto_broadcast: AutoBroadcastConfig = field(default_factory=AutoBroadcastConfig)
    radiant: RadiantConfig = field(default_factory=RadiantConfig)
    quick_start: QuickStartConfig = field(default_factory=QuickStartConfig)
    footprint: FootprintConfig = field(default_factory=FootprintConfig)
    cook: CookConfig = field(default_factory=CookConfig)
    recipes: RecipeConfig = field(default_factory=RecipeConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    fish: FishConfig = field(default_factory=FishConfig)
    tree: TreeConfig = field(default_factory=TreeConfig)
    daily: DailyConfig = field(default_factory=DailyConfig)
    flows: FlowsConfig = field(default_factory=FlowsConfig)
    shop: ShopConfig = field(default_factory=ShopConfig)
    visit: VisitConfig = field(default_factory=VisitConfig)
    gift: GiftConfig = field(default_factory=GiftConfig)
    water: WaterConfig = field(default_factory=WaterConfig)
    tea: TeaConfig = field(default_factory=TeaConfig)
    music: MusicConfig = field(default_factory=MusicConfig)
    log: LogConfig = field(default_factory=LogConfig)

    def save(self, path: Path = CONFIG_PATH) -> None:
        """写到临时文件再替换，两个线程同时保存、或保存到一半退出都不会留下半截文件。"""
        with _SAVE_LOCK:
            # 在锁里取快照：两个线程先后保存时，后写的一定是最新的设置
            text = json.dumps(asdict(self), ensure_ascii=False, indent=2)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> AppConfig:
        """读设置，见 load_checked。"""
        return cls.load_checked(path)[0]

    @classmethod
    def load_checked(cls, path: Path = CONFIG_PATH) -> tuple[AppConfig, bool]:
        """读设置；文件不存在、字段缺失或类型不对时用默认值，多余字段忽略。

        返回 (设置, 能不能保存)。文件坏了（手改出错、记事本存成带 BOM 等读不了）时，
        先改名成 config.json.bad-时间 留底再用默认值；连改名都失败（文件被占用等）就返回「不能保存」，
        调用方这次别保存，免得把用户的文件用默认值覆盖掉。
        """
        if not path.exists():
            return cls(), True
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict):
                raise TypeError("最外层不是对象")
        except (OSError, ValueError, TypeError) as e:
            backup = path.with_name(f"{path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}")
            try:
                os.replace(path, backup)
            except OSError:
                print(f"设置文件读不了（{e}），也没法备份，这次用默认设置且不保存", file=sys.stderr)
                return cls(), False
            print(f"设置文件读不了（{e}），已改名为 {backup.name}，改用默认设置", file=sys.stderr)
            return cls(), True
        sections = {}
        for name, klass in _SECTIONS.items():
            section_raw = raw.get(name)
            sections[name] = klass(**_known(klass, section_raw if isinstance(section_raw, dict) else {}))
        # 内置的两首卡农、两首欢乐颂各合成了一首「和弦长完全版」，We Will Rock You 的伴奏从四套合成了两套：设置里存着旧名字的改成新的
        music_cfg = sections["music"]
        music_cfg.song = _MERGED_SONGS.get(music_cfg.song, music_cfg.song)
        music_cfg.accompaniment = _MERGED_SONGS.get(music_cfg.accompaniment, music_cfg.accompaniment)
        # 旧版只有一个热键 toggle_hotkey（开关自动对话），搬到新的 hotkeys.toggle_dialogue
        old = raw.get("toggle_hotkey")
        if isinstance(old, str) and not isinstance(raw.get("hotkeys"), dict):
            hk = sections["hotkeys"]
            hk.toggle_dialogue = old
            # 旧版正好用的是 F8（新版自动拾取的默认热键）：自动拾取先不设热键，免得两个撞在一起
            if old.strip().upper() == hk.toggle_pick.upper():
                hk.toggle_pick = ""
            # 同样，旧版用的是 F11（新版「全部开关」的默认热键）：全部开关先不设
            if old.strip().upper() == hk.toggle_all.upper():
                hk.toggle_all = ""
        hk = sections["hotkeys"]
        raw_hk = raw.get("hotkeys") if isinstance(raw.get("hotkeys"), dict) else {}

        def others(name: str) -> set[str]:
            """除了 name 以外，别的热键现在用的键（大写）。"""
            return {getattr(hk, f.name).strip().upper() for f in fields(hk) if f.name != name}

        version = raw.get("hotkey_version")
        if not isinstance(version, int) or version < 2:
            # 0.6.0 及以前「全部开关」默认不设，存下来的是空的（或者没有这一项）：改成新默认 F11，别的热键已经用了 F11 就空着
            old_all = raw_hk.get("toggle_all")
            if not isinstance(old_all, str) or not old_all.strip():
                hk.toggle_all = "" if "F11" in others("toggle_all") else "F11"
            raw = {**raw, "hotkey_version": 2}
        # 「显示 / 收起窗口」是新加的：设置文件里没有这一项、别的热键又已经用了 F12 时先空着，免得两个撞在一起
        if not isinstance(raw_hk.get("show_window"), str) and "F12" in others("show_window"):
            hk.show_window = ""
        # 「自动跳跃开关」是新加的：设置文件里没有这一项、F9 已经给了别的热键时先空着
        if not isinstance(raw_hk.get("toggle_jump"), str) and "F9" in others("toggle_jump"):
            hk.toggle_jump = ""
        # 「日志浮窗开关」是新加的：设置文件里没有这一项、F11 又没被别的热键用时给它 F11
        if not isinstance(raw_hk.get("toggle_log"), str) and "F11" not in others("toggle_log"):
            hk.toggle_log = "F11"
        flows = load_flows(raw.get("flows"), raw.get("daily"))
        return cls(**_known(cls, raw), **sections, flows=flows), True


_SAVE_LOCK = threading.Lock()

# 嵌套的几段设置
_SECTIONS: dict[str, type] = {
    "hotkeys": HotkeyConfig,
    "auto_dialogue": AutoDialogueConfig,
    "auto_pick": AutoPickConfig,
    "auto_catch": AutoCatchConfig,
    "auto_bug": AutoBugConfig,
    "auto_eat": AutoEatConfig,
    "auto_jump": AutoJumpConfig,
    "auto_broadcast": AutoBroadcastConfig,
    "radiant": RadiantConfig,
    "quick_start": QuickStartConfig,
    "footprint": FootprintConfig,
    "cook": CookConfig,
    "recipes": RecipeConfig,
    "hybrid": HybridConfig,
    "fish": FishConfig,
    "tree": TreeConfig,
    "daily": DailyConfig,
    "shop": ShopConfig,
    "visit": VisitConfig,
    "gift": GiftConfig,
    "water": WaterConfig,
    "tea": TeaConfig,
    "music": MusicConfig,
    "log": LogConfig,
}

# 有固定取值的字段
_CHOICES = {
    "advance": {ADVANCE_SPACE, ADVANCE_F, ADVANCE_CLICK},
    "option_mode": {OPTION_FIRST, OPTION_LAST, OPTION_RANDOM, OPTION_NONE},
    "ui_theme": {THEME_DARK, THEME_LIGHT, THEME_AUTO},
    "route": {"forward", "side_left", "side_right", "low_angle", "blind"},
    "blind_side": {"left", "right"},
    "coast_pier_mode": {"contour", "pose"},
    "target_quality": {"all", "gold_priority", "gold_only"},
    "max_quality": {"white", "blue", "purple", "gold"},
    "value_quality": {"white", "blue", "purple", "gold"},
    "value_least": {"best", "good", "even"},
    "value_fruit": {"tree", "islet_tree", "crop", "bred", "limited"},
    "value_vegetable": {"bamboo", "crop", "mushroom", "bred"},
    "value_fish": {"home", "beach", "islet", "limited"},
    "value_flower": {"shop", "islet", "bred", "limited"},
    "model": {"m3", "m1"},
    "place_mode": {"new", "resume", "restart"},
    "instrument": {"竖笛", "吉他", "沙锤", "架子鼓"},
}
# 数值字段的范围
_RANGES = {
    "interval_ms": (50, 5000),
    "before_advance_delay_ms": (0, 3000),
    "option_stable_checks": (1, 10),
    "after_option_delay_ms": (0, 5000),
    "option_loop_limit": (1, 100),
    "capture_interval_ms": (10, 1000),
    "stable_checks": (1, 10),
    "repress_ms": (100, 5000),
    "timeout_s": (60, 3600),
    "keep_days": (1, 365),
    "hold_ms": (200, 5000),
    "max_times": (0, 999),
    "anchor_count": (1, 99),
    "max_friends": (1, 75),
    "fields": (1, 9),
    "lanes": (1, 30),
    "count": (1, 99),
    "speed_percent": (25, 300),
    "repeat": (1, 99),
    "cooldown_ms": (500, 30000),
    "overlay_font_px": (10, 40),
    "max_casts": (0, 999),
    "cast_hold_ms": (80, 1500),
    "bite_timeout_s": (8, 40),
    "reel_timeout_s": (15, 60),
    "patrol_max_catches": (0, 999),
    "coast_offset_px": (-40, 260),
    "pitch_u": (0, 1),
    "chop_hold_s": (1, 15),
    "max_trees": (0, 9999),
    "blind_rows": (1, 99),
    "blind_columns": (1, 99),
    "blind_spacing": (0, 19),
    "blind_across": (2, 21),
    "blind_bridge": (2, 21),
    "blind_up_ms": (1, 999),
    "blind_down_ms": (1, 999),
    "blind_side_ms": (1, 999),
    "blind_turn_ms": (1, 99),
    "blind_turn_wait_ms": (0, 2000),
    "blind_face_wait_ms": (0, 999),
    "blind_pickup_ms": (200, 5000),
    "blind_pickup_wait_ms": (0, 5000),
    "blind_chop_hold_s": (1, 15),
    "max_stars": (1, 3),
    "max_portions": (0, 999),
    "value_portions": (0, 999),
    "value_stars": (1, 3),
    "value_keep": (0, 999),
    "rows": (1, 15),
    "cols": (1, 15),
    "guest_water": (0, 4),
    "npc_water": (0, 4),
    "layout_rows": (0, 15),
    "layout_cols": (0, 15),
    "keep_parents": (0, 99),
    "open_wait_s": (1, 30),
    "card_wait_s": (1, 30),
    "daily_wait_s": (1, 30),
}


def _known(klass: type, raw: dict) -> dict:
    """只留 klass 认识、类型和默认值一致的字段；数值超范围的夹到范围内。类型不对的丢掉，用默认值。"""
    defaults = klass()
    out: dict = {}
    for f in fields(klass):
        if f.name not in raw:
            continue
        value = raw[f.name]
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            ok = isinstance(value, bool)
        elif isinstance(default, int):
            ok = isinstance(value, int) and not isinstance(value, bool)
            if ok and f.name in _RANGES:
                lo, hi = _RANGES[f.name]
                value = min(max(value, lo), hi)
        elif isinstance(default, float):
            # 小数项写成整数也行；json 能读进 NaN / Infinity，比大小会漏过去，直接不要
            ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            if ok:
                lo, hi = _RANGES.get(f.name, (value, value))
                value = float(min(max(value, lo), hi))
        elif isinstance(default, str):
            ok = isinstance(value, str) and (f.name not in _CHOICES or value in _CHOICES[f.name])
        elif isinstance(default, list):
            ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
        else:
            ok = False  # 嵌套的几段（_SECTIONS）由调用方单独处理
        if ok:
            out[f.name] = value
    return out
