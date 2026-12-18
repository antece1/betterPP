"""自动演奏：拿起乐器、打开演奏界面后，按简谱一个个按音符键。

乐器的 7 个音符键：1 do = A、2 re = S、3 mi = D、4 fa = F、5 so = J、6 la = K、7 ti = L（只有一个八度）。

曲子用简谱写（空格隔开，「|」小节线可写可不写）：
- 1~7：一个音，一拍；0：休止一拍
- 「-」单独一个：前一个音（或休止）再延长一拍
- 后面加「_」：半拍（「5_」）；加「__」：四分之一拍
- 后面加「.」：附点，长度乘 1.5（「5.」= 一拍半，「5_.」= 3/4 拍）；「..」双附点乘 1.75
- 和弦：两个音写在方括号里（「[35]」），后面一样可以加「_」「.」，也可以跟「-」。
  游戏里同时按的话高音会盖掉低音，所以先按低的、隔一小会儿（CHORD_STAGGER）再按高的；
  最多两个音，旋律音放在高的那个（和声音写在旋律音下面）

乐器分开放曲子：竖笛的 7 个键是 1 do 到 7 ti；吉他的 7 个键是 7 个和弦（C Dm Em F G Am G7），
吉他的曲子里 1~7 就是这 7 个和弦，一个数字扫一下弦（别用「[135]」，会同时按三个和弦）。
沙锤只有两个键：曲子里写 1 = F 轻摇、2 = J 重摇；架子鼓：1 = F 咚（敲中间）、2 = J 哒（敲侧面）（写别的数字读不进来）。

除了内置的曲子，user/songs/<乐器> 文件夹里的 .txt 也会读进来（文件名就是曲子名，不上传 GitHub；
直接放在 user/songs 里的算竖笛的）：
- 「#」开头的行是注释
- 「速度 72」（或「bpm 72」）一行：每分钟几拍，不写就是 90
- 其余的行都是简谱

开始时没看到演奏界面、人在大世界：右下角有「♫ T」图标（乐器已经拿在手上）就直接按 T；
没有就自己拿出乐器——按 E 开背包 → 点「杂物」分类 → 点乐器 → 「拿在手上」→ 按 T。

在单独的后台线程里跑（按时间点按键，截图线程那几十毫秒的间隔会让节奏不稳）。
"""

from __future__ import annotations

import bisect
import ctypes
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from betterpp import vision
from betterpp.config import user_dir

# 7 个音符键：1 do … 7 ti
NOTE_KEYS = {1: 0x41, 2: 0x53, 3: 0x44, 4: 0x46, 5: 0x4A, 6: 0x4B, 7: 0x4C}  # A S D F J K L
NOTE_KEY_NAMES = {1: "A", 2: "S", 3: "D", 4: "F", 5: "J", 6: "K", 7: "L"}

OPEN_TIMEOUT = 5.0  # 开始时这么久都没看到音符键就停
COUNT_IN = 0.5  # 看到音符键以后等一下再开始
CHECK_INTERVAL = 0.3  # 两个音之间有空时，隔多久看一次音符键还在不在
CHECK_MARGIN = 0.03  # 离下一个音还有「看一次要的时间 + 这么多」才在中间看，不耽误节奏
CHECK_COST_START = 0.08  # 看一次（截图 + 找）要多久：先这么估，之后按实际量的算
SEEN_MAX_AGE = (
    0.8  # 按每个音之前，音符键要在这么久以内看到过；太久没看（音很密、中间没空）就按之前先看一眼，这个音会晚一点点
)
GONE_CHECKS = 2  # 连续这么多次没看到音符键：演奏界面关了，停下（不然 A / S / D 会让角色走动）
RECHECK_DELAY = 0.1  # 没看到时隔一下再看一次（刚按下的键样子会变，别一次没看到就停）
REPEAT_GAP_BEATS = 2  # 重复演奏时，两遍之间空几拍
CHORD_STAGGER = 0.08  # 和弦两个音错开多久（秒）：先按低的，这么久以后按高的（同时按游戏只出一个音，错开才两个音都响）
CHORD_MAX = 2  # 和弦最多几个音（再多高音会盖掉低音，听不出来）
# 长音：曲子文件里写一行「长音」，长的音（含和弦）就按住不放，到下一个音之前才松开，声音拖得长
HOLD_MIN = 0.5  # 一个音至少这么长（秒）才按住；短的照常点一下
HOLD_RELEASE_EARLY = 0.05  # 提前这么久松开，下一个音是同一个键也能重新按响
# 按住 do 键时它的样子会变，认不出演奏界面：按着的时候、松开后这么久以内没看到不算数
HOLD_GRACE = 0.4
BAND_LOOK_AHEAD = 0.4  # 乐队：到点前多久看最后一眼演奏界面（之后第一个音直接按，不再截图）
SONGS_DIR = user_dir() / "songs"  # 自己加的曲子（.txt），每种乐器一个子文件夹
RECORDER = "竖笛"
GUITAR = "吉他"
MARACAS = "沙锤"
DRUM = "架子鼓"
INSTRUMENTS = (RECORDER, GUITAR, MARACAS, DRUM)
# 每种乐器曲子里的数字按哪个键；没写的用 NOTE_KEYS（1~7 = A S D F J K L）
# 沙锤（聆音沙锤）只有两个键：1 = F 轻摇，2 = J 重摇；架子鼓也是两个键：1 = F 咚（敲中间），2 = J 哒（敲侧面）
INSTRUMENT_KEYS = {MARACAS: {1: 0x46, 2: 0x4A}, DRUM: {1: 0x46, 2: 0x4A}}
# 认演奏界面用哪个键的模板：竖笛看「1 do」，吉他看「C」，沙锤看 F（轻摇）键
INSTRUMENT_TEMPLATES = {
    RECORDER: ("music_do.png",),
    GUITAR: ("music_guitar_c.png",),
    MARACAS: ("music_maracas_f.png",),
    DRUM: ("music_drum_f.png",),
}
# 背包「杂物」里乐器的图标；名字里要有的字（吉他的名字没见过，不查；沙锤叫「聆音沙锤」）
# 架子鼓的全名没见过，只查「鼓」
BAG_ICONS = {RECORDER: "bag_recorder.png", GUITAR: "bag_guitar.png", MARACAS: "bag_maracas.png", DRUM: "bag_drum.png"}
BAG_NAMES = {RECORDER: "竖笛", GUITAR: "", MARACAS: "沙锤", DRUM: "鼓"}

# 拿出乐器（2560 宽的坐标）
VK_E = 0x45
VK_T = 0x54
VK_ESCAPE = 0x1B
MISC_TAB = (2445, 1011)  # 背包右边分类栏最下面的图标：杂物
BAG_TITLE_ROI = (1700, 0, 2350, 130)  # 背包右上角分类名字
BAG_TITLE_TEXT = "其他"  # 点「杂物」后标题写的是「其他」
NAME_ROI = (1100, 300, 1900, 600)  # 左边详情里的物品名字
HOLD_ROI = (1200, 800, 1950, 1350)  # 「拿在手上」按钮
HOLD_TEXT = "手上"
OPEN_WAIT = 1.5  # 按完 E 等背包出来
TAB_WAIT = 1.0
PICK_WAIT = 0.8
HOLD_WAIT = 1.5
BACK_TIMEOUT = 8.0  # 拿在手上以后这么久没回到大世界：停下
KEYS_TIMEOUT = 3.0  # 按 T 以后这么久没出现音符键：再按一次 / 停下
DEFAULT_BPM = 90  # 曲子文件里没写速度时


class Stopped(Exception):
    """按了停止。"""


@dataclass(frozen=True)
class Note:
    """一个音或和弦：keys 是要一起按的音（1~7），空的是休止；beats 是几拍。"""

    keys: tuple[int, ...]
    beats: float


@dataclass(frozen=True)
class Song:
    name: str
    bpm: int  # 每分钟几拍（原速）
    score: str  # 简谱
    instrument: str = RECORDER  # 给哪种乐器的
    hold: bool = False  # 长音：长的音按住不放（曲子文件里写「长音」）


SONGS: dict[str, Song] = {
    "小星星": Song(
        "小星星",
        100,
        """
        1 1 5 5 | 6 6 5 - | 4 4 3 3 | 2 2 1 - |
        5 5 4 4 | 3 3 2 - | 5 5 4 4 | 3 3 2 - |
        1 1 5 5 | 6 6 5 - | 4 4 3 3 | 2 2 1 - |
        """,
    ),
    # 同一首，一部分音下面加一个和声音（C / F / G 和弦里的音）。旋律音是 1 / 2 的地方下面没有键，不加
    "小星星（和弦）": Song(
        "小星星（和弦）",
        100,
        """
        1 1 [15] 5 | [46] 6 [35] - | [14] 4 [13] 3 | 2 2 1 - |
        [35] 5 [24] 4 | [13] 3 2 - | [35] 5 [24] 4 | [13] 3 2 - |
        1 1 [15] 5 | [46] 6 [35] - | [14] 4 [13] 3 | 2 2 1 - |
        """,
    ),
    # 贝多芬《第九交响曲》第四乐章的主题。原曲中段末尾是低音 5，乐器只有一个八度，改成中音 5
    "欢乐颂": Song(
        "欢乐颂",
        110,
        """
        3 3 4 5 | 5 4 3 2 | 1 1 2 3 | 3. 2_ 2 - |
        3 3 4 5 | 5 4 3 2 | 1 1 2 3 | 2. 1_ 1 - |
        2 2 3 1 | 2 3_ 4_ 3 1 | 2 3_ 4_ 3 2 | 1 2 5 - |
        3 3 4 5 | 5 4 3 2 | 1 1 2 3 | 2. 1_ 1 - |
        """,
    ),
    # 同一首，一部分音下面加一个和声音（C / G 和弦里的音）。旋律音是 1 / 2 的地方下面没有合适的键，不加
    "欢乐颂（和弦）": Song(
        "欢乐颂（和弦）",
        110,
        """
        [13] 3 4 [35] | [25] 4 3 2 | 1 1 2 [13] | [13]. 2_ 2 - |
        [13] 3 4 [35] | [25] 4 3 2 | 1 1 2 [13] | 2. 1_ 1 - |
        2 2 [13] 1 | 2 3_ 4_ [13] 1 | 2 3_ 4_ [13] 2 | 1 2 [25] - |
        [13] 3 4 [35] | [25] 4 3 2 | 1 1 2 [13] | 2. 1_ 1 - |
        """,
    ),
    # 贝多芬《致爱丽丝》开头的主题（简化版）。原曲要用黑键（升 re）、跨两个八度，这个乐器只有 7 个白键：
    # - 整体移到 D 小调（原曲的 A → 2 re、E → 6 la），这样主旋律的音都在一个八度里
    # - 黑键升 re 那个音换成下面一个白键（5 so），所以开头的颤音听起来会宽一点
    # - 低音区的几个陪衬音（原曲每小节后面那几个十六分音符）去掉了，换成休止
    # 一拍 = 一个八分音符（原曲 3/8 拍，开头有半拍弱起）
    "致爱丽丝（简化）": Song(
        "致爱丽丝（简化）",
        150,
        """
        6_ 5_ |
        6_ 5_ 6_ 3_ 5_ 4_ | 2 0_ 0_ 0_ 2_ | 3 0_ 0_ 0_ 3_ | 4 0_ 0_ 6_ 5_ |
        6_ 5_ 6_ 3_ 5_ 4_ | 2 0_ 0_ 0_ 2_ | 3 0_ 0_ 4_ 3_ | 2 0 6_ 5_ |
        6_ 5_ 6_ 3_ 5_ 4_ | 2 0_ 0_ 0_ 2_ | 3 0_ 0_ 0_ 3_ | 4 0_ 0_ 6_ 5_ |
        6_ 5_ 6_ 3_ 5_ 4_ | 2 0_ 0_ 0_ 2_ | 3 0_ 0_ 4_ 3_ | 2 - - |
        """,
    ),
    # 圣诞歌《铃儿响叮当》的副歌（1857 年的美国歌曲），欢快的节日风格
    "铃儿响叮当": Song(
        "铃儿响叮当",
        120,
        """
        3 3 3 - | 3 3 3 - | 3 5 1. 2_ | 3 - - - |
        4 4 4. 4_ | 4 3 3 3_ 3_ | 3 2 2 3 | 2 - 5 - |
        3 3 3 - | 3 3 3 - | 3 5 1. 2_ | 3 - - - |
        4 4 4. 4_ | 4 3 3 3_ 3_ | 5 5 4 2 | 1 - - - |
        """,
    ),
    # 英国传统圣诞歌（16 世纪）。3/4 拍，开头一拍弱起。
    # 原曲从低音 so 到 fa，跨出一个八度：整体移到 F 大调（4 当 do），这样所有音都在 1~7 里不用翻八度；
    # F 大调的 fa 是黑键（降 si），这里没有，那一小句「mi mi fa mi re」改成「mi mi mi mi re」
    "圣诞快乐（We Wish You a Merry Christmas）": Song(
        "圣诞快乐（We Wish You a Merry Christmas）",
        120,
        """
        1 |
        4 4_ 5_ 4_ 3_ | 2 2 2 | 5 5_ 6_ 5_ 4_ | 3 1 1 |
        6 6_ 6_ 6_ 5_ | 4 2 1_ 1_ | 2 5 3 | 4 - 1 |
        4 4_ 5_ 4_ 3_ | 2 2 2 | 5 5_ 6_ 5_ 4_ | 3 1 1 |
        6 6_ 6_ 6_ 5_ | 4 2 1_ 1_ | 2 5 3 | 4 - - |
        """,
    ),
    # 圣诞快乐（We Wish You a Merry Christmas）完全版：主歌 → 副歌 → 主歌（第二段）→ 主歌（第三段）→ 副歌 → 主歌（结尾）
    # 英国传统圣诞歌（16 世纪），3/4 拍，开头一拍弱起；和内置那首一样移到 F 大调（4 当 do），所有音都在 1~7 里
    # fa 是黑键没有键：那一小句「mi mi fa mi re」改成「mi mi mi mi re」（和内置一样）
    # 副歌第六小节开头是高音 so，键不够高，改成 mi（6），还是往下跳
    "圣诞快乐（完全版）": Song(
        "圣诞快乐（完全版）",
        120,
        """
        1 |
        4 4_ 5_ 4_ 3_ | 2 2 2 | 5 5_ 6_ 5_ 4_ | 3 1 1 |
        6 6_ 6_ 6_ 5_ | 4 2 1_ 1_ | 2 5 3 | 4 - 1 |

        4 4 4 | 3 - 3 | 4 3 2 | 1 - 5 |
        6 5 4 | 6 1 1_ 1_ | 2 5 3 | 4 - 1 |

        4 4_ 5_ 4_ 3_ | 2 2 2 | 5 5_ 6_ 5_ 4_ | 3 1 1 |
        6 6_ 6_ 6_ 5_ | 4 2 1_ 1_ | 2 5 3 | 4 - 1 |

        4 4_ 5_ 4_ 3_ | 2 2 2 | 5 5_ 6_ 5_ 4_ | 3 1 1 |
        6 6_ 6_ 6_ 5_ | 4 2 1_ 1_ | 2 5 3 | 4 - 1 |

        4 4 4 | 3 - 3 | 4 3 2 | 1 - 5 |
        6 5 4 | 6 1 1_ 1_ | 2 5 3 | 4 - 1 |

        4 4_ 5_ 4_ 3_ | 2 2 2 | 5 5_ 6_ 5_ 4_ | 3 1 1 |
        6 6_ 6_ 6_ 5_ | 4 2 1_ 1_ | 2 5 3 | 4 - - |
        """,
        RECORDER,
        hold=True,
    ),
    # 圣诞快乐 吉他伴奏
    # 配「竖笛/圣诞快乐（完全版）」一起弹：速度 120、3/4 拍、弱起一拍，主歌 → 副歌 → 主歌 → 主歌 → 副歌 → 主歌，一共 145 拍
    # 和弦按原曲（移到 F 大调）：主歌 F | Dm | G7 | C | Am | Dm | Dm C | F；副歌 F | C | G7 | C | F | F | Dm C | F
    #   原曲的降 B 和 Gm 吉他上没有：用 Dm 代替
    # 吉他：每个键是一个和弦（A=C S=Dm D=Em F=F J=G K=Am L=G7），数字 1~7 就是这 7 个和弦；每拍扫一下
    "圣诞快乐（完全版·吉他伴奏）": Song(
        "圣诞快乐（完全版·吉他伴奏）",
        120,
        """
        0 |

        4 4 4 | 2 2 2 | 7 7 7 | 1 1 1 |
        6 6 6 | 2 2 2 | 2 1 1 | 4 4 4 |

        4 4 4 | 1 1 1 | 7 7 7 | 1 1 1 |
        4 4 4 | 4 4 4 | 2 1 1 | 4 4 4 |

        4 4 4 | 2 2 2 | 7 7 7 | 1 1 1 |
        6 6 6 | 2 2 2 | 2 1 1 | 4 4 4 |

        4 4 4 | 2 2 2 | 7 7 7 | 1 1 1 |
        6 6 6 | 2 2 2 | 2 1 1 | 4 4 4 |

        4 4 4 | 1 1 1 | 7 7 7 | 1 1 1 |
        4 4 4 | 4 4 4 | 2 1 1 | 4 4 4 |

        4 4 4 | 2 2 2 | 7 7 7 | 1 1 1 |
        6 6 6 | 2 2 2 | 2 1 1 | 4 - - |
        """,
        GUITAR,
        hold=True,
    ),
    # 圣诞快乐 沙锤伴奏
    # 配「竖笛/圣诞快乐（完全版）」一起弹：速度 120、3/4 拍、弱起一拍，主歌 → 副歌 → 主歌 → 主歌 → 副歌 → 主歌，一共 145 拍
    # 沙锤：1 = F 轻摇，2 = J 重摇；华尔兹：每小节第一拍重摇，后两拍轻摇
    "圣诞快乐（完全版·沙锤伴奏）": Song(
        "圣诞快乐（完全版·沙锤伴奏）",
        120,
        """
        0 |

        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |
        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |

        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |
        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |

        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |
        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |

        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |
        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |

        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |
        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |

        2 1 1 | 2 1 1 | 2 1 1 | 2 1 1 |
        2 1 1 | 2 1 1 | 2 1 1 | 2 - - |
        """,
        MARACAS,
    ),
    # 圣诞快乐 架子鼓伴奏
    # 配「竖笛/圣诞快乐（完全版）」一起弹：速度 120、3/4 拍、弱起一拍，主歌 → 副歌 → 主歌 → 主歌 → 副歌 → 主歌，一共 145 拍
    # 架子鼓：1 = F 咚（敲中间），2 = J 哒（敲侧面）；华尔兹：每小节「咚 哒 哒」
    "圣诞快乐（完全版·架子鼓伴奏）": Song(
        "圣诞快乐（完全版·架子鼓伴奏）",
        120,
        """
        0 |

        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |
        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |

        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |
        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |

        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |
        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |

        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |
        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |

        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |
        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |

        1 2 2 | 1 2 2 | 1 2 2 | 1 2 2 |
        1 2 2 | 1 2 2 | 1 2 2 | 1 - - |
        """,
        DRUM,
    ),
    # 铃儿响叮当（Jingle Bells）完全版：主歌 → 副歌 → 主歌（第二段）→ 副歌
    # 1857 年的美国歌曲，C 大调 4/4（1 当 do），副歌和内置那首一样
    # 主歌第六小节原来是低音 ti（1 下面），没有低音键，改成上面的 7
    "铃儿响叮当（完全版）": Song(
        "铃儿响叮当（完全版）",
        120,
        """
        5 3 2 1 | 5 - - 5_ 5_ | 5 3 2 1 | 6 - - - |
        6 4 3 2 | 7 - - - | 5 5 4 2 | 3 - - - |
        5 3 2 1 | 5 - - - | 5 3 2 1 | 6 - - 6 |
        6 4 3 2 | 5 5 5 5 | 6 5 4 2 | 1 - - - |

        3 3 3 - | 3 3 3 - | 3 5 1. 2_ | 3 - - - |
        4 4 4. 4_ | 4 3 3 3_ 3_ | 3 2 2 3 | 2 - 5 - |
        3 3 3 - | 3 3 3 - | 3 5 1. 2_ | 3 - - - |
        4 4 4. 4_ | 4 3 3 3_ 3_ | 5 5 4 2 | 1 - - - |

        5 3 2 1 | 5 - - 5_ 5_ | 5 3 2 1 | 6 - - - |
        6 4 3 2 | 7 - - - | 5 5 4 2 | 3 - - - |
        5 3 2 1 | 5 - - - | 5 3 2 1 | 6 - - 6 |
        6 4 3 2 | 5 5 5 5 | 6 5 4 2 | 1 - - - |

        3 3 3 - | 3 3 3 - | 3 5 1. 2_ | 3 - - - |
        4 4 4. 4_ | 4 3 3 3_ 3_ | 3 2 2 3 | 2 - 5 - |
        3 3 3 - | 3 3 3 - | 3 5 1. 2_ | 3 - - - |
        4 4 4. 4_ | 4 3 3 3_ 3_ | 5 5 4 2 | 1 - - - |
        """,
    ),
    # 铃儿响叮当 吉他伴奏
    # 配「竖笛/铃儿响叮当（完全版）」一起弹：速度 120、4/4 拍，主歌 → 副歌 → 主歌 → 副歌，64 小节 256 拍
    # 和弦按原曲（C 大调）：主歌 C C C F | F G G7 C | C C C F | F G G7 C；副歌 C C C C | F C Dm G | C C C C | F C G7 C
    #   副歌第七小节原曲是 D7，吉他上没有：用 Dm
    # 吉他：每个键是一个和弦（A=C S=Dm D=Em F=F J=G K=Am L=G7），数字 1~7 就是这 7 个和弦
    # 主歌每拍扫一下；副歌扫「一拍、半拍、半拍、一拍、一拍」更跳
    "铃儿响叮当（完全版·吉他伴奏）": Song(
        "铃儿响叮当（完全版·吉他伴奏）",
        120,
        """
        1 1 1 1 | 1 1 1 1 | 1 1 1 1 | 4 4 4 4 |
        4 4 4 4 | 5 5 5 5 | 7 7 7 7 | 1 1 1 1 |
        1 1 1 1 | 1 1 1 1 | 1 1 1 1 | 4 4 4 4 |
        4 4 4 4 | 5 5 5 5 | 7 7 7 7 | 1 1 1 1 |

        1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 |
        4 4_ 4_ 4 4 | 1 1_ 1_ 1 1 | 2 2_ 2_ 2 2 | 5 5_ 5_ 5 5 |
        1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 |
        4 4_ 4_ 4 4 | 1 1_ 1_ 1 1 | 7 7_ 7_ 7 7 | 1 1_ 1_ 1 1 |

        1 1 1 1 | 1 1 1 1 | 1 1 1 1 | 4 4 4 4 |
        4 4 4 4 | 5 5 5 5 | 7 7 7 7 | 1 1 1 1 |
        1 1 1 1 | 1 1 1 1 | 1 1 1 1 | 4 4 4 4 |
        4 4 4 4 | 5 5 5 5 | 7 7 7 7 | 1 1 1 1 |

        1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 |
        4 4_ 4_ 4 4 | 1 1_ 1_ 1 1 | 2 2_ 2_ 2 2 | 5 5_ 5_ 5 5 |
        1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 | 1 1_ 1_ 1 1 |
        4 4_ 4_ 4 4 | 1 1_ 1_ 1 1 | 7 7_ 7_ 7 7 | 1 - - - |
        """,
        GUITAR,
        hold=True,
    ),
    # 铃儿响叮当 沙锤伴奏
    # 配「竖笛/铃儿响叮当（完全版）」一起弹：速度 120、4/4 拍，主歌 → 副歌 → 主歌 → 副歌，64 小节 256 拍
    # 沙锤：1 = F 轻摇，2 = J 重摇；像雪橇铃一样半拍摇一下，第 1、3 拍重摇
    "铃儿响叮当（完全版·沙锤伴奏）": Song(
        "铃儿响叮当（完全版·沙锤伴奏）",
        120,
        """
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |

        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |

        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |

        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ |
        2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2_ 1_ 1_ 1_ 2_ 1_ 1_ 1_ | 2 - - - |
        """,
        MARACAS,
    ),
    # 铃儿响叮当 架子鼓伴奏
    # 配「竖笛/铃儿响叮当（完全版）」一起弹：速度 120、4/4 拍，主歌 → 副歌 → 主歌 → 副歌，64 小节 256 拍
    # 架子鼓：1 = F 咚（敲中间），2 = J 哒（敲侧面）；波尔卡：第 1、3 拍「咚」，第 2、4 拍「哒」
    "铃儿响叮当（完全版·架子鼓伴奏）": Song(
        "铃儿响叮当（完全版·架子鼓伴奏）",
        120,
        """
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |

        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |

        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |

        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 2 1 2 |
        1 2 1 2 | 1 2 1 2 | 1 2 1 2 | 1 - - - |
        """,
        DRUM,
    ),
    # Shape of You（Ed Sheeran，2017）还在版权期内：只内置伴奏（和弦进行和节奏型），不放旋律谱。
    # 配的竖笛谱「Shape of You（和弦长音）」要自己放进 user/songs/竖笛（速度 192、185 小节）。
    # Shape of You 吉他伴奏（配「竖笛/Shape of You（和弦长音）」一起弹：速度、小节数都一样，1~185 小节）
    # 吉他：每个键是一个和弦（A=C S=Dm D=Em F=F J=G K=Am L=G7），数字 1~7 就是这 7 个和弦
    # 和弦跟竖笛版一样：Dm G G7 C（竖笛版里的 [246] [572] [724] [135]）→ 2 5 7 1
    # 原曲一个和弦两小节（这份谱子的两小节 = 原曲一小节），8 小节转一圈，整首都是这一圈
    # 扫弦按原曲的 3-3-2 节奏：两小节里第 1、4、7 拍扫（「c - - c | - - c -」），长音按住让和弦响满
    # 乐队：竖笛选「Shape of You（和弦长音）」、吉他选这首，用「音乐」页的整分钟开始一起弹
    "Shape of You（和弦长音·吉他伴奏）": Song(
        "Shape of You（和弦长音·吉他伴奏）",
        192,
        """
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |

        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |

        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |

        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |

        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |

        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |

        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |

        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |

        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |

        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |

        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - 2 | - - 2 - | 5 - - 5 | - - 5 - |
        7 - - 7 | - - 7 - | 1 - - 1 | - - 1 - |
        2 - - - |
        """,
        GUITAR,
        hold=True,
    ),
    # Shape of You 沙锤伴奏
    # 配「竖笛/Shape of You（和弦长音）」和「吉他/Shape of You（和弦长音·吉他伴奏）」：速度、小节数都一样（1~185 小节）
    # 沙锤：1 = F 轻摇，2 = J 重摇
    # 每拍摇一下：原曲 3-3-2 的重拍（两小节里第 1、4、7 拍）重摇，其余轻摇
    "Shape of You（和弦长音·沙锤伴奏）": Song(
        "Shape of You（和弦长音·沙锤伴奏）",
        192,
        """
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |

        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 1 1 2 | 1 1 2 1 | 2 1 1 2 | 1 1 2 1 |
        2 - - - |
        """,
        MARACAS,
    ),
    # Shape of You 架子鼓伴奏
    # 配「竖笛/Shape of You（和弦长音）」和「吉他/Shape of You（和弦长音·吉他伴奏）」：速度、小节数都一样（1~185 小节）
    # 架子鼓：1 = F 咚（敲中间），2 = J 哒（敲侧面）
    # 两小节一组：第 1、4 拍「咚」（原曲 3-3-2 的前两个重拍），第 3、7 拍「哒」（反拍）；前奏 1~8 小节只敲「哒」
    "Shape of You（和弦长音·架子鼓伴奏）": Song(
        "Shape of You（和弦长音·架子鼓伴奏）",
        192,
        """
        0 0 2 0 | 0 0 2 0 | 0 0 2 0 | 0 0 2 0 |
        0 0 2 0 | 0 0 2 0 | 0 0 2 0 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |

        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 0 2 1 | 0 0 2 0 | 1 0 2 1 | 0 0 2 0 |
        1 - - - |
        """,
        DRUM,
    ),
    # 《新年好》：英国传统民歌的曲调。C 大调 3/4，唱两遍。
    # 原曲有三个低音（1 下面的低音 so、低音 ti），这里没有低音键，按上面一个八度的 5、7
    "新年好": Song(
        "新年好",
        120,
        """
        1_ 1_ 1 5 | 3_ 3_ 3 1 | 1_ 3_ 5 5 | 4_ 3_ 2 - |
        2_ 3_ 4 4 | 3_ 2_ 3 1 | 1_ 3_ 2 5 | 7_ 2_ 1 - |
        1_ 1_ 1 5 | 3_ 3_ 3 1 | 1_ 3_ 5 5 | 4_ 3_ 2 - |
        2_ 3_ 4 4 | 3_ 2_ 3 1 | 1_ 3_ 2 5 | 7_ 2_ 1 - |
        """,
    ),
    # 威尔士传统圣诞歌（18 世纪）。C 大调 4/4。
    # 「fa la la」结尾原曲有一个低音 ti（1 下面），这里改成 re；第三句往上跑到高音 do，这里停在 ti
    "装饰大厅（Deck the Halls）": Song(
        "装饰大厅（Deck the Halls）",
        112,
        """
        5. 4_ 3 2 | 1 2 3 1 | 2_ 3_ 4_ 2_ 3. 2_ | 1 2 1 - |
        5. 4_ 3 2 | 1 2 3 1 | 2_ 3_ 4_ 2_ 3. 2_ | 1 2 1 - |
        2. 3_ 4 2 | 3. 4_ 5 2 | 3_ 4_ 5 6_ 7_ 7 | 7 6 5 - |
        5. 4_ 3 2 | 1 2 3 1 | 6_ 6_ 6_ 6_ 5. 4_ | 3 2 1 - |
        """,
    ),
    # 帕赫贝尔《卡农》的和弦进行（巴洛克风格）：C - G - Am - Em - F - C - F - G。
    # 先两遍和弦（每个和弦两个音、两拍，上面的音连起来是 5 5 6 7 6 5 6 7），再两遍分解和弦（一个音半拍），最后落回 C
    "卡农（和弦）": Song(
        "卡农（和弦）",
        72,
        """
        [35] - [25] - | [36] - [37] - | [46] - [35] - | [46] - [57] - |
        [35] - [25] - | [36] - [37] - | [46] - [35] - | [46] - [57] - |
        1_ 3_ 5_ 3_ 5_ 7_ 2_ 7_ | 6_ 1_ 3_ 1_ 3_ 5_ 7_ 5_ | 4_ 6_ 1_ 6_ 1_ 3_ 5_ 3_ | 4_ 6_ 1_ 6_ 5_ 7_ 2_ 7_ |
        1_ 3_ 5_ 3_ 5_ 7_ 2_ 7_ | 6_ 1_ 3_ 1_ 3_ 5_ 7_ 5_ | 4_ 6_ 1_ 6_ 1_ 3_ 5_ 3_ | 4_ 6_ 1_ 6_ 5_ 7_ 2_ 7_ |
        [15] - - - |
        """,
    ),
    # 卡农长版：同一个和弦进行（C G Am Em F C F G，每个和弦两拍）走 7 遍，每遍换一种写法，
    # 从和弦 → 二分音符旋律 → 四分音符 → 八分音符分解和弦 → 十六分音符音阶 → 再回到旋律收尾。
    # 原曲三把小提琴跨好几个八度，这里是按 7 个键改编的，不是逐音照搬
    "卡农（长版）": Song(
        "卡农（长版）",
        72,
        """
        [35] - [25] - | [36] - [37] - | [46] - [35] - | [46] - [57] - |
        [13] - 2 - | 1 - [37] - | [46] - [35] - | [46] - [57] - |
        1 3 2 5 | 1 3 3 7 | 1 4 3 5 | 4 6 5 7 |
        3_ 1_ 3_ 5_ 2_ 5_ 7_ 5_ | 6_ 3_ 1_ 3_ 7_ 5_ 3_ 5_ | 6_ 4_ 1_ 4_ 5_ 3_ 1_ 3_ | 6_ 4_ 1_ 4_ 7_ 5_ 2_ 5_ |
        1__ 2__ 3__ 4__ 5__ 4__ 3__ 2__ 2__ 3__ 4__ 5__ 7__ 5__ 4__ 3__ |
        1__ 2__ 3__ 2__ 1__ 3__ 6__ 3__ 3__ 4__ 5__ 7__ 5__ 4__ 3__ 2__ |
        4__ 5__ 6__ 5__ 4__ 3__ 2__ 1__ 1__ 3__ 5__ 3__ 1__ 3__ 5__ 3__ |
        4__ 6__ 1__ 6__ 4__ 6__ 1__ 6__ 5__ 7__ 2__ 7__ 5__ 4__ 3__ 2__ |
        1_ 3_ 5_ 3_ 5_ 7_ 2_ 7_ | 6_ 1_ 3_ 1_ 3_ 5_ 7_ 5_ | 4_ 6_ 1_ 6_ 1_ 3_ 5_ 3_ | 4_ 6_ 1_ 6_ 5_ 7_ 2_ 7_ |
        [13] - 2 - | 1 - [37] - | [46] - [35] - | [46] - [57] - |
        [35] - [25] - | [36] - [37] - | [46] - [35] - | [46] - [57] - |
        [15] - - - |
        """,
    ),
}


def parse_score(score: str) -> list[Note]:
    """简谱 → 音符列表。写错了抛 ValueError（说哪个地方不对）。"""
    notes: list[Note] = []
    for raw in score.split():
        token = raw.strip()
        if not token or token == "|":
            continue
        if token == "-":
            if not notes:
                raise ValueError("「-」前面要有一个音")
            last = notes[-1]
            notes[-1] = Note(last.keys, last.beats + 1)
            continue
        if token.startswith("["):
            end = token.find("]")
            if end < 0:
                raise ValueError(f"和弦少了「]」：{token}")
            inside, rest = token[1:end], token[end + 1 :]
            if not inside or not all(c in "1234567" for c in inside):
                raise ValueError(f"和弦里只能写 1~7：{token}")
            if len(set(inside)) != len(inside):
                raise ValueError(f"和弦里有重复的音：{token}")
            if len(inside) > CHORD_MAX:
                raise ValueError(f"和弦最多 {CHORD_MAX} 个音（同时按多了高音会盖掉低音）：{token}")
            keys = tuple(sorted(int(c) for c in inside))  # 从低到高，按的时候先按低的
        else:
            head, rest = token[0], token[1:]
            if not head.isdigit() or int(head) > 7:
                raise ValueError(f"不认识的音：{token}（只能写 0~7）")
            keys = (int(head),) if head != "0" else ()
        if any(c in rest for c in "'’,，"):
            raise ValueError(f"{token}：这个乐器只有一个八度，不能写高音 / 低音")
        beats = 1.0
        underlines = rest.count("_")
        dots = rest.count(".")
        if rest.replace("_", "").replace(".", ""):
            raise ValueError(f"不认识的写法：{token}")
        beats /= 2**underlines
        beats *= 2 - 0.5**dots  # 附点 1.5 倍，双附点 1.75 倍
        notes.append(Note(keys, beats))
    if not notes:
        raise ValueError("曲子是空的")
    return notes


def load_song_file(path: Path) -> Song:
    """读一个曲子文件（格式见文件开头）。写错了抛 ValueError。"""
    bpm = DEFAULT_BPM
    hold = False
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text == "长音":
            hold = True
            continue
        head = text.replace("：", " ").replace(":", " ").split()
        if head[0].lower() in ("速度", "bpm"):
            if len(head) != 2 or not head[1].isdigit() or not 20 <= int(head[1]) <= 300:
                raise ValueError(f"速度要写 20~300 的数字：{text}")
            bpm = int(head[1])
            continue
        lines.append(text)
    song = Song(path.stem, bpm, "\n".join(lines), hold=hold)
    parse_score(song.score)
    return song


def songs_dir(instrument: str, folder: Path | None = None) -> Path:
    """这种乐器的曲子文件夹。"""
    return (SONGS_DIR if folder is None else folder) / instrument


# ------------------------------------------------------------ 曲子按字母排（中文按拼音首字母）

# 每个拼音首字母读音最靠前的一个字：Windows 中文排序（按拼音）里排在它和下一个字之间的字，拼音就是这个字母开头
_PINYIN_BOUNDS = tuple(zip("abcdefghjklmnopqrstwxyz", "阿八嚓咑鵽发旮哈丌咔垃妈拏噢妑七冉仨他屲夕丫帀", strict=True))
_LCMAP_SORTKEY = 0x400


def _zh_key(text: str) -> bytes:
    """Windows 中文（按拼音）排序用的键。"""
    k32 = ctypes.windll.kernel32
    n = k32.LCMapStringEx("zh-CN", _LCMAP_SORTKEY, text, len(text), None, 0, None, None, None)
    buf = ctypes.create_string_buffer(n)
    k32.LCMapStringEx("zh-CN", _LCMAP_SORTKEY, text, len(text), buf, n, None, None, None)
    return buf.raw


_bound_keys: list[bytes] = []


def _char_key(ch: str) -> tuple[str, int, bytes]:
    if not ("\u4e00" <= ch <= "\u9fff"):
        return ch.casefold(), 0, b""
    if not _bound_keys:
        _bound_keys.extend(_zh_key(c) for _, c in _PINYIN_BOUNDS)
    key = _zh_key(ch)
    i = max(bisect.bisect_right(_bound_keys, key) - 1, 0)
    return _PINYIN_BOUNDS[i][0], 1, key  # 同一个字母里英文在前，汉字按拼音


def song_sort_key(name: str) -> tuple[tuple[str, int, bytes], ...] | str:
    """曲子名字按字母排：英文不分大小写，汉字按拼音首字母插进去（「Shape of You」和「圣诞快乐」都在 S）。"""
    if not hasattr(ctypes, "windll"):
        return name.casefold()
    return tuple(_char_key(ch) for ch in name)


def sorted_songs(names: list[str]) -> list[str]:
    return sorted(names, key=song_sort_key)


ACCOMPANIMENT_MARK = "伴奏"  # 名字里有「伴奏」的曲子算伴奏：不进「曲子」列表，在「伴奏」里选


def is_accompaniment(name: str) -> bool:
    return ACCOMPANIMENT_MARK in name


def all_songs(instrument: str = RECORDER, folder: Path | None = None) -> tuple[dict[str, Song], list[str]]:
    """这种乐器的内置曲子 + 它的曲子文件夹里的 .txt（竖笛还读直接放在 songs 里的）。
    返回 (曲子, 读不了的文件说明)。和内置重名的文件不读。"""
    root = SONGS_DIR if folder is None else folder
    songs = {name: song for name, song in SONGS.items() if song.instrument == instrument}
    errors: list[str] = []
    paths = sorted(songs_dir(instrument, root).glob("*.txt"))
    if instrument == RECORDER:
        paths = sorted(root.glob("*.txt")) + paths
    for path in paths:
        if path.stem in songs:
            errors.append(f"{path.name}：和已有的曲子重名，没读")
            continue
        try:
            song = load_song_file(path)
        except (OSError, UnicodeDecodeError, ValueError) as e:
            errors.append(f"{path.name}：{e}")
            continue
        keys = INSTRUMENT_KEYS.get(instrument)
        if keys is not None:
            bad = sorted({k for note in parse_score(song.score) for k in note.keys} - set(keys))
            if bad:
                allowed = "、".join(str(k) for k in keys)
                errors.append(
                    f"{path.name}：{instrument}只能写 {allowed}（和 0 休止），不能写 {'、'.join(map(str, bad))}"
                )
                continue
        songs[path.stem] = Song(song.name, song.bpm, song.score, instrument, song.hold)
    return songs, errors


class KeySink(Protocol):
    def press_key(self, vk: int) -> bool: ...

    def key_down(self, vk: int) -> bool: ...

    def key_up(self, vk: int) -> None: ...

    def click(self, x: int, y: int) -> bool: ...


class TextFinder(Protocol):
    def find(self, frame: np.ndarray, box: tuple[int, int, int, int], text: str) -> tuple[int, int] | None: ...


def _box(frame: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    s = vision.scale_of(frame)
    return round(box[0] * s), round(box[1] * s), round(box[2] * s), round(box[3] * s)


class MusicPlayer:
    """演奏一首曲子 times 遍。run() 阻塞到演奏完或被停下；stop_reason 是没演奏完时停下的原因。"""

    def __init__(
        self,
        sink: KeySink,
        grab: Callable[[], np.ndarray | None],
        song: Song,
        should_stop: Callable[[], bool],
        speed: float = 1.0,
        times: int = 1,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        keys_visible: Callable[[np.ndarray], bool] = vision.music_keys_visible,
        reader: TextFinder | None = None,
        start_at: float | None = None,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.sink = sink
        self.grab = grab
        self.song = song
        self.notes = parse_score(song.score)
        self.keys = INSTRUMENT_KEYS.get(song.instrument, NOTE_KEYS)  # 曲子里的数字 → 按哪个键
        self.should_stop = should_stop
        self.beat = 60.0 / (song.bpm * max(0.1, speed))  # 一拍几秒
        self.times = max(1, times)
        self.log = log
        self.clock = clock
        self.sleep = sleep
        self.keys_visible = keys_visible
        self.reader = reader  # 有 OCR 才能自己拿出乐器（要读「拿在手上」按钮）
        # 乐队：几个人约好的开始时间（电脑时钟 time.time()），第一个音正好在这时按；None = 准备好就开始
        self.start_at = start_at
        self.wall = wall
        self.played = 0  # 按了几个音（和弦算一个）
        self.rounds = 0  # 演奏完了几遍
        self.stop_reason = ""
        self._last_check = -float("inf")  # 上次看音符键的时间
        self._seen_at = -float("inf")  # 上次看到音符键的时间
        self._gone = 0  # 连续几次没看到
        self._cost = CHECK_COST_START  # 看一次大约要多久
        self._held: list[int] = []  # 长音正按着的键
        self._do_released_at = -float("inf")  # 上次松开按住的 do 键的时间

    def summary(self) -> str:
        return f"《{self.song.name}》演奏完 {self.rounds} 遍，按了 {self.played} 个音"

    # ------------------------------------------------------------ 内部

    def _check(self) -> None:
        if self.should_stop():
            raise Stopped()

    def _look(self) -> bool | None:
        """看一眼音符键在不在（顺便量这一次花了多久）；游戏不在前台（截不到图）返回 None。
        连续 GONE_CHECKS 次没看到就停下。"""
        start = self.clock()
        self._last_check = start
        frame = self.grab()
        if frame is None:
            return None
        seen = self.keys_visible(frame)
        now = self.clock()
        self._cost = 0.7 * self._cost + 0.3 * (now - start)
        if seen:
            self._seen_at = now
            self._gone = 0
            return True
        if NOTE_KEYS[1] in self._held or now - self._do_released_at < HOLD_GRACE:
            return False  # 按着 do 键（认界面就看它，样子变了）：这次没看到不算
        self._gone += 1
        if self._gone >= GONE_CHECKS:
            self.stop_reason = "演奏界面关掉了（看不到音符键），停下了，免得按键让角色走动"
            raise Stopped()
        return False

    def _wait_until(self, t: float, look: bool = True) -> float:
        """等到时间 t（按了停止马上抛 Stopped）。look 时中途有空就看一眼音符键还在不在。
        游戏切到后台时暂停，t 往后挪暂停的时间；返回一共挪了几秒。"""
        shift = 0.0
        while True:
            self._check()
            now = self.clock()
            left = t + shift - now
            if left <= 0:
                return shift
            if look and left > self._cost + CHECK_MARGIN and now - self._last_check >= CHECK_INTERVAL:
                if self._look() is None:
                    shift += self._wait_for_game()
                continue
            self.sleep(min(0.01, left))

    def _wait_for_game(self) -> float:
        """游戏不在前台：暂停，等它回来。返回等了几秒（后面的音整体往后挪）。"""
        self._release()  # 按着的长音先松开，别把键按死在别的窗口
        start = self.clock()
        self.log("游戏不在前台，暂停演奏，切回游戏接着弹")
        while self.grab() is None:
            self._check()
            self.sleep(0.2)
        self._seen_at = -float("inf")  # 回来以后先看到音符键才接着按（演奏界面可能关了）
        return self.clock() - start

    def _make_sure_open(self) -> float:
        """按音之前：音符键最近没看到过（或者上次没看到）就先看一眼，确认演奏界面还开着。
        返回因为游戏不在前台暂停了几秒。"""
        paused = 0.0
        while self._gone or self.clock() - self._seen_at > SEEN_MAX_AGE:
            seen = self._look()
            if seen is None:
                paused += self._wait_for_game()
            elif not seen:
                self._check()
                self.sleep(RECHECK_DELAY)
        return paused

    def _release(self) -> None:
        """松开长音按着的键。按住前刚确认过演奏界面开着，松开时就当刚看到过，下一个音不用先停下来看。"""
        if not self._held:
            return
        now = self.clock()
        if NOTE_KEYS[1] in self._held:
            self._do_released_at = now
        for vk in self._held:
            self.sink.key_up(vk)
        self._held.clear()
        self._seen_at = max(self._seen_at, now)

    def _press(self, keys: tuple[int, ...], hold: bool = False) -> float:
        """按一个音或和弦（演奏界面确认开着才按）。和弦从低到高一个个按，相邻两个错开 CHORD_STAGGER 秒。
        hold 时按下不松（长音），之后用 _release 松开。
        游戏不在前台按不下去时暂停等它回来再按（已经按过的不重按）；返回暂停了几秒。"""
        paused = 0.0
        for i, key in enumerate(keys):
            if i:
                self._check()
                self.sleep(CHORD_STAGGER)
            while True:
                paused += self._make_sure_open()
                vk = self.keys[key]
                if hold and self.sink.key_down(vk):
                    self._held.append(vk)
                    break
                if not hold and self.sink.press_key(vk):
                    break
                self._check()
                paused += self._wait_for_game()
        self.played += 1
        return paused

    # ------------------------------------------------------------ 演奏

    def run(self) -> None:
        try:
            self._run()
        except Stopped:
            pass
        finally:
            self._release()

    def _pause(self, seconds: float) -> None:
        end = self.clock() + seconds
        while self.clock() < end:
            self._check()
            self.sleep(min(0.05, end - self.clock()))

    def _frame(self) -> np.ndarray:
        """截一张图；游戏不在前台就等它回来。"""
        while True:
            frame = self.grab()
            if frame is not None:
                return frame
            self._wait_for_game()

    def _fail(self, reason: str) -> bool:
        self.stop_reason = reason
        return False

    def _open_play(self) -> bool:
        """按 T 打开演奏界面（乐器已经拿在手上）。没出现音符键再按一次。"""
        for attempt in range(2):
            self.log("按 T 打开演奏界面" if not attempt else "演奏界面没出来，再按一次 T")
            if not self.sink.press_key(VK_T):
                return self._fail("游戏不在前台，没法按 T")
            deadline = self.clock() + KEYS_TIMEOUT
            while self.clock() < deadline:
                if self.keys_visible(self._frame()):
                    return True
                self._pause(0.2)
        return self._fail("按了两次 T 都没出现音符键（手里拿的可能不是设置里选的乐器），停下了")

    def _take_out(self) -> bool:
        """在大世界里把乐器拿出来、按 T 打开演奏界面。成功返回 True；失败设 stop_reason 返回 False。"""
        assert self.reader is not None
        instrument = self.song.instrument
        if vision.music_t_visible(self._frame()):
            self.log("右下角有「♫ T」：乐器已经拿在手上")
            return self._open_play()
        self.log(f"没看到演奏界面，自己拿出{instrument}：按 E 打开背包")
        if not self.sink.press_key(VK_E):
            return self._fail("游戏不在前台，没法打开背包")
        self._pause(OPEN_WAIT)
        frame = self._frame()
        if self.reader.find(frame, _box(frame, BAG_TITLE_ROI), BAG_TITLE_TEXT) is None:
            self.log("点「杂物」分类")
            self.sink.click(*vision.scaled_point(frame, MISC_TAB))
            self._pause(TAB_WAIT)
            frame = self._frame()
        if instrument not in BAG_ICONS:
            self.sink.press_key(VK_ESCAPE)
            return self._fail(f"还不认得背包里的{instrument}，先自己拿出{instrument}、按 T 打开演奏界面再开始")
        point = vision.find_bag_item(frame, BAG_ICONS[instrument])
        if point is None:
            self.sink.press_key(VK_ESCAPE)
            return self._fail(f"背包「杂物」里没找到{instrument}，先自己拿出{instrument}再开始")
        self.log(f"点{instrument} ({point[0]},{point[1]})")
        self.sink.click(*point)
        self._pause(PICK_WAIT)
        frame = self._frame()
        name = BAG_NAMES[instrument]
        if name and self.reader.find(frame, _box(frame, NAME_ROI), name) is None:
            self.sink.press_key(VK_ESCAPE)
            return self._fail(f"点的东西名字里没有「{name}」，停下了")
        hold = self.reader.find(frame, _box(frame, HOLD_ROI), HOLD_TEXT)
        if hold is None:
            self.sink.press_key(VK_ESCAPE)
            return self._fail("没找到「拿在手上」按钮，停下了")
        self.log("点「拿在手上」")
        self.sink.click(*hold)
        self._pause(HOLD_WAIT)
        deadline = self.clock() + BACK_TIMEOUT
        while not vision.world_ui_visible(self._frame()):
            if self.clock() > deadline:
                return self._fail("拿在手上以后没回到大世界，停下了")
            self._pause(0.3)
        return self._open_play()

    def _run(self) -> None:
        deadline = self.clock() + OPEN_TIMEOUT
        tried = False
        while True:
            self._check()
            frame = self.grab()
            if frame is not None and self.keys_visible(frame):
                break
            if frame is not None and not tried and self.reader is not None and vision.world_ui_visible(frame):
                tried = True
                if not self._take_out():
                    return
                break
            if frame is not None and self.clock() > deadline:
                self.stop_reason = "没看到乐器的音符键：先拿出乐器、打开演奏界面再开始（要在大世界里才能自己拿出来）"
                return
            self.sleep(0.2)
        self._seen_at = self._last_check = self.clock()
        times = f"，{self.times} 遍" if self.times > 1 else ""
        if self.start_at is None:
            self.log(f"开始演奏《{self.song.name}》（每分钟 {round(60 / self.beat)} 拍{times}）")
            t = self.clock() + COUNT_IN
        else:
            left = self.start_at - self.wall()
            at = time.strftime("%H:%M:%S", time.localtime(self.start_at))
            if left < 0:
                self.stop_reason = f"准备好时已经过了约好的 {at}，没演奏（选晚一点的时间再来）"
                return
            self.log(
                f"乐队：《{self.song.name}》准备好了，{at} 准时开始（还有 {left:.0f} 秒，每分钟 {round(60 / self.beat)} 拍{times}）"
            )
            t = self.clock() + left
            # 约好的时间不跟着挪：等的时候不看画面（游戏切后台也照样到点开始）
            # 到点前 BAND_LOOK_AHEAD 秒看一眼音符键：第一个音就不用先截图确认（截图要几十毫秒，每台电脑不一样，会错开）
            self._wait_until(t - BAND_LOOK_AHEAD, look=False)
            self._look()
            self._wait_until(t, look=False)
        for round_no in range(self.times):
            if round_no:
                t += REPEAT_GAP_BEATS * self.beat
            for note in self.notes:
                t += self._wait_until(t)
                length = note.beats * self.beat
                if note.keys:
                    t += self._press(note.keys, hold=self.song.hold and length >= HOLD_MIN)
                t += length
                if self._held:  # 长音按到下一个音前一点再松开
                    t += self._wait_until(t - HOLD_RELEASE_EARLY)
                    self._release()
            self.rounds += 1
        self._wait_until(t, look=False)  # 最后一个音的长度也等完（不再按键，不用看）
