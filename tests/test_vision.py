"""用录下来的真实游戏画面测识别。"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from betterpp import vision

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / f"{name}.webp"))
    assert img is not None, name
    return img


@pytest.mark.parametrize(
    "name",
    [
        "dialogue_plain",
        "dialogue_dots",
        "dialogue_one_option",
        "dialogue_two_options",
        "dialogue_two_options_1080p",
        "dialogue_two_options_touching_legs",
    ],
)
def test_in_dialogue(name: str) -> None:
    assert vision.analyze(load(name)).in_dialogue


@pytest.mark.parametrize(
    "name",
    [
        "world_beach",
        "world_inventory",
        "world_two_interact_prompts",
        "chapter_banner",
        "black_screen",
        # 「上钩了！」的米色弹窗没有名字牌，不算对话
        "catch_popup",
        # 对话框正在收起、大世界界面已经出来了：不能再按推进键（按 F 会又跟 NPC 搭话）
        "dialogue_closing_with_interact_prompt",
        "dialogue_closing_with_hud",
    ],
)
def test_not_in_dialogue(name: str) -> None:
    assert not vision.analyze(load(name)).in_dialogue


@pytest.mark.parametrize(
    ("name", "count"),
    [
        ("dialogue_plain", 0),
        ("dialogue_dots", 0),
        ("dialogue_one_option", 1),
        ("dialogue_two_options", 2),
        ("dialogue_two_options_1080p", 2),
        ("dialogue_two_options_touching_legs", 2),
    ],
)
def test_option_count(name: str, count: int) -> None:
    assert len(vision.analyze(load(name)).options) == count


def test_options_sorted_top_down_and_inside_pills() -> None:
    frame = load("dialogue_two_options")
    first, second = vision.analyze(frame).options
    assert first.rect.y < second.rect.y
    s = vision.scale_of(frame)
    # 两个胶囊在 2560 画面里大约是 x 1730-2160，y 706-800 / 820-915
    for opt, (y0, y1) in ((first, (706, 800)), (second, (820, 915))):
        cx, cy = opt.rect.center
        assert 1730 * s < cx < 2160 * s
        assert y0 * s < cy < y1 * s


def test_interact_prompts_are_not_options() -> None:
    # 大世界两个交互提示（查看 / 莫白）左边带「F」图标
    assert vision.find_options(load("world_two_interact_prompts")) == []


def test_black_ratio() -> None:
    assert vision.black_ratio(load("black_screen")) > 0.99
    assert vision.black_ratio(load("world_beach")) < 0.1


@pytest.mark.parametrize("name", ["dialogue_closing_with_interact_prompt", "dialogue_closing_with_hud"])
def test_closing_box_is_world(name: str) -> None:
    state = vision.analyze(load(name))
    assert state.world_ui
    assert state.options == []


def test_interact_prompt_never_an_option_even_if_box_seen() -> None:
    # 直接调 find_options（绕过 world_ui 判断）也不能把「F 查看」当选项
    assert vision.find_options(load("dialogue_closing_with_interact_prompt")) == []


def _draw_pill(frame: np.ndarray, x: int, y: int, w: int, h: int) -> None:
    """在画面上画一个深色胶囊（坐标按 2560 宽），里面放几块浅色「字」。"""
    s = vision.scale_of(frame)
    x, y, w, h = round(x * s), round(y * s), round(w * s), round(h * s)
    r = h // 2
    color = vision.OPTION_DARK_BGR
    cv2.rectangle(frame, (x + r, y), (x + w - r, y + h - 1), color, -1)
    cv2.circle(frame, (x + r, y + r), r, color, -1)
    cv2.circle(frame, (x + w - r, y + r), r, color, -1)
    for i in range(2):
        cx = x + r + round(i * 30 * s)
        cv2.rectangle(frame, (cx, y + h // 3), (cx + round(22 * s), y + 2 * h // 3), (230, 240, 245), -1)


def test_short_one_character_option_found() -> None:
    # 「嗯。」这种很短的选项：实测胶囊约 135x94
    frame = load("dialogue_plain").copy()
    _draw_pill(frame, 1900, 600, 135, 94)
    opts = vision.find_options(frame)
    assert len(opts) == 1
    cx, cy = opts[0].rect.center
    s = vision.scale_of(frame)
    assert 1900 * s < cx < 2035 * s and 600 * s < cy < 694 * s


def test_pill_without_text_is_not_option() -> None:
    frame = load("dialogue_plain").copy()
    s = vision.scale_of(frame)
    x, y = round(1900 * s), round(600 * s)
    cv2.rectangle(frame, (x, y), (x + round(400 * s), y + round(94 * s)), vision.OPTION_DARK_BGR, -1)
    assert vision.find_options(frame) == []


def test_long_option_reaching_screen_edge_found() -> None:
    # 很长的选项（英文客户端）胶囊会一直伸到屏幕右边，不能因为贴边被丢掉
    frame = load("dialogue_plain").copy()
    _draw_pill(frame, 1730, 600, 830, 94)
    assert len(vision.find_options(frame)) == 1


# ---------------------------------------------------------------- 交互提示（自动拾取）


@pytest.mark.parametrize("name", ["world_prompt_pick_grass", "world_prompt_pick_sand", "world_prompt_pick_1080p"])
def test_pick_prompt_found(name: str) -> None:
    prompt = vision.find_interact_prompt(load(name))
    assert prompt is not None
    assert prompt.pick
    assert not prompt.extra_text
    # 选中的那一条：F 图标中心在 2560 画面的 (1700, 887) 附近
    frame = load(name)
    s = vision.scale_of(frame)
    cx, cy = prompt.key.center
    assert abs(cx - 1700 * s) < 6 * s and abs(cy - 887 * s) < 6 * s


@pytest.mark.parametrize(
    ("name", "extra"),
    [
        ("world_prompt_inspect", False),  # 查看
        ("world_prompt_npc", False),  # 格连（两个字，和「拾取」最像的一个）
        ("world_prompt_npc_long_name", True),  # 艾莎莎尼
        ("world_two_interact_prompts", False),  # 查看 / 莫白，选中的是「查看」
        ("dialogue_closing_with_interact_prompt", False),  # 对话框还没收完，已经出来「查看」
        ("chapter_banner", False),  # 章节标题下面也露着「查看」
    ],
)
def test_other_prompts_are_not_pick(name: str, extra: bool) -> None:
    prompt = vision.find_interact_prompt(load(name))
    assert prompt is not None
    assert not prompt.pick
    assert prompt.extra_text == extra


@pytest.mark.parametrize(
    "name",
    [
        "world_after_pick",  # 刚捡完，提示已经没了
        "world_beach",
        "world_inventory",
        "dialogue_plain",
        "dialogue_two_options",  # 对话选项胶囊颜色一样，但左边没有 F
        "dialogue_two_options_1080p",
        "black_screen",
        "catch_popup",
    ],
)
def test_no_prompt(name: str) -> None:
    assert vision.find_interact_prompt(load(name)) is None


def test_pick_with_more_text_flags_extra() -> None:
    # 「拾取雪球」这种：在「拾取」后面画两块浅色「字」
    frame = load("world_prompt_pick_grass").copy()
    s = vision.scale_of(frame)
    for x in (1890, 1930):
        cv2.rectangle(frame, (round(x * s), round(872 * s)), (round((x + 30) * s), round(905 * s)), (206, 237, 242), -1)
    prompt = vision.find_interact_prompt(frame)
    assert prompt is not None and prompt.pick and prompt.extra_text


def test_f_icon_without_prompt_pill_is_ignored() -> None:
    # F 图标右边不是深色胶囊（比如别的界面上的按键说明），不算交互提示
    frame = load("world_prompt_pick_grass").copy()
    s = vision.scale_of(frame)
    cv2.rectangle(frame, (round(1737 * s), round(837 * s)), (round(2151 * s), round(939 * s)), (200, 160, 90), -1)
    assert vision.find_interact_prompt(frame) is None


# ------------------------------------------------------------ 大世界左上角的手机图标

HUD_WORLD = [
    "world_after_pick",
    "world_bug_marker",
    "world_hungry",
    "world_prompt_inspect",
    "world_prompt_npc",
    "world_prompt_npc_long_name",
    "world_prompt_pick_1080p",
    "world_prompt_pick_grass",
    "world_prompt_pick_sand",
    "world_two_interact_prompts",
    "chapter_banner",
    "tool_wheel_net",
]


def face_corner_frame(width: int = 2560) -> np.ndarray:
    """换了图案的手机图标（屏幕里是黄色笑脸，不是星星）：左上角贴上实拍的一角，其余是灰的。"""
    frame = np.full((1440, 2560, 3), 120, np.uint8)
    frame[:240, :320] = load("hud_corner_face")
    if width != 2560:
        frame = cv2.resize(frame, (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
    return frame


@pytest.mark.parametrize("name", HUD_WORLD)
def test_hud_phone_visible(name: str) -> None:
    assert vision.hud_phone_visible(load(name))


@pytest.mark.parametrize(
    "name",
    [
        "world_beach",  # 界面藏起来了
        "world_inventory",
        "dialogue_plain",
        "dialogue_two_options",
        "dialogue_two_options_1080p",
        "monologue_bubble",
        "catch_bubble",
        "catch_popup",
        "phone_menu",
        "footprint_resident_claimable",
        "footprint_daily_gift",
        "shop_anchor",
        "cook_recipe_tea",
        "title_start_game",
        "black_screen",
    ],
)
def test_hud_phone_not_visible(name: str) -> None:
    assert not vision.hud_phone_visible(load(name))


@pytest.mark.parametrize("width", [2560, 1920, 1280, 960, 640])
def test_hud_phone_with_new_picture(width: int) -> None:
    # 手机屏幕里的图案会换；身后是很亮的天空。以前的模板连图案和背景一起比，这里只有 0.6，认不出在大世界
    assert vision.hud_phone_visible(face_corner_frame(width))
    assert vision.world_ui_visible(face_corner_frame(width))


def test_hud_phone_ignores_picture_badge_and_background() -> None:
    frame = load("world_prompt_npc").copy()
    s = vision.scale_of(frame)
    rng = np.random.default_rng(1)

    def fill(box: tuple[int, int, int, int], color: object) -> None:
        x0, y0, x1, y1 = (round(v * s) for v in box)
        frame[y0:y1, x0:x1] = color if color is not None else rng.integers(0, 256, (y1 - y0, x1 - x0, 3), np.uint8)

    fill((88, 50, 136, 116), None)  # 屏幕里的图案换成乱的
    fill((134, 8, 180, 54), (250, 250, 250))  # 没有礼物角标，那里是白的
    fill((0, 0, 40, 220), (250, 250, 250))  # 左边背景很亮
    fill((158, 60, 320, 220), (250, 250, 250))  # 右边背景很亮
    assert vision.hud_phone_visible(frame)


def test_hud_phone_slid_up() -> None:
    # 界面出来时从上往下滑：手机图标比平时高 20 像素（2560 画面）
    frame = load("world_prompt_npc")
    s = vision.scale_of(frame)
    shift = round(20 * s)
    moved = np.full_like(frame, 120)
    moved[:-shift] = frame[shift:]
    assert vision.hud_phone_visible(moved)
