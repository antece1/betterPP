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
        "dialogue_closing_with_interact_prompt",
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
        # 对话框收起时大世界的「F 查看」提示已经出来了，不能当成选项
        ("dialogue_closing_with_interact_prompt", 0),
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
