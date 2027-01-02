"""鱼塘地面的识别：不看地板认白线、认拐角的粉色星星、判断脚下动没动。画面都是画出来的。"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from betterpp.pond_slope import line_heading, stood_still
from betterpp.pond_star import find_stars, star_nearby
from betterpp.pond_stripe import find_white_stripe
from betterpp.tree.line_contour import plan_white_line_contour_2d

NONE = np.zeros((720, 1280), np.uint8)
LINE_BGR = (236, 206, 158)  # 夜里的白线
FLOORS = {"石板": (110, 84, 66), "草": (70, 78, 12), "土路": (40, 46, 58), "白天石板": (150, 150, 150)}


def ground(bgr: tuple[int, int, int], *, tiles: bool = False) -> np.ndarray:
    rng = np.random.default_rng(3)
    noise = cv2.resize(rng.normal(0, 7, (180, 320)), (1280, 720), interpolation=cv2.INTER_CUBIC)
    img = np.clip(np.array(bgr, np.float32) + noise[..., None], 0, 255).astype(np.uint8)
    if tiles:  # 石板上的细花纹
        for x in range(40, 1280, 150):
            for y in range(40, 720, 110):
                cv2.ellipse(img, (x, y), (60, 42), 0, 0, 360, tuple(int(v * 1.35) for v in bgr), 3)
    return img


def body(img: np.ndarray) -> np.ndarray:
    cv2.ellipse(img, (632, 360), (30, 90), 0, 0, 360, (225, 205, 200), -1)
    return img


@pytest.mark.parametrize("floor", list(FLOORS))
def test_finds_the_line_on_any_floor(floor: str) -> None:
    """换了地板也认得出白线，角色挡住的一截补得上，能算出往哪走。"""
    img = ground(FLOORS[floor], tiles="石板" in floor)
    color = (250, 250, 248) if "白天" in floor else LINE_BGR
    cv2.line(img, (420, 60), (760, 640), color, 20, cv2.LINE_AA)
    mask = find_white_stripe(body(img), NONE)
    truth = cv2.line(NONE.copy(), (420, 60), (760, 640), 255, 40)
    assert np.count_nonzero(mask & truth) > 0.95 * np.count_nonzero(mask)
    plan = plan_white_line_contour_2d(img, seg_white_line_mask=mask)
    assert plan.found and -45 < plan.bearing_deg < -10
    heading = line_heading(mask)
    assert heading is not None and -32 < heading < -18


def test_ignores_things_that_are_not_the_line() -> None:
    """路沿太宽、水纹太弯、花一朵一朵的、字太碎，都不是白线。"""
    img = ground(FLOORS["石板"], tiles=True)
    cv2.line(img, (0, 120), (1280, 200), (215, 205, 195), 60)
    t = np.linspace(0, 1, 200)
    wave = np.stack([300 + 700 * t, 560 + 45 * np.sin(t * 25)], axis=1).astype(np.int32)
    cv2.polylines(img, [wave], False, (190, 240, 225), 9, cv2.LINE_AA)
    for x in range(100, 500, 90):
        cv2.circle(img, (x, 330), 22, (235, 190, 240), -1)
    cv2.putText(img, "player name", (560, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (230, 240, 240), 4)
    assert not find_white_stripe(img, NONE).any()


def test_keeps_the_same_line_beyond_a_slope() -> None:
    """脚下这段和斜坡对面那段不相连，颜色一样就都留着。"""
    img = ground(FLOORS["石板"])
    cv2.line(img, (640, 700), (640, 430), LINE_BGR, 22, cv2.LINE_AA)
    cv2.line(img, (680, 190), (680, 20), LINE_BGR, 16, cv2.LINE_AA)
    mask = find_white_stripe(img, NONE)
    assert mask[80:180, 670:690].any() and mask[520:680, 630:650].all()


def star(img: np.ndarray, x: int, y: int, bgr: tuple[int, int, int], r: int = 24) -> None:
    a = np.arange(10) * math.pi / 5 - math.pi / 2
    radius = np.where(np.arange(10) % 2, r * 0.58, r)
    pts = np.stack([x + radius * np.cos(a), y + radius * np.sin(a) * 0.75], axis=1)
    cv2.fillPoly(img, [pts.round().astype(np.int32)], bgr, cv2.LINE_AA)


@pytest.mark.parametrize("color", [(158, 62, 140), (190, 110, 240)])  # 夜里偏紫，白天粉
def test_finds_pink_stars(color: tuple[int, int, int]) -> None:
    img = ground(FLOORS["草"])
    star(img, 760, 520, color)
    assert len(find_stars(img)) == 1 and star_nearby(img)
    plain = ground(FLOORS["草"])
    cv2.ellipse(plain, (760, 520), (24, 18), 0, 0, 360, color, -1)  # 圆的不算
    star(plain, 1150, 200, color)  # 太远的不算拐角上的
    assert not star_nearby(plain)


def test_moving_on_plain_grass_is_not_standing_still() -> None:
    """草坡花纹很淡、角色又一直在画面中间：走动了就不能当成没动。"""
    rng = np.random.default_rng(5)
    field = cv2.resize(rng.normal(0, 5, (300, 320)), (1280, 1200), interpolation=cv2.INTER_CUBIC)
    grass = np.clip(np.array(FLOORS["草"], np.float32) + field[..., None], 0, 255).astype(np.uint8)

    def view(moved: int) -> np.ndarray:
        frame = grass[300 - moved : 1020 - moved].astype(np.int16) + rng.normal(0, 0.8, (720, 1280, 3))
        return body(np.clip(frame, 0, 255).astype(np.uint8))

    assert stood_still(view(0), view(0))
    assert not any(stood_still(view(0), view(d)) for d in (15, 40, 75, 110))
    wet = view(0), view(0)
    for f in wet:  # 半边是晃动的水：没动还是没动
        f[:, :560] = rng.integers(60, 200, (720, 560, 3), np.uint8)
    assert stood_still(*wet)
