"""海岸巡逻遇到码头、够不着的鱼：用 test_pond_fishing 的俯视假地图跑整个流程。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from test_pond_fishing import PIER, WATER, World

from betterpp import coastal_fishing as cf
from betterpp.fish_aim import AimResult, CastOutcome, FishShadow


def coast(monkeypatch: pytest.MonkeyPatch, *, pier: bool, **extra: object) -> tuple[World, cf.CoastalFishing, list[str]]:
    """海在左边，往北走；码头从海里伸到沙滩上，挡住去路。"""
    world = World([(1080, 2200), (1080, 400)], water=(0, 0, 1000, 2600))
    world.cls[world.cls == 1] = 0
    if pier:
        world.cls[1480:1560, 850:1180] = PIER

    def segment(_frame: np.ndarray, **_k: object) -> tuple[np.ndarray, np.ndarray]:
        view = cv2.warpAffine(world.cls, world.matrix(), (1280, 720), flags=cv2.INTER_NEAREST)
        return tuple(np.where(view == k, 255, 0).astype(np.uint8) for k in (WATER, PIER))  # type: ignore[return-value]

    logs: list[str] = []
    options = cf.CoastalOptions(max_catches=1, **extra)  # type: ignore[arg-type]
    bot = cf.CoastalFishing(options, world, lambda: world.t > 40.0, logs.append, None, world.sleep, lambda: world.t)
    monkeypatch.setattr(cf, "segment_coastal_scene", segment)
    monkeypatch.setattr(cf, "detect_fish_shadows", world.shadows)
    monkeypatch.setattr(cf.fish_models, "models_ready", lambda *_a: "")
    monkeypatch.setattr(cf.ReticleVision, "ready", property(lambda _s: True))
    ctx = bot.ctx
    ctx.ensure_rod_equipped = lambda *a, **k: True  # type: ignore[method-assign]
    ctx.is_idle_hud = lambda _b: True  # type: ignore[method-assign]
    ctx.catch_bubble = lambda _b: False  # type: ignore[method-assign]
    ctx.stamina_toast = lambda _b, ocr=False: False  # type: ignore[method-assign]
    return world, bot, logs


@pytest.mark.parametrize("pier", [False, True], ids=["open", "pier"])
def test_walks_past_a_pier(monkeypatch: pytest.MonkeyPatch, pier: bool) -> None:
    """有没有码头挡路都能一直往北走，不会卡在码头前面，也不会跑到离海很远的地方。"""
    world, bot, logs = coast(monkeypatch, pier=pier)
    bot.run()
    assert min(y for _x, y in world.track) < 1250, logs
    assert max(x for x, _y in world.track) < 1450
    assert world.released and not world.keys


@pytest.mark.parametrize("extra", [{"pier_mode": "pose"}, {"always_sprint": True}], ids=["pose", "sprint"])
def test_other_ways_past_a_pier(monkeypatch: pytest.MonkeyPatch, extra: dict[str, object]) -> None:
    """精确定位绕法（假画面上认不出码头的样子，走它自己的兜底）和全程冲刺也能过去。"""
    world, bot, logs = coast(monkeypatch, pier=True, **extra)
    bot.run()
    assert min(y for _x, y in world.track) < 1250, logs
    assert world.released and not world.keys


def test_out_of_range_fish_is_retried_closer(monkeypatch: pytest.MonkeyPatch) -> None:
    world, bot, logs = coast(monkeypatch, pier=False)
    world.fish = [(860.0, 1700.0)]
    targets: list[FishShadow] = []

    def aim(_ctx: object, _reticle: object, *, initial_target: FishShadow, **_kw: object) -> AimResult:
        targets.append(initial_target)
        world.sleep(1.0)
        if len(targets) == 1:
            return AimResult("cancelled", None, cancel_reason="out_of_range")
        return AimResult("hit_cast", None, (round(initial_target.cx), round(initial_target.cy)))

    monkeypatch.setattr(cf, "aim_and_cast_reticle", aim)
    monkeypatch.setattr(cf, "finish_cast_and_reel", lambda *_a, **_k: CastOutcome("caught"))
    bot.run()
    assert bot.catches == 1 and len(targets) == 2, logs
    assert targets[1].dist_to_player < targets[0].dist_to_player
