"""钓鱼用的三个 onnx 模型能加载、能跑（没装 onnxruntime 就跳过），以及不需要模型的码头遮挡分析。"""

from __future__ import annotations

import numpy as np
import pytest

from betterpp import fish_models as fm

needs_ort = pytest.mark.skipif(not fm.onnxruntime_available(), reason="没装 onnxruntime")


def test_model_files_are_shipped() -> None:
    for path in (fm.FISH_MODEL_PATH, fm.COASTAL_SEG_MODEL_PATH, fm.RETICLE_CLS_MODEL_PATH):
        assert path.is_file(), path
        assert path.stat().st_size > 10_000


@needs_ort
def test_models_ready() -> None:
    assert fm.models_ready() == ""
    assert fm.get_fish_detector() is fm.get_fish_detector()


@needs_ort
def test_fish_detector_runs_on_blank_frame() -> None:
    det = fm.get_fish_detector()
    assert det.ready
    out = det.detect(np.zeros((720, 1280, 3), np.uint8))
    assert isinstance(out, list)
    assert out == []


@needs_ort
def test_coastal_segmenter_shapes() -> None:
    seg = fm.get_coastal_segmenter()
    assert seg.ready
    frame = np.full((720, 1280, 3), (40, 120, 30), np.uint8)
    res = seg.segment(frame)
    assert res is not None
    assert res.ocean_mask.shape == (720, 1280)
    assert res.pier_mask.shape == (720, 1280)
    assert res.ocean_mask.dtype == np.uint8
    assert 0 <= res.ocean_px <= 720 * 1280


@needs_ort
def test_reticle_classifier_runs() -> None:
    cls = fm.get_reticle_classifier()
    assert cls.ready
    out = cls.classify(np.zeros((720, 1280, 3), np.uint8), 640, 360)
    assert out is not None
    assert out.label in ("none", "miss", "solid", "red")
    assert sum(out.probs) == pytest.approx(1.0, abs=1e-3)


def test_reticle_crop_pads_edges() -> None:
    crop = fm.reticle_crop(np.zeros((720, 1280, 3), np.uint8), 5, 5)
    assert crop is not None
    assert crop.shape[:2] == (96, 96)
    assert fm.reticle_crop(np.zeros((10, 10, 3), np.uint8), 5, 5) is None


def test_pier_obstacle_blocking_and_empty() -> None:
    assert fm.analyze_pier_obstacle(None).detected is False
    small = np.zeros((720, 1280), np.uint8)
    small[0:10, 0:10] = 255
    assert fm.analyze_pier_obstacle(small).detected is False
    pier = np.zeros((720, 1280), np.uint8)
    pier[80:430, 470:810] = 255  # 正前方一大块码头
    st = fm.analyze_pier_obstacle(pier)
    assert st.detected
    assert st.blocking_center
    assert st.pier_cx is not None
    assert 470 <= st.pier_cx <= 810
