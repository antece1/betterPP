"""选项文字识别（可选）。装了 ocr 可选依赖（rapidocr）才可用：uv sync --extra ocr"""

from __future__ import annotations

import numpy as np

from betterpp.vision import Rect


class RapidOcrReader:
    """用 RapidOCR 读选项胶囊里的文字。第一次用时才加载模型。"""

    def __init__(self) -> None:
        self._engine = None

    def _get(self):
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError:
                from rapidocr import RapidOCR
            self._engine = RapidOCR()
        return self._engine

    def read(self, frame: np.ndarray, rect: Rect) -> str:
        crop = frame[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w]
        result = self._get()(crop)
        # rapidocr_onnxruntime 返回 (列表, 耗时)；新版 rapidocr 返回带 txts 的对象
        if isinstance(result, tuple):
            items = result[0] or []
            return "".join(item[1] for item in items)
        return "".join(getattr(result, "txts", None) or [])


def ocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        try:
            import rapidocr  # noqa: F401
        except ImportError:
            return False
    return True
