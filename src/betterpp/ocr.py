"""选项文字识别（可选）。装了 ocr 可选依赖（rapidocr）才可用：uv sync --extra ocr"""

from __future__ import annotations

import numpy as np

from betterpp.vision import Rect


class RapidOcrReader:
    """用 RapidOCR 读选项胶囊里的文字。第一次用时才加载模型。"""

    def __init__(self) -> None:
        self._engine = None
        self._last: tuple[np.ndarray, object] | None = None  # find 上次认的那一块和结果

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

    def lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        """认出整张图里的每一行字：[(文字, (x, y, 宽, 高))]，坐标是这张图的像素。"""
        if frame.size == 0:
            return []
        result = self._get()(np.ascontiguousarray(frame))
        if isinstance(result, tuple):
            items = [(item[0], item[1]) for item in (result[0] or [])]
        else:
            boxes = getattr(result, "boxes", None)
            txts = getattr(result, "txts", None)
            items = list(zip(boxes if boxes is not None else [], txts if txts is not None else [], strict=False))
        out: list[tuple[str, tuple[int, int, int, int]]] = []
        for corners, line in items:
            pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            out.append((str(line), (round(float(x0)), round(float(y0)), round(float(x1 - x0)), round(float(y1 - y0)))))
        return out

    def scored_lines(self, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int], float]]:
        """和 lines 一样，多一个把握（0~1）：[(文字, (x, y, 宽, 高), 把握)]。"""
        if frame.size == 0:
            return []
        result = self._get()(np.ascontiguousarray(frame))
        if isinstance(result, tuple):
            items = [(item[0], item[1], item[2]) for item in (result[0] or [])]
        else:
            columns = [getattr(result, name, None) for name in ("boxes", "txts", "scores")]
            items = list(zip(*([] if c is None else c for c in columns), strict=False))
        out: list[tuple[str, tuple[int, int, int, int], float]] = []
        for corners, line, score in items:
            pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
            (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
            box = (round(float(x0)), round(float(y0)), round(float(x1 - x0)), round(float(y1 - y0)))
            out.append((str(line), box, float(score)))
        return out

    def find(self, frame: np.ndarray, box: tuple[int, int, int, int], text: str) -> tuple[int, int] | None:
        """在 box（画面像素坐标 x0, y0, x1, y1）里找含 text 的一行字，返回那行字中心的画面坐标；找不到返回 None。"""
        h, w = frame.shape[:2]
        x0, y0 = max(0, box[0]), max(0, box[1])
        x1, y1 = min(w, box[2]), min(h, box[3])
        if x1 <= x0 or y1 <= y0:
            return None
        # 同一块画面常常要连着找好几个词：只认一次，认一次要零点几秒
        crop = frame[y0:y1, x0:x1].copy()
        last = self._last
        if last is not None and np.array_equal(last[0], crop):
            result = last[1]
        else:
            result = self._get()(crop)
            self._last = (crop, result)
        if isinstance(result, tuple):
            items = [(item[0], item[1]) for item in (result[0] or [])]
        else:
            boxes = getattr(result, "boxes", None)  # 新版是 numpy 数组，不能直接拿来判断真假
            txts = getattr(result, "txts", None)
            items = list(zip(boxes if boxes is not None else [], txts if txts is not None else [], strict=False))
        for corners, line in items:
            if text in line:
                pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
                cx, cy = pts.mean(axis=0)
                return round(float(cx)) + x0, round(float(cy)) + y0
        return None


def ocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        try:
            import rapidocr  # noqa: F401
        except ImportError:
            return False
    return True
