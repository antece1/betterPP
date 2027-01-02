"""照搬来的 MaaPetit 代码要的基础接口：计时、路径、类型名。真正的截图 / 认字 / 按键在 runtime.py。"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import cv2
import numpy as np

from betterpp.config import user_dir

Frame = MaskBool = I16Array = np.ndarray
FULL_ROI = (0, 0, 1280, 720)
RESOURCE = Path(__file__).resolve().parents[1] / "assets" / "maapetit"

# 只拿来写类型标注
Runtime = RuntimeProtocol = FoodVisionProtocol = Any

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class OCRHit:
    text: str
    box: tuple[int, int, int, int]
    score: float = 1.0

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)


class _TaskTime:
    """照搬的代码都用 task_time.monotonic() 计时，开始钓鱼时换成钓鱼用的那个钟。"""

    clock: Callable[[], float] = staticmethod(time.monotonic)

    def monotonic(self) -> float:
        return self.clock()


task_time = _TaskTime()


@contextmanager
def timed(_name: str) -> Iterator[None]:
    yield


measure = timed


def timed_fn(_name: str) -> Callable[[F], F]:
    return lambda fn: fn


def count(_name: str) -> None:
    pass


def app_root() -> Path:
    return user_dir()


def data_directory(root: Path) -> Path:
    return root


def capture_original_frame(_controller: object, _reference: Frame) -> Frame | None:
    return None


def save_image(path: Path, frame: Frame, *, full_frame: bool = True) -> None:
    """存 PNG；full_frame 时先抹掉右下角的 UID。"""
    image = frame.copy()
    if full_frame:
        h, w = image.shape[:2]
        image[round(h * 0.965) :, round(w * 0.80) :] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"存不了图片：{path.name}")
    path.write_bytes(data.tobytes())
