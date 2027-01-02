# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit）agent/coastal_ai.py（原作者 architect9331 及贡献者，
# AGPL-3.0-only），模型文件 resource/model/fish/fish_det.onnx、resource/model/coastal/{coastal_seg,reticle_cls}.onnx、
# resource/model/inland/inland_seg.onnx 原样拷贝（coastal_seg、reticle_cls 是 v0.2.6 的；fish_det、inland_seg 是
# main 分支 bdb77eca 的，认得出温泉水和里面的鱼）。
# 改动：MaaPetit 用 ctypes 调 MaaFramework 自带的 onnxruntime_maa.dll（失败再退回 cv2.dnn），
# 这里直接用 onnxruntime.InferenceSession（intra_op_num_threads=0、inter_op_num_threads=1，和原来一样），
# 没有 cv2.dnn 退路；模型第一次用到才加载。
"""钓鱼用的四个 ONNX 模型（画面都按 1280x720 算）：

1. 鱼影检测 FishDetector（fish_det.onnx，YOLOv8n，输入 640x384）：
   类别 0 = 普通鱼影 / 鱼群，类别 1 = 金边鱼（高品质）。海边各种天气、夜里、星空街市的运河都能认。
2. 海面分割 CoastalSegmenter（coastal_seg.onnx，MobileNetV2-FPN，输入 320x192）：
   每个像素分成 0 = 其他（沙滩、草地、雪、石头、广场）、1 = 能钓鱼的开阔海面、2 = 木码头 / 木坡道。
3. 准星分类 ReticleClassifier（reticle_cls.onnx，输入 96x96）：
   按住左键瞄准时，落点圈附近截一块，分成 none（没有圈）/ miss（虚线圈，落在水上没鱼）/
   solid（实线发光圈，正对着鱼）/ red（红圈，落在陆地上，松手不会抛出去）。
4. 鱼塘分割 RouteSegmenter（inland_seg.onnx，MobileNetV2-FPN，输入 480x288）：
   每个像素分成 0 = 其他、1 = 白线（印花「绿茵场」）、2 = 鱼塘 / 湖水、3 = 耕种土路。

onnxruntime 是可选依赖（BetterPP 的 ocr 那组）；没装或者模型文件不在时，models_ready() 返回出错原因，
几个巡逻钓鱼模式据此拒绝启动。
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODELS_DIR = Path(__file__).parent / "assets" / "fishing" / "models"
FISH_MODEL_PATH = MODELS_DIR / "fish_det.onnx"
COASTAL_SEG_MODEL_PATH = MODELS_DIR / "coastal_seg.onnx"
RETICLE_CLS_MODEL_PATH = MODELS_DIR / "reticle_cls.onnx"
ROUTE_SEG_MODEL_PATH = MODELS_DIR / "inland_seg.onnx"

FISH_INPUT_W = 640
FISH_INPUT_H = 384
SEG_INPUT_W = 320
SEG_INPUT_H = 192
ROUTE_INPUT_W = 480
ROUTE_INPUT_H = 288
RETICLE_CROP_W = 192
RETICLE_CROP_H = 144
RETICLE_INPUT_SIZE = 96
RETICLE_CLASSES: tuple[str, ...] = ("none", "miss", "solid", "red")

# 俯视画面里角色脚下大概在这里（1280x720）
DEFAULT_PLAYER_XY = (640.0, 420.0)


@dataclass(frozen=True)
class FishDetection:
    cx: float
    cy: float
    box: tuple[int, int, int, int]  # (x, y, 宽, 高)
    area_px: int
    confidence: float
    is_gold: bool
    dist_to_player: float


@dataclass(frozen=True)
class CoastalSegResult:
    ocean_mask: np.ndarray  # 0/255，和输入一样大
    pier_mask: np.ndarray
    ocean_px: int
    pier_px: int


@dataclass(frozen=True)
class ReticleClassification:
    label: str  # "none" | "miss" | "solid" | "red"
    confidence: float
    probs: tuple[float, float, float, float]


@dataclass(frozen=True)
class PierObstacleState:
    """木码头挡路的情况（都按 1280x720 的像素数）。"""

    detected: bool
    ahead_px: int
    near_feet_px: int
    total_px: int
    pier_cx: float | None
    pier_bottom_y: float | None
    blocking_center: bool
    pier_left_x: float | None = None
    pier_right_x: float | None = None
    pier_top_y: float | None = None
    side_front_px: int | None = None


def onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except Exception:  # noqa: BLE001 - 没装 / 装坏了（缺 DLL）都当没有
        return False
    return True


def _load_session(model_path: Path) -> Any | None:
    """从字节读入模型（中文路径也不会出错）。onnxruntime 没装 / 文件不在 / 读坏了返回 None。"""
    if not model_path.is_file():
        return None
    try:
        import onnxruntime as ort
    except Exception:  # noqa: BLE001 - 没装 / 装坏了都当没有
        return None
    raw = model_path.read_bytes()
    if not raw:
        return None
    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 0
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(raw, sess_options=opts, providers=["CPUExecutionProvider"])
    except Exception:  # noqa: BLE001 - 模型文件读坏了就当没有，不影响别的功能
        return None


def _run(session: Any, blob: np.ndarray) -> np.ndarray:
    """跑一次推理，返回第一个输出（float32）。"""
    name = session.get_inputs()[0].name
    out = session.run(None, {name: np.ascontiguousarray(blob, dtype=np.float32)})
    return np.asarray(out[0], dtype=np.float32)


def _blob_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 → 1x3xHxW 的 RGB float32（0..1），等于 cv2.dnn.blobFromImage(img, 1/255, swapRB=True)。"""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...].astype(np.float32) * (1.0 / 255.0))


class _Model:
    """懒加载的 ONNX 模型：第一次用到才建 session；多线程共用时加锁。"""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._tried = False

    def _get(self) -> Any | None:
        if not self._tried:
            with self._lock:
                if not self._tried:
                    self._session = _load_session(self.model_path)
                    self._tried = True
        return self._session

    @property
    def ready(self) -> bool:
        return self._get() is not None

    def infer(self, blob: np.ndarray) -> np.ndarray | None:
        session = self._get()
        if session is None:
            return None
        with self._lock:
            return _run(session, blob)


class FishDetector(_Model):
    """鱼影 / 金边鱼检测（YOLOv8n）。"""

    def __init__(self, model_path: Path = FISH_MODEL_PATH) -> None:
        super().__init__(model_path)
        self.input_w = FISH_INPUT_W
        self.input_h = FISH_INPUT_H

    def letterbox(self, bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """等比缩放后居中贴到 640x384 的灰底（114）上。返回 (画布, 缩放, 左边距, 上边距)。"""
        h, w = bgr.shape[:2]
        scale = min(self.input_w / max(1, w), self.input_h / max(1, h))
        nw = max(1, round(w * scale))
        nh = max(1, round(h * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.input_w - nw) // 2
        pad_y = (self.input_h - nh) // 2
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        return canvas, scale, pad_x, pad_y

    def raw_output(self, bgr: np.ndarray) -> np.ndarray | None:
        """模型原始输出（N, 4 + 类别数）。"""
        canvas, _, _, _ = self.letterbox(bgr)
        out = self.infer(_blob_rgb(canvas))
        if out is None:
            return None
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:
            out = out.T
        return out

    def detect(
        self,
        bgr: np.ndarray,
        *,
        conf_fish: float = 0.28,
        conf_gold: float = 0.35,
        iou_nms: float = 0.45,
        min_y: int = 65,
        max_y: int = 595,
        hud_mask: np.ndarray | None = None,
        exclude_xy: tuple[float, float] | None = None,
        water_mask: np.ndarray | None = None,
        max_water_dist_px: float | None = None,
        pier_mask: np.ndarray | None = None,
        player_xy: tuple[float, float] = DEFAULT_PLAYER_XY,
    ) -> list[FishDetection]:
        """找鱼影，按离角色由近到远排序。

        - 不分类别一起做 NMS（iou 0.45），再按类别各自的置信度门槛过滤；
        - hud_mask / pier_mask 上的不要；exclude_xy 附近（78x54 的椭圆，一般是准星自己）不要；
        - water_mask + max_water_dist_px：离水面超过这么多像素的不要（挡掉沙滩上的海胆、贝壳）；
          只给 water_mask 不给距离：中心必须在水面里（星空街市的运河）。
        """
        if bgr is None or bgr.size == 0:
            return []
        h, w = bgr.shape[:2]
        canvas, scale, pad_x, pad_y = self.letterbox(bgr)
        out = self.infer(_blob_rgb(canvas))
        if out is None:
            return []
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:
            out = out.T  # (N, 4 + 类别数)
        if out.shape[1] < 5:
            return []

        boxes_xywh = out[:, :4]
        scores = out[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(scores.shape[0]), class_ids]
        min_thr = float(min(conf_fish, conf_gold))
        keep = confs >= min_thr
        if not np.any(keep):
            return []
        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        confs = confs[keep]

        cx_arr = (boxes_xywh[:, 0] - pad_x) / scale
        cy_arr = (boxes_xywh[:, 1] - pad_y) / scale
        bw_arr = boxes_xywh[:, 2] / scale
        bh_arr = boxes_xywh[:, 3] / scale
        x1 = np.clip(cx_arr - bw_arr * 0.5, 0.0, float(w - 1))
        y1 = np.clip(cy_arr - bh_arr * 0.5, 0.0, float(h - 1))
        x2 = np.clip(cx_arr + bw_arr * 0.5, 1.0, float(w))
        y2 = np.clip(cy_arr + bh_arr * 0.5, 1.0, float(h))

        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        nms_scores = confs.tolist()
        idxs = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, min_thr, float(iou_nms))
        if len(idxs) == 0:
            return []

        water_dist: np.ndarray | None = None
        if water_mask is not None and max_water_dist_px is not None:
            if int(np.count_nonzero(water_mask)) > 0:
                water_dist = cv2.distanceTransform((water_mask == 0).astype(np.uint8) * 255, cv2.DIST_L2, 3)
            else:
                return []

        px, py = float(player_xy[0]), float(player_xy[1])
        results: list[FishDetection] = []
        for idx in np.asarray(idxs).reshape(-1):
            cls = int(class_ids[idx])
            conf = float(confs[idx])
            is_gold = cls == 1
            if is_gold and conf < conf_gold:
                continue
            if (not is_gold) and conf < conf_fish:
                continue
            bx, by, bw, bh = (round(v) for v in nms_boxes[idx])
            bw = max(1, bw)
            bh = max(1, bh)
            fcx = bx + bw * 0.5
            fcy = by + bh * 0.5
            if fcy < min_y or fcy > max_y:
                continue
            ix = min(w - 1, max(0, round(fcx)))
            iy = min(h - 1, max(0, round(fcy)))
            if hud_mask is not None and hud_mask[iy, ix] > 0:
                continue
            if exclude_xy is not None:
                ex_dx = (fcx - float(exclude_xy[0])) / 78.0
                ex_dy = (fcy - float(exclude_xy[1])) / 54.0
                if (ex_dx * ex_dx + ex_dy * ex_dy) <= 1.0:
                    continue
            if pier_mask is not None and pier_mask[iy, ix] > 0:
                continue
            if water_dist is not None and max_water_dist_px is not None:
                if float(water_dist[iy, ix]) > float(max_water_dist_px):
                    continue
            elif water_mask is not None and max_water_dist_px is None and water_mask[iy, ix] == 0:
                continue
            results.append(
                FishDetection(
                    cx=round(fcx, 1),
                    cy=round(fcy, 1),
                    box=(bx, by, bw, bh),
                    area_px=max(1, round(bw * bh * 0.55)),
                    confidence=round(conf, 4),
                    is_gold=is_gold,
                    dist_to_player=math.hypot(fcx - px, fcy - py),
                )
            )
        results.sort(key=lambda d: (d.dist_to_player, -d.confidence))
        return results


class CoastalSegmenter(_Model):
    """海面 / 木码头分割。"""

    def __init__(self, model_path: Path = COASTAL_SEG_MODEL_PATH) -> None:
        super().__init__(model_path)
        self.input_w = SEG_INPUT_W
        self.input_h = SEG_INPUT_H

    def logits(self, bgr: np.ndarray) -> np.ndarray | None:
        """模型原始输出 (3, 192, 320)。"""
        small = cv2.resize(bgr, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)
        out = self.infer(_blob_rgb(small))
        if out is None:
            return None
        return out[0] if out.ndim == 4 else out

    def segment(self, bgr: np.ndarray, *, ocean_thr: float = 0.50, pier_thr: float = 0.50) -> CoastalSegResult | None:
        """缩到 320x192 跑模型 → softmax → 概率 ≥ 0.5 → 在小图上做 3x3 开运算去噪 → 最近邻放大回原尺寸。"""
        if bgr is None or bgr.size == 0:
            return None
        h, w = bgr.shape[:2]
        logits = self.logits(bgr)
        if logits is None:
            return None
        logits = logits - np.max(logits, axis=0, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.sum(ex, axis=0, keepdims=True)
        oc_s = (probs[1] >= float(ocean_thr)).astype(np.uint8) * 255
        pr_s = (probs[2] >= float(pier_thr)).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        oc_s = cv2.morphologyEx(oc_s, cv2.MORPH_OPEN, k3)
        pr_s = cv2.morphologyEx(pr_s, cv2.MORPH_OPEN, k3)
        oc_full = cv2.resize(oc_s, (w, h), interpolation=cv2.INTER_NEAREST)
        pr_full = cv2.resize(pr_s, (w, h), interpolation=cv2.INTER_NEAREST)
        return CoastalSegResult(
            ocean_mask=oc_full,
            pier_mask=pr_full,
            ocean_px=int(np.count_nonzero(oc_full)),
            pier_px=int(np.count_nonzero(pr_full)),
        )


class RouteSegmenter(_Model):
    """鱼塘白线 / 水面 / 土路分割。"""

    def __init__(self, model_path: Path = ROUTE_SEG_MODEL_PATH) -> None:
        super().__init__(model_path)

    def probs(self, bgr: np.ndarray) -> np.ndarray | None:
        """每一类的概率 (4, 288, 480)。"""
        small = cv2.resize(bgr, (ROUTE_INPUT_W, ROUTE_INPUT_H), interpolation=cv2.INTER_AREA)
        out = self.infer(_blob_rgb(small))
        if out is None:
            return None
        logits = out[0] if out.ndim == 4 else out
        ex = np.exp(logits - np.max(logits, axis=0, keepdims=True))
        return ex / np.sum(ex, axis=0, keepdims=True)


def reticle_crop(bgr: np.ndarray, cx: int, cy: int, vertical_scale: float = 1.0) -> np.ndarray | None:
    """以 (cx, cy) 为中心截 192 x (144 * 纵向比例) 的一块（出界的部分复制边缘像素补齐），缩成 96x96。"""
    h, w = bgr.shape[:2]
    if h < 32 or w < 32:
        return None
    v_scale = max(0.5, min(1.5, float(vertical_scale)))
    crop_w = RETICLE_CROP_W
    crop_h = max(32, round(RETICLE_CROP_H * v_scale))
    hw = crop_w // 2
    hh = crop_h // 2
    x0, y0 = int(cx) - hw, int(cy) - hh
    x1, y1 = x0 + crop_w, y0 + crop_h
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)
    sub = bgr[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if sub.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return cv2.resize(sub, (RETICLE_INPUT_SIZE, RETICLE_INPUT_SIZE), interpolation=cv2.INTER_AREA)


class ReticleClassifier(_Model):
    """准星截图四分类：none / miss / solid / red。"""

    def __init__(self, model_path: Path = RETICLE_CLS_MODEL_PATH) -> None:
        super().__init__(model_path)

    def classify(
        self, bgr: np.ndarray, cx: int, cy: int, *, vertical_scale: float = 1.0
    ) -> ReticleClassification | None:
        if bgr is None or bgr.ndim != 3:
            return None
        crop = reticle_crop(bgr, cx, cy, vertical_scale)
        if crop is None:
            return None
        raw = self.infer(_blob_rgb(crop))
        if raw is None:
            return None
        logits = np.asarray(raw, dtype=np.float32).reshape(-1)
        if logits.size < len(RETICLE_CLASSES):
            return None
        logits = logits[: len(RETICLE_CLASSES)]
        exps = np.exp(logits - float(np.max(logits)))
        probs = exps / max(float(np.sum(exps)), 1e-8)
        best_idx = int(np.argmax(probs))
        return ReticleClassification(
            label=RETICLE_CLASSES[best_idx],
            confidence=float(probs[best_idx]),
            probs=(float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3])),
        )


def analyze_pier_obstacle(pier_mask: np.ndarray | None, *, ahead_min_px: int = 16000) -> PierObstacleState:
    """看 1280x720 的木码头掩码：码头是不是挡在角色前面（要提前绕开）。"""
    if pier_mask is None or pier_mask.size == 0:
        return PierObstacleState(False, 0, 0, 0, None, None, False)
    h, w = pier_mask.shape[:2]
    total_px = int(np.count_nonzero(pier_mask))
    if total_px < 4000:
        return PierObstacleState(False, 0, 0, total_px, None, None, False)
    # 角色前方要走过去的那一片（画面中上）
    y0, y1 = int(h * 0.10), int(h * 0.61)
    x0, x1 = int(w * 0.18), int(w * 0.82)
    ahead_roi = pier_mask[y0:y1, x0:x1]
    ahead_px = int(np.count_nonzero(ahead_roi))
    # 脚下
    fy0, fy1 = int(h * 0.40), int(h * 0.65)
    fx0, fx1 = int(w * 0.37), int(w * 0.63)
    near_feet_px = int(np.count_nonzero(pier_mask[fy0:fy1, fx0:fx1]))
    # 正前方走的那条道
    cy0, cy1 = int(h * 0.16), int(h * 0.61)
    cx0, cx1 = int(w * 0.34), int(w * 0.66)
    center_px = int(np.count_nonzero(pier_mask[cy0:cy1, cx0:cx1]))
    all_ys, all_xs = np.nonzero(pier_mask)
    pier_left_x = float(np.percentile(all_xs, 2))
    pier_right_x = float(np.percentile(all_xs, 98))
    pier_top_y = float(np.percentile(all_ys, 2))
    pier_bottom_y = float(np.percentile(all_ys, 98))
    _, xs = np.nonzero(ahead_roi)
    pier_cx = (float(x0) + float(np.mean(xs))) if xs.size > 0 else float(np.mean(all_xs))
    # 还在脚前 / 和脚齐平的码头像素（y < 460），远处角落一小条码头不算
    side_front_px = int(np.count_nonzero(pier_mask[: int(h * 0.64), :]))
    blocking_center = center_px >= 6000 or near_feet_px >= 2500
    detected = ahead_px >= ahead_min_px and (blocking_center or ahead_px >= 32000)
    return PierObstacleState(
        detected=detected,
        ahead_px=ahead_px,
        near_feet_px=near_feet_px,
        total_px=total_px,
        pier_cx=pier_cx,
        pier_bottom_y=pier_bottom_y,
        blocking_center=blocking_center,
        pier_left_x=pier_left_x,
        pier_right_x=pier_right_x,
        pier_top_y=pier_top_y,
        side_front_px=side_front_px,
    )


_SINGLETON_LOCK = threading.Lock()
_FISH: FishDetector | None = None
_SEG: CoastalSegmenter | None = None
_RETICLE: ReticleClassifier | None = None
_ROUTE: RouteSegmenter | None = None


def get_fish_detector() -> FishDetector:
    global _FISH
    with _SINGLETON_LOCK:
        if _FISH is None:
            _FISH = FishDetector()
        return _FISH


def get_coastal_segmenter() -> CoastalSegmenter:
    global _SEG
    with _SINGLETON_LOCK:
        if _SEG is None:
            _SEG = CoastalSegmenter()
        return _SEG


def get_reticle_classifier() -> ReticleClassifier:
    global _RETICLE
    with _SINGLETON_LOCK:
        if _RETICLE is None:
            _RETICLE = ReticleClassifier()
        return _RETICLE


def get_route_segmenter() -> RouteSegmenter:
    global _ROUTE
    with _SINGLETON_LOCK:
        if _ROUTE is None:
            _ROUTE = RouteSegmenter()
        return _ROUTE


def models_ready(need: tuple[str, ...] = ("fish", "seg", "reticle")) -> str:
    """检查要用的模型能不能加载。都能用返回空字符串，不然返回给人看的原因。"""
    if not onnxruntime_available():
        return "没装 onnxruntime（BetterPP 的 ocr 那组依赖），没法跑钓鱼模型"
    getters = {
        "fish": (get_fish_detector, FISH_MODEL_PATH),
        "seg": (get_coastal_segmenter, COASTAL_SEG_MODEL_PATH),
        "reticle": (get_reticle_classifier, RETICLE_CLS_MODEL_PATH),
        "route": (get_route_segmenter, ROUTE_SEG_MODEL_PATH),
    }
    for key in need:
        getter, path = getters[key]
        if not path.is_file():
            return f"缺少模型文件 {path.name}（assets/fishing/models）"
        if not getter().ready:
            return f"模型 {path.name} 加载失败"
    return ""
