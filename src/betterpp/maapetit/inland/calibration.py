# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit main 分支 bdb77eca（https://github.com/architect9331/MaaPetit）（原作者 architect9331 及贡献者，AGPL-3.0-only）：
# agent/action/inland/calibration.py。代码没改，只把 import 换成了 BetterPP 的。
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from betterpp.maapetit.shims import data_directory
from betterpp.maapetit.shims import app_root
from betterpp.maapetit.inland.settings import CAM_CALIBRATION_MIN_PX_PER_DEG, CAM_CALIBRATION_MAX_PX_PER_DEG


def _yaw_calibration_path() -> Path:
    return data_directory(app_root()) / "config" / "pond_yaw_calibration.json"


def _load_saved_yaw_px_per_deg() -> float | None:
    try:
        data = json.loads(_yaw_calibration_path().read_text(encoding="utf-8"))
        val = float(data.get("px_per_deg", 0.0))
        if CAM_CALIBRATION_MIN_PX_PER_DEG <= val <= CAM_CALIBRATION_MAX_PX_PER_DEG:
            return val
    except Exception:
        return None
    return None


def _save_yaw_px_per_deg(ppd: float) -> None:
    if not (CAM_CALIBRATION_MIN_PX_PER_DEG <= ppd <= CAM_CALIBRATION_MAX_PX_PER_DEG):
        return
    path = _yaw_calibration_path()
    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"px_per_deg": round(float(ppd), 3)}, ensure_ascii=False)
        fd, raw_tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        tmp_path = Path(raw_tmp)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_path, path)
        tmp_path = None
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
