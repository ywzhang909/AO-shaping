"""WS-OPMPC 会话归档记录器（仅在 ``save_frames`` 开启时启用，纯离线数据落盘）。

除既有 CCD 帧 ``rXXXX_<shape>[_init].npy`` 外，补足离线历史回放所需的
相位与标定元数据：每次会话在保存根下写

* ``ws_opmpc_record.json`` —— 一次会话的 schema、初始目标、光路标定与闭环超参；
* ``ws_opmpc_rounds.jsonl`` —— 每条一轮记录一行，指向同目录的帧与相位 ``.npy``；
* ``rXXXX_<shape>[_init]_phase.npy`` —— 该轮上屏相位（弧度, float32）。

不引入 Qt / 硬件驱动；归档只追加、不覆盖旧文件，供
:mod:`ao_shaping.gui.slm.transfer_desktop.history_formats` 离线读取。
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

__all__ = [
    "ROUNDS_NAME",
    "SCHEMA",
    "WS_RECORD_NAME",
    "WSOPMPCRecorder",
]

SCHEMA = "ws_opmpc_history/1"
WS_RECORD_NAME = "ws_opmpc_record.json"
ROUNDS_NAME = "ws_opmpc_rounds.jsonl"


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


def _jsonable(value: Any) -> Any:
    """递归把 dataclass / numpy / Path 收敛成 ``json.dumps`` 可编码对象。"""
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def _phase_numpy(phase: Any) -> np.ndarray | None:
    if phase is None:
        return None
    if hasattr(phase, "detach"):
        phase = phase.detach()
    if hasattr(phase, "cpu"):
        phase = phase.cpu()
    if hasattr(phase, "numpy"):
        phase = phase.numpy()
    return np.ascontiguousarray(np.asarray(phase, dtype=np.float32))


class WSOPMPCRecorder:
    """单次 WS-OPMPC 会话的追加式归档记录器（线程安全）。"""

    def __init__(
        self,
        root: str | Path,
        calibration: Stage1Calibration,
        config: Any,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._rounds_path = self.root / ROUNDS_NAME
        manifest = {
            "schema": SCHEMA,
            "created_utc": _utc_iso(),
            "calibration": _jsonable(calibration),
            "config": _jsonable(config),
        }
        (self.root / WS_RECORD_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        #: 已写入的轮数（供会话/测试读取，不参与回放逻辑）。
        self.record_count = 0

    def frame_name(self, round_index: int, shape: str, suffix: str = "") -> str:
        """与 :meth:`ao_shaping.tools.slm.ws_opmpc.session.WSOPMPCSession.run` 的帧名一致。"""
        tail = f"_{suffix}" if suffix else ""
        return f"r{int(round_index):04d}_{shape}{tail}.npy"

    def record(
        self,
        round_index: int,
        spec: Any,
        metrics: Any,
        phase: Any = None,
        *,
        suffix: str = "",
        wall_ms: float = 0.0,
        solve_ms: float = 0.0,
        compose_ms: float = 0.0,
        exposure_ms: float | None = None,
        gain: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """写入一轮归档记录；相位数组落为同目录 ``*_phase.npy``。"""
        shape = str(getattr(spec, "shape", "unknown"))
        frame = self.frame_name(round_index, shape, suffix)
        stem = Path(frame).stem
        phase_name: str | None = None
        arr = _phase_numpy(phase)
        if arr is not None:
            phase_name = f"{stem}_phase.npy"
            np.save(self.root / phase_name, arr, allow_pickle=False)
        row = {
            "schema": SCHEMA,
            "round": int(round_index),
            "label": stem,
            "suffix": suffix or "round",
            "shape": shape,
            "utc": _utc_iso(),
            "frame": frame,
            "phase": phase_name,
            "target": _jsonable(spec),
            "metrics": _jsonable(metrics),
            "wall_ms": float(wall_ms),
            "solve_ms": float(solve_ms),
            "compose_ms": float(compose_ms),
            "exposure_ms": None if exposure_ms is None else float(exposure_ms),
            "gain": None if gain is None else float(gain),
            "extra": _jsonable(extra) if extra else {},
        }
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            with self._rounds_path.open("a", encoding="utf-8") as stream:
                stream.write(line)
            self.record_count += 1
        return row
