"""WS-OPMPC 会话以 replay_v1 记录 CCD 帧、弧度相位、标定和逐轮指标。"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ao_shaping.utils.io.replay_archive import REPLAY_SCHEMA, ReplayArchiveWriter, jsonable
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

__all__ = [
    "ROUNDS_NAME",
    "SCHEMA",
    "WS_RECORD_NAME",
    "WSOPMPCRecorder",
]

SCHEMA = REPLAY_SCHEMA
# 仅供旧归档读者识别。
WS_RECORD_NAME = "ws_opmpc_record.json"
ROUNDS_NAME = "ws_opmpc_rounds.jsonl"


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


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
        self.archive = ReplayArchiveWriter(self.root, "ws_opmpc", calibration=calibration, config=config)
        self._lock = threading.Lock()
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
        """写入一轮归档记录；相位数组落为phases/ 下的 ``*_phase.npy``。"""
        shape = str(getattr(spec, "shape", "unknown"))
        frame = self.frame_name(round_index, shape, suffix)
        stem = Path(frame).stem
        phase_name: str | None = None
        arr = _phase_numpy(phase)
        if arr is not None:
            phase_name = self.archive.save_phase(f"{stem}_phase.npy", arr)
        row = {
            "schema": SCHEMA,
            "round": int(round_index),
            "label": stem,
            "suffix": suffix or "round",
            "shape": shape,
            "utc": _utc_iso(),
            "frame": f"frames/{frame}",
            "phase": phase_name,
            "target": jsonable(spec),
            "metrics": jsonable(metrics),
            "wall_ms": float(wall_ms),
            "solve_ms": float(solve_ms),
            "compose_ms": float(compose_ms),
            "exposure_ms": None if exposure_ms is None else float(exposure_ms),
            "gain": None if gain is None else float(gain),
            "extra": jsonable(extra) if extra else {},
        }
        with self._lock:
            self.archive.append(row)
            self.record_count += 1
        return row
