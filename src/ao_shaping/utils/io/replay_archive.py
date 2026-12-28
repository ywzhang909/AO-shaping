"""可迁移的回放会话。所有资源路径相对于 session.json 所在目录。"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPLAY_SCHEMA = "replay_v1"
SESSION_FILE = "session.json"
RECORDS_FILE = "records.jsonl"


def jsonable(value: Any) -> Any:
    """递归把 dataclass / numpy / Path 收敛成 ``json.dumps`` 可编码对象。"""
    if is_dataclass(value) and not isinstance(value, type):
        return jsonable(asdict(value))
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


class ReplayArchiveWriter:
    """共享会话清单、数组存储和逐行追加协议。"""

    def __init__(self, root: Path, source: str, **metadata: Any) -> None:
        self.root = root
        self.frames = root / "frames"
        self.phases = root / "phases"
        self.records = root / RECORDS_FILE
        self._lock = threading.Lock()
        for directory in (self.frames, self.phases):
            directory.mkdir(parents=True, exist_ok=True)
        manifest = dict(
            metadata,
            schema=REPLAY_SCHEMA,
            source=source,
            created_utc=datetime.now(UTC).isoformat(),
        )
        (root / SESSION_FILE).write_text(
            json.dumps(jsonable(manifest), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.records.touch(exist_ok=True)

    def _save(self, directory: Path, name: str, data: np.ndarray) -> str:
        if Path(name).name != name or not name.endswith(".npy"):
            raise ValueError(f"Invalid replay filename: {name}")
        path = directory / name
        np.save(path, data, allow_pickle=False)
        return path.relative_to(self.root).as_posix()

    def save_frame(self, name: str, frame: np.ndarray) -> str:
        return self._save(self.frames, name, frame)

    def save_phase(self, name: str, phase: np.ndarray) -> str:
        return self._save(self.phases, name, phase)

    def append(self, row: dict[str, Any]) -> None:
        line = json.dumps(jsonable(dict(row, schema=REPLAY_SCHEMA)), ensure_ascii=False)
        with self._lock, self.records.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
