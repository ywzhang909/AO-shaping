"""统一回放归档协议的离线契约测试（不碰设备，不依赖 Qt）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.utils.io.replay_archive import (
    RECORDS_FILE,
    REPLAY_SCHEMA,
    SESSION_FILE,
    ReplayArchiveWriter,
)


def test_writer_uses_relative_frame_and_phase_paths(tmp_path: Path) -> None:
    writer = ReplayArchiveWriter(tmp_path, "unit", config={"policy": "accept"})

    frame_name = writer.save_frame("00001_frame.npy", np.arange(4, dtype=np.uint16))
    phase_name = writer.save_phase(
        "00001_phase.npy", np.linspace(0, 6.28, 4, dtype=np.float32)
    )
    assert frame_name == "frames/00001_frame.npy"
    assert phase_name == "phases/00001_phase.npy"
    assert (tmp_path / frame_name).is_file()
    assert (tmp_path / phase_name).is_file()

    writer.append(
        {
            "kind": "round",
            "frame": frame_name,
            "phase": phase_name,
            "value": np.float64(1.5),
        }
    )

    manifest = json.loads((tmp_path / SESSION_FILE).read_text(encoding="utf-8"))
    assert manifest["schema"] == REPLAY_SCHEMA
    assert manifest["source"] == "unit"
    row = json.loads(
        (tmp_path / RECORDS_FILE).read_text(encoding="utf-8").splitlines()[0]
    )
    assert row["schema"] == REPLAY_SCHEMA
    assert row["frame"] == frame_name
    assert row["phase"] == phase_name
    assert row["value"] == pytest.approx(1.5)


def test_writer_rejects_names_that_escape_the_session_directory(tmp_path: Path) -> None:
    writer = ReplayArchiveWriter(tmp_path, "unit")
    with pytest.raises(ValueError):
        writer.save_frame("../frame.npy", np.zeros((2, 2), dtype=np.uint16))
