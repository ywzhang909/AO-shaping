"""``scripts/slm/offline_capture_timing_validation_20261128.py`` 的离线测试。

只测纯逻辑，不读真实采集数据、不碰硬件：
- manifest 行解析：帧数、耗时、显式 discard 字段；
- 缺 discard 字段时保持 ``None``，不把 probe 帧数差当成实测丢帧；
- discard 3→2 的理论节省等于(差值 × 单帧均值)；
- 缺 manifest / 非列表时明确报错。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts/slm/offline_capture_timing_validation_20261128.py"
)


def _load():
    """按路径加载脚本模块。"""
    spec = importlib.util.spec_from_file_location(
        "offline_capture_timing_validation_20261128_under_test", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ov = _load()


def _frame(start_ns: int, end_ns: int) -> dict[str, object]:
    return {
        "monotonic_ns": start_ns,
        "end_monotonic_ns": end_ns,
        "exposure_ms": 0.05,
    }


def _row(
    *, frames: list[dict[str, object]], discard: int | None = None
) -> dict[str, object]:
    row: dict[str, object] = {
        "file": "sample_0000.npz",
        "label": "probe",
        "exposure_ms": 0.05,
        "frames": frames,
        "exposure_probe_clocks": [{}, {}, {}],
        "exposure_setting": {"status": "ok", "reads": 3},
    }
    if discard is not None:
        row["discard_frames"] = discard
    return row


def test_extract_round_stats_reads_frames_and_duration() -> None:
    row = _row(
        frames=[_frame(1_000_000, 11_000_000), _frame(20_000_000, 30_000_000)],
        discard=3,
    )
    stats = ov._extract_round_stats(row, 0)
    assert stats["measure_frames"] == 2
    assert stats["probe_clocks"] == 3
    assert stats["discard_frames"] == 3
    assert stats["round_duration_ms"] == pytest.approx(29.0)
    assert stats["per_frame_ms"] == pytest.approx([10.0, 10.0])
    assert stats["exposure_status"] == "ok"


def test_extract_round_stats_keeps_missing_discard_unknown() -> None:
    row = _row(frames=[_frame(0, 5_000_000)])
    stats = ov._extract_round_stats(row, 0)
    assert stats["discard_frames"] is None


def test_simulate_discard_change_uses_delta_times_mean_frame() -> None:
    stats = [
        ov._extract_round_stats(_row(frames=[_frame(0, 10_000_000)]), 0),
        ov._extract_round_stats(_row(frames=[_frame(0, 20_000_000)]), 1),
    ]
    sim = ov._simulate_discard_change(stats, 3, 2)
    assert sim["changed"] is True
    assert sim["applicable_rounds"] == 2
    assert sim["mean_per_frame_ms"] == pytest.approx(15.0)
    assert sim["delta_ms"] == pytest.approx(2 * 1 * 15.0)


def test_simulate_discard_change_noop_when_equal() -> None:
    stats = [ov._extract_round_stats(_row(frames=[_frame(0, 5_000_000)]), 0)]
    assert ov._simulate_discard_change(stats, 2, 2)["changed"] is False


def test_load_manifest_missing_and_non_list(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ov._load_manifest(tmp_path / "missing")

    session = tmp_path / "bad"
    session.mkdir()
    (session / "manifest.json").write_text('{"not": "a list"}', encoding="utf-8")
    with pytest.raises(ValueError):
        ov._load_manifest(session)


def test_format_table_marks_missing_discard() -> None:
    row = _row(frames=[_frame(0, 5_000_000)])
    stats = ov._extract_round_stats(row, 0)
    table = ov._format_table([stats])
    assert "未记录" in table
