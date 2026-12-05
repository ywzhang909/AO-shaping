"""Offline tests for the GigE PTP (IEEE 1588) timestamp-alignment probe.

No hardware, no SDK import: the analysis functions are pure numpy, and
``run_probe`` is driven by duck-typed fake cameras with a ``capture_one``
callback; the CLI ``--no-hw`` path is exercised with CliRunner.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from ao_shaping.tools.ccd.gige_ptp_probe import (
    ALIGNED_STD_MAX_S,
    DRIFT_SLOPE_MAX,
    analyze_alignment,
    main as probe_main,
    pair_series_seconds,
    run_probe,
    timestamps_valid,
)

FREQ = 1e9


# --------------------------------------------------------------------------- #
# Pure analysis helpers
# --------------------------------------------------------------------------- #
def test_timestamps_valid_requires_finite_and_nontrivial():
    assert not timestamps_valid([0.0, 0.0, 0.0])
    assert not timestamps_valid([float("nan"), 1.0, 2.0])
    assert not timestamps_valid([1.0])
    assert timestamps_valid([1.0, 2.0, 3.0])
    assert timestamps_valid(np.array([0.0, 0.0, 1.0]))


def test_pair_series_same_freq_index_aligned():
    n = 5
    ts_a = np.arange(n, dtype=float) * FREQ
    ts_b = ts_a + int(0.5e6)  # 0.5 ms offset
    dt = pair_series_seconds(ts_a, ts_b, FREQ, FREQ)
    np.testing.assert_allclose(dt, 5e-4)


def test_pair_series_mismatched_freq_converts_to_seconds():
    n = 4
    ts_a = np.arange(n, dtype=float) * FREQ
    ts_b = np.arange(n, dtype=float) * (2e9)  # same wall seconds as A
    dt = pair_series_seconds(ts_a, ts_b, FREQ, 2e9)
    np.testing.assert_allclose(dt, 0.0, atol=1e-12)


def test_pair_series_nan_absent_ticks():
    ts_a = np.array([1.0, float("nan"), 3.0]) * FREQ
    ts_b = np.array([1.0, 2.0, 3.0]) * FREQ
    dt = pair_series_seconds(ts_a, ts_b, FREQ, FREQ)
    assert dt.shape == (3,)
    assert dt[1] != dt[1]  # nan
    assert dt[0] == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# analyze_alignment
# --------------------------------------------------------------------------- #
def _monotonic_ticks(n: int, freq: float = FREQ, start: int = 0) -> np.ndarray:
    return np.arange(n, dtype=float) * float(freq) + float(start)


def test_aligned_pair_judged_aligned():
    n = 8
    ts_a = _monotonic_ticks(n)
    ts_b = ts_a + 1_000  # 1 µs
    stats = analyze_alignment(ts_a, ts_b, FREQ, FREQ)
    assert stats["aligned"] is True
    assert stats["freq_match"] is True
    assert stats["valid_pairs"] == n
    assert stats["dt_mean_s"] == pytest.approx(1e-6)
    assert stats["dt_std_s"] <= ALIGNED_STD_MAX_S
    assert abs(stats["drift_slope_s_per_s"]) <= DRIFT_SLOPE_MAX


def test_drifting_pair_not_aligned():
    n = 8
    ts_a = _monotonic_ticks(n)
    # B drifts +10 µs per second of A time: 10 ppm, above the 10 ppm gate.
    drift = 1e-5
    ts_b = ts_a + 1_000 + (ts_a / FREQ) * drift * FREQ
    stats = analyze_alignment(ts_a, ts_b, FREQ, FREQ)
    assert stats["aligned"] is False
    assert stats["drift_slope_s_per_s"] > DRIFT_SLOPE_MAX


def test_freq_mismatch_blocks_aligned():
    n = 8
    ts_a = _monotonic_ticks(n)
    ts_b = ts_a + 1_000
    stats = analyze_alignment(ts_a, ts_b, FREQ, FREQ * 1.001)
    assert stats["freq_match"] is False
    assert stats["aligned"] is False


def test_zero_timestamps_block_aligned():
    n = 8
    ts_a = np.zeros(n)
    ts_b = np.zeros(n)
    stats = analyze_alignment(ts_a, ts_b, FREQ, FREQ)
    assert stats["ts_a_valid"] is False
    assert stats["ts_b_valid"] is False
    assert stats["aligned"] is False


def test_analysis_counts_valid_pairs_only():
    n = 4
    ts_a = np.array([0.0, 1.0, float("nan"), 3.0]) * FREQ
    ts_b = np.array([0.0, 1.0, 2.0, 3.0]) * FREQ
    stats = analyze_alignment(ts_a, ts_b, FREQ, FREQ)
    assert stats["valid_pairs"] == 3
    assert stats["total_pairs"] == 4


# --------------------------------------------------------------------------- #
# run_probe with fake cameras
# --------------------------------------------------------------------------- #
class FakeFrame:
    def __init__(self, ts_tick: float):
        self._ts = ts_tick

    def get_timestamp(self) -> float:
        return self._ts


class FakeCam:
    def __init__(self, ts_tick: float, cam_id: int = 0):
        self._ts = ts_tick
        self.cam_id = cam_id

    def capture_one(self) -> FakeFrame:
        return FakeFrame(self._ts)


def _aligned_pair_fakes(n: int, offset_tick: int = 1_000) -> tuple[FakeCam, FakeCam]:
    a = FakeCam(0.0, 0)
    b = FakeCam(0.0, 1)
    a._seq = 0
    b._seq = 0

    # Mutate timestamps per call so both cameras advance together.
    def _make(cam: FakeCam, i0: int):
        def capture() -> FakeFrame:
            cam._seq += 1
            return FakeFrame(float(i0 + cam._seq - 1) * FREQ + int(offset_tick if cam is b else 0))

        return capture

    a.capture = _make(a, 0)
    b.capture = _make(b, 0)
    a.ts_a = _monotonic_ticks(n)
    b.ts_b = a.ts_a + offset_tick
    return a, b


def test_run_probe_dual_writes_npz_and_json(tmp_path):
    n = 6
    a, b = _aligned_pair_fakes(n)

    def capture_one(cam):
        return cam.capture()

    summary = run_probe(
        a, b, n_frames=n, period_s=0.0, out_dir=tmp_path,
        cam_ids=[0, 1], capture_one=capture_one,
    )
    assert summary["mode"] == "dual"
    assert summary["aligned"] is True
    assert summary["n_frames"] == n
    assert summary["valid_pairs"] == n
    assert summary["dt_mean_s"] == pytest.approx(1e-6)

    npz = np.load(tmp_path / "summary.npz")
    assert int(npz["n_frames"]) == n
    assert npz["dt_mean_s"].item() == pytest.approx(1e-6)

    side = json.loads((tmp_path / "sync_series.json").read_text(encoding="utf-8"))
    assert side["aligned"] is True
    assert len(side["ts_a_s"]) == n


def test_run_probe_single_mode_degrades(tmp_path):
    a = FakeCam(1.0, 7)
    summary = run_probe(
        a, None, n_frames=4, period_s=0.0, out_dir=tmp_path,
        cam_ids=[7], capture_one=lambda cam: cam.capture_one(),
    )
    assert summary["mode"] == "single"
    assert summary["aligned"] is None
    assert summary["cam_ids"] == [7]
    assert summary["ts_a_valid"] is True
    assert "dt_mean_s" not in summary

    side = json.loads((tmp_path / "sync_series.json").read_text(encoding="utf-8"))
    assert side["aligned"] is None


def test_run_probe_zero_timestamps_flagged_not_aligned(tmp_path):
    n = 5
    a = FakeCam(0.0, 0)
    b = FakeCam(0.0, 1)

    def capture_one(_cam):
        return FakeFrame(0.0)

    summary = run_probe(
        a, b, n_frames=n, period_s=0.0, out_dir=tmp_path,
        cam_ids=[0, 1], capture_one=capture_one,
    )
    assert summary["mode"] == "dual"
    assert summary["aligned"] is False
    assert summary["ts_a_valid"] is False
    assert summary["ts_b_valid"] is False
    assert summary["valid_pairs"] == n  # dt all 0 -> finite, but timestamps invalid


def test_run_probe_take_frames_mismatched_lists_rejected(tmp_path):
    from ao_shaping.tools.ccd.gige_ptp_probe import _take_frames_paced

    with pytest.raises(ValueError, match="captures 与 outs"):
        _take_frames_paced(
            [lambda: FakeFrame(1.0)], n=1, period_s=0.0,
            outs=[np.empty(1), np.empty(1)],
        )
    with pytest.raises(ValueError, match="captures 与 outs"):
        _take_frames_paced(
            [], n=1, period_s=0.0, outs=[np.empty(1)]
        )


# --------------------------------------------------------------------------- #
# Real-capture gate
# --------------------------------------------------------------------------- #
def test_real_capture_requires_acquisition_on():
    from ao_shaping.tools.ccd.gige_ptp_probe import _real_capture_one

    class StoppedCam:
        cam_id = 0
        _acquisition_on = False

    take = _real_capture_one(StoppedCam())
    with pytest.raises(RuntimeError, match="取流未开启"):
        take()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_no_hw_prints_plan_without_devices(monkeypatch, capsys):
    def explode(*_args, **_kwargs):
        raise AssertionError("--no-hw 不得创建相机")

    import ao_shaping.drivers.ccd.common as common

    monkeypatch.setattr(common, "create_camera", explode)
    result = CliRunner().invoke(probe_main, ["--no-hw", "--cam-ids", "0,1", "--n-frames", "3"])
    assert result.exit_code == 0, result.output
    assert "双机模式" in result.output
    assert "不打开硬件" in result.output
    assert "索引配对" in result.output


def test_cli_no_hw_single_cam_degrades():
    result = CliRunner().invoke(probe_main, ["--no-hw", "--cam-ids", "3"])
    assert result.exit_code == 0, result.output
    assert "单机模式" in result.output


def test_cli_rejects_empty_or_too_many_cam_ids():
    result = CliRunner().invoke(probe_main, ["--cam-ids", ""])
    assert result.exit_code != 0
    assert "至少需要一个" in result.output
    result = CliRunner().invoke(probe_main, ["--cam-ids", "0,1,2"])
    assert result.exit_code != 0
    assert "最多两个" in result.output