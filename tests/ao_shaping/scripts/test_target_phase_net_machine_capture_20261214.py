from __future__ import annotations

import pytest

from scripts.slm.target_phase_inversion_bench_capture_20261211 import CaptureHardStop
from scripts.slm.target_phase_net_20261214.analyze_machine import summarize
from scripts.slm.target_phase_net_20261214.machine_capture import select_exposure


def test_exposure_requires_every_plate_and_prefers_margin() -> None:
    labels = {f"plate_{i}" for i in range(6)}
    rows = [
        {"label": label, "exposure_ms": exposure, "window_peak": peak, "pass": True}
        for exposure, peak in [(1.1, 2010), (1.2, 2800), (1.3, 3590)]
        for label in labels
    ]
    assert select_exposure(rows, labels) == 1.2


def test_failed_or_missing_plate_cannot_define_common_exposure() -> None:
    rows = [
        {"label": "net", "exposure_ms": 1.1, "window_peak": 2800, "pass": True},
        {"label": "transfer", "exposure_ms": 1.1, "window_peak": 3601, "pass": False},
        {"label": "net", "exposure_ms": 1.2, "window_peak": 2900, "pass": True},
    ]
    with pytest.raises(CaptureHardStop, match="共同通过"):
        select_exposure(rows, {"net", "transfer"})


def test_duplicate_plate_does_not_replace_missing_measurement() -> None:
    rows = [
        {"label": "net", "exposure_ms": 1.1, "window_peak": 2800, "pass": True},
        {"label": "net", "exposure_ms": 1.1, "window_peak": 2800, "pass": True},
    ]
    with pytest.raises(CaptureHardStop):
        select_exposure(rows, {"net", "transfer"})


def test_group_median_win_does_not_imply_any_instance_win() -> None:
    candidates = [(0.9, 0.5, 0.8), (2.0, 1.1, 0.8), (2.0, 0.5, 0.4)]
    rows = []
    for shape in ("cross", "star"):
        for repeat, candidate in enumerate(candidates):
            for method in ("net", "net_tto", "transfer"):
                ee, cv, pearson = (1.0, 1.0, 0.5) if method == "transfer" else candidate
                rows.append(
                    {
                        "shape": shape,
                        "method": method,
                        "repeat": repeat,
                        "ee_roi": ee,
                        "cv": cv,
                        "target_pearson": pearson,
                    }
                )
    result = summarize(rows)
    for shape, count in [("cross", 3), ("star", 3), ("pooled", 6)]:
        comparison = result[shape]["comparisons"]["net"]
        assert comparison["group_median_joint_win"] is True
        assert comparison["instance_joint_wins"] == 0
        assert comparison["instance_count"] == count
