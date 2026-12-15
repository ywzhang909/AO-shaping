"""既有采集离线复算脚本的定向测试（只读数据，不占用设备）。"""
from __future__ import annotations

import hashlib
import numpy as np
import pytest
from pathlib import Path

from scripts.slm import target_phase_existing_analysis_20261215 as ana


def test_frame_stats_and_zero_disc_stats(tmp_path: Path) -> None:
    frame = np.zeros((20, 20), dtype=np.uint16)
    frame[5, 7] = 100
    frame[0, 0] = 60
    st = ana.frame_stats(frame, sat_level=90.0)
    assert st["peak"] == 100.0
    assert st["peak_xy"] == [7, 5]
    assert st["saturated_px"] == 1

    disc = ana.zero_disc_stats(frame, cx=7.0, cy=5.0, radius=2.0)
    assert disc["peak"] == 100.0
    assert disc["peak_xy"] == [7, 5]
    assert disc["n_px"] == 13
    assert disc["energy"] == 100.0
    assert disc["energy_fraction"] == pytest.approx(100.0 / frame.sum())


def test_compare_numbers_nested() -> None:
    recorded = {"a": {"b": [1.0, True]}, "c": "x"}
    same = {"a": {"b": [1.0 + 1e-12, True]}, "c": "x"}
    max_diff, bad = ana.compare_numbers(recorded, same)
    assert max_diff < 1e-9 and bad == []

    other = {"a": {"b": [1.1, True]}, "c": "y"}
    max_diff, bad = ana.compare_numbers(recorded, other)
    assert max_diff == pytest.approx(0.1)
    assert any("a.b[0]" in m for m in bad)
    assert any("c" in m for m in bad)


def test_sha256_file_and_array(tmp_path: Path) -> None:
    path = tmp_path / "frame.npy"
    arr = np.arange(12, dtype=np.uint16)
    np.save(path, arr)
    assert ana.sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert ana.sha256_array(arr) == hashlib.sha256(arr.tobytes()).hexdigest()


def test_precheck_recompute_matches_manifest() -> None:
    result = ana.precheck_verification()
    assert result["frame_count"] == 6
    assert result["frames_all_ok"] is True
    assert result["exposure_ms"] == [0.02]
    assert result["verdict_frozen"] == "PASS"
    assert result["recomputed_verdict"] == "PASS"
    assert result["mismatches"] == []


def test_halfplane_recompute_keeps_hard_fail() -> None:
    result = ana.halfplane_verification()
    assert result["config_sha_matches_manifest"] is True
    assert result["precheck_manifest_sha_matches_config"] is True
    assert result["frame_count"] == 104 and result["extra_frames"] == []
    assert result["saturated_px_total"] == 0
    axis = result["recomputed_axis"]
    assert result["status_frozen"] == "hard_fail"
    assert axis["two_pass_diff_px"] > 4.0
    assert result["diagnostics"]["1"]["r_rel_diff"] > 0.10
    assert result["diagnostics"]["2"]["r_rel_diff"] < 0.10
    assert result["mismatches"] == []


def test_v4_recompute_matches_analysis() -> None:
    result = ana.v4_verification()
    assert result["frame_count"] == 33
    assert result["sha_verify_ok"] is True
    assert result["config_sha_matches_analysis"] is True
    assert result["manifest_sha_matches_analysis"] is True
    assert all(p["ok"] for p in result["plate_checks"])
    assert result["group_joint_win_frozen"] == {"net": False, "net_tto": False}
    assert result["joint_win_recomputed"] == {"net": False, "net_tto": False}
    assert result["zero_order_geometry"]["target_box_clearance_px"] > 0
    assert result["mismatches"] == []
