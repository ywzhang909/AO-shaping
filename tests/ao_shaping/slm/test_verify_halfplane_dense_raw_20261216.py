"""离线核验脚本的单元测试（不接设备、不获取 bench.lock）。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/slm/verify_halfplane_dense_raw_20261216.py"
EVIDENCE_JSON = ROOT / "data/debug/target_phase_next_capture_20261216/raw_verify/raw_verify_evidence.json"


def _load():
    spec = importlib.util.spec_from_file_location("verify_halfplane_dense_raw", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def verify():
    return _load()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frame_identity_hash_and_saturation(verify, tmp_path):
    cap = tmp_path / "cap"
    (cap / "frames").mkdir(parents=True)
    (cap / "references").mkdir(parents=True)
    arr_a = np.array([[0, 10], [20, 30]], dtype=np.uint16)
    arr_b = np.array([[4095, 4094], [0, 0]], dtype=np.uint16)
    arr_c = np.array([[1, 2], [3, 4095]], dtype=np.uint16)
    p_a = cap / "frames/y_pass1_0000.npy"
    p_b = cap / "frames/y_pass2_0000.npy"
    p_c = cap / "references/flat_start.npy"
    np.save(p_a, arr_a)
    np.save(p_b, arr_b)
    np.save(p_c, arr_c)

    result = verify.analyze_frame_set(cap)
    assert result["npy_count"] == 3
    assert result["scan_frame_count"] == 2
    assert result["scan_frames_per_pass"] == {"1": 1, "2": 1}
    assert result["reference_npy_count"] == 1
    assert result["all_same_shape_dtype"] is True
    assert result["shape_dtype_distribution"] == [{"shape": [2, 2], "dtype": "uint16", "count": 3}]
    assert result["saturation"]["saturated_px_total"] == 2
    assert result["saturation"]["saturated_frames"] == 2
    assert result["saturation"]["peak_pixel_value"] == 4095

    expected = hashlib.sha256()
    for rel, path in [
        ("frames/y_pass1_0000.npy", p_a),
        ("frames/y_pass2_0000.npy", p_b),
        ("references/flat_start.npy", p_c),
    ]:
        expected.update(f"{rel}\t{_sha(path)}\n".encode("utf-8"))
    assert result["frame_set_sha256"] == expected.hexdigest()
    assert result["first_frame"]["path"] == "frames/y_pass1_0000.npy"
    assert result["middle_frame"]["index"] == 1
    assert result["last_frame"]["path"] == "references/flat_start.npy"
    assert [f["path"] for f in result["frames"]] == [
        "frames/y_pass1_0000.npy",
        "frames/y_pass2_0000.npy",
        "references/flat_start.npy",
    ]


def test_parse_log_exposure_and_scan_sampling(verify):
    text = "\n".join(
        [
            "2026-12-16 09:37:11 | INFO | Exposure time range: 20.0~1000000.0 us",
            "2026-12-16 09:37:14 | INFO | 平场峰值 cam=(1263.0,1151.0) peak=2833 exp=0.0470 ms",
            "2026-12-16 09:37:17 | INFO | 预检 0/pi 半盘: 中心比=0.7700",
            "2026-12-16 09:37:19 | INFO | y pass1 边 420 E=831839 sat=0",
            "2026-12-16 09:37:29 | INFO | y pass1 边 450 E=858641 sat=0",
            "2026-12-16 09:37:39 | INFO | y pass1 拟合 R=230.93 cx=744.53 all_pass=True （C1-C5b 判据）",
            "2026-12-16 09:41:30 | INFO | y pass2 边 420 E=944998 sat=0",
            "2026-12-16 09:45:39 | INFO | y pass2 拟合 R=175.71 cx=777.61 all_pass=False （C1-C5b 判据）",
            "2026-12-16 09:45:40 | INFO | 成功关闭SLM #1",
        ]
    )
    parsed = verify.parse_log(text)
    assert parsed["line_count"] == 9
    assert parsed["exposure_range_line"]["line"] == 1
    assert parsed["flat_tune_line"]["line"] == 2
    assert parsed["flat_tune_line"]["peak"] == 2833
    assert parsed["flat_tune_line"]["exposure_ms"] == 0.047
    assert parsed["precheck_line"]["line"] == 3
    assert parsed["scan_log"]["total_lines"] == 3
    assert parsed["scan_log"]["contains_exposure_field"] is False
    assert parsed["scan_log"]["by_pass"]["1"]["line_count"] == 2
    assert parsed["scan_log"]["by_pass"]["1"]["observed_edge_steps_px"] == [30.0]
    assert parsed["scan_log"]["by_pass"]["2"]["line_count"] == 1
    assert len(parsed["fit_lines"]) == 2
    assert parsed["fit_lines"][0]["all_pass"] is True
    assert parsed["close_lines"][0]["line"] == 9
    assert [row["line"] for row in parsed["exposure_related_lines"]] == [1, 2]


def _write_capture(base: Path, *, final_exp: float, step: float, r2: float, passes: dict[str, bool]) -> None:
    (base / "frames").mkdir(parents=True)
    (base / "references").mkdir(parents=True)
    for pass_id in ("1", "2"):
        np.save(
            base / f"frames/y_pass{pass_id}_0000.npy",
            np.full((2, 2), 100, dtype=np.uint16),
        )
    np.save(base / "references/flat_start.npy", np.full((2, 2), 200, dtype=np.uint16))

    config = {
        "sweep_grids_px": {
            "x": {"lo": 780.0, "hi": 1860.0, "step": 15.0, "n_points": 73, "executed": False},
            "y": {"lo": 420.0, "hi": 1190.0, "step": step, "n_points": int(round(770 / step)) + 1, "executed": True},
        },
        "laser_nm": 1064,
    }
    config_path = base / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    summary = {
        "verdict": "PUPIL_RADIUS_HARD_FAIL",
        "axis_status": {
            "y": {
                "passes": passes,
                "pass_fails": {"pass2.C5b_fit_stability": False},
                "R_pass1": 230.0,
                "R_pass2": r2,
                "two_pass_diff_px": abs(230.0 - r2),
                "d_star_pass1_px": 990.0,
                "d_star_pass2_px": 988.0,
                "two_pass_dstar_diff_px": 2.0,
                "status": "hard_fail",
                "reason": "two_pass_diff test",
            }
        },
        "r_star_px": {},
        "d_star_px": {},
        "centre_prior_agree": True,
        "centre_deviation_px": {"y": 10.0},
        "criterion_fails": [],
        "saturated_px_total": 0,
        "saturated_frames": 0,
    }
    summary_path = base / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    lock_path = base.parent / "bench.lock"
    manifest = {
        "config": "config.json",
        "config_sha256": _sha(config_path),
        "bench_lock": {"path": str(lock_path), "acquired_utc": "2026-12-16T01:33:40+00:00", "released": None},
        "devices": {
            "camera": {"serial_number": "cam", "full_scale": 4095},
            "slm": {"serial_number": "slm"},
        },
        "exposure": {
            "start_ms": 0.02,
            "final_ms": final_exp,
            "tune": {
                "history": [
                    {"exposure_ms": 0.02, "peak": 100},
                    {"exposure_ms": final_exp, "peak": 200},
                ],
                "final_exposure_ms": final_exp,
            },
        },
        "precheck": {"exposure_ms": final_exp},
        "cleanup": {"slm_closed": True, "camera_closed": True, "lock_released": True},
        "summary": summary,
    }
    (base / "halfplane_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    optical = {
        "devices": {
            "slm": {"drive_board_id": "slm", "wavelength_nm": 1064, "two_pi_grayscale": 993},
            "camera": {"serial": "cam", "full_scale": 4095, "exposure_used_ms": final_exp},
            "wfs": "not used",
            "dm": "not used",
        },
        "occupancy": {
            "acquired_at": "2026-12-16T01:33:40+00:00",
            "released_at": None,
            "closed_normally": True,
        },
    }
    (base / "optical_path_record.json").write_text(json.dumps(optical), encoding="utf-8")

    release = {
        "schema": "device-release/1",
        "released_utc": "2026-12-16T01:45:40+00:00",
        "slm_closed": True,
        "camera_closed": True,
        "lock_released": True,
        "lock_path": str(lock_path),
    }
    (base / "device_release.json").write_text(json.dumps(release), encoding="utf-8")

    log_lines = [
        "2026-12-16 09:37:11 | INFO | Exposure time range: 20.0~1000000.0 us",
        f"2026-12-16 09:37:14 | INFO | 平场峰值 cam=(1.0,2.0) peak=200 exp={final_exp:.4f} ms",
        "2026-12-16 09:37:17 | INFO | 预检 0/pi 半盘: 中心比=0.77",
        "2026-12-16 09:37:19 | INFO | y pass1 边 420 E=100 sat=0",
        "2026-12-16 09:37:29 | INFO | y pass1 边 450 E=90 sat=0",
        "2026-12-16 09:37:39 | INFO | y pass1 拟合 R=230.00 cx=20.00 all_pass=True",
        "2026-12-16 09:41:30 | INFO | y pass2 边 420 E=95 sat=0",
        f"2026-12-16 09:45:39 | INFO | y pass2 拟合 R={r2:.2f} cx=21.00 all_pass=False",
        "2026-12-16 09:45:40 | INFO | 成功关闭SLM #1",
    ]
    (base / "halfplane_run.log").write_text("\n".join(log_lines), encoding="utf-8")


def test_build_evidence_end_to_end(verify, tmp_path):
    dense = tmp_path / "dense"
    baseline = tmp_path / "baseline"
    _write_capture(dense, final_exp=0.047, step=3.0, r2=175.0, passes={"1": True, "2": False})
    _write_capture(baseline, final_exp=0.034, step=15.0, r2=222.0, passes={"1": False, "2": True})
    lock_path = tmp_path / "bench.lock"

    evidence = verify.build_evidence(dense, baseline, lock_path)
    assert evidence["schema"] == "halfplane-dense-raw-verify/1"
    assert evidence["offline_only"] is True
    assert evidence["dense"]["frame_identity"]["npy_count"] == 3
    assert evidence["dense"]["saturation_recomputed"]["matches_summary"] is True
    assert evidence["dense"]["config_manifest_consistency"]["matches"] is True
    assert evidence["dense"]["manifest_summary_consistent"] is True
    assert evidence["dense"]["exposure"]["scan_exposure_per_frame_provable"] is False
    assert evidence["dense"]["devices_occupancy_release"]["lock_check"]["exists"] is False
    assert evidence["comparison"]["exposure_ms"]["dense_20261216"] == {"start": 0.02, "final": 0.047}
    assert evidence["comparison"]["exposure_ms"]["baseline_20261215"] == {"start": 0.02, "final": 0.034}
    assert evidence["comparison"]["config_sha256"]["equal"] is False
    assert evidence["comparison"]["R_dstar_C5b"]["dense_20261216"]["R_pass2"] == 175.0

    json_path, md_path = verify.write_outputs(evidence, tmp_path / "out")
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["schema"] == evidence["schema"]
    md = md_path.read_text(encoding="utf-8")
    assert "帧集合SHA256" in md
    assert "扫描期间曝光变化判定" in md
    assert "bench.lock" in md


def test_generated_real_evidence_if_present(verify):
    if not EVIDENCE_JSON.is_file():
        pytest.skip("raw_verify_evidence.json 尚未生成")
    evidence = json.loads(EVIDENCE_JSON.read_text(encoding="utf-8"))
    dense = evidence["dense"]
    assert dense["frame_identity"]["npy_count"] == 519
    assert dense["frame_identity"]["scan_frame_count"] == 514
    assert dense["frame_identity"]["all_same_shape_dtype"] is True
    assert dense["saturation_recomputed"]["saturated_px_total"] == 0
    assert dense["saturation_recomputed"]["saturated_frames"] == 0
    assert dense["config_manifest_consistency"]["matches"] is True
    assert dense["exposure"]["manifest_exposure"]["final_ms"] == 0.047
    assert evidence["comparison"]["exposure_ms"]["baseline_20261215"]["final"] == 0.034
    assert evidence["comparison"]["frame_counts"]["baseline_20261215"]["npy_total"] == 109
    assert evidence["dense"]["devices_occupancy_release"][
        "three_flags_all_true_in_manifest_cleanup_and_release"
    ] is True
    assert evidence["schema"] == "halfplane-dense-raw-verify/1"
