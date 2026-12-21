"""``scripts/slm/target_phase_single_preflight_20261222.py`` 的离线测试。

全部测试只读内存构造的字典或已落盘 JSON，不导入设备 SDK、不申请采集锁、
不运行任何采集入口。覆盖：冻结三指标方向、联合胜重算、漂移检测、单模型
相位盘互异、光瞳硬失败不得放宽、缺证据不得静默通过，以及两处真实归档对账。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/slm/target_phase_single_preflight_20261222.py"
RESULTS = ROOT / "data/debug/offline_sota_bench_20261210/results.json"
CAPTURE = ROOT / "data/debug/target_phase_offzero_20261211/live/capture_manifest.json"
PUPIL = ROOT / "data/capture/halfplane_boundary_20261215_y/summary.json"
HAS_ARCHIVE = all(p.exists() for p in (RESULTS, CAPTURE, PUPIL))


def _load():
    spec = importlib.util.spec_from_file_location("target_phase_single_preflight", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pf = _load()


def _sha(seed: str) -> str:
    return seed * 64


def _manifest() -> dict:
    return {
        "mode": "live",
        "plates_sha256": {
            "cross_transfer": _sha("a"),
            "cross_inversion": _sha("b"),
            "star_transfer": _sha("c"),
            "star_inversion": _sha("d"),
        },
        "geometry_preflight": {
            "coordinate_system": "CCD_xy_not_SLM_xy",
            "zero_disc_target_box_overlap": False,
            "target_box_to_zero_disc_clearance_px": 80.68,
        },
        "exposure_ms": 0.097,
        "exposure_window": {
            "target_peak": [2000.0, 3600.0],
            "converged_attempt": 2,
            "attempts": [{"exposure_ms": 0.097, "peak": 3001.0, "saturation_px": 0}],
        },
        "probe": {"pass": True},
        "frozen_denominators": {
            "total_energy": 76532272.0,
            "ee_roi_denominator": 76532272.0,
            "flat_core_mean": 15.15,
        },
    }


def _pupil(verdict: str, axis_r_ok: bool = True) -> dict:
    return {
        "verdict": verdict,
        "axis_status": {"y": {"two_pass_r_ok": axis_r_ok, "two_pass_dstar_ok": True}},
        "two_pass": {"y": 1.2},
        "two_pass_dstar": {"y": 0.9},
        "criterion_fails": [] if verdict == "PASS" else ["y.C5b_fit_stability"],
    }


def _results(winner: str) -> dict:
    transfer = {"ee_roi": 0.25, "cv": 0.60, "target_pearson": 0.70}
    candidate = dict(transfer)
    if winner == "all":
        candidate.update(ee_roi=0.28, cv=0.40, target_pearson=0.78)
    elif winner == "ee_only":
        candidate.update(ee_roi=0.28, cv=0.80, target_pearson=0.65)
    row = {
        "row": "R262", "shape": "cross", "method": "baseline_adam",
        **candidate,
        "d_ee_roi": candidate["ee_roi"] - transfer["ee_roi"],
        "d_cv": candidate["cv"] - transfer["cv"],
        "d_target_pearson": candidate["target_pearson"] - transfer["target_pearson"],
        "joint_win": winner == "all",
    }
    return {
        "meta": {
            "metric_sign": pf.METRIC_SIGN,
            "delta_definition": "candidate - transfer (delta_cv negative is better)",
        },
        "table": [
            {"row": "R262", "shape": "cross", "method": pf.TRANSFER_ROLE,
             **transfer, "d_ee_roi": 0.0, "d_cv": 0.0,
             "d_target_pearson": 0.0, "joint_win": False},
            row,
        ],
    }


def test_frozen_metric_direction_is_not_relaxed() -> None:
    assert pf.METRIC_SIGN == {
        "ee_roi": "higher_better", "cv": "lower_better",
        "target_pearson": "higher_better",
    }


def test_recompute_requires_all_three_metrics_to_win() -> None:
    assert pf.recompute_offline_summary(_results("all"))["summary"]["joint_wins"]["baseline_adam"] == 1
    assert pf.recompute_offline_summary(_results("ee_only"))["summary"]["joint_wins"]["baseline_adam"] == 0


def test_recompute_flags_delta_drift() -> None:
    data = _results("all")
    data["table"][1]["d_ee_roi"] = 0.99
    assert any("d_ee_roi" in item["issue"] for item in pf.recompute_offline_summary(data)["drift"])


def test_recompute_flags_joint_win_drift() -> None:
    data = _results("ee_only")
    data["table"][1]["joint_win"] = True
    assert any("joint_win" in item["issue"] for item in pf.recompute_offline_summary(data)["drift"])


def test_preflight_go_when_every_gate_passes() -> None:
    verdict = pf.check_preflight(_manifest(), _pupil("PASS"))
    assert verdict["verdict"] == "GO", verdict
    assert verdict["hard_fail"] == []


def test_pupil_hard_fail_cannot_be_relaxed() -> None:
    verdict = pf.check_preflight(_manifest(), _pupil("PUPIL_RADIUS_HARD_FAIL", axis_r_ok=False))
    assert verdict["verdict"] == "NO_GO"
    assert "pupil_radius_gate" in verdict["hard_fail"]


def test_missing_pupil_evidence_is_not_evaluation() -> None:
    verdict = pf.check_preflight(_manifest(), None)
    assert verdict["verdict"] == "NO_GO"
    assert "pupil_radius_gate" in verdict["not_evaluable"]


def test_inversion_plate_must_differ_from_transfer() -> None:
    data = _manifest()
    data["plates_sha256"]["star_inversion"] = data["plates_sha256"]["star_transfer"]
    verdict = pf.check_preflight(data, _pupil("PASS"))
    assert "inversion_distinct_from_transfer" in verdict["hard_fail"]


def test_malformed_plate_hash_is_rejected() -> None:
    data = _manifest()
    data["plates_sha256"]["cross_inversion"] = "not-a-sha256"  # 拒绝计入
    verdict = pf.check_preflight(data, _pupil("PASS"))
    assert "plate_hash_integrity" in verdict["hard_fail"]


def test_script_has_no_device_or_capture_path() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("import daheng", "from ao_shaping.drivers", "add_parser(\"capture\"",
                      "bench.lock", "--confirm-live"):
        assert forbidden not in source, forbidden


@pytest.mark.skipif(not RESULTS.exists(), reason="离线结果未落盘")
def test_archived_offline_verdict_reproduces() -> None:
    payload = pf.verify_offline(RESULTS, ROOT / "data/debug/target_phase_offline_audit_20261222")
    assert payload["verdict"] == "PASS"
    assert payload["recomputed"]["summary"]["joint_wins"] == {
        "baseline_adam": 1, "unrolled_tv": 1, "prior_sweep": 1,
    }
    assert all(
        not any(c["candidate_joint_win"].values())
        for key, c in payload["recomputed"]["cells"].items() if key.endswith("/star")
    )


@pytest.mark.skipif(not (CAPTURE.exists() and PUPIL.exists()), reason="归档证据未落盘")
def test_archived_preflight_is_hard_fail_on_pupil() -> None:
    manifest = json.loads(CAPTURE.read_text(encoding="utf-8"))
    pupil = json.loads(PUPIL.read_text(encoding="utf-8"))
    verdict = pf.check_preflight(manifest, pupil)
    assert verdict["verdict"] == "NO_GO"
    assert verdict["hard_fail"] == ["pupil_radius_gate"]
