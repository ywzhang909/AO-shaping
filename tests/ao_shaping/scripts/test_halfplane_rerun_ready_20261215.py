"""Offline tests for the #267 half-plane rerun readiness checker.

No device, no lock, no acquisition; all fixtures are temporary.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

MOD = importlib.import_module("scripts.slm.halfplane_rerun_ready_20261215")

SCRIPT_TEXT = "\n".join(
    [
        "PANEL_H, PANEL_W = 1200, 1920",
        "PERIOD = 32",
        "ENCODING_SCALE = 993",
        "FIRST_ORDER_HALF = 64",
        "PUPIL_CENTRE_PANEL = (1320.0, 824.5)",
        "CENTRE_PRIOR_TOL = 80.0",
        "SWEEP_X = (780.0, 1860.0, 15.0)",
        "SWEEP_Y = (420.0, 1190.0, 15.0)",
        "EXPOSURE_CAP_MS = 0.1",
        "TWO_PASS_R_TOL = 4.0",
        "TWO_PASS_DSTAR_TOL = 4.0",
        "DSTAR_LEVEL_FRAC = 0.05",
        "MOD_RATIO_GATE_HI = 0.95",
        "PRECHECK_RADIUS = 360.0",
        "MIN_SHIFT_CAM = 150.0",
        "SIGNAL_MIN_RANGE = 500.0",
        "SIGNAL_MIN_SNR = 20.0",
        "MONO_MAX_REVERSAL = 0.10",
        "FIT_MAX_RESID = 0.05",
        "FIT_STABILITY_R_TOL = 0.10",
        "FIT_STABILITY_CX_TOL = 40.0",
    ]
)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(MOD, "REPO_ROOT", tmp_path)
    (tmp_path / MOD.SCRIPT_REL).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / MOD.SCRIPT_REL).write_text(SCRIPT_TEXT, encoding="utf-8")
    (tmp_path / MOD.PLAN_REL).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / MOD.PLAN_REL).write_text("# frozen plan\n", encoding="utf-8")

    _write_json(
        tmp_path / MOD.PRECHECK_REL,
        {
            "verdict": "PASS",
            "judge": {"checks": {k: True for k in ("P1", "P2", "P3", "P4", "P5", "R0_pair")}},
            "R_post": 0.8861358661057901,
            "exposure": {"final_ms": 0.02},
        },
    )

    ydir = tmp_path / MOD.Y_RUN_REL
    _write_json(
        ydir / "summary.json",
        {
            "verdict": "PUPIL_RADIUS_HARD_FAIL",
            "criterion_fails": ["y.C5b_fit_stability"],
            "centre_deviation_px": 56.73,
            "axis_status": {
                "y": {
                    "status": "hard_fail",
                    "two_pass_r_ok": False,
                    "two_pass_diff_px": 4.467237186219052,
                    "two_pass_dstar_ok": True,
                    "two_pass_dstar_diff_px": 0.9082300384926612,
                    "R_pass1": 226.8885,
                    "R_pass2": 222.4213,
                    "d_star_pass1_px": 996.2087,
                    "d_star_pass2_px": 995.3005,
                }
            },
        },
    )
    _write_json(
        ydir / "halfplane_manifest.json",
        {
            "exposure": {"final_ms": 0.02},
            "cleanup": {"slm_closed": True, "camera_closed": True, "lock_released": True},
        },
    )
    _write_json(ydir / "config.json", {"schema": "issue267-halfplane-config/1"})
    _write_json(
        ydir / "device_release.json",
        {"slm_closed": True, "camera_closed": True, "lock_released": True},
    )
    (ydir / "frames").mkdir(parents=True, exist_ok=True)
    for idx in range(104):
        (ydir / "frames" / f"y_pass1_{idx:04d}.npy").write_bytes(b"")
    return tmp_path


def test_build_report_ok(fake_repo: Path) -> None:
    report = MOD.build_report()
    assert report["device_touched"] is False
    assert report["frozen_constants"]["all_match"] is True
    assert report["precheck"]["pass"] is True
    y = report["existing_y_hard_fail"]
    assert y["preserved_unchanged"] is True
    assert y["verdict"] == "PUPIL_RADIUS_HARD_FAIL"
    assert y["status"] == "hard_fail"
    assert y["frame_count"] == 104
    assert y["release_ok"] is True
    assert 4.0 < y["abs_dR_px"] < 4.5
    assert y["abs_ddstar_px"] <= 4.0
    assert "--axis y" in report["next_capture_command_y"]
    assert "--wait-until-idle 900" in report["next_capture_command_y"]
    assert "--post-acquire-delay-s 210" in report["next_capture_command_y"]


def test_relaxed_threshold_is_detected(fake_repo: Path) -> None:
    p = fake_repo / MOD.SCRIPT_REL
    p.write_text(p.read_text(encoding="utf-8").replace("TWO_PASS_R_TOL = 4.0", "TWO_PASS_R_TOL = 5.0"), encoding="utf-8")
    report = MOD.build_report()
    assert report["frozen_constants"]["all_match"] is False
    assert report["frozen_constants"]["checks"]["two_pass_r_tol"] is False


def test_precheck_failure_blocks(fake_repo: Path) -> None:
    p = fake_repo / MOD.PRECHECK_REL
    data = json.loads(p.read_text(encoding="utf-8"))
    data["verdict"] = "FAIL"
    _write_json(p, data)
    assert MOD.build_report()["precheck"]["pass"] is False


def test_hard_fail_not_overturned_by_dstar_only(fake_repo: Path) -> None:
    p = fake_repo / MOD.Y_RUN_REL / "summary.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["verdict"] = "PASS"
    data["axis_status"]["y"]["status"] = "pass"
    _write_json(p, data)
    report = MOD.build_report()
    # d* gate passing alone must not turn the radius hard_fail into a pass.
    assert report["existing_y_hard_fail"]["preserved_unchanged"] is False


def test_missing_evidence_is_explicit(fake_repo: Path) -> None:
    (fake_repo / MOD.Y_RUN_REL / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="summary.json"):
        MOD.build_report()


def test_check_mode_no_device_and_markdown(fake_repo: Path) -> None:
    assert MOD.main(["--check"]) == 0
    report = MOD.build_report()
    md = MOD.render_markdown(report)
    assert "PUPIL_RADIUS_HARD_FAIL" in md
    assert "门限未放宽" in md
    assert "不打开 SLM/CCD/激光" in md
