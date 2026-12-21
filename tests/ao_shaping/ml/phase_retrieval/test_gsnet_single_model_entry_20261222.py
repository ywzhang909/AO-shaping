# -*- coding: utf-8 -*-
"""FourierGSNet 下一轮单模型入口的离线测试（不接触设备）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.phase_retrieval.gsnet_single_model_entry_20261222 import (
    CONFIG_PATH,
    METRIC_DIRECTIONS,
    PLATE_MANIFEST_PATH,
    TASK_DIR,
    default_config,
    evaluate_gates,
    joint_win,
    main,
    planned_frames,
)


def test_default_config_uses_real_transfer_baseline_and_sole_three_metrics() -> None:
    cfg = default_config()
    assert cfg["baseline"]["role"] == "real_transfer_shaping_final"
    assert cfg["baseline"]["is_blaze_or_geometry_surrogate"] is False
    assert cfg["frozen_metrics"]["sole_judgment"] == ["ee_roi", "cv", "target_pearson"]
    assert cfg["frozen_metrics"]["directions"] == METRIC_DIRECTIONS
    assert cfg["frozen_metrics"]["subtracted_pedestal_or_zero_order_cannot_overturn"]
    assert cfg["device"]["enabled"] is False
    assert cfg["device"]["authorization_required"] is True
    assert cfg["candidate"]["shaping_quality_claim"] is False


def test_planned_frame_names_are_unique_across_repeated_blocks() -> None:
    frames = planned_frames()
    assert len(frames) == 20
    names = [frame["filename"] for frame in frames]
    assert len(set(names)) == len(names)
    assert "01_black_00.npy" in names
    assert "08_black_00.npy" in names
    assert "03_zern_00.npy" in names
    assert "06_zern_00.npy" in names


def test_joint_win_requires_all_three_directions() -> None:
    baseline = {"ee_roi": 0.2, "cv": 0.5, "target_pearson": 0.3}
    better = {"ee_roi": 0.3, "cv": 0.4, "target_pearson": 0.4}
    worse_cv = {"ee_roi": 0.3, "cv": 0.6, "target_pearson": 0.4}
    assert joint_win(better, baseline) is True
    assert joint_win(worse_cv, baseline) is False
    assert joint_win({"ee_roi": 0.3, "cv": 0.4}, baseline) is False


def test_gates_block_unresolved_geometry_and_missing_plate_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_manifest = tmp_path / "plate_manifest.json"
    monkeypatch.setattr(
        "scripts.phase_retrieval.gsnet_single_model_entry_20261222.PLATE_MANIFEST_PATH",
        fake_manifest,
    )
    monkeypatch.setattr(
        "scripts.phase_retrieval.gsnet_single_model_entry_20261222.TASK_DIR", tmp_path
    )
    cfg = default_config()
    cfg["plate_manifest_sha256"] = "deadbeef"
    result = evaluate_gates(cfg)
    assert result["verdict"] == "NO_GO"
    names = {gate["name"] for gate in result["gates"] if not gate["pass"]}
    assert "plate_manifest_prepared" in names
    assert "pupil_geometry_unresolved" in names
    assert "ccd_scale_unresolved" in names
    assert "candidate_target_matches_frozen_shapes" in names


def test_gates_never_promote_blaze_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_dir = tmp_path / "plates"
    fake_dir.mkdir()
    fake_manifest = fake_dir / "plate_manifest.json"
    fake_manifest.write_text(
        json.dumps(
            {
                "files": {
                    "cross_final_phase_rad.npy": {
                        "role": "blaze_geometry_control",
                        "is_blaze_or_geometry_surrogate": True,
                    },
                    "star_final_phase_rad.npy": {
                        "role": "blaze_geometry_control",
                        "is_blaze_or_geometry_surrogate": True,
                    },
                    "phase_design.npz": {
                        "role": default_config()["candidate"]["role"],
                        "shaping_quality_claim": False,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    import hashlib

    digest = hashlib.sha256(fake_manifest.read_bytes()).hexdigest()
    monkeypatch.setattr(
        "scripts.phase_retrieval.gsnet_single_model_entry_20261222.PLATE_MANIFEST_PATH",
        fake_manifest,
    )
    cfg = default_config()
    cfg["plate_manifest_sha256"] = digest
    result = evaluate_gates(cfg)
    baseline_gate = next(
        gate for gate in result["gates"] if gate["name"] == "real_transfer_final_baseline"
    )
    assert baseline_gate["pass"] is False
    assert result["verdict"] == "NO_GO"


def test_self_test_recomputes_frozen_three_metrics_offline() -> None:
    rc = main(["self-test"])
    assert rc == 0
    report = json.loads((TASK_DIR / "self_test_report.json").read_text(encoding="utf-8"))
    assert report["simulated_device"] is True
    assert report["dry_run"] is True
    assert report["metric_chain_reproduced"] is True
    assert report["max_abs_diff_vs_archived"] <= 1e-6
    assert set(report["recomputed"]) == {"cross", "star"}


def test_device_subcommand_refuses_without_authorization() -> None:
    assert main(["device"]) == 2
    assert main(["device", "--device-released", "--confirm", "RUN"]) == 1


def test_prepare_and_preflight_do_not_import_device_sdk() -> None:
    import sys

    main(["prepare"])
    before = set(sys.modules)
    main(["preflight"])
    loaded = set(sys.modules) - before
    forbidden = tuple(name for name in loaded if name.startswith(("pyvisa", "nidaqmx", "MvCamera", "daheng")))
    assert forbidden == ()
    assert CONFIG_PATH.is_file() and PLATE_MANIFEST_PATH.is_file()
