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
    assert cfg["capture"]["probe_mode"] == "multi"
    assert cfg["capture"]["probe"] == "zern"
    assert cfg["capture"]["exposure_is_reference_only"] is True
    assert any("光路六项" in item for item in cfg["bench_preconditions"])
    assert any("曝光窗口现场" in item for item in cfg["bench_preconditions"])
    assert any("静默回落" in item for item in cfg["auto_stop"])


def test_planned_frame_names_are_unique_across_repeated_blocks() -> None:
    frames = planned_frames("multi")
    assert len(frames) == 20
    names = [frame["filename"] for frame in frames]
    assert len(set(names)) == len(names)
    assert "01_black_00.npy" in names
    assert "08_black_00.npy" in names
    assert "03_zern_00.npy" in names
    assert "06_zern_00.npy" in names


def test_single_probe_mode_keeps_abba_symmetry_and_unique_names() -> None:
    for probe in ("zern", "rand_lp", "rand_hp"):
        frames = planned_frames("single", probe)
        names = [frame["filename"] for frame in frames]
        assert len(frames) == 14
        assert len(set(names)) == len(names)
        labels = [frame["label"] for frame in frames]
        blocks = [label for index, label in enumerate(labels) if index == 0 or label != labels[index - 1]]
        assert blocks[0] == blocks[-1] == "black"
        assert blocks[1] == blocks[-2] == "half"
        assert [frame["label"] for frame in frames if frame["kind"] == "probe"] == [
            probe
        ] * 6
        assert "03_" + probe + "_00.npy" in names
        assert "04_" + probe + "_00.npy" in names


def test_invalid_probe_mode_or_probe_is_rejected() -> None:
    with pytest.raises(ValueError):
        planned_frames("unknown")
    with pytest.raises(ValueError):
        planned_frames("single", "blaze")
    with pytest.raises(ValueError):
        default_config("unknown")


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
    assert "bench_preconditions_verified" in names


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
    (TASK_DIR / "device_command_plan.json").unlink(missing_ok=True)
    assert main(["device"]) == 2
    assert main(["device", "--device-released", "--confirm", "RUN"]) == 1
    assert not (TASK_DIR / "device_command_plan.json").exists()


def test_device_writes_command_plan_without_executing_when_gates_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert main(["prepare", "--probe-mode", "single", "--probe", "rand_hp"]) == 0
    fake_gates = {
        "verdict": "GO",
        "gates": [{"name": "stub", "pass": True, "blocking": True, "evidence": "stub"}],
    }
    monkeypatch.setattr(
        "scripts.phase_retrieval.gsnet_single_model_entry_20261222.evaluate_gates",
        lambda config: fake_gates,
    )
    plan_path = TASK_DIR / "device_command_plan.json"
    plan_path.unlink(missing_ok=True)
    assert main(["device", "--device-released", "--confirm", "RUN"]) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["executed"] is False
    assert plan["device_access"] == "none"
    assert plan["verdict"] == "GO"
    assert plan["probe_mode"] == "single"
    assert plan["probe"] == "rand_hp"
    assert len(plan["frame_plan"]) == 14
    assert plan["delegated_program"].endswith("target_phase_inversion_bench_capture_20261211.py")
    assert plan["command_template"].startswith(".venv\\Scripts\\python.exe ")
    assert main(["prepare"]) == 0


def test_prepare_and_preflight_do_not_import_device_sdk() -> None:
    import sys

    main(["prepare"])
    before = set(sys.modules)
    main(["preflight"])
    loaded = set(sys.modules) - before
    forbidden = tuple(name for name in loaded if name.startswith(("pyvisa", "nidaqmx", "MvCamera", "daheng")))
    assert forbidden == ()
    assert CONFIG_PATH.is_file() and PLATE_MANIFEST_PATH.is_file()


def test_prepare_single_mode_and_dry_run_carry_probe_mode_and_preconditions() -> None:
    assert main(["prepare", "--probe-mode", "single", "--probe", "rand_lp"]) == 0
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["capture"]["probe_mode"] == "single"
    assert cfg["capture"]["probe"] == "rand_lp"
    assert cfg["capture"]["frame_count"] == 14
    assert main(["dry-run"]) == 0
    report = json.loads((TASK_DIR / "dry_run_report.json").read_text(encoding="utf-8"))
    assert report["probe_mode"] == "single"
    assert report["probe"] == "rand_lp"
    assert len(report["frame_plan"]) == 14
    assert "--probe-mode single" in report["future_command"]
    assert any("光路六项" in item for item in report["bench_preconditions"])
    assert report["device_access"] == "none"
    # 恢复默认多探针配置，避免测试间产物串扰。
    assert main(["prepare"]) == 0
