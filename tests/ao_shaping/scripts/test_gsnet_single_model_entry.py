"""GSNet 单模型入口的离线测试：不导入设备 SDK，不申请采集锁。"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.slm import gsnet_single_model_entry as entry  # noqa: E402

REAL_CONFIG = ROOT / "data/debug/gsnet_single_entry_20261222/config.json"


def _base_config() -> dict:
    config = copy.deepcopy(entry.DEFAULT_CONFIG_SPEC)
    config["_config_path"] = str(REAL_CONFIG)
    return config


def _go_config(tmp_path: Path) -> dict:
    config = _base_config()
    plates = {}
    for shape in entry.SHAPES:
        path = tmp_path / f"{shape}_candidate.npy"
        array = np.zeros((1200, 1920), dtype=np.uint16)
        if shape == "star":
            array[0, 0] = 1
        np.save(path, array)
        plates[shape] = {
            "path": str(path),
            "sha256": entry._sha256_file(path),
        }
    config["candidate"]["plates"] = plates
    pupil = tmp_path / "pupil.json"
    pupil.write_text(json.dumps({"verdict": "PASS", "criterion_fails": []}), encoding="utf-8")
    config["pupil_gate"]["summary_path"] = str(pupil)
    return config


def test_real_preflight_is_no_go_without_touching_devices(tmp_path):
    status = entry.preflight(_base_config())
    assert status["verdict"] == "NO_GO"
    assert "受照光瞳判定" in status["blockers"]
    assert "候选盘 cross" in status["blockers"]
    assert status["frozen_metrics"] == ["ee_roi", "cv", "target_pearson"]
    assert any("machine_capture_v4.py compare" in c for c in status["commands"])
    assert status["auto_stop_conditions"]


def test_preflight_go_when_candidates_and_pupil_gate_present(tmp_path):
    config = _go_config(tmp_path)
    status = entry.preflight(config)
    assert status["verdict"] == "GO", status["blockers"]
    assert status["blockers"] == []


def test_build_plan_refuses_blockers_and_writes_four_plates_when_go(tmp_path):
    with pytest.raises(ValueError):
        entry.build_plan(_base_config(), tmp_path / "refused")

    config = _go_config(tmp_path)
    result = entry.build_plan(config, tmp_path / "out")
    plan = json.loads(Path(result["plan"]).read_text(encoding="utf-8"))
    assert set(plan["plates"]) == {
        "cross_gsnet_hybrid", "cross_transfer", "star_gsnet_hybrid", "star_transfer",
    }
    assert plan["frozen_reference"]["sha256"] == config["frozen"]["frozen_config_sha256"]
    assert plan["geometry"]["coordinate_system"] == "CCD_xy_not_SLM_xy"
    assert result["sha256"] == entry._sha256_file(Path(result["plan"]))


def test_simulate_fault_injection_and_auto_stop(tmp_path):
    config = {
        "candidate": {"method": "gsnet_hybrid"},
        "gates": {
            "saturation_max_px": 0,
            "exposure_peak_min": 1000.0,
            "exposure_peak_max": 64000.0,
            "drift_max_px": 20.0,
            "probe_modulation_min": 0.05,
        },
    }
    expected = {
        "none": [],
        "saturation": ["saturation"],
        "drift": ["drift"],
        "exposure": ["exposure"],
        "probe": ["probe"],
    }
    for fault, wanted in expected.items():
        status = entry.simulate(config, tmp_path / fault, fault)
        assert status["behaviour_ok"] is True, fault
        assert status["evidence_class"] == "simulated_device_no_hardware_access"
        assert status["bench_acceptance"] is False
        observed = status["records"]["cross_gsnet_hybrid"]["auto_stop"]["reasons"]
        assert observed == wanted if fault == "none" else fault in observed


def test_analyze_on_synthetic_capture_reports_frozen_three_metrics(tmp_path):
    capture_dir = tmp_path / "capture"
    capture_dir.mkdir()
    plates_dir = tmp_path / "plates"
    ccd_hw = (256, 320)
    camera_xy, args, _objectives = entry._synthetic_setup(plates_dir, ccd_hw=ccd_hw)
    zero = (0.30 * ccd_hw[1], 0.5 * ccd_hw[0])
    flat = entry._synthetic_frame(ccd_hw=ccd_hw, zero=zero, fault="none")
    frames = []
    for index in range(3):
        name = f"flat_{index:03d}.npy"
        np.save(capture_dir / name, flat)
        frames.append({"label": f"flat_{index}", "path": name})
    frozen_cfg = {
        "zero_order_radius": args.zero_order_radius,
        "target_centre_xy": list(args.target_centre),
        "target_side_px": args.target_side,
        "flat_extrapolation_factor": 1.0,
    }
    (capture_dir / "frozen_config.json").write_text(
        json.dumps(frozen_cfg), encoding="utf-8")
    method = "gsnet_hybrid"
    for shape in entry.SHAPES:
        for label in (method, "transfer"):
            name = f"{shape}_{label}_000.npy"
            np.save(capture_dir / name, flat)
            frames.append({"label": f"{shape}_{label}_000", "path": name})
    (capture_dir / "capture_manifest.json").write_text(
        json.dumps({"frames": frames}), encoding="utf-8")
    config = {
        "candidate": {"method": method},
        "frozen": {"metric_plates_dir": str(plates_dir)},
    }
    result = entry.analyze(capture_dir, config)
    assert result["stage"] == "analyze"
    assert set(result["group_medians"]) == {
        f"{shape}_{method}" for shape in entry.SHAPES
    } | {f"{shape}_transfer" for shape in entry.SHAPES}
    for row in result["group_medians"].values():
        assert set(row) == {"ee_roi", "cv", "target_pearson"}
    assert result["pass"] is False
    assert all(win is False for win in result["group_joint_win"].values())
    assert camera_xy.shape[-1] == 2


def test_execute_requires_triple_switch_and_go_verdict(tmp_path):
    real = tmp_path / "real_config.json"
    real.write_text(json.dumps(_base_config()), encoding="utf-8")
    out = tmp_path / "out"
    assert entry.main(["execute", "--config", str(real), "--out", str(out)]) == 2
    assert entry.main([
        "execute", "--config", str(real), "--out", str(out),
        "--execute", "--device-release", "--confirm", "RUN",
    ]) == 1

    go = _go_config(tmp_path)
    go_path = tmp_path / "go_config.json"
    go_path.write_text(json.dumps(go), encoding="utf-8")
    assert entry.main([
        "execute", "--config", str(go_path), "--out", str(out),
        "--execute", "--device-release", "--confirm", "RUN",
    ]) == 0
