from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.slm.target_phase_inversion_bench_capture_20261211 import CaptureHardStop
from scripts.slm.target_phase_net_20261214.analyze_machine import summarize
from scripts.slm.target_phase_net_20261214.machine_capture import select_exposure
from scripts.slm.target_phase_net_20261214 import machine_capture_v4
from scripts.slm.target_phase_net_20261214.machine_capture_v4 import dry_run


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


def _write_plate(path: Path, value: int = 100) -> str:
    arr = np.full((1200, 1920), value, dtype=np.uint16)
    np.save(path, arr)
    from scripts.slm.target_phase_net_20261214.machine_capture import digest
    return digest(path)


def test_dry_run_validates_plates_geometry_and_frozen_reference(tmp_path: Path) -> None:
    plates_dir = tmp_path / "phases"
    plates_dir.mkdir()
    labels = [f"{shape}_{label}" for shape in ("cross", "star")
              for label in ("net_tto", "transfer")]
    plate_entries: dict[str, dict] = {}
    for label in labels:
        gp = plates_dir / f"{label}_gray993.npy"
        sha = _write_plate(gp)
        plate_entries[label] = {"gray_path": str(gp), "gray_sha256": sha}

    xy_path = plates_dir / "camera_xy.npy"
    xy_path.write_bytes(b"fake-xy")
    from scripts.slm.target_phase_net_20261214.machine_capture import digest
    xy_sha = digest(xy_path)
    target_shas = {}
    for shape in ("cross", "star"):
        tp = plates_dir / f"target_{shape}.npy"
        tp.write_bytes(b"fake-target")
        target_shas[shape] = digest(tp)

    frozen_cfg = tmp_path / "frozen_config.json"
    frozen_cfg.write_text(json.dumps({"dummy": 1}), encoding="utf-8")
    frozen_sha = digest(frozen_cfg)

    obs_path = tmp_path / "obs.npz"
    obs_path.write_bytes(b"fake-obs")
    obs_sha = digest(obs_path)

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "plates": plate_entries,
        "geometry": {
            "target_centre_xy": [1654.8, 1107.1],
            "target_side_px": 600.0,
            "zero_order_centre_xy": [1234.0, 1106.0],
            "zero_order_radius_px": 40.0,
            "window_bounds_xy": {"x_min": 1254.8, "x_max": 2054.8,
                                 "y_min": 707.1, "y_max": 1507.1},
        },
        "metric_plates_dir": str(plates_dir),
        "candidate_exposures_ms": [1.1, 1.2],
        "camera_xy_sha256": xy_sha,
        "target_sha256": target_shas,
        "frozen_reference": {"config_path": str(frozen_cfg), "sha256": frozen_sha},
        "observation_reference": {"path": str(obs_path), "sha256": obs_sha},
    }, ensure_ascii=False), encoding="utf-8")

    out_dir = tmp_path / "dryout"
    ns = type("NS", (), {})()
    ns.mode = "compare"
    ns.plan = plan
    ns.out = out_dir
    ns.probe_gray = None
    ns.probe_grid = None
    ns.flat_exposure_ms = 0.022
    result = {"frames": [], "mode": "compare",
              "flat_exposure_ms_requested": 0.022}
    code = dry_run(ns, result)
    assert code == 0
    manifest = json.loads((out_dir / "dry_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "dry-run-ok"
    assert all(c["ok"] for c in manifest["checks"])


def test_dry_run_rejects_bad_plate_hash(tmp_path: Path) -> None:
    plates_dir = tmp_path / "phases"
    plates_dir.mkdir()
    labels = [f"{shape}_{label}" for shape in ("cross", "star")
              for label in ("net_tto", "transfer")]
    plate_entries: dict[str, dict] = {}
    for label in labels:
        gp = plates_dir / f"{label}_gray993.npy"
        _write_plate(gp)
        plate_entries[label] = {"gray_path": str(gp), "gray_sha256": "0" * 64}

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "plates": plate_entries,
        "geometry": {
            "target_centre_xy": [1654.8, 1107.1], "target_side_px": 600.0,
            "zero_order_centre_xy": [1234.0, 1106.0],
            "zero_order_radius_px": 40.0,
            "window_bounds_xy": {"x_min": 1254.8, "x_max": 2054.8,
                                 "y_min": 707.1, "y_max": 1507.1},
        },
        "metric_plates_dir": str(plates_dir),
        "candidate_exposures_ms": [1.1, 1.2],
        "camera_xy_sha256": "0" * 64,
        "target_sha256": {},
        "frozen_reference": {},
        "observation_reference": {},
    }, ensure_ascii=False), encoding="utf-8")

    out_dir = tmp_path / "dryout"
    ns = type("NS", (), {})()
    ns.mode = "compare"
    ns.plan = plan
    ns.out = out_dir
    ns.probe_gray = None
    ns.probe_grid = None
    ns.flat_exposure_ms = 0.022
    result = {"frames": [], "mode": "compare", "flat_exposure_ms_requested": 0.022}
    with pytest.raises(ValueError, match="盘哈希"):
        dry_run(ns, result)


def test_simulate_four_plate_entry_runs_gates_without_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """单模型四盘入口的纯合成流程自测；禁止触摸设备锁与 SDK。"""
    monkeypatch.setattr(machine_capture_v4.time, "sleep", lambda _: None)

    def _forbid_lock(*args: object, **kwargs: object) -> None:
        raise AssertionError("--simulate 不得申请设备锁")

    monkeypatch.setattr(machine_capture_v4.DeviceLock, "default", _forbid_lock)
    out = tmp_path / "sim"
    code = machine_capture_v4.main([
        "compare", "--simulate", "--repeats", "2", "--out", str(out),
        "--plan", "data/debug/target_phase_net_offline_audit_20261222/"
                  "next_machine_entry_config.json",
    ])
    assert code == 0
    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "simulation-ok"
    assert manifest["simulation"]["enabled"] is True
    assert manifest["flat_gate"]["pass"] is True
    assert manifest["flat_linearity"]["pass"] is True
    assert len(manifest["ladder"]) == 4 * 4
    formal_labels = {
        f"{label}_{repeat:03d}"
        for label in ("cross_net_tto", "cross_transfer", "star_net_tto", "star_transfer")
        for repeat in range(2)
    }
    formal = [r for r in manifest["frames"] if r["label"] in formal_labels]
    assert len(formal) == 4 * 2
    frozen = json.loads((out / "frozen_config.json").read_text(encoding="utf-8"))
    assert frozen["simulation_only"] is True


def test_simulate_stops_when_no_exposure_passes_all_plates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """候选曝光阶梯无共同通过档位时，自动停止且不进入正式采集。"""
    monkeypatch.setattr(machine_capture_v4.time, "sleep", lambda _: None)
    plan = json.loads(Path("data/debug/target_phase_net_offline_audit_20261222/"
                           "next_machine_entry_config.json").read_text(encoding="utf-8"))
    plan["acquisition"]["candidate_exposures_ms"] = [0.020, 0.030]
    plan_path = tmp_path / "bad_plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "sim_stop"
    code = machine_capture_v4.main([
        "compare", "--simulate", "--repeats", "1", "--out", str(out),
        "--plan", str(plan_path),
    ])
    assert code == 3
    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "simulation-stopped"
    assert "候选曝光" in manifest["error"]
