"""Offline tests for the GS direct unrolling next-round single-model bench entry."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase_retrieval import gs_direct_unrolling_bench_next_20261222 as entry  # noqa: E402


@pytest.fixture(scope="module")
def prepared() -> dict:
    assert entry.prepare() == 0
    config = json.loads(entry.CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads((entry.PLATES_DIR / "manifest.json").read_text(encoding="utf-8"))
    return {"config": config, "manifest": manifest}


def test_frozen_gate_blocks_this_method(prepared: dict) -> None:
    gate = entry.gate_status()
    assert gate["algorithm"] == "gs_direct_unrolling"
    assert gate["sim_verdict"] == "invalid"
    assert gate["passed"] is False
    assert gate["decision"] == "NO-GO"
    assert gate["capture_hash_gate"] == "NO-GO"
    assert gate["upstream_source"] == "GO"
    assert gate["metrics"]["frcm"] > entry.EFFECTIVE_FRCM_MAX
    assert prepared["config"]["frozen_gate"]["decision"] == "NO-GO"
    assert prepared["config"]["real_device_mode"] == "blocked_by_frozen_gate"


def test_prepare_uses_real_transfer_final_phase_disc(prepared: dict) -> None:
    config = prepared["config"]
    manifest = prepared["manifest"]
    assert config["true_transfer_source"] == "phases/{shape}_final.npz::panel_phase"
    assert manifest["true_transfer_source"] == config["true_transfer_source"]
    for shape in entry.SHAPES:
        npz = entry.TARGETS_DIR / f"{shape}_final.npz"
        prov = manifest["provenance"][shape]
        assert prov["source_field"] == "panel_phase"
        assert prov["target_npz_sha256"] == entry._sha(npz)
        with np.load(npz, allow_pickle=True) as z:
            panel_rad = np.asarray(z["panel_phase"], dtype=np.float64)
        plate = np.load(entry.PLATES_DIR / f"{shape}_transfer_gray993.npy", allow_pickle=False)
        assert plate.dtype == np.uint16
        assert plate.shape == (entry.PANEL_H, entry.PANEL_W)
        np.testing.assert_array_equal(plate, entry._gray993(panel_rad))
        assert manifest["files"][f"{shape}_transfer_gray993.npy"]["sha256"] == entry._sha(
            entry.PLATES_DIR / f"{shape}_transfer_gray993.npy"
        )
    assert config["plate_manifest_sha256"] == entry._sha(entry.PLATES_DIR / "manifest.json")


def test_no_blaze_or_geometry_control_substitution(prepared: dict) -> None:
    config = prepared["config"]
    manifest = prepared["manifest"]
    assert config["no_blaze_or_geometry_control"] is True
    assert manifest["no_blaze_or_geometry_control"] is True
    assert "plan_a" in config["disallowed_transfer_source"]
    assert manifest["candidate_plate_available"] is False
    assert config["candidate_plate"]["available"] is False
    assert config["candidate_plate"]["blocked_by"] == "frozen_protocol_sim_verdict_invalid"
    assert all(
        meta["shaping_quality_claim"] is False for meta in manifest["files"].values()
    )
    blaze = (
        entry.BENCH_ROOT / "run_20261210T020143Z/plan_a/cross_final_3_transfer.npy"
    )
    assert blaze.is_file()
    transfer_sha = manifest["files"]["cross_transfer_gray993.npy"]["sha256"]
    assert transfer_sha != entry._sha(blaze)
    assert np.load(blaze, allow_pickle=False).shape != (entry.PANEL_H, entry.PANEL_W)


@pytest.mark.parametrize(
    "argv",
    [
        ["device", "--dry-run"],
        ["device", "--device", "--device-released"],
    ],
)
def test_device_paths_never_import_drivers_or_take_lock(
    prepared: dict, argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    forbidden = ("ao_shaping.drivers", "ao_shaping.tools.kernels.device_mutex")
    real_import = builtins.__import__

    def guarded(name: str, *args: object, **kwargs: object) -> object:
        if any(name == mod or name.startswith(mod + ".") for mod in forbidden):
            raise AssertionError(f"forbidden device import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    rc = entry.main(argv)
    out = capsys.readouterr().out
    assert rc == (0 if "--dry-run" in argv else 2)
    assert "未导入驱动、未取设备锁、未枚举设备、未采集任何帧" in out
    if "--dry-run" in argv:
        assert "dry_run=True auto_stopped=True gate_passed=False" in out
        assert "freeze_new_protocol" in out
        record = json.loads((entry.TASK_DIR / "dry_run/device_dry_run.json").read_text(encoding="utf-8"))
        assert record["dry_run"] is True
        assert record["device_access"] == "none"
        assert record["driver_imported"] is False
        assert record["device_lock_acquired"] is False
        assert record["frames_captured"] == 0
    else:
        assert "拒绝实机" in out
        assert "sim_verdict=invalid" in out


def test_simulated_device_self_test_is_dry_run_only(prepared: dict) -> None:
    assert entry.self_test() == 0
    runs = sorted(entry.TASK_DIR.glob("self_test_*/self_test_record.json"))
    assert runs
    record = json.loads(runs[-1].read_text(encoding="utf-8"))
    assert record["dry_run"] is True
    assert record["simulated_device"] is True
    assert record["shaping_quality_claim"] is False
    assert record["candidate_plate_available"] is False
    assert record["no_blaze_or_geometry_control"] is True
    assert all(record["checks"].values())

    capture = json.loads((runs[-1].parent / "capture_manifest.json").read_text(encoding="utf-8"))
    assert capture["dry_run"] is True
    assert capture["capture_complete"] is True
    assert capture["device"]["sn"]["status"] == "stub"
    assert float(capture["frozen_denominators"]["ee_roi_denominator"]) > 0
