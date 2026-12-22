"""Offline tests for the issue #270 known-phase bench recovery harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase_retrieval import (
    bench_recover_analysis_20261220 as analysis,
    bench_recover_capture_20261220 as capture,
    frozen_probe_phases as probes,
)


def _capture_args(out_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        out_dir=str(out_dir),
        operator="offline-test",
        exposure_ms=0.04,
        flat_exposure_ms=0.04,
        settle_s=0.0,
        frames_per_probe=3,
        max_peak_drift_px=60.0,
        slm_number=1,
        cam_type="daheng",
        cam_id=0,
    )


def test_probes_are_deterministic_and_branch_free() -> None:
    first = probes.known_phases()
    second = probes.known_phases()
    assert tuple(first) == probes.PROBE_ORDER
    for name in probes.PROBE_ORDER:
        np.testing.assert_array_equal(first[name], second[name])
        assert first[name].shape == (probes.MODEL_GRID, probes.MODEL_GRID)
        assert float(np.max(np.abs(first[name]))) <= probes.PHASE_LIMIT_RAD
        disk = probes._coordinates()[2]
        assert np.all(first[name][~disk] == 0.0)
        assert probes.probe_manifest()[name]["sha256"] == probes.sha256_array(first[name])


def test_panels_follow_frozen_geometry() -> None:
    panels = capture.build_panels()
    assert set(panels) == set(probes.PROBE_ORDER) | {"black", "half"}
    for name, panel in panels.items():
        assert panel.dtype == np.uint16
        assert panel.shape == (capture.PANEL_H, capture.PANEL_W)
        np.testing.assert_array_equal(panel, capture.build_panels()[name])
    assert int(panels["black"].max()) == 0
    assert int(panels["half"].max()) == capture.TWO_PI_GRAY // 2


def test_dry_run_writes_plan_without_device(tmp_path: Path) -> None:
    out = tmp_path / "plan"
    assert capture.run_dry_run(_capture_args(out)) == 0
    payload = json.loads((out / "dry_run.json").read_text(encoding="utf-8"))
    assert payload["device"] is False
    assert payload["algorithm"] == "fourier_gsnet"
    assert [row["label"] for row in payload["config"]["sequence"]] == [
        row["label"] for row in capture.planned_sequence(3)
    ]
    assert not (out / "config.json").exists()


def test_device_flag_requires_release(tmp_path: Path) -> None:
    script = ROOT / "scripts/phase_retrieval/bench_recover_capture_20261220.py"
    result = subprocess.run(
        [sys.executable, str(script), "--out-dir", str(tmp_path / "never"), "--device"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert not (tmp_path / "never").exists()


def test_nonempty_output_dir_refused(tmp_path: Path) -> None:
    out = tmp_path / "dirty"
    out.mkdir()
    (out / "keep.txt").write_text("other lane", encoding="utf-8")
    assert capture.run_dry_run(_capture_args(out)) == 2
    assert (out / "keep.txt").read_text(encoding="utf-8") == "other lane"


def test_crop_bin_is_deterministic_and_square() -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 200, size=(1944, 2592), dtype=np.uint16)
    first = analysis.crop_bin(frame, (1263, 1149))
    second = analysis.crop_bin(frame, (1263, 1149))
    np.testing.assert_array_equal(first, second)
    assert first.shape == (probes.MODEL_GRID, probes.MODEL_GRID)
    assert first.dtype == np.float32


def test_simulated_control_shape_and_nonzero() -> None:
    far = analysis.simulate_far_field(probes.known_phases()["zern"])
    assert far.shape == (probes.MODEL_GRID, probes.MODEL_GRID)
    assert float(far.max()) > 0.0
    assert float(far.min()) >= 0.0


def test_recovery_metrics_separate_perfect_and_null() -> None:
    known = probes.known_phases()["zern"]
    perfect = analysis.recovery_metrics(known, known)
    null = analysis.recovery_metrics(np.zeros_like(known), known)
    assert perfect["phase_mae_rad"] < 1e-6
    assert perfect["circular_agreement"] > 0.999999
    assert null["phase_mae_rad"] > perfect["phase_mae_rad"]
    # The zern probe is itself a Zernike combination, so the low-order-stripped
    # metric gives the zero-phase predictor a perfect score; the raw metric is
    # what tells the two apart for that probe.
    assert null["raw_phase_mae_rad"] > 0.1
    assert perfect["raw_phase_mae_rad"] < 1e-6


def _write_synthetic_capture(tmp_path: Path) -> Path:
    capture_dir = tmp_path / "synthetic_capture"
    capture_dir.mkdir()
    phases = probes.known_phases()
    labels = ["black", *probes.PROBE_ORDER]
    frames: list[dict[str, object]] = []
    for label in labels:
        far = analysis.simulate_far_field(
            phases[label] if label in phases else np.zeros_like(phases["zern"])
        )
        image = np.ascontiguousarray(
            np.clip(far / max(float(far.max()), 1e-9) * 3000.0, 0, 4095).astype(np.uint16)
        )
        path = capture_dir / f"{label}_000.npy"
        np.save(path, image, allow_pickle=False)
        frames.append(
            {
                "label": label,
                "kind": "probe" if label in phases else "reference",
                "repeat": 0,
                "path": str(path),
                "sha256": probes.sha256_array(image),
                "peak_xy": [972, 972],
            }
        )
    (capture_dir / "config.json").write_text(
        json.dumps(
            {"created_at_utc": "offline", "crop_side": analysis.CROP_SIDE},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (capture_dir / "capture_manifest.json").write_text(
        json.dumps({"failure": None, "frames": frames}, ensure_ascii=False),
        encoding="utf-8",
    )
    return capture_dir


def test_end_to_end_analysis_on_synthetic_capture(tmp_path: Path) -> None:
    capture_dir = _write_synthetic_capture(tmp_path)
    payload = analysis.run_analysis(capture_dir, "cpu", None)
    assert payload["algorithm"] == "fourier_gsnet"
    assert payload["gate"]["gate"]["passed"] is True
    assert set(payload["results"]) == set(probes.PROBE_ORDER)
    for name in probes.PROBE_ORDER:
        entry = payload["results"][name]
        assert entry["frames"] == 1
        assert entry["measured"]["pupil_px"] == entry["simulated_control"]["pupil_px"]
        assert np.isfinite(entry["measured"]["phase_mae_rad"])
    assert (capture_dir / "analysis.json").is_file()


def test_analysis_rejects_hard_stop_capture(tmp_path: Path) -> None:
    capture_dir = _write_synthetic_capture(tmp_path)
    manifest_path = capture_dir / "capture_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["failure"] = "saturated pixel"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="hard stop"):
        analysis.load_capture(capture_dir)


def test_full_session_unique_files_and_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A-B-B-A repeated blocks write 20 unique frames, hashes match, frozen analysis can read them."""
    from unittest.mock import Mock

    from ao_shaping.tools.kernels import device_mutex

    monkeypatch.setattr(capture, "ROOT", tmp_path)
    self_path = tmp_path / "bench_recover_capture_20261220.py"
    self_path.write_bytes(Path(capture.__file__).read_bytes())
    monkeypatch.setattr(capture, "SELF_PATH", self_path)
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    analysis_self = tmp_path / "bench_recover_analysis_20261220.py"
    analysis_self.write_bytes(Path(analysis.__file__).read_bytes())
    monkeypatch.setattr(analysis, "SELF_PATH", analysis_self)
    out = tmp_path / "session"
    lock = Mock()
    lock.acquire.return_value = True
    lock.holder.return_value = "test"
    slm = Mock()
    cam = Mock()
    cam.ms = 0.025
    cam.reset_exposure_time.side_effect = lambda ms: setattr(cam, "ms", ms)
    cam.get_exposure_time_ms.side_effect = lambda: cam.ms
    y, x = np.ogrid[-972:972, -1296:1296]
    profile = np.exp(-(x * x + y * y) / 80.0)

    def fake_image(**_: object) -> np.ndarray:
        frame = (profile * 1000.0).astype(np.uint16)
        frame[0, 0] = cam.get_numpy_image.call_count
        return frame

    cam.get_numpy_image.side_effect = fake_image
    monkeypatch.setattr(device_mutex, "DeviceLock", SimpleNamespace(default=lambda name: lock))
    monkeypatch.setattr(device_mutex, "wait_until_idle", lambda *a, **kw: SimpleNamespace(ok=True))
    monkeypatch.setattr(capture, "time", SimpleNamespace(sleep=lambda _s: None, monotonic=lambda: 0.0))
    monkeypatch.setattr(capture, "_open_slm", Mock(return_value=slm))
    monkeypatch.setattr(capture, "_open_camera", Mock(return_value=cam))
    result = capture.main([
        "--device", "--device-released", "--operator", "offline-test",
        "--out-dir", str(out), "--exposure-ms", "0.025", "--flat-exposure-ms", "0.025",
        "--post-acquire-delay-s", "0", "--settle-s", "0",
    ])
    assert result == 0
    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    entries = manifest["frames"]
    assert [e["label"] for e in entries] == [name for name, _, n in capture.SEQUENCE for _ in range(n)]
    names = [Path(e["path"]).name for e in entries]
    assert len(set(names)) == 20
    assert sorted(p.name for p in out.glob("*.npy")) == sorted(names)
    for entry in entries:
        path = analysis._frame_path(out, entry["path"])
        assert analysis._sha256_file(path) == entry["file_sha256"]
        assert probes.sha256_array(np.load(path, allow_pickle=False)) == entry["sha256"]
    payload = analysis.run_analysis(out, "cpu", None)
    assert set(payload["results"]) == {"zern", "rand_lp", "rand_hp"}
    slm.close.assert_called_once()
    cam.close.assert_called_once()
    lock.release.assert_called_once()
