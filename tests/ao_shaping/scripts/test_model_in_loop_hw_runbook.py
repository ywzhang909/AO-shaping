"""Tests for the model-in-the-loop hardware runbook script.

The device-facing code in ``scripts/slm/model_in_loop_hw_runbook.py`` cannot be
exercised without the bench, so it is driven here against mock SLM/camera
objects. That covers the parts most likely to be wrong in a way a dry run
misses: the radian-vs-gray conversion call, ``display_data`` arguments, the
millisecond unit of ``reset_exposure_time``, the 0-order lookup, the artefact
round-trips, and the stage sequencing.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "slm" / "model_in_loop_hw_runbook.py"
PANEL_H, PANEL_W = 1200, 1920


def _load_runbook() -> Any:
    """Import the runbook script as a module (it is not an installed package)."""
    spec = importlib.util.spec_from_file_location("mil_hw_runbook", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class MockSLM:
    """Minimal Santec stand-in that records what it was asked to display."""

    Panel_Res = (PANEL_W, PANEL_H)  # (W, H) like the real driver

    def __init__(self, **_: Any) -> None:
        self.shown: list[np.ndarray] = []
        self.closed = False

    def __enter__(self) -> "MockSLM":
        return self

    def __exit__(self, *exc: object) -> None:
        self.closed = True

    def get_wavelength_info(self) -> tuple[int, int]:
        return 1064, 993

    def create_phase_from_array(self, phase_rad: np.ndarray) -> np.ndarray:
        # The real driver takes radians and returns uint16 gray; it also rejects
        # a non-(H, W) array, which is what the runbook must respect. Returning
        # float here instead of uint16 would hide a runbook bug that re-encodes
        # or re-scales the driver's output.
        if phase_rad.shape != (PANEL_H, PANEL_W):
            raise ValueError(f"bad phase shape {phase_rad.shape}")
        gray = np.mod(phase_rad, 2 * np.pi) / (2 * np.pi) * 1023
        # The real driver clips to the device's grayscale range before casting.
        return np.clip(gray, 0, 1023).astype(np.uint16)

    def display_data(self, gray: np.ndarray, wait_time_s: float) -> None:
        assert gray.dtype == np.uint16
        assert gray.shape == (PANEL_H, PANEL_W)
        assert wait_time_s >= 0.0
        self.shown.append(gray)


class MockCamera:
    """Daheng stand-in returning a phase-dependent peaked far-field frame.

    The frame is deterministic in whatever the SLM last displayed, so the
    geometry solve sees genuinely different captures per probe instead of a
    constant (an all-zero or constant frame is rejected by the calibrator's
    degeneracy guard, which is itself worth exercising).
    """

    SIZE = 64
    #: Marks this as a stand-in. ``shoot`` reads it to skip the real-hardware
    #: exposure ceiling -- a simulated camera has no saturation limit, so the
    #: guard would otherwise reject legitimate simulated runs.
    is_mock = True

    def __init__(self, *args: Any, slm: "MockSLM | None" = None, **kwargs: Any) -> None:
        # create_camera(cam_type, cam_id, exposure_time_ms=...) is called
        # positionally, so the stand-in has to accept positional arguments.
        self.exposures: list[float] = []
        self._slm = slm

    def __enter__(self) -> "MockCamera":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def reset_exposure_time(self, time_ms: float) -> float:
        # Milliseconds: passing microseconds silently clamps to 1000 ms and
        # saturates every frame, which is one of the documented failure modes.
        self.exposures.append(float(time_ms))
        return float(time_ms)

    @property
    def exposure_time(self) -> float:
        """Read-back exposure in **milliseconds**, matching :attr:`DahengCamera`.

        The SDK's ``ExposureTime.get()`` is microseconds and the driver divides
        by 1000, so this property is ms -- the *same* unit its own
        ``reset_exposure_time()`` setter takes. Cross-checked against
        ``tools/ccd/exposure_check.py``, which reads the raw GenICam value and
        prints it against ``exposure_ms * 1000``.
        """
        return float(self.exposures[-1]) if self.exposures else 0.0

    def get_numpy_image(self, n_sample: int = 1) -> np.ndarray:
        assert n_sample >= 1
        shown = self._slm.shown[-1] if self._slm and self._slm.shown else None
        key = 0 if shown is None else int(np.asarray(shown, np.int64).sum() % (2**31))
        rng = np.random.default_rng(key)
        frame = rng.random((self.SIZE, self.SIZE))
        yy, xx = np.mgrid[0 : self.SIZE, 0 : self.SIZE]
        frame *= np.exp(-((xx - self.SIZE / 2) ** 2 + (yy - self.SIZE / 2) ** 2) / 32.0)
        # Scaled below full scale on purpose: ``shoot`` raises via
        # ``common.is_saturated(frame, cam)`` (bit-depth aware) and the runbook
        # itself warns at 0.98 * ``common.full_scale(frame, cam)``. The stand-in
        # reports no bit depth, so both resolve to the float-frame fallback
        # 255.0; ``rng.random()`` over a 64x64 grid peaks near 0.999, so a
        # *255.0 scale produced frames at ~254 and tripped the guard during long
        # sweeps. 200.0 keeps every stand-in frame bright but unsaturated, which
        # is what a healthy bench frame looks like.
        return frame * 200.0


@pytest.fixture
def runbook(monkeypatch: pytest.MonkeyPatch) -> Any:
    module = _load_runbook()
    created: dict[str, Any] = {}

    def make_slm(**kwargs: Any) -> MockSLM:
        created["slm"] = MockSLM(**kwargs)
        return created["slm"]

    def make_cam(*args: Any, **kwargs: Any) -> MockCamera:
        created["cam"] = MockCamera(*args, slm=created.get("slm"), **kwargs)
        return created["cam"]

    monkeypatch.setattr(module, "Santec", make_slm)
    monkeypatch.setattr(module, "create_camera", make_cam)
    module._created = created  # type: ignore[attr-defined]
    return module


def _args(runbook: Any, tmp_path: Path, **over: Any) -> Any:
    import argparse

    defaults = dict(
        stage="all", out=tmp_path, probes=3, region=32, far_field_size=256,
        collect_disc=60, target_cam_px=8.0, shape_iterations=5, slm_number=1,
        slm_wavelength=1064, cam_type="daheng", cam_id=0,
        # The runbook requests Mono12 by default (--bit-depth 12, full scale
        # 4095) and verifies the device read-back after open; the mock reports
        # no bit depth, so the verification is skipped for it. This default
        # keeps the stage tests aligned with what the CLI now requests.
        bit_depth=12,
        # A simulated camera has no saturation ceiling, so the stage tests are
        # free to use a bench-typical exposure; ``shoot`` skips the real-hardware
        # guard for mocks. The hardware path is covered by TestExposureGuardUnits.
        exposure_ms=1.1,
        settle_s=0.0, discard=1, frames=1, seed=0, dry_run=False,
        defocus_rad=1.0, zernike_radius=200, n_orders=6, fit_epochs=2,
        fit_lr=0.1, crop=64, pupil_center="960,600", save_frames=False,
        method="sweep", sweep_tilt=[-1.0, 1.0], sweep_defocus=[-1.0, 1.0],
        sweep_astig=[-1.0, 1.0], sweep_repeats=2, sweep_ramps=[480.0, 960.0],
        sweep_coma=[-0.6, 0.6], sweep_spherical=[-0.6, 0.6],
        stable_tol=0.02, max_wait_s=2.0,
    )
    defaults.update(over)
    return argparse.Namespace(**defaults)


class TestPureHelpers:
    """Helpers that must hold with no devices present."""

    def test_probe_phase_is_strongly_scattering(self, runbook: Any) -> None:
        phase = runbook.probe_phase(64, seed=0)
        assert phase.shape == (64, 64)
        assert phase.min() >= 0.0 and phase.max() <= 2 * np.pi
        # A *weak* probe would leave the focal pattern insensitive to the
        # aberration, which is the identifiability failure being avoided.
        assert float(phase.std()) > 1.0

    def test_phase_to_panel_places_disc_at_the_pupil(self, runbook: Any) -> None:
        phase = runbook.probe_phase(32, seed=1)
        pupil = (1000, 480)
        panel = runbook.phase_to_panel(phase, 60, pupil)
        assert panel.shape == (PANEL_H, PANEL_W)
        assert float(panel.std()) > 0.0
        # Everything outside the disc must stay flat.
        assert float(panel[0, 0]) == 0.0
        assert float(panel[-1, -1]) == 0.0
        # The phase must land ON the pupil, not on the panel centre: the panel
        # centre is the wrong coordinate frame (camera 0-order != panel pixel).
        # All content lives in the 2r x 2r box centred on the pupil.
        r = 60
        box = np.zeros_like(panel, dtype=bool)
        box[pupil[1] - r : pupil[1] + r, pupil[0] - r : pupil[0] + r] = True
        assert np.array_equal(panel[~box], np.zeros_like(panel[~box]))
        assert float(np.abs(panel).sum()) > 0.0
        # A different pupil moves the pattern.
        assert not np.array_equal(runbook.phase_to_panel(phase, 60, (960, 600)), panel)

    def test_gaussian_grid_is_masked_to_the_inscribed_circle(self, runbook: Any) -> None:
        amp = runbook.gaussian_grid(32, 4.0)
        assert amp.shape == (32, 32)
        # The inscribed circle of radius 16 touches the frame midpoints, so it is
        # the corners that must be strictly outside it.
        assert amp[0, 0] == 0.0
        assert amp[15, 0] == 0.0
        assert amp[16, 16] == pytest.approx(1.0)  # centre is the peak
        # Radially decreasing away from the centre.
        assert amp[16, 20] < amp[16, 18] < amp[16, 16]

    def test_record_round_trip(self, runbook: Any, tmp_path: Path) -> None:
        from ao_shaping.optimizer.wfless.model_in_loop_shaping import CalibrationRecord

        records = [
            CalibrationRecord(
                image=np.full((8, 8), float(i), dtype=np.float64),
                phase=np.full((8, 8), float(i) / 10, dtype=np.float64),
                label=f"r{i}",
            )
            for i in range(3)
        ]
        path = tmp_path / "records.npz"
        runbook.save_records(records, path)
        assert path.exists()
        loaded = runbook.load_records(path)
        assert len(loaded) == len(records)
        assert [r.label for r in loaded] == [r.label for r in records]
        np.testing.assert_allclose(loaded[1].image, records[1].image)
        np.testing.assert_allclose(loaded[1].phase, records[1].phase)

    def test_geometry_round_trip(self, runbook: Any) -> None:
        from ao_shaping.optimizer.wfless.model_in_loop_shaping import BenchGeometry

        geo = BenchGeometry(
            panel_disc_radius=200, region=256, beam_waist_panel_px=192.0,
            far_field_size=4096, camera_px_per_model_px=1.845,
            spot_fwhm_camera_px=29.5, spot_fwhm_model_px=17.25, correlation=0.93,
        )
        back = runbook.geometry_from_json(runbook.geometry_to_json(geo))
        assert back == geo
        assert json.loads(runbook.geometry_to_json(geo))["panel_disc_radius"] == 200

    def test_shared_serialisation_round_trip(self) -> None:
        """#152: producer writes via ``to_json``, consumer reads via
        ``from_json_text`` / ``load_bench_geometry`` — same object back, and the
        producer's module functions delegate to the same code (no drift)."""
        from ao_shaping.optimizer.wfless.model_in_loop_shaping import (
            BenchGeometry,
            load_bench_geometry,
        )

        sweep = BenchGeometry(
            panel_disc_radius=450, region=64, beam_waist_panel_px=450.0,
            far_field_size=192, camera_px_per_model_px=2.7955,
            spot_fwhm_camera_px=12.0, spot_fwhm_model_px=4.0, correlation=0.8376,
            method="sweep",
        )
        # producer (class) -> consumer (class)
        back = BenchGeometry.from_json_text(sweep.to_json())
        assert back == sweep
        assert back.is_sweep is True
        # consumer via the disk entry point
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bench_geometry.json"
            p.write_text(sweep.to_json(), encoding="utf-8")
            assert load_bench_geometry(p) == sweep
        # is_sweep false for a speckle geometry
        speckle = BenchGeometry(
            panel_disc_radius=200, region=256, beam_waist_panel_px=192.0,
            far_field_size=4096, camera_px_per_model_px=1.845,
            spot_fwhm_camera_px=29.5, spot_fwhm_model_px=17.25, correlation=0.93,
        )
        assert speckle.is_sweep is False
        # producer module functions delegate to the classmethods
        from scripts.slm.model_in_loop_hw_runbook import (
            geometry_from_json,
            geometry_to_json,
        )

        assert geometry_to_json(sweep) == sweep.to_json()
        assert geometry_from_json(sweep.to_json()) == sweep


class TestExposureGuardUnits:
    """``shoot``'s Daheng read-back guard, pinned in the driver's own unit.

    ``DahengCamera.exposure_time`` reads the SDK's ``ExposureTime.get()`` -- which
    is **microseconds** -- and divides by 1000, so the property is
    **milliseconds**, the same unit ``reset_exposure_time`` takes. A stand-in
    that returns seconds instead makes every read-back ~1000x too small, and the
    ``<= session ceiling`` guard silently stops guarding: the bench would happily
    run at 1.1 ms.

    The ceiling is a property of the optical path (resolved from
    ``AO_DAHENG_MAX_EXPOSURE_MS`` or an image probe), so these tests pin it via
    the environment with ``is_mock`` cleared, and separately assert that a
    simulated camera is *not* held to it.
    """

    @staticmethod
    def _real_camera(exposure_ms: float) -> MockCamera:
        """A stand-in that claims to be real hardware, so the guard applies."""
        cam = MockCamera()
        cam.is_mock = False
        cam.reset_exposure_time(exposure_ms)
        return cam

    def test_auto_session_exposure_uses_current_ceiling(
        self, runbook: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AO_DAHENG_MAX_EXPOSURE_MS", "0.4")
        args = _args(runbook, tmp_path, exposure_ms=0.0)
        cam = self._real_camera(0.02)
        assert runbook._resolve_exposure_ceiling(cam, args) == 0.4
        assert args.exposure_ms == pytest.approx(0.2)
        assert cam.exposure_time == pytest.approx(0.2)

    def test_readback_is_milliseconds(self) -> None:
        cam = MockCamera()
        cam.reset_exposure_time(0.2)
        assert cam.exposure_time == pytest.approx(0.2), (
            "exposure_time must be ms, not s -- the SDK value is us / 1000"
        )

    def test_unsafe_daheng_exposure_is_rejected(
        self, runbook: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AO_DAHENG_MAX_EXPOSURE_MS", "0.4")
        args = _args(runbook, tmp_path, exposure_ms=1.1)
        with pytest.raises(RuntimeError, match="unsafe Daheng exposure readback"):
            runbook.shoot(
                self._real_camera(1.1), MockSLM(),
                np.zeros((runbook.PANEL_H, runbook.PANEL_W)), args,
            )

    def test_safe_daheng_exposure_is_accepted(
        self, runbook: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AO_DAHENG_MAX_EXPOSURE_MS", "0.4")
        args = _args(runbook, tmp_path, exposure_ms=0.2)
        frame = runbook.shoot(
            self._real_camera(0.2), MockSLM(),
            np.zeros((runbook.PANEL_H, runbook.PANEL_W)), args,
        )
        assert frame.shape == (MockCamera.SIZE, MockCamera.SIZE)

    def test_simulated_camera_is_not_held_to_the_hardware_ceiling(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        """A mock reports whatever it was told, so the ceiling must not apply."""
        args = _args(runbook, tmp_path, exposure_ms=1.1)
        cam = MockCamera()
        cam.reset_exposure_time(1.1)
        assert cam.is_mock is True
        frame = runbook.shoot(
            cam, MockSLM(), np.zeros((runbook.PANEL_H, runbook.PANEL_W)), args
        )
        assert frame.shape == (MockCamera.SIZE, MockCamera.SIZE)


class TestStagesWithMocks:
    """The device-facing code paths, driven without hardware."""

    def test_collect_saves_records_and_offset(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        args = _args(runbook, tmp_path)
        runbook.stage_collect(args, tmp_path)

        assert (tmp_path / "calibration_records.npz").exists()
        assert (tmp_path / "probe_phases.npy").exists(), (
            "Step A needs the model-side probe phases saved"
        )
        probes = np.load(tmp_path / "probe_phases.npy")
        assert probes.shape == (args.probes, args.region, args.region)
        meta = json.loads((tmp_path / "beam_offset.json").read_text(encoding="utf-8"))
        assert meta["pupil_center_panel"] == [960, 600]
        assert meta["collect_disc"] == args.collect_disc

        slm = runbook._created["slm"]
        cam = runbook._created["cam"]
        assert slm.closed, "SLM context manager must close"
        # One flat reference, then a bare AND a defocus frame per probe.
        assert len(slm.shown) == 2 * args.probes + 1
        # Milliseconds, not microseconds: 3.0 ms must not become 3000.
        assert cam.exposures and all(e == 1.1 for e in cam.exposures)

    def test_collect_writes_phase_and_ccd_images(self, runbook: Any, tmp_path: Path) -> None:
        """Every displayed phase and CCD frame must land on disk.

        This is the only artefact that can show *where on the panel* the pupil
        phase landed, which is what a pupil-placement mistake looks like; the
        numbers alone cannot distinguish it.
        """
        args = _args(runbook, tmp_path, probes=2, save_frames=True)
        runbook.stage_collect(args, tmp_path)
        vis = tmp_path / "frames" / "collect"
        assert (vis / "flat_ccd.png").exists()
        for i in range(2):
            for name in (
                f"probe{i:02d}_phase_bare.png",
                f"probe{i:02d}_phase_defocus.png",
                f"probe{i:02d}_ccd_bare.png",
                f"probe{i:02d}_ccd_defocus.png",
            ):
                assert (vis / name).exists(), f"missing {name}"
                assert (vis / name).stat().st_size > 0

    def test_injected_defocus_is_displayed_but_withheld_from_the_model(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        """The defocus must reach the panel and NOT the stored probe phase."""
        defocus = runbook.defocus_panel(1.0, 200, (960, 600))
        assert defocus.shape == (PANEL_H, PANEL_W)
        # Non-zero inside the disc, exactly zero far outside it.
        assert np.abs(defocus[600, 960]) > 0.0
        assert defocus[5, 5] == 0.0
        # Centred on the pupil, so moving the pupil moves the aberration.
        moved = runbook.defocus_panel(1.0, 200, (1000, 480))
        assert not np.array_equal(moved, defocus)

        args = _args(runbook, tmp_path)
        runbook.stage_collect(args, tmp_path)
        probes = np.load(tmp_path / "probe_phases.npy")
        # Stored probes are the bare random phases, so the aberration the run
        # displays is genuinely unknown to Step A.
        assert np.isfinite(probes).all()
        assert abs(float(probes.max())) <= 2 * np.pi + 1e-6
        assert abs(float(probes.min())) >= -1e-6

    def test_collect_rejects_wrong_phase_orientation(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        """phase_to_panel must hand the driver a (H, W) array or the SLM errors."""
        bad = np.zeros((PANEL_W, PANEL_H))  # transposed on purpose
        with pytest.raises(ValueError, match="bad phase shape"):
            MockSLM().create_phase_from_array(bad)

    def test_calibrate_requires_collect_first(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        with pytest.raises(SystemExit, match="collect"):
            runbook.stage_calibrate(_args(runbook, tmp_path), tmp_path)

    def test_shape_requires_geometry(self, runbook: Any, tmp_path: Path) -> None:
        with pytest.raises(SystemExit, match="calibrate"):
            runbook.stage_shape(_args(runbook, tmp_path), tmp_path)

    def test_full_sequence_writes_geometry_and_frames(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        args = _args(runbook, tmp_path)
        runbook.stage_collect(args, tmp_path)
        runbook.stage_calibrate(args, tmp_path)

        geo_path = tmp_path / "bench_geometry.json"
        assert geo_path.exists(), "calibrate must persist the geometry"
        geometry = runbook.geometry_from_json(geo_path.read_text(encoding="utf-8"))
        assert geometry.region == args.region
        assert geometry.correlation <= 1.0

        runbook.stage_shape(args, tmp_path)
        saved = list(tmp_path.glob("hw_*.npy"))
        assert saved, "shape stage must persist the measured frames"
        assert any(p.name.startswith("hw_before_") for p in saved)
        assert any(p.name.startswith("hw_shaped_") for p in saved)
        assert any(p.name.startswith("hw_phase_") for p in saved)


    def test_sweep_writes_standard_recorder_artifacts(self, runbook: Any, tmp_path: Path) -> None:
        """The sweep must land in the repo's standard debug-artefact shape.

        ``save_recorder_debug_artifacts`` keys the pkl by ``_epoch`` and every
        ``scripts/generate_*_report.py`` reads that form, so a hardware sweep can
        be re-rendered offline without re-running the bench.
        """
        import pickle

        args = _args(runbook, tmp_path, save_frames=False)
        runbook.stage_sweep(args, tmp_path)

        debug = runbook.ROOT / "data" / "debug"
        # debug_run_dir() nests a date-stamped dir INSIDE the prefixed one, i.e.
        # debug/model_in_loop_hw_sweep/<stamp>/. The old flat layout was
        # debug/model_in_loop_hw_sweep_<stamp>/, which is what this glob used to
        # match and which no longer exists.
        runs = sorted(
            (p for p in debug.glob("model_in_loop_hw_sweep/*") if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
        )
        assert runs, "no model_in_loop_hw_sweep/<stamp>/ debug dir written"
        pkls = sorted(runs[-1].rglob("*.pkl"))
        assert pkls, f"no pkl under {runs[-1]}"
        with open(pkls[0], "rb") as fh:
            data = pickle.load(fh)
        assert isinstance(data, dict) and data, "pkl must be a {epoch: record} dict"
        epochs = sorted(data)
        assert epochs == list(range(len(epochs))), "epochs must be 0..N-1"
        first = data[epochs[0]]
        # Scalars the fit and the reports rely on. `mode`/`axis` are strings and
        # cannot survive save_recorder_debug_artifacts (it float()-casts every
        # declared scalar), so provenance travels as numeric codes resolved via
        # the sidecar's mapping.
        for key in (
            "peak", "fwhm_px", "centroid_x", "centroid_y", "hollowness",
            "coefficient", "mode_id", "axis_id", "_phase", "_img",
        ):
            assert key in first, f"missing {key}"
        # Raw process data: the displayed phase and the CCD frame it produced.
        assert np.asarray(first["_phase"]).shape == (PANEL_H, PANEL_W)
        assert np.asarray(first["_img"]).ndim == 2
        # Sidecar carries the provenance needed to re-run the fit offline.
        jsons = sorted(runs[-1].rglob("*.json"))
        assert jsons, f"no json sidecar under {runs[-1]}"
        payload = json.loads(jsons[0].read_text(encoding="utf-8"))
        assert payload["pupil_center_panel"] == [960, 600]
        assert "sweep_tilt_rad" in payload and "sweep_astig_rad" in payload
        assert payload["mode_codes"]["defocus"] == 2
        assert payload["axis_codes"]["x"] == 1
        # The first point is the flat reference, and it must decode back to "flat".
        codes = {v: k for k, v in payload["mode_codes"].items()}
        assert codes[int(first["mode_id"])] == "flat"


class TestFocusPreflight:
    """The focus (defocus) compensation preflight stage.

    The 2f bench sits permanently **out of focus**, and a forward model fitted
    on an uncorrected bench predicts a **broader** spot than the hardware
    produces (measured width ratio 1.328, CV bias -0.3009 over 51/51 records
    -- ``report/shape_trials/experiment_summary_20261022.md`` §2).  So the
    Fresnel focus phase must be on the panel for *every* displayed pupil
    phase.

    The hard requirement is the **default**: with the compensation off, the
    panel phase that reaches the SLM must be the very same array it was
    before the stage existed.  That is checked against ``HEAD`` directly
    (``git show HEAD:...``), not against a re-implementation.
    """

    @staticmethod
    def _focus_json(directory: Path, *, focal_mm: float = 1783.5418257111967) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "focus.json"
        path.write_text(
            json.dumps(
                {
                    "focus": {
                        "best_focal_mm": focal_mm,
                        "best_diopter_m1": 1.0 / focal_mm,
                        "gain_vs_flat": 31.36,
                    },
                    "settings": {
                        "center_x": 960,
                        "center_y": 600,
                        "radius": 450,
                        "wavelength": 1064,
                        "slm_number": 1,
                        "cam_type": "daheng",
                        "cam_id": 0,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def _head_runbook(tmp_path: Path) -> Any:
        """The pre-change runbook, straight out of git."""
        import subprocess

        source = subprocess.run(
            ["git", "show", "HEAD:scripts/slm/model_in_loop_hw_runbook.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        path = tmp_path / "head_runbook.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("mil_hw_runbook_head", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def _patch_devices(monkeypatch: pytest.MonkeyPatch, module: Any) -> dict[str, Any]:
        created: dict[str, Any] = {}

        def make_slm(**kwargs: Any) -> MockSLM:
            created["slm"] = MockSLM(**kwargs)
            return created["slm"]

        def make_cam(*args: Any, **kwargs: Any) -> MockCamera:
            created["cam"] = MockCamera(*args, slm=created.get("slm"), **kwargs)
            return created["cam"]

        monkeypatch.setattr(module, "Santec", make_slm)
        monkeypatch.setattr(module, "create_camera", make_cam)
        module._created = created  # type: ignore[attr-defined]
        return created

    def test_collect_is_bit_identical_to_head_when_the_compensation_is_off(
        self, runbook: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The strongest form of "off means off": diff against ``HEAD``."""
        head = self._head_runbook(tmp_path)
        self._patch_devices(monkeypatch, head)
        head_out = tmp_path / "head_out"
        head_out.mkdir()
        head_args = _args(runbook, head_out)
        head.stage_collect(head_args, head_out)
        head_shown = list(head._created["slm"].shown)  # type: ignore[attr-defined]

        out = tmp_path / "new_out"
        out.mkdir()
        args = _args(runbook, out)
        runbook.stage_collect(args, out)
        shown = list(runbook._created["slm"].shown)

        assert len(shown) == len(head_shown) == 2 * args.probes + 1
        for index, (new, old) in enumerate(zip(shown, head_shown, strict=True)):
            assert new.dtype == old.dtype
            assert np.array_equal(new, old), f"frame {index} differs from HEAD"

    def test_sweep_is_bit_identical_to_head_when_the_compensation_is_off(
        self, runbook: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        head = self._head_runbook(tmp_path)
        self._patch_devices(monkeypatch, head)
        head_out = tmp_path / "head_out"
        head_out.mkdir()
        head.stage_sweep(_args(runbook, head_out), head_out)
        head_shown = list(head._created["slm"].shown)  # type: ignore[attr-defined]

        out = tmp_path / "new_out"
        out.mkdir()
        runbook.stage_sweep(_args(runbook, out), out)
        shown = list(runbook._created["slm"].shown)

        assert len(shown) == len(head_shown)
        for index, (new, old) in enumerate(zip(shown, head_shown, strict=True)):
            assert np.array_equal(new, old), f"frame {index} differs from HEAD"

    def test_collect_adds_the_focus_phase_to_every_display(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        focus_dir = tmp_path / "focus"
        self._focus_json(focus_dir)
        out = tmp_path / "run"
        out.mkdir()
        args = _args(
            runbook,
            out,
            focus_dir=str(focus_dir),
            focus_compensation=True,
        )
        runbook.stage_collect(args, out)

        from ao_shaping.tools.kernels.bench_kernels import fresnel_panel

        focus = fresnel_panel(
            1783.5418257111967,
            radius=450,
            pupil_center=(960, 600),
            panel_shape=(PANEL_H, PANEL_W),
            wavelength_nm=1064.0,
        )
        slm = runbook._created["slm"]
        shown = slm.shown
        assert len(shown) == 2 * args.probes + 1

        def gray(phase: np.ndarray) -> np.ndarray:
            return np.clip(
                np.mod(phase, 2 * np.pi) / (2 * np.pi) * 1023, 0, 1023
            ).astype(np.uint16)

        # Flat reference first, then bare + defocus per probe.
        assert np.array_equal(shown[0], gray(focus))
        for index in range(args.probes):
            probe = runbook.probe_phase(args.region, args.seed + index)
            base = runbook.phase_to_panel(probe, args.collect_disc, (960, 600))
            defocus = runbook.defocus_panel(
                args.defocus_rad, args.zernike_radius, (960, 600)
            )
            assert np.array_equal(shown[1 + 2 * index], gray(base + focus))
            assert np.array_equal(
                shown[2 + 2 * index], gray(base + defocus + focus)
            )

    def test_the_evidence_file_is_written_even_when_the_compensation_is_off(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        out = tmp_path / "run"
        out.mkdir()
        runbook.stage_collect(_args(runbook, out), out)
        path = out / "focus_preflight.json"
        assert path.exists(), "the off state must be recorded too"
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["requested"] is False
        assert payload["enabled"] is False
        assert payload["disable_reason"]

    def test_the_evidence_file_records_the_calibration_when_enabled(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        focus_dir = tmp_path / "focus"
        self._focus_json(focus_dir)
        out = tmp_path / "run"
        out.mkdir()
        args = _args(
            runbook, out, focus_dir=str(focus_dir), focus_compensation=True
        )
        runbook.stage_collect(args, out)
        payload = json.loads(
            (out / "focus_preflight.json").read_text(encoding="utf-8")
        )
        assert payload["requested"] is True
        assert payload["enabled"] is True
        assert payload["calibration"]["focal_mm"] == pytest.approx(
            1783.5418257111967
        )
        assert payload["calibration"]["gain_vs_flat"] == pytest.approx(31.36)
        assert payload["overlay_order"] == ["focus", "tilt", "panel"]
        assert payload["focus_phase_stats"]["max_abs_rad"] > 0.0

    def test_a_broken_focus_file_aborts_the_stage(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        focus_dir = tmp_path / "focus"
        focus_dir.mkdir()
        (focus_dir / "focus.json").write_text("{not json", encoding="utf-8")
        out = tmp_path / "run"
        out.mkdir()
        args = _args(
            runbook, out, focus_dir=str(focus_dir), focus_compensation=True
        )
        with pytest.raises(SystemExit, match="焦面补偿前置阶段失败"):
            runbook.stage_collect(args, out)

    def test_requesting_the_compensation_without_evidence_aborts(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        """Silently collecting on an uncorrected bench is the failure this
        stage exists to remove, so it must not be a quiet no-op."""
        out = tmp_path / "run"
        out.mkdir()
        args = _args(runbook, out, focus_compensation=True)
        with pytest.raises(SystemExit, match="焦面补偿被要求但没有生效"):
            runbook.stage_collect(args, out)
        # The evidence is still written, so the operator can see why.
        payload = json.loads(
            (out / "focus_preflight.json").read_text(encoding="utf-8")
        )
        assert payload["requested"] is True
        assert payload["enabled"] is False

    def test_the_de_steer_ramp_is_added_on_top_of_the_focus_phase(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        focus_dir = tmp_path / "focus"
        self._focus_json(focus_dir)
        tilt_map = tmp_path / "axis_map.json"
        shift = 7400.0 / 240
        tilt_map.write_text(
            json.dumps(
                {
                    "axis_map": {
                        "panel_axis_0": {
                            "panel_axis": 0,
                            "camera_axis": 1,
                            "shift_px": shift,
                            "period_px": 240,
                        },
                        "panel_axis_1": {
                            "panel_axis": 1,
                            "camera_axis": 0,
                            "shift_px": -shift,
                            "period_px": 240,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        out = tmp_path / "run"
        out.mkdir()
        args = _args(
            runbook,
            out,
            focus_dir=str(focus_dir),
            focus_compensation=True,
            focus_tilt_map=str(tilt_map),
            focus_tilt_shift="3.5,-2.25",
        )
        runbook.stage_collect(args, out)
        payload = json.loads(
            (out / "focus_preflight.json").read_text(encoding="utf-8")
        )
        assert payload["enabled"] is True
        assert payload["tilt_specs"], "the de-steer ramp must be recorded"
        assert payload["tilt_source"].endswith("axis_map.json")
        assert payload["tilt_phase_stats"]["max_abs_rad"] > 0.0
        # The ramp is a 2*pi-per-period sawtooth, so it is not a constant.
        assert payload["tilt_phase_stats"]["max_abs_rad"] > 1.0
        assert payload["tilt_phase_stats"]["min_rad"] < -1.0
        # The period comes from the measured slope: |slope| / |desired shift|.
        periods = sorted(spec["period_px"] for spec in payload["tilt_specs"])
        assert periods == sorted([round(7400.0 / 2.25), round(7400.0 / 3.5)])


class TestDryRun:
    """The offline self-check must run green with no devices."""

    def test_dry_run_completes(self, runbook: Any, tmp_path: Path,
                               capsys: pytest.CaptureFixture[str]) -> None:
        args = _args(runbook, tmp_path, dry_run=True, region=64, far_field_size=256)
        # Mirror the geometry main() writes for a dry run, then exercise the path.
        from ao_shaping.optimizer.wfless.model_in_loop_shaping import BenchGeometry

        geo = BenchGeometry(
            panel_disc_radius=200, region=64, beam_waist_panel_px=24.0,
            far_field_size=256, camera_px_per_model_px=3.69,
            spot_fwhm_camera_px=12.0, spot_fwhm_model_px=44.0, correlation=0.97,
        )
        (tmp_path / "bench_geometry.json").write_text(
            runbook.geometry_to_json(geo), encoding="utf-8"
        )
        runbook.dry_run(args, tmp_path)
        out = capsys.readouterr().out
        assert "dry-run" in out
        assert "panel placement" in out


# ---------------------------------------------------------------------------
# Retest preflight / plan-only (docs/dev/pupil_b_retest_checklist_20261203.md)
# ---------------------------------------------------------------------------
RETEST_ARGS = (
    "--region", "256", "--far-field-size", "4096", "--collect-disc", "262",
    "--zernike-radius", "262", "--illumination-radius-px", "262",
    "--pupil-center", "1050,712", "--target-cam-px", "40",
    "--shape-iterations", "150", "--weight-uniformity", "0.2",
    "--weight-efficiency", "0.8", "--exposure-ms", "0.08", "--frames", "3",
    "--discard", "3", "--settle-s", "0.5", "--max-wait-s", "6.0",
)


def _retest_args(runbook: Any, tmp_path: Path, **over: Any) -> Any:
    """The checklist §3 run-path namespace, not the stage-test toy geometry."""
    base = dict(
        stage="shape", out=tmp_path, region=256, far_field_size=4096,
        collect_disc=262, zernike_radius=262, illumination_radius_px=262.0,
        pupil_center="1050,712", target_cam_px=40.0, shape_iterations=150,
        weight_uniformity=0.2, weight_efficiency=0.8, exposure_ms=0.08,
        frames=3, discard=3, settle_s=0.5, max_wait_s=6.0,
        cooldown_s=220.0, dry_run=False,
    )
    base.update(over)
    return _args(runbook, tmp_path, **base)


def _write_retest_geometry(runbook: Any, out: Path) -> Path:
    from ao_shaping.optimizer.wfless.model_in_loop_shaping import BenchGeometry

    geo = BenchGeometry(
        panel_disc_radius=262, region=256, beam_waist_panel_px=524.0,
        far_field_size=4096, camera_px_per_model_px=0.9231234723925487,
        spot_fwhm_camera_px=15.52, spot_fwhm_model_px=16.66,
        correlation=0.954,
    )
    path = out / "bench_geometry.json"
    path.write_text(runbook.geometry_to_json(geo), encoding="utf-8")
    return path


def _check(report: dict[str, Any], check_id: str) -> dict[str, Any]:
    return next(check for check in report["checks"] if check["id"] == check_id)


def _forbid_devices(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[str]:
    """Any device open/shoot marks the test failed; returns the call log."""
    calls: list[str] = []

    def boom(name: str) -> Any:
        def fail(*_args: Any, **_kwargs: Any) -> Any:
            calls.append(name)
            raise AssertionError(f"device path {name} must not be reached")
        return fail

    monkeypatch.setattr(module, "Santec", boom("Santec"))
    monkeypatch.setattr(module, "create_camera", boom("create_camera"))
    return calls


class TestRetestPreflight:
    """The offline retest checks: no bench_geometry, consistency, lock, cooldown."""

    def test_missing_geometry_fails_without_devices(
        self, runbook: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _forbid_devices(monkeypatch, runbook)
        exit_code = runbook.main(
            ["--stage", "preflight", "--out", str(tmp_path), *RETEST_ARGS]
        )
        assert exit_code == 2, "a missing bench_geometry.json must not exit 0"
        report = json.loads(
            (tmp_path / "preflight_check.json").read_text(encoding="utf-8")
        )
        assert report["overall"] == "fail"
        assert _check(report, "bench_geometry")["verdict"] == "FAIL"
        assert calls == []

    def test_consistent_geometry_passes(
        self, runbook: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _forbid_devices(monkeypatch, runbook)
        _write_retest_geometry(runbook, tmp_path)
        exit_code = runbook.main(
            ["--stage", "preflight", "--out", str(tmp_path), *RETEST_ARGS]
        )
        assert exit_code == 0
        report = json.loads(
            (tmp_path / "preflight_check.json").read_text(encoding="utf-8")
        )
        assert report["overall"] == "pass"
        assert _check(report, "run_path_consistency")["verdict"] == "PASS"
        assert _check(report, "budget_point")["verdict"] == "PASS"
        assert calls == []

    def test_mismatched_zernike_radius_fails(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        _write_retest_geometry(runbook, tmp_path)
        args = _retest_args(runbook, tmp_path, zernike_radius=999)
        report = runbook.run_preflight(args, tmp_path, strict_geometry=True)
        check = _check(report, "run_path_consistency")
        assert check["verdict"] == "FAIL"
        assert "--zernike-radius 999" in check["detail"]
        assert report["overall"] == "fail"

    def test_held_lock_fails_and_stage_shape_never_opens_devices(
        self, runbook: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_retest_geometry(runbook, tmp_path)
        calls = _forbid_devices(monkeypatch, runbook)
        # A fake holder that is a live pid (the test process): held, not stale.
        (tmp_path / ".device.lock").write_text(
            json.dumps({"pid": os.getpid(), "cmdline": "fake holder"}),
            encoding="utf-8",
        )
        with pytest.raises(SystemExit) as excinfo:
            runbook.stage_shape(_retest_args(runbook, tmp_path), tmp_path)
        assert "preflight FAIL" in str(excinfo.value)
        assert calls == [], "a held lock must abort before any device is opened"
        report = json.loads(
            (tmp_path / "preflight_check.json").read_text(encoding="utf-8")
        )
        assert _check(report, "device_cooldown")["verdict"] == "FAIL"

    def test_cooldown_window(
        self, runbook: Any, tmp_path: Path
    ) -> None:
        from datetime import datetime, timedelta, timezone

        args = _retest_args(runbook, tmp_path)
        missing = runbook.run_preflight(
            args, tmp_path, strict_geometry=False, write=False
        )
        assert _check(missing, "device_cooldown")["verdict"] == "PASS", (
            "no lock/evidence file means idle"
        )

        lock_path = tmp_path / "device_lock.json"
        fresh = datetime.now(timezone.utc) - timedelta(seconds=30)
        lock_path.write_text(
            json.dumps({"lock": {"held": False, "released_utc": fresh.isoformat()}}),
            encoding="utf-8",
        )
        report = runbook.run_preflight(
            args, tmp_path, strict_geometry=False, write=False
        )
        check = _check(report, "device_cooldown")
        assert check["verdict"] == "FAIL"
        assert "wait" in check["detail"]

        old = datetime.now(timezone.utc) - timedelta(seconds=300)
        lock_path.write_text(
            json.dumps({"lock": {"held": False, "released_utc": old.isoformat()}}),
            encoding="utf-8",
        )
        report = runbook.run_preflight(
            args, tmp_path, strict_geometry=False, write=False
        )
        assert _check(report, "device_cooldown")["verdict"] == "PASS"

    def test_bad_weights_fail(self, runbook: Any, tmp_path: Path) -> None:
        _write_retest_geometry(runbook, tmp_path)
        args = _retest_args(
            runbook, tmp_path, weight_uniformity=0.5, weight_efficiency=0.6
        )
        report = runbook.run_preflight(args, tmp_path, strict_geometry=False)
        assert _check(report, "weights")["verdict"] == "FAIL"

    def test_plan_only_prints_command_and_occupancy_without_devices(
        self, runbook: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls = _forbid_devices(monkeypatch, runbook)
        geometry_path = _write_retest_geometry(runbook, tmp_path)
        before = geometry_path.read_bytes()
        exit_code = runbook.main(
            ["--stage", "shape", "--dry-run", "--out", str(tmp_path), *RETEST_ARGS]
        )
        out = capsys.readouterr().out
        assert exit_code == 0
        assert "scripts/slm/model_in_loop_hw_runbook.py --stage shape" in out
        assert "-X utf8" in out
        assert "--weight-uniformity 0.2 --weight-efficiency 0.8" in out
        assert "SLM #1" in out and "shoot" in out
        assert "冷却" in out
        assert "plan-only" in out
        assert calls == [], "plan-only must never open a device"
        assert geometry_path.read_bytes() == before, (
            "plan-only must not overwrite the run-path bench_geometry.json"
        )
