"""Offline tests for the extracted beam-extent sweep (panel/beam_extent).

``sweep_axis`` was split out of the Click command so the GUI can call the
measurement directly -- it is the probe the model-in-loop geometry warning names
when its two focal-scale routes disagree. These tests pin the edge rule that
the split had to preserve, because that rule is what makes the number usable:

* the edge is where ``rel`` stops falling (the *last* index still above the
  fully-randomised floor), not the first point that dropped;
* ``edge_px`` is a far edge from the panel origin, so ``radius_px`` is an upper
  bound rather than a radius.

The devices are stubbed: ``Santec`` and ``create_camera`` are replaced, so no
hardware and no SDK import happens.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ao_shaping.tools.slm.panel import beam_extent as be


class _StubSLM:
    """Records the displayed phase and reports the panel half-plane it covered."""

    def __init__(self, *a: Any, **k: Any) -> None:
        self.displayed: list[np.ndarray] = []

    def __enter__(self) -> "_StubSLM":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _StubCamera:
    """Camera stub: peak falls with how much of the beam is still un-randomised."""

    def __init__(self, profile: list[float] | None = None) -> None:
        self.profile = profile
        self.flat_rel = 1.0
        self.current_ms = 0.0
        self.n_calls = 0

    def __enter__(self) -> "_StubCamera":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def reset_exposure_time(self, ms: float) -> float:
        self.current_ms = float(ms)
        return self.current_ms

    def get_numpy_image(self, n_sample: int = 1) -> np.ndarray:
        self.n_calls += 1
        peak = 200
        if self.profile is not None:
            idx = min(self.n_calls - 1, len(self.profile) - 1)
            peak = max(1, int(200 * self.profile[idx]))
        frame = np.zeros((64, 64), dtype=np.uint8)
        frame[32, 32] = peak
        return frame

    def next_rel(self) -> float:
        """The ``rel`` value the next frame will score, or 0.0 on a dark bench.

        ``core_fraction`` is a disc-energy ratio, so a stub that divides by the
        flat peak does not reproduce it. This drives the sweep's *scoring* seam
        directly, which is what the edge rule actually reads.
        """
        if self.profile is None:
            return 1.0
        # n_calls was already incremented by the display this score belongs to.
        idx = min(self.n_calls - 1, len(self.profile) - 1)
        return self.profile[idx]


@pytest.fixture
def stub_devices(monkeypatch):
    """Replace Santec / create_camera so no SDK import or device access happens."""
    slm = _StubSLM()
    cam = _StubCamera()
    monkeypatch.setattr(
        "ao_shaping.drivers.slm.santec.Santec", lambda *a, **k: slm
    )
    monkeypatch.setattr(
        "ao_shaping.drivers.ccd.common.create_camera", lambda *a, **k: cam
    )
    # Deterministic scoring: the flat reference scores 1.0, and each swept frame
    # scores whatever the stub camera says next. Both stubs record the acquisition
    # keywords, so the fixed-budget policy is observable (see
    # TestAcquisitionPolicy) without a device.
    monkeypatch.setattr(
        be, "measure_flat_reference",
        lambda cam, slm, n_frames, panel_shape, **kwargs: (
            np.full((64, 64), 200, dtype=np.uint8),
            type("F", (), {
                "centroid_x": 32.0, "centroid_y": 32.0, "peak": 200.0,
                "as_row": staticmethod(lambda: "flat"),
            })(),
        ),
    )
    def _score(img, cx, cy, r):
        # n_calls == 0 means this is the flat reference, not a swept frame.
        return cam.flat_rel if not cam.n_calls else cam.next_rel()

    monkeypatch.setattr(be, "core_fraction", _score)
    monkeypatch.setattr(
        be, "display_and_average",
        lambda cam, slm, phase, n_frames, **kwargs: cam.get_numpy_image(),
    )
    return slm, cam


def _run(**over: Any) -> be.BeamExtentResult:
    kwargs: dict[str, Any] = {
        "axis": "x",
        "steps": 8,
        "frames": 1,
        "repeats": 1,
        "core_radius": 8.0,
        "seed": 2024,
        "slm_number": 1,
        "slm_wavelength": 1064,
        "cam_type": "daheng",
        "cam_id": 0,
        "exposure_ms": 0.1,
    }
    kwargs.update(over)
    return be.sweep_axis(**kwargs)


class TestEdgeRule:
    def test_edge_is_where_the_response_stops_falling(self, stub_devices) -> None:
        """rel falls to a floor and stays there; the edge is the last step before it."""
        profile = [1.0, 1.0, 0.95, 0.9, 0.7, 0.5, 0.5, 0.5]
        stub_devices[1].profile = profile
        result = _run(steps=8)
        assert result.profile_rel[0] == pytest.approx(1.0)
        assert result.floor_rel == pytest.approx(0.5)
        # argmin of the profile: the global minimum (0.5) first occurs at
        # index 5, exactly where the fall pinned.
        assert result.edge_px == result.positions_px[5]

    def test_a_monotonic_fall_reports_the_last_step(
        self, stub_devices
    ) -> None:
        """A profile that never flattens still yields a usable far edge."""
        profile = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
        stub_devices[1].profile = profile
        result = _run(steps=8)
        assert result.edge_px == result.positions_px[-1]


class TestCentreFreeWidth:
    """Radius from the fall's own width — no ``panel_locate`` in the loop.

    The measured 2026-10-17 x profile is the reference case: it produced 180 px
    when the centre was subtracted and 300 px for a different centre, while its
    fall width says ~330 px on its own.
    """

    # positions 120..1920 step 120; rel holds ~1, falls, then pins at 0.48
    MEASURED_X = (
        [0.99, 1.0, 1.0, 0.99, 0.97, 0.92, 0.84, 0.72,
         0.61, 0.52, 0.49, 0.48, 0.48, 0.48, 0.48, 0.49],
        120,
    )

    def test_the_measured_profile_yields_about_330_px(self, stub_devices) -> None:
        profile, step = self.MEASURED_X
        stub_devices[1].profile = profile
        result = _run(steps=16)
        assert result.radius_px == pytest.approx(330, abs=2 * step)
        assert result.centre_px == pytest.approx(990, abs=step)

    def test_the_width_needs_no_centre_at_all(self, stub_devices) -> None:
        """The whole point: two centres must give the same radius."""
        profile, _ = self.MEASURED_X
        stub_devices[1].profile = profile
        result = _run(steps=16)
        width = result.fall_hi_px - result.fall_lo_px
        assert result.radius_px == pytest.approx(width / 2.0)

    def test_onset_ignores_the_non_monotonic_first_points(
        self, stub_devices
    ) -> None:
        """One random draw per point makes the head of a scan noisy; a tight
        threshold would latch onto it and report a radius far too large."""
        profile, _ = self.MEASURED_X
        noisy = [1.0, 0.985, 1.0, 1.0] + profile[4:]
        stub_devices[1].n_calls = 0
        stub_devices[1].profile = noisy
        noisy_result = _run(steps=16)
        stub_devices[1].n_calls = 0
        stub_devices[1].profile = profile
        clean_result = _run(steps=16)
        assert noisy_result.radius_px == clean_result.radius_px

    ### 2026-12-02 real-scan regression: two band rules failed on this data.
    ### floor*1.10 fired mid-fall on x (rel 0.791 at 960, descent ended 1320);
    ### floor*1.01 latched on a noise touch at y=862 (rel 0.7402) while the
    ### true floor is at 975. The edge is the first occurrence of the global
    ### minimum, and the plateau after it never creates a new low.
    DEC_X_PROFILE = (
        [1.0232, 0.997, 1.0299, 1.0232, 1.0356, 1.0374, 1.0081, 1.0274,
         1.0308, 1.0277, 1.0167, 0.995, 0.9568, 0.8726, 0.8301, 0.791,
         0.7672, 0.7668, 0.7505, 0.7513, 0.7421, 0.7301, 0.7398, 0.7637,
         0.7368, 0.7361, 0.7358, 0.7358, 0.7399, 0.7322, 0.7492, 0.7403],
        [60, 120, 180, 240, 300, 360, 420, 480, 540, 600, 660, 720,
         780, 840, 900, 960, 1020, 1080, 1140, 1200, 1260, 1320, 1380,
         1440, 1500, 1560, 1620, 1680, 1740, 1800, 1860, 1920],
    )
    DEC_Y_PROFILE = (
        [1.0519, 1.0247, 1.0283, 1.0309, 1.0399, 1.0208, 1.0284, 1.0244,
         1.0176, 1.0184, 0.9884, 0.9663, 0.9444, 0.9044, 0.8878, 0.8415,
         0.8005, 0.7917, 0.7828, 0.7585, 0.7572, 0.7438, 0.7402, 0.7475,
         0.7446, 0.7342, 0.736, 0.7383, 0.7354, 0.7391, 0.7416, 0.7458],
        [37, 75, 112, 150, 187, 225, 262, 300, 337, 375, 412, 450,
         487, 525, 562, 600, 637, 675, 712, 750, 787, 825, 862, 900,
         937, 975, 1012, 1050, 1087, 1125, 1162, 1200],
    )

    def test_december_measured_edge_is_the_first_global_min(
        self, stub_devices
    ) -> None:
        for axis, (profile, positions) in (
            ("x", self.DEC_X_PROFILE), ("y", self.DEC_Y_PROFILE),
        ):
            stub_devices[1].n_calls = 0
            stub_devices[1].profile = profile
            result = _run(axis=axis, steps=32)
            assert result.positions_px == tuple(positions)
            edge_idx = int(np.argmin(profile))
            assert result.edge_px == positions[edge_idx]
            assert min(profile[edge_idx + 1:]) >= min(profile)

    def test_the_uncertainty_is_one_step(self, stub_devices) -> None:
        profile, step = self.MEASURED_X
        stub_devices[1].profile = profile
        result = _run(steps=16)
        assert result.step_px == pytest.approx(step)

    def test_decide_profile_matches_december_measurement(self) -> None:
        """The pure rule scores the stored December scan identically."""
        profile, positions = self.DEC_X_PROFILE
        x = be.decide_profile("x", positions, profile)
        assert x["edge_px"] == 1320
        assert x["radius_px"] == 270
        assert x["centre_px"] == 1050.0
        assert x["fall_lo_px"] == 780

        profile, positions = self.DEC_Y_PROFILE
        y = be.decide_profile("y", positions, profile)
        assert y["edge_px"] == 975
        assert y["radius_px"] == 262
        assert y["centre_px"] == 712.5
        assert y["fall_lo_px"] == 450


class TestAxisHandling:
    def test_x_and_y_use_different_panel_spans(self, stub_devices) -> None:
        stub_devices[1].profile = [1.0] * 4 + [0.5] * 4
        x = _run(axis="x", steps=8)
        y = _run(axis="y", steps=8)
        assert x.positions_px[-1] == pytest.approx(1920, abs=1)
        assert y.positions_px[-1] == pytest.approx(1200, abs=1)

    def test_flat_centroid_is_carried_through(self, stub_devices) -> None:
        stub_devices[1].profile = [1.0] * 4 + [0.5] * 4
        result = _run(steps=8)
        assert result.flat_centroid == (32.0, 32.0)


class TestFailureModes:
    def test_a_dark_bench_raises_instead_of_scoring_noise(
        self, stub_devices
    ) -> None:
        """The first beam-extent run of 2026-10-17 hit exactly this: the camera was
        disconnected, every frame was flat noise, and the tool printed a confident
        'extent ends near 120 px'. It must refuse instead."""
        cam = stub_devices[1]
        cam.flat_rel = 0.0
        cam.profile = [0.0] * 8
        with pytest.raises(RuntimeError, match="not reaching the camera"):
            _run(steps=8)


class TestResultShape:
    def test_fields_are_plain_data(self, stub_devices) -> None:
        """The GUI renders these straight into st.success / st.caption."""
        stub_devices[1].profile = [1.0] * 4 + [0.5] * 4
        result = _run(steps=8)
        assert isinstance(result.axis, str)
        assert isinstance(result.edge_px, int)
        assert isinstance(result.radius_px, int)
        assert isinstance(result.profile_rel, tuple)
        assert isinstance(result.positions_px, tuple)
        assert len(result.profile_rel) == len(result.positions_px)
        assert result.axis == "x"


class TestAcquisitionPolicy:
    """Every write goes through the fixed frame budget, not the settle gate.

    The gate waits on peak **and centroid** **and** width agreeing; this probe
    reads ``core_fraction`` at a *frozen* centroid, so a moving centroid is
    irrelevant to the answer while it holds the gate shut. Measured 2026-10-24:
    61 writes, 8.1 s each, every one of them ``settled=False (timeout)``.
    """

    def test_every_write_uses_the_fixed_budget_policy(self, monkeypatch) -> None:
        slm = _StubSLM()
        cam = _StubCamera(profile=[1.0] * 8)
        seen: list[dict] = []

        monkeypatch.setattr(
            "ao_shaping.drivers.slm.santec.Santec", lambda *a, **k: slm
        )
        monkeypatch.setattr(
            "ao_shaping.drivers.ccd.common.create_camera", lambda *a, **k: cam
        )

        def _flat(cam, slm, n_frames, panel_shape, **kwargs):
            seen.append(dict(kwargs, n_frames=n_frames))
            return np.full((64, 64), 200, dtype=np.uint8), type("F", (), {
                "centroid_x": 32.0, "centroid_y": 32.0, "peak": 200.0,
                "as_row": staticmethod(lambda: "flat"),
            })()

        def _sweep(cam, slm, phase, n_frames, **kwargs):
            seen.append(dict(kwargs, n_frames=n_frames))
            return cam.get_numpy_image()

        monkeypatch.setattr(be, "measure_flat_reference", _flat)
        monkeypatch.setattr(be, "display_and_average", _sweep)
        monkeypatch.setattr(be, "core_fraction", lambda img, cx, cy, r: 1.0)

        # frames=2 must not lower the budget below the measured 7.
        _run(steps=3, frames=2)

        assert len(seen) == 4  # one flat reference + three boundary positions
        for call in seen:
            policy = call["policy"]
            assert policy.mode == "frames"
            assert policy.n_discard == 2
            assert policy.n_frames == 7
            assert policy.combine == "median"
            # The driver's own flip estimate replaces the unconditional 0.5 s
            # sleep; the min-wait floor plus the 2 discarded frames cover it.
            assert call["wait_time_s"] is None


_SCRIPT_PATH = (
    Path(__file__).resolve().parents[4]
    / "scripts" / "slm" / "measure_illumination_pupil_20261202.py"
)
_SCRIPT_MODULE = "measure_illumination_pupil_recompute_under_test"


def _load_pupil_script() -> Any:
    """Import the runbook script by path without importing any hardware module."""
    spec = importlib.util.spec_from_file_location(_SCRIPT_MODULE, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before executing: the script's ``from __future__`` annotations and
    # any dataclasses need their module present in sys.modules.
    sys.modules[_SCRIPT_MODULE] = module
    spec.loader.exec_module(module)
    return module


class TestRecomputeMode:
    def test_recompute_reads_stored_profiles_without_touching_the_source(
        self, tmp_path: Path
    ) -> None:
        module = _load_pupil_script()
        x_profile, x_positions = TestCentreFreeWidth.DEC_X_PROFILE
        y_profile, y_positions = TestCentreFreeWidth.DEC_Y_PROFILE
        evidence = {
            "created": "2026-12-02T22:50:47",
            "verdict": {"radius_px": 90, "span_px": 180.0},
            "axes": {
                "x": {
                    "step_px": 60.0,
                    "positions_px": x_positions,
                    "profile_rel": x_profile,
                },
                "y": {
                    "step_px": 37.5,
                    "positions_px": y_positions,
                    "profile_rel": y_profile,
                },
            },
        }
        src = tmp_path / "illumination_pupil_fixture.json"
        src.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        before = src.read_bytes()

        out_dir = tmp_path / "derived"
        args = argparse.Namespace(
            recompute=str(src),
            recompute_out=str(out_dir),
            sweep_out="data/model_in_loop_hw_pupil_20261202",
        )
        assert module._recompute(args) == 0

        assert src.read_bytes() == before
        written = sorted(out_dir.glob("derived_verdict_*.json"))
        assert len(written) == 1
        payload = json.loads(written[0].read_text(encoding="utf-8"))
        assert payload["verdict"]["radius_px"] == 262
        assert payload["derived_from"] == str(src.resolve())
        assert payload["source_verdict"] == evidence["verdict"]
        for axis in ("x", "y"):
            assert payload["axes"][axis]["positions_px"] == evidence["axes"][axis][
                "positions_px"
            ]
