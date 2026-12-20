"""Offline guards for the 2026-12-20 diagnostic-only scan-window extension.

No device is opened: ``Santec``/``create_camera`` and the acquisition helpers
are stubbed.  The frozen full-panel default must stay bit-identical; the new
window is only for the not-yet-approved d2 discrimination measurements.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ao_shaping.tools.slm.panel import beam_extent as be

_ROOT = Path(__file__).resolve().parents[4]
_SCRIPT = _ROOT / "scripts" / "slm" / "measure_illumination_pupil_20261202.py"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("mip_diag_window", _SCRIPT)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _StubSLM:
    def __enter__(self) -> "_StubSLM":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _StubCam:
    def __enter__(self) -> "_StubCam":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def reset_exposure_time(self, _ms: float) -> None:
        return None


def _stub_acquisition(monkeypatch: pytest.MonkeyPatch, *, steps: int) -> None:
    """Make ``core_fraction`` report the swept boundary position from the mask."""

    import ao_shaping.drivers.ccd.common as ccd_common
    import ao_shaping.drivers.slm.santec as santec_mod

    monkeypatch.setattr(santec_mod, "Santec", lambda **_: _StubSLM())
    monkeypatch.setattr(ccd_common, "create_camera", lambda *_a, **_k: _StubCam())
    monkeypatch.setattr(
        be, "measure_flat_reference",
        lambda cam, slm, n_frames, panel_shape, **kw: (
            None,
            type("F", (), {
                "centroid_x": 10.0, "centroid_y": 10.0, "peak": 100.0,
                "as_row": staticmethod(lambda: "flat"),
            })(),
        ),
    )
    # Derive the reported fraction from ``phase`` in display_and_average so the
    # profile is deterministic without touching a camera.
    def fake_display(cam: Any, slm: Any, phase: Any, **kw: Any) -> None:
        be._last_mask = phase  # type: ignore[attr-defined]
        return None

    be._last_mask = None  # type: ignore[attr-defined]

    def fake_core(img: Any, cx: float, cy: float, r: float) -> float:
        mask = getattr(be, "_last_mask", None)
        return 1.0 if mask is None else float((mask != 0).mean())

    monkeypatch.setattr(be, "display_and_average", fake_display)
    monkeypatch.setattr(be, "core_fraction", fake_core)


def _sweep(**over: Any) -> be.BeamExtentResult:
    kwargs: dict[str, Any] = {
        "axis": "x", "steps": 8, "frames": 1, "repeats": 1,
        "core_radius": 8.0, "seed": 2024, "slm_number": 1,
        "slm_wavelength": 1064, "cam_type": "daheng", "cam_id": 0,
        "exposure_ms": 0.1,
    }
    kwargs.update(over)
    return be.sweep_axis(**kwargs)


class TestWindowGuards:
    def test_default_keeps_full_panel_positions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _stub_acquisition(monkeypatch, steps=8)
        result = _sweep()
        assert result.positions_px == (240, 480, 720, 960, 1200, 1440, 1680, 1920)
        assert result.sweep_window is None

    @pytest.mark.parametrize("lo,hi", [
        ((0, 0), (1920, 1200)),
        ((300, 200), (1620, 1000)),
    ])
    def test_valid_window_is_recorded_and_positions_are_inside(
        self, monkeypatch: pytest.MonkeyPatch,
        lo: tuple[int, int], hi: tuple[int, int],
    ) -> None:
        _stub_acquisition(monkeypatch, steps=8)
        result = _sweep(window_lo=lo, window_hi=hi)
        assert result.sweep_window == (lo[0], lo[1], hi[0], hi[1])
        assert result.positions_px[0] == int(lo[0] + (hi[0] - lo[0]) / 8)
        assert result.positions_px[-1] == hi[0]

    @pytest.mark.parametrize("lo,hi", [
        ((-1, 0), (1000, 1000)),
        ((0, 0), (1921, 1000)),
        ((400, 0), (300, 1000)),
        ((0, 700), (1000, 600)),
        ((0, 0), (255, 1000)),
        ((0, 0), (1000, 100)),
    ])
    def test_out_of_panel_or_too_small_window_raises(
        self, monkeypatch: pytest.MonkeyPatch,
        lo: tuple[int, int], hi: tuple[int, int],
    ) -> None:
        _stub_acquisition(monkeypatch, steps=8)
        with pytest.raises(ValueError):
            _sweep(window_lo=lo, window_hi=hi)

    @pytest.mark.parametrize("steps", [31, 257, 0])
    def test_resolve_steps_rejects_out_of_range(self, steps: int) -> None:
        with pytest.raises(ValueError, match="steps must be within"):
            be.resolve_steps(steps)

    @pytest.mark.parametrize("steps", [32, 64, 256])
    def test_resolve_steps_accepts_bounds(self, steps: int) -> None:
        assert be.resolve_steps(steps) == steps

    def test_window_randomises_only_inside_window(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pixels outside the window must keep zero phase (frozen full-panel
        default is checked separately, but a window run has to clip both axes)."""
        _stub_acquisition(monkeypatch, steps=8)
        result = _sweep(window_lo=(300, 200), window_hi=(1620, 1000))
        phase = be._last_mask  # type: ignore[attr-defined]  (the random phase array)
        assert phase is not None
        nonzero = phase != 0.0
        # last boundary is the window's far edge, so everything inside is set
        rows = np.nonzero(nonzero.any(axis=1))[0]
        cols = np.nonzero(nonzero.any(axis=0))[0]
        assert (rows.min(), rows.max()) == (200, 999)
        assert (cols.min(), cols.max()) == (300, 1619)
        assert result.sweep_window == (300, 200, 1620, 1000)

    def test_default_mask_is_full_panel(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _stub_acquisition(monkeypatch, steps=8)
        _sweep()
        phase = be._last_mask  # type: ignore[attr-defined]
        assert phase is not None
        nonzero = phase != 0.0
        # full panel: every pixel has been randomised by the last boundary
        assert nonzero.all()

    def test_steps_64_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _stub_acquisition(monkeypatch, steps=64)
        result = _sweep(steps=64)
        assert len(result.positions_px) == 64
        assert result.step_px == pytest.approx(1920 / 64)


class TestWindowSetGuard:
    def test_disjoint_windows_pass(self) -> None:
        resolved = be.validate_scan_windows(
            [((0, 0), (640, 1200)), ((640, 0), (1280, 1200))], (1200, 1920)
        )
        assert len(resolved) == 2

    def test_overlapping_windows_rejected(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            be.validate_scan_windows(
                [((0, 0), (700, 1200)), ((640, 0), (1280, 1200))], (1200, 1920)
            )

    def test_full_panel_plus_window_rejected(self) -> None:
        with pytest.raises(ValueError, match="full-panel"):
            be.validate_scan_windows([(None, None), ((0, 0), (640, 1200))], (1200, 1920))


class TestScriptArgGuards:
    @pytest.mark.parametrize("argv", [
        ["--steps", "31", "--plan-only"],
        ["--steps", "257", "--plan-only"],
        ["--window-lo", "1.5,0", "--plan-only"],
        ["--window-hi", "1", "--plan-only"],
        # A pair is required, and an out-of-panel / too-small window must fail
        # at argument time, before any device would open.
        ["--window-lo", "300,200", "--plan-only"],
        ["--window-lo", "300,200", "--window-hi", "100,900", "--plan-only"],
        ["--window-lo", "0,0", "--window-hi", "200,1000", "--plan-only"],
    ])
    def test_argparse_rejects_bad_values(self, argv: list[str]) -> None:
        mod = _load_script()
        with pytest.raises(SystemExit) as exc:
            mod.main(argv)
        assert exc.value.code == 2

    def test_steps_64_and_window_parse(self) -> None:
        mod = _load_script()
        # --plan-only with --radius-px avoids every device path.
        rc = mod.main([
            "--steps", "64", "--window-lo", "300,200", "--window-hi", "1620,1000",
            "--radius-px", "225", "--plan-only",
        ])
        assert rc == 0
