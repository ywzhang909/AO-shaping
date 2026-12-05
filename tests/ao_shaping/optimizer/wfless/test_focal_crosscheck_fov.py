"""FOV focal-scale cross-check regression (2026-12-03).

The FOV route must report camera px per *model px*. The old form divided by
the whole camera FOV (2592 * camera_pixel_m), which gives camera px per FFT
frame and inflated the ratio by far_field_size/2592 = 1.58x on this bench:
it read 1.42 against the ramp route's 0.92 (35% apart) for the same scale.

Both numbers below come from the 2026-12-02 sweep; no device is touched.
"""
from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.optimizer.wfless.model_in_loop_shaping import _fov_ratio_cross_check, _tilt_physical_cross_check
from ao_shaping.utils.slm.bench_constants import LASER_WAVELENGTH_M, SLM_PITCH_M

A = 128
FAR_FIELD_SIZE = 4096
APERTURE_M = 262 * SLM_PITCH_M
CAMERA_PIXEL_M = 2.2e-6
FOCAL_LENGTH_M = 0.125
RAMP_SCALE = 7739.0
MODEL_TO_PANEL = 524.0 / 256.0


def _fov_ratio(ramp: float) -> float:
    return _fov_ratio_cross_check(
        ramp,
        "ramp sweep",
        a=A,
        far_field_size=FAR_FIELD_SIZE,
        aperture_m=APERTURE_M,
        camera_pixel_m=CAMERA_PIXEL_M,
        focal_length_m=FOCAL_LENGTH_M,
        wavelength_m=LASER_WAVELENGTH_M,
    )


def test_fov_route_reports_camera_px_per_model_px() -> None:
    """One far-field sample per model px: p_fft / camera_pixel_m."""
    model_pitch_m = APERTURE_M / A
    p_fft = LASER_WAVELENGTH_M * FOCAL_LENGTH_M / (FAR_FIELD_SIZE * model_pitch_m)
    assert _fov_ratio(0.9231) == pytest.approx(p_fft / CAMERA_PIXEL_M, rel=1e-12)


def test_fov_route_agrees_with_ramp_on_measured_bench() -> None:
    """The two independent routes must now agree to within 5%, not 35%."""
    ramp = RAMP_SCALE / (MODEL_TO_PANEL * FAR_FIELD_SIZE)
    assert ramp == pytest.approx(0.9231, rel=0.01)
    assert _fov_ratio(ramp) == pytest.approx(ramp, rel=0.05)


def _physical_tilt_slope() -> float:
    """The predicted tilt slope the cross-check compares against."""
    return (
        FOCAL_LENGTH_M
        * LASER_WAVELENGTH_M
        / (np.pi * APERTURE_M * CAMERA_PIXEL_M)
    )


def test_out_of_band_tilt_recommends_corrected_scale() -> None:
    """A tilt slope outside 0.4-1.6x the physical prediction must return a
    concrete corrected focal scale (not just a warning), reconstructed by
    substituting the physical prediction for the corrupted measurement."""
    k_pred = _physical_tilt_slope()
    k_tilt = 0.13 * k_pred  # measured tilt, deliberately outside the credible band
    measured_scale = 0.9231
    ratio, implied_aperture_mm, recommended = _tilt_physical_cross_check(
        k_tilt,
        measured_scale,
        aperture_m=APERTURE_M,
        camera_pixel_m=CAMERA_PIXEL_M,
        focal_length_m=FOCAL_LENGTH_M,
        wavelength_m=LASER_WAVELENGTH_M,
    )
    assert ratio == pytest.approx(0.13, rel=1e-6)
    # Corrected scale = measured scale x (k_pred / k_tilt) = measured / 0.13.
    assert recommended == pytest.approx(measured_scale / 0.13, rel=1e-6)
    assert recommended != measured_scale
    # Back-solved aperture exceeds the panel short side (9.6 mm): corrupted.
    assert implied_aperture_mm > 9.6


def test_in_band_tilt_keeps_the_measured_scale() -> None:
    """When the tilt slope is credible, the recommendation equals the measured
    scale -- no correction is fabricated."""
    k_tilt = _physical_tilt_slope()
    measured_scale = 0.9231
    ratio, _, recommended = _tilt_physical_cross_check(
        k_tilt,
        measured_scale,
        aperture_m=APERTURE_M,
        camera_pixel_m=CAMERA_PIXEL_M,
        focal_length_m=FOCAL_LENGTH_M,
        wavelength_m=LASER_WAVELENGTH_M,
    )
    assert ratio == pytest.approx(1.0, rel=1e-6)
    assert recommended == pytest.approx(measured_scale)
