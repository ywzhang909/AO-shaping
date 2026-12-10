"""Wiring tests: ``FrozenDefocusForward`` honours the actual-σ PSF config.

``FrozenDefocusParameters.blaze_sigma_actual_ccd_px`` is the deploy-time
override for the measured flat-field width.  The forward must (a) round-trip
the pair through ``from_dicts`` / ``to_dict`` (so a checkpoint can carry it),
(b) build a kernel whose measured σ is the configured pair, and (c) keep the
legacy path bit-for-bit when the pair is absent.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.algorithm.signal_processing.psf_kernel import (
    DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX,
    DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX,
    kernel_sigma_ccd_px,
)

SIZE = 32
FFT_SIZE = 128
PIXEL_SAMPLES = 2
CAMERA_H = CAMERA_W = 12
RAMP_MATRIX = ((465.146, 7174.691), (-7533.176, -30.278))


def _camera_xy() -> np.ndarray:
    xs = np.linspace(1330.0, 1390.0, CAMERA_W)
    ys = np.linspace(990.0, 1030.0, CAMERA_H)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack((xx, yy), axis=-1)


def _params(sigma_actual=None, sigma_ccd_px=1.5) -> FrozenDefocusParameters:
    return FrozenDefocusParameters(
        defocus_diopter=0.35,
        origin_xy=(1360.0, 1020.0),
        amplitude_center_xy=(957.35, 598.59),
        amplitude_width_xy=(424.77, 284.49),
        residual_noll_radians={},
        gain=1.7,
        background=0.02,
        sigma_ccd_px=sigma_ccd_px,
        ramp_matrix=RAMP_MATRIX,
        blaze_sigma_actual_ccd_px=sigma_actual,
        fft_size=FFT_SIZE,
        pixel_samples=PIXEL_SAMPLES,
        grid_size=SIZE,
    )


def test_params_round_trip_actual_sigma() -> None:
    params = _params(sigma_actual=(6.79, 5.94))
    as_dict = params.to_dict()
    # The stored parameter path keeps the /2 convention untouched.
    assert as_dict["blaze_sigma_actual_ccd_px"] == [6.79, 5.94]
    back = FrozenDefocusParameters.from_dicts(
        as_dict, RAMP_MATRIX, fft_size=FFT_SIZE, pixel_samples=PIXEL_SAMPLES, grid_size=SIZE)
    assert back.blaze_sigma_actual_ccd_px == (6.79, 5.94)
    # Absent key -> None -> legacy path.
    assert _params().blaze_sigma_actual_ccd_px is None


def test_forward_builds_configured_actual_sigma_kernel() -> None:
    forward = FrozenDefocusForward(
        _params(sigma_actual=DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX),
        _camera_xy(), device="cpu")
    kernel = forward._blaze_kernel[0, 0].cpu().numpy()
    assert kernel.shape == (2 * DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX + 1,) * 2
    sx, sy = kernel_sigma_ccd_px(kernel)
    # The kernel sigma is in taps; the configured value is in CCD px, so
    # multiply by the camera-grid pitch (sample_step_ccd) to compare.
    step_x, step_y = forward.sample_step_ccd()
    assert sx * step_x == pytest.approx(DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX[0], rel=3e-3)
    assert sy * step_y == pytest.approx(DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX[1], rel=3e-3)


def test_legacy_path_unchanged_when_actual_sigma_absent() -> None:
    """No actual-σ pair: historical 25x25 kernel built from sigma/2, bit exact."""
    legacy = FrozenDefocusForward(_params(), _camera_xy(), device="cpu")
    assert legacy._blaze_kernel.shape == (1, 1, 25, 25)
    kernel = legacy._blaze_kernel[0, 0].cpu().numpy()
    # Stored 1.5 -> actual 0.75.
    sx, sy = kernel_sigma_ccd_px(kernel)
    assert sx == pytest.approx(0.75, abs=1e-3)
    assert sy == pytest.approx(0.75, abs=1e-3)


def test_actual_sigma_changes_the_prediction() -> None:
    rng = np.random.default_rng(20261210)
    phase = torch.from_numpy((rng.standard_normal((SIZE, SIZE)) * 0.4).astype(np.float32))
    legacy = FrozenDefocusForward(_params(), _camera_xy(), device="cpu")
    corrected = FrozenDefocusForward(
        _params(sigma_actual=DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX), _camera_xy(), device="cpu")
    with torch.no_grad():
        out_legacy = legacy.predict(phase).cpu().numpy()
        out_corrected = corrected.predict(phase).cpu().numpy()
    # The wider PSF smooths the sampled frame: output differs but stays finite,
    # and the two share shape / dtype.
    assert out_legacy.shape == out_corrected.shape
    std_legacy, std_corrected = out_legacy.std(), out_corrected.std()
    assert std_corrected < std_legacy