# -*- coding: utf-8 -*-
"""Phase B compatibility: the default-off correction fields must not change the
frozen forward's behaviour versus the pre-Phase-B checkpoint format.

The Phase B candidates (phase_sign, command_panel_layout, phase_gain,
registration_scale, sigma_ccd_px, pupil_gate) are all default-off.  A checkpoint
written before Phase B carries none of these keys (``phase_sign`` /
``phase_sign_scope`` in particular), and ``load_frozen_parameters`` must keep
interpreting it exactly as before.  These tests prove that an old-format
checkpoint loads to the same defaults and predicts bit-identically to a model
built with those defaults made explicit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
    load_frozen_parameters,
)

# --- same synthetic geometry as test_defocus_forward_registration.py ---
SIZE = 16
FFT_SIZE = 64
PIXEL_SAMPLES = 2
CAMERA_H = CAMERA_W = 12
RAMP_MATRIX = ((465.146, 7174.691), (-7533.176, -30.278))
ORIGIN_XY = (1360.0, 1020.0)
AMPLITUDE_WIDTH = (260.00006103515625, 260.00006103515625)
AMPLITUDE_CENTER = (960.0, 600.0)
DEFOCUS_DIOPTER = 0.35
GAIN = 1.7
BACKGROUND = 0.02
SIGMA_CCD_PX = 1.5


def _camera_xy() -> np.ndarray:
    xs = np.linspace(1330.0, 1390.0, CAMERA_W)
    ys = np.linspace(990.0, 1030.0, CAMERA_H)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack((xx, yy), axis=-1)


def _phases() -> np.ndarray:
    rng = np.random.default_rng(20261025)
    return (rng.standard_normal((2, SIZE, SIZE)) * 0.4).astype(np.float32)


def _json_payload(phase_sign: float | None = None) -> dict:
    """A ``frozen_parameters.json``-shaped dict (JSON key names, not field names).

    ``phase_sign``/``phase_sign_scope`` are only included when requested, so the
    default call simulates the pre-Phase-B format.
    """
    payload = {
        "defocus_diopter": DEFOCUS_DIOPTER,
        "origin": list(ORIGIN_XY),
        "amplitude_center": list(AMPLITUDE_CENTER),
        "amplitude_width": list(AMPLITUDE_WIDTH),
        "residual_noll_radians": {},
        "gain": GAIN,
        "background": BACKGROUND,
        "sigma_ccd_px": SIGMA_CCD_PX,
        "ramp_matrix": [list(r) for r in RAMP_MATRIX],
        "grid_size": SIZE,
        "fft_size": FFT_SIZE,
        "pixel_samples": PIXEL_SAMPLES,
    }
    if phase_sign is not None:
        payload["phase_sign"] = phase_sign
        payload["phase_sign_scope"] = "command"
    return payload


def _predict(params: FrozenDefocusParameters) -> np.ndarray:
    import torch
    forward = FrozenDefocusForward(params, _camera_xy(), device="cpu")
    with torch.no_grad():
        return forward.predict(torch.tensor(_phases(), dtype=torch.float32)).numpy()


def test_old_checkpoint_loads_to_default_off_values(tmp_path: Path) -> None:
    """A pre-Phase-B checkpoint (no phase_sign key) loads to the defaults."""
    ckpt = tmp_path / "frozen_parameters.json"
    ckpt.write_text(json.dumps(_json_payload()), encoding="utf-8")

    loaded = load_frozen_parameters(ckpt)
    assert loaded.phase_sign == 1.0
    assert loaded.phase_sign_scope == "command"
    assert loaded.command_panel_layout == "control_grid"
    assert loaded.phase_gain == 1.0
    assert loaded.registration_scale == 1.0


def test_default_off_fields_do_not_change_prediction() -> None:
    """Old-format load and explicit defaults predict bit-identically."""
    loaded = FrozenDefocusParameters.from_dicts(
        _json_payload(), RAMP_MATRIX,
        fft_size=FFT_SIZE, pixel_samples=PIXEL_SAMPLES, grid_size=SIZE)
    explicit = FrozenDefocusParameters.from_dicts(
        _json_payload(phase_sign=1.0), RAMP_MATRIX,
        fft_size=FFT_SIZE, pixel_samples=PIXEL_SAMPLES, grid_size=SIZE)
    a = _predict(loaded)
    b = _predict(explicit)
    assert a.shape == b.shape
    assert float(np.max(np.abs(a - b))) == 0.0
    assert np.array_equal(a, b)


def test_phase_sign_round_trip_is_self_describing(tmp_path: Path) -> None:
    """phase_sign / phase_sign_scope survive the checkpoint write and read."""
    ckpt = tmp_path / "frozen_parameters.json"
    ckpt.write_text(json.dumps(_json_payload()), encoding="utf-8")
    loaded = load_frozen_parameters(ckpt)
    assert loaded.phase_sign == 1.0
    assert loaded.phase_sign_scope == "command"
    # Explicit -1 also round-trips.
    ckpt.write_text(json.dumps(_json_payload(phase_sign=-1.0)), encoding="utf-8")
    loaded_neg = load_frozen_parameters(ckpt)
    assert loaded_neg.phase_sign == -1.0
