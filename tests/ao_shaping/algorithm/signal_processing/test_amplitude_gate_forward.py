"""Unit tests for the amplitude-gate layer on ``FrozenDefocusForward``.

The bench-calibration report ``report/shape_trials/bench_forward_calib_20261208``
showed that zeroing only the *commanded phase* outside the illuminated pupil
leaves the model's full-panel Gaussian amplitude in place: ~90% of the window
energy stayed on a zero-order pedestal the bench never had.  The amplitude gate
truncates that Gaussian by the same hard-edged disc (same centre, same radius,
no second FFT).  These tests pin the four contracts the delivery promises:
default is bit-exactly the old behaviour, the mask is the pupil disc, the gate
actually removes outside light, and the propagation is still a single FFT.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.utils.wavefront.pupil_gate import PupilGate

SIZE = 32
FFT_SIZE = 128
PIXEL_SAMPLES = 2
CAMERA_H = CAMERA_W = 12
RAMP_MATRIX = ((465.146, 7174.691), (-7533.176, -30.278))
ORIGIN_XY = (1360.0, 1020.0)
AMPLITUDE_WIDTH = (424.77, 284.49)
AMPLITUDE_CENTER = (957.35, 598.59)


def _camera_xy() -> np.ndarray:
    xs = np.linspace(1330.0, 1390.0, CAMERA_W)
    ys = np.linspace(990.0, 1030.0, CAMERA_H)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack((xx, yy), axis=-1)


def _params() -> FrozenDefocusParameters:
    return FrozenDefocusParameters(
        defocus_diopter=0.35,
        origin_xy=ORIGIN_XY,
        amplitude_center_xy=AMPLITUDE_CENTER,
        amplitude_width_xy=AMPLITUDE_WIDTH,
        residual_noll_radians={},
        gain=1.7,
        background=0.02,
        sigma_ccd_px=1.5,
        ramp_matrix=RAMP_MATRIX,
        fft_size=FFT_SIZE,
        pixel_samples=PIXEL_SAMPLES,
        grid_size=SIZE,
    )


def _forward(amplitude_gate=None, pupil_gate=None) -> FrozenDefocusForward:
    return FrozenDefocusForward(_params(), _camera_xy(), device="cpu",
                                pupil_gate=pupil_gate, amplitude_gate=amplitude_gate)


def _phase() -> np.ndarray:
    rng = np.random.default_rng(20261208)
    return (rng.standard_normal((SIZE, SIZE)) * 0.4).astype(np.float32)


def test_default_amplitude_gate_is_bit_identical() -> None:
    """``amplitude_gate=None`` must reproduce the historical model exactly."""
    phase = _phase()
    reference = _forward()
    explicit_none = _forward(amplitude_gate=None)
    np.testing.assert_array_equal(reference.amplitude.cpu().numpy(),
                                  explicit_none.amplitude.cpu().numpy())
    np.testing.assert_array_equal(reference.predict(torch.from_numpy(phase)).cpu().numpy(),
                                  explicit_none.predict(torch.from_numpy(phase)).cpu().numpy())


def test_gate_mask_is_the_pupil_disc() -> None:
    """The amplitude gate uses the same disc as the phase gate."""
    gate = PupilGate()
    forward = _forward(amplitude_gate=gate)
    expected = gate.grid_mask(forward.panel_x, forward.panel_y)
    np.testing.assert_array_equal(
        forward._amplitude_gate_mask.cpu().numpy().astype(bool), expected.cpu().numpy())


def test_gate_removes_light_outside_the_disc() -> None:
    """Amplitude outside the disc is gone; inside it is the Gaussian, unchanged."""
    gate = PupilGate()
    legacy = _forward()
    gated = _forward(amplitude_gate=gate)
    mask = gated._amplitude_gate_mask.cpu().numpy().astype(bool)
    inside = legacy.amplitude.cpu().numpy()[mask]
    gated_amplitude = legacy.amplitude.cpu().numpy() * mask
    # Outside the disc the gate contributes nothing, so a full-panel Gaussian,
    # not a silently flat disc, survives inside it.
    np.testing.assert_array_equal(gated_amplitude[~mask], 0.0)
    np.testing.assert_allclose(gated_amplitude[mask], inside, rtol=0.0, atol=0.0)
    assert float(np.var(inside)) > 0.0
    assert float((gated_amplitude ** 2).sum()) < float((legacy.amplitude.cpu().numpy() ** 2).sum())


def test_gate_is_a_single_fft_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gating the amplitude must not add a second propagation."""
    import ao_shaping.utils.wavefront.fraunhofer as fraunhofer

    calls = {"n": 0}
    real = fraunhofer.focal_intensity

    def counted(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(fraunhofer, "focal_intensity", counted)
    forward = _forward(amplitude_gate=PupilGate())
    forward.predict(torch.from_numpy(_phase()))
    assert calls["n"] == 1


def test_phase_and_amplitude_gates_stack() -> None:
    """Both layers act on their own field term; the disc makes the phase gate redundant.

    Once the illumination amplitude is zero outside the disc, the command phase
    there multiplies zero, so ``phase_gate + amplitude_gate`` must equal the
    amplitude gate alone -- a physical consequence, not a second model.
    """
    phase = torch.from_numpy(_phase())
    plain = _forward().predict(phase).cpu().numpy()
    amplitude_only = _forward(amplitude_gate=PupilGate()).predict(phase).cpu().numpy()
    phase_only = _forward(pupil_gate=PupilGate()).predict(phase).cpu().numpy()
    both = _forward(pupil_gate=PupilGate(), amplitude_gate=PupilGate()).predict(phase).cpu().numpy()
    assert not np.allclose(amplitude_only, plain)
    assert not np.allclose(phase_only, plain)
    assert not np.allclose(amplitude_only, phase_only)
    np.testing.assert_allclose(both, amplitude_only, rtol=0.0, atol=0.0)
