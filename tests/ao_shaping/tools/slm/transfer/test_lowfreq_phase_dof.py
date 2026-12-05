"""Low-frequency command-phase contrast DOF (default off).

The fitter and the frozen forward share one structural term on the commanded
phase: ``phase' = phase + (g - 1) * (lowpass_sigma(phase) - mean(...))``, applied
before the panel layout.  These tests pin the four properties the change claims:

* **default off and byte-preserving** -- ``g == 1`` is the identity fast path
  (the helper returns the *same* object) and a fitter / frozen model at ``g = 1``
  reproduces the model built without the DOF at all, ``np.array_equal``;
* **semantics** -- ``g != 1`` changes the prediction, in the fitter and the
  frozen forward alike, and the gradient reaches the fitted raw gain;
* **serialisation** -- ``to_dict`` / ``from_dicts`` / ``load_frozen_parameters``
  round-trip both new keys, and an old payload defaults to ``1.0`` / ``12.0``;
* **export** -- ``fit_loss`` writes both keys into ``result.json`` parameters,
  which is what promotes them into ``frozen_parameters.json``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

# --- same synthetic geometry as test_physical_forward_layout_equivalence -----
RAMP_MATRIX = ((465.146, 7174.691), (-7533.176, -30.278))
ORIGIN_XY = (1360.0, 1020.0)
AMPLITUDE_CENTER = (960.0, 600.0)
AMPLITUDE_WIDTH = (260.0, 260.0)
DEFOCUS_DIOPTER = 0.35
GRID = 64
FFT_SIZE = 128
SIGMA = 6.0  # panel px; small so the 64-grid command stays cheap in the test


def _camera_xy() -> np.ndarray:
    xs = np.linspace(1330.0, 1390.0, 8)
    ys = np.linspace(985.0, 1035.0, 6)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([xx, yy], axis=-1)


def _command(seed: int = 20261203) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((2, GRID, GRID)) * np.pi).astype(np.float32)


def _params(**overrides):
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusParameters,
    )

    fields = dict(
        defocus_diopter=DEFOCUS_DIOPTER, origin_xy=ORIGIN_XY,
        amplitude_center_xy=AMPLITUDE_CENTER, amplitude_width_xy=AMPLITUDE_WIDTH,
        residual_noll_radians={}, gain=1.0, background=0.0, sigma_ccd_px=0.0,
        ramp_matrix=RAMP_MATRIX, fft_size=FFT_SIZE, pixel_samples=1, grid_size=GRID,
    )
    fields.update(overrides)
    return FrozenDefocusParameters(**fields)


def _frozen(**overrides):
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
    )

    return FrozenDefocusForward(_params(**overrides), _camera_xy(), device="cpu")


def _fitter(*, learn_lowfreq=False, lowfreq_gain_init=1.0):
    from ao_shaping.algorithm.signal_processing.physical_forward_fit import (
        PhysicalForwardFit,
    )

    command = _command()
    images = np.zeros((command.shape[0], 6, 8), dtype=np.float32)
    train = np.ones_like(images, dtype=bool)
    return PhysicalForwardFit(
        command, images, _camera_xy(), RAMP_MATRIX, DEFOCUS_DIOPTER, train,
        AMPLITUDE_CENTER, initial_defocus=DEFOCUS_DIOPTER, fft_size=FFT_SIZE,
        pixel_samples=1, grid_size=GRID, learn_lowfreq=learn_lowfreq,
        lowfreq_sigma_panel_px=SIGMA, lowfreq_gain_init=lowfreq_gain_init,
    )


def test_helper_gain_one_is_the_identity_object():
    from ao_shaping.algorithm.signal_processing.defocus_forward_core import (
        lowfreq_phase_contrast,
    )

    phase = torch.as_tensor(_command())
    assert lowfreq_phase_contrast(torch, phase, SIGMA, 1.0) is phase
    assert lowfreq_phase_contrast(torch, phase, 0.0, 0.5) is phase

    # And the term is band-limited: changing the slow component only.
    changed = lowfreq_phase_contrast(torch, phase, SIGMA, 0.5)
    assert not torch.equal(changed, phase)
    assert torch.isfinite(changed).all()
    # The delta is exactly (g - 1) * zero-mean lowpass(phase), nothing else.
    kernel_radius = int(np.ceil(3.0 * SIGMA))
    coords = torch.arange(-kernel_radius, kernel_radius + 1, dtype=phase.dtype)
    kernel = torch.exp(-0.5 * (coords / SIGMA) ** 2)
    kernel = kernel / kernel.sum()
    padded = torch.nn.functional.pad(phase.unsqueeze(1), (kernel_radius,) * 4, mode="replicate")
    low = torch.nn.functional.conv2d(padded, kernel.view(1, 1, -1, 1))
    low = torch.nn.functional.conv2d(low, kernel.view(1, 1, 1, -1)).squeeze(1)
    low = low - low.mean(dim=(1, 2), keepdim=True)
    assert torch.allclose(changed - phase, -0.5 * low, atol=1e-5)


def test_fitter_gain_one_matches_the_disabled_model():
    off = _fitter()
    on = _fitter(learn_lowfreq=True, lowfreq_gain_init=1.0)
    assert on.lowfreq_raw is not None
    assert on.lowfreq_gain_value() == pytest.approx(1.0, abs=1e-7)
    assert np.array_equal(off.prediction().detach().numpy(),
                          on.prediction().detach().numpy())


def test_fitter_gain_other_than_one_changes_prediction_and_trains():
    off = _fitter()
    on = _fitter(learn_lowfreq=True, lowfreq_gain_init=0.5)
    prediction = on.prediction()
    assert prediction.shape == off.prediction().shape
    assert not np.allclose(prediction.detach().numpy(), off.prediction().detach().numpy())

    prediction.mean().backward()
    assert on.lowfreq_raw.grad is not None
    assert torch.isfinite(on.lowfreq_raw.grad).all()
    assert float(on.lowfreq_raw.grad.abs()) > 0.0


def test_frozen_gain_one_matches_default_and_gain_moves_prediction():
    phase = torch.as_tensor(_command())
    default = _frozen().predict(phase)
    explicit = _frozen(lowfreq_gain=1.0).predict(phase)
    assert np.array_equal(default.numpy(), explicit.numpy())

    moved = _frozen(lowfreq_gain=0.5, lowfreq_sigma_panel_px=SIGMA).predict(phase)
    assert moved.shape == default.shape
    assert not np.allclose(moved.numpy(), default.numpy())

    # A single (h, w) phase takes the same term through the batch wrapper.
    single = _frozen(lowfreq_gain=0.5, lowfreq_sigma_panel_px=SIGMA).predict(phase[0])
    assert not np.allclose(single.numpy(), default[0].numpy())


def test_parameters_roundtrip_and_old_payload_defaults(tmp_path):
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusParameters,
        load_frozen_parameters,
    )

    params = _params(lowfreq_gain=0.62, lowfreq_sigma_panel_px=9.5)
    payload = params.to_dict()
    assert payload["lowfreq_gain"] == pytest.approx(0.62)
    assert payload["lowfreq_sigma_panel_px"] == pytest.approx(9.5)

    loaded = FrozenDefocusParameters.from_dicts(payload, RAMP_MATRIX,
                                                fft_size=FFT_SIZE, pixel_samples=1,
                                                grid_size=GRID)
    assert loaded.lowfreq_gain == pytest.approx(0.62)
    assert loaded.lowfreq_sigma_panel_px == pytest.approx(9.5)
    # effective_parameters() must keep the extension fields.
    effective = loaded.effective_parameters()
    assert effective.lowfreq_gain == pytest.approx(0.62)

    old_payload = {k: v for k, v in payload.items()
                   if k not in ("lowfreq_gain", "lowfreq_sigma_panel_px")}
    old = FrozenDefocusParameters.from_dicts(old_payload, RAMP_MATRIX,
                                             fft_size=FFT_SIZE, pixel_samples=1,
                                             grid_size=GRID)
    assert old.lowfreq_gain == 1.0
    assert old.lowfreq_sigma_panel_px == 12.0

    # Standalone checkpoint round-trip through load_frozen_parameters.
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "frozen_parameters.json").write_text(json.dumps(payload), encoding="utf-8")
    reread = load_frozen_parameters(checkpoint)
    assert reread.lowfreq_gain == pytest.approx(0.62)
    assert reread.lowfreq_sigma_panel_px == pytest.approx(9.5)

    # Values are validated.
    with pytest.raises(ValueError):
        replace(params, lowfreq_gain=0.0)
    with pytest.raises(ValueError):
        replace(params, lowfreq_sigma_panel_px=-1.0)


@pytest.fixture
def synthetic_capture(tmp_path):
    from ao_shaping.tools.slm.transfer.simulation import generate_dataset

    dataset = tmp_path / "synthetic"
    checkpoint = generate_dataset(dataset, power=1.0, count=6)
    return dataset, Path(checkpoint)


def test_fit_loss_exports_lowfreq_keys(synthetic_capture):
    from ao_shaping.tools.slm.transfer.fit import build_fit_model, fit_loss

    dataset, checkpoint = synthetic_capture
    comps = build_fit_model(dataset, checkpoint, span=120, device="cpu",
                            learn_lowfreq=True, lowfreq_sigma_panel_px=SIGMA,
                            lowfreq_gain_init=0.5)
    _, entry, _ = fit_loss(comps.model, comps, "exposure", 0)
    parameters = entry["parameters"]
    assert parameters["lowfreq_gain"] == pytest.approx(0.5, abs=1e-5)
    assert parameters["lowfreq_sigma_panel_px"] == pytest.approx(SIGMA)


def test_fit_checkpoint_writes_lowfreq_keys(synthetic_capture):
    from ao_shaping.tools.slm.transfer.fit import fit

    dataset, checkpoint = synthetic_capture
    out = dataset / "fit_lowfreq_out"
    fit(SimpleNamespace(
        dataset=dataset, checkpoint=checkpoint, out=out, span=120,
        iterations=2, adaptation="full", device="cpu", radiometry="exposure",
        learn_lowfreq=True, lowfreq_sigma=SIGMA, lowfreq_init=0.5,
    ))
    params = json.loads((out / "frozen_parameters.json").read_text(encoding="utf-8"))
    assert params["lowfreq_gain"] == pytest.approx(0.5, abs=1e-3)
    assert params["lowfreq_sigma_panel_px"] == pytest.approx(SIGMA)
