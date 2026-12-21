"""Offline tests for the differentiable forward model and discriminative fit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "phase_retrieval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))

from ml.phase_retrieval import diff_forward as forward
from scripts.phase_retrieval import differentiable_forward_20261221 as recorder
from scripts.phase_retrieval import frozen_probe_phases as probes


def _small_constants(grid: int = 32, crop_side: int = 96) -> dict[str, torch.Tensor]:
    constants = forward.precompute(grid=grid, crop_side=crop_side)
    constants.pop("amplitude")
    return {key: value.to(torch.float64) for key, value in constants.items()}


def test_forward_matches_numpy_float64() -> None:
    check = recorder.numeric_check(probes.known_phases())
    assert check["passed"], check
    assert all(
        entry["relative_max_abs"] < recorder.NUMERIC_REL_TOL
        for entry in check["probes"].values()
    )


def test_gradient_reaches_phase() -> None:
    constants = _small_constants()
    phase = torch.as_tensor(
        probes.known_phases()["zern"][:32, :32].copy(), dtype=torch.float64
    )
    target = forward.far_field_intensity(
        phase.detach() + 0.1, crop_side=96, grid=32, **constants
    )
    phase.requires_grad_(True)
    loss = ((forward.far_field_intensity(phase, crop_side=96, grid=32, **constants) - target) ** 2).sum()
    # The target is built from a different phase, so the gradient is non-zero.
    loss.backward()
    assert phase.grad is not None
    assert torch.isfinite(phase.grad).all()
    assert float(phase.grad.abs().max()) > 0.0


def test_zero_phase_and_random_phase_are_finite() -> None:
    constants = _small_constants()
    for phase in (
        torch.zeros((32, 32), dtype=torch.float64),
        torch.randn((32, 32), dtype=torch.float64, generator=torch.Generator().manual_seed(3)),
    ):
        output = forward.far_field_intensity(
            phase, crop_side=96, grid=32, **constants
        )
        assert output.shape == (32, 32)
        assert torch.isfinite(output).all()
        assert float(output.min()) >= 0.0


def test_zero_amplitude_pupil_gives_zero_field() -> None:
    constants = _small_constants()
    amplitude = torch.zeros((32, 32), dtype=torch.float64)
    args = {key: value for key, value in constants.items() if key != "amplitude"}
    output = forward.far_field_intensity(
        torch.randn(32, 32, dtype=torch.float64),
        amplitude=amplitude,
        crop_side=96,
        grid=32,
        **args,
    )
    assert torch.isfinite(output).all()
    assert float(output.max()) == 0.0


def test_resample_matrix_placement() -> None:
    weights = forward.linear_resample_matrix(10, 5, dtype=torch.float64)
    assert weights.shape == (5, 10)
    np.testing.assert_allclose(weights.sum(dim=1).numpy(), np.ones(5), atol=1e-12)
    # output centre 0 sits at input -0.5 -> half of inputs 0 and 1.
    np.testing.assert_allclose(weights[0].numpy()[:4], [0.5, 0.5, 0.0, 0.0], atol=1e-12)
    with pytest.raises(ValueError):
        forward.linear_resample_matrix(0, 5)


def test_far_field_rejects_bad_shapes() -> None:
    constants = _small_constants()
    args = {key: value for key, value in constants.items() if key != "amplitude"}
    with pytest.raises(ValueError):
        forward.far_field_intensity(torch.zeros(32), **args)
    with pytest.raises(ValueError):
        forward.far_field_intensity(
            torch.zeros((32, 32), dtype=torch.float64),
            amplitude=torch.zeros((16, 16), dtype=torch.float64),
            **args,
        )
