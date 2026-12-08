"""Unit tests for the illuminated-pupil gate layer (2026-12-08 bench calib)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ao_shaping.utils.wavefront.pupil_gate import PupilGate, pupil_residual
from ao_shaping.utils.wavefront.phase_unwrap import wrap


def test_mask_area_matches_disc() -> None:
    gate = PupilGate(centre_xy_px=(5.0, 5.0), radius_px=2.5, panel_shape=(11, 11))
    mask = gate.mask()
    yy, xx = np.mgrid[0:11, 0:11]
    expected = (xx - 5.0) ** 2 + (yy - 5.0) ** 2 <= 2.5 ** 2
    np.testing.assert_array_equal(mask, expected)
    assert gate.area_fraction() == pytest.approx(float(expected.mean()))


def test_apply_keeps_inside_and_drops_outside() -> None:
    gate = PupilGate(centre_xy_px=(2.0, 2.0), radius_px=1.0, panel_shape=(5, 5))
    phase = np.full((5, 5), 0.3)
    out = gate.apply(phase, piston_rad=0.0)
    assert out[2, 2] == pytest.approx(0.3)  # centre unchanged
    assert out[0, 0] == pytest.approx(0.0)  # outside -> piston


def test_apply_wraps_outside_piston() -> None:
    gate = PupilGate(centre_xy_px=(2.0, 2.0), radius_px=1.0, panel_shape=(5, 5))
    phase = np.ones((5, 5)) * 0.3
    out = gate.apply(phase, piston_rad=2 * np.pi + 0.5)
    assert (out >= 0.0).all() and (out < 2 * np.pi).all()
    assert out[0, 0] == pytest.approx(0.5)  # wrapped piston


def test_total_phase_grid_is_identity_times_mask() -> None:
    gate = PupilGate(centre_xy_px=(4.0, 4.0), radius_px=3.0)
    grid_size = 8
    # Grid nodes at c * 5, r * 5 panel px (pitch 5 in the frozen forward).
    panel_x = torch.arange(grid_size, dtype=torch.float64) * 5.0
    panel_y = torch.arange(grid_size, dtype=torch.float64) * 5.0
    total = torch.arange(grid_size * grid_size, dtype=torch.float64).reshape(grid_size, grid_size)
    out = gate.total_phase_grid(torch, total, panel_x, panel_y, grid_size)
    expected = total * torch.as_tensor(
        gate.grid_mask(panel_x.numpy(), panel_y.numpy()), dtype=torch.float64
    )
    torch.testing.assert_close(out, expected)


def test_pupil_residual_recomposes() -> None:
    gate = PupilGate(centre_xy_px=(2.0, 2.0), radius_px=1.0, panel_shape=(5, 5))
    phase = np.linspace(0.0, 5.0, 25).reshape(5, 5)
    residual = pupil_residual(phase, gate, piston_rad=0.0)
    wrapped = np.asarray(wrap(phase))
    kept = gate.apply(phase, piston_rad=0.0)
    recomposed = np.asarray(wrap(kept + residual.wrapped_outside_rad))
    np.testing.assert_allclose(recomposed, wrapped, atol=1e-12)
    expected_discarded = float(np.sum(np.where(~gate.mask(), wrapped, 0.0) ** 2)) / float(
        np.sum(wrapped ** 2)
    )
    assert residual.discarded_fraction == pytest.approx(expected_discarded)
