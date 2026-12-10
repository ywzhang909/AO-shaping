"""Tests for the pupil gate factory from bench geometry and the energy ledger.

The ruling bench quantity is the hard-edge illuminated aperture
``aperture_radius_panel_px`` (262 px on the 2026-12-02/12-08 geometry); the
older schema's ``panel_disc_radius`` is the fallback.  Neither JSON carries a
centre, so the factory pins the default centre (1050, 712.5).  The energy
ledger is the *record-keeping* half of the gate: what fraction of a commanded
phase sits on light vs outside the measured pupil.
"""
from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.pupil_gate_geometry import (
    amplitude_gate_from_geometry,
    gate_energy_ledger,
    gate_radius_px,
    gates_from_bench_geometry,
    pupil_gate_from_geometry,
)
from ao_shaping.utils.wavefront.pupil_gate import (
    DEFAULT_PUPIL_CENTRE_PX,
    PupilGate,
    PupilResidual,
    pupil_residual,
)

SWEEP_GEOMETRY = {
    "panel_disc_radius": 262,
    "region": 256,
    "aperture_radius_panel_px": 262.0,
    "beam_waist_panel_px": 262.0,
    "method": "sweep",
}
LEGACY_GEOMETRY = {
    "panel_disc_radius": 262,
    "region": 256,
    "beam_waist_panel_px": 524.0,
    "method": "speckle",
}


def test_gate_radius_prefers_aperture_field() -> None:
    assert gate_radius_px(SWEEP_GEOMETRY) == 262.0


def test_gate_radius_falls_back_to_panel_disc() -> None:
    assert gate_radius_px(LEGACY_GEOMETRY) == 262.0


def test_gate_radius_rejects_empty_geometry() -> None:
    with pytest.raises(ValueError, match="aperture_radius_panel_px"):
        gate_radius_px({"region": 256})


def test_factory_builds_gate_from_sweep_geometry() -> None:
    gate = pupil_gate_from_geometry(SWEEP_GEOMETRY)
    assert gate.radius_px == 262.0
    assert gate.centre_xy_px == DEFAULT_PUPIL_CENTRE_PX
    assert gate.panel_shape == (1200, 1920)
    # ~9% of the panel area is the illuminated disc (report §2.2).
    assert gate.area_fraction() == pytest.approx(0.094, abs=1e-3)


def test_gates_pair_share_one_disc() -> None:
    gate, amplitude = gates_from_bench_geometry(SWEEP_GEOMETRY)
    assert amplitude.radius_px == gate.radius_px == 262.0
    assert amplitude.centre_xy_px == gate.centre_xy_px
    # Two distinct instances: the forward mutates neither, but a shared object
    # would silently couple the command gate and the amplitude gate.
    assert gate is not amplitude


def test_amplitude_gate_has_same_disc() -> None:
    gate = pupil_gate_from_geometry(LEGACY_GEOMETRY)
    amplitude = amplitude_gate_from_geometry(LEGACY_GEOMETRY)
    assert gate.radius_px == amplitude.radius_px
    np.testing.assert_array_equal(gate.mask(), amplitude.mask())


def test_energy_ledger_sums_and_fractions() -> None:
    rng = np.random.default_rng(20261210)
    panel = (80, 80)
    gate = PupilGate(centre_xy_px=(40.0, 40.0), radius_px=20.0, panel_shape=panel)
    phase = rng.standard_normal(panel)
    residual = pupil_residual(phase, gate)
    # Sum of the two ledgers is the whole command (wrapped).
    wrapped = np.mod(phase, 2 * np.pi)
    assert residual.phase_energy_inside_rad2 + residual.phase_energy_outside_rad2 == pytest.approx(
        float(np.sum(wrapped ** 2)))

    ledger = gate_energy_ledger(phase, gate)
    assert ledger["phase_energy_inside_rad2"] == pytest.approx(residual.phase_energy_inside_rad2)
    assert ledger["phase_energy_outside_rad2"] == pytest.approx(residual.phase_energy_outside_rad2)
    total = residual.phase_energy_inside_rad2 + residual.phase_energy_outside_rad2
    assert ledger["phase_energy_fraction_inside"] == pytest.approx(
        residual.phase_energy_inside_rad2 / total)
    assert ledger["discarded_fraction"] == pytest.approx(residual.discarded_fraction)


def test_energy_ledger_backward_compatible_construction() -> None:
    """Existing positional construction (5 fields) still works; ledger defaults."""
    panel = (10, 10)
    residual = pupil_residual(np.zeros(panel), PupilGate(centre_xy_px=(5.0, 5.0), radius_px=3.0,
                                                         panel_shape=panel))
    # Positional dataclass construction with the original 5 fields:
    legacy = PupilResidual(residual.phase_rms_inside_rad, residual.phase_rms_outside_rad,
                           residual.wrapped_inside_rad, residual.wrapped_outside_rad,
                           residual.discarded_fraction)
    assert legacy.phase_energy_inside_rad2 == 0.0
    assert legacy.phase_energy_outside_rad2 == 0.0