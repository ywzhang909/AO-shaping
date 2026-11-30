from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.utils.wavefront.pattern_helper import PatternHelper
from ao_shaping.utils.wavefront.phase_unwrap import (
    PhaseUnwrapper,
    UnwrapStrategy,
    default_quality_map,
    herraez_unreliability,
    herraez_unwrap,
    unwrap_1d,
    unwrap2,
    unwrap_phase,
    wrap,
    wls_unwrap,
)

GRID = np.arange(48, dtype=np.float64)
YY, XX = np.meshgrid(GRID, GRID, indexing="ij")
TRUE_PHASE = 0.06 * XX + 0.03 * YY + 0.02 * np.sin(XX / 5.0)
WRAPPED = wrap(TRUE_PHASE)
NOISY_PATCH = (slice(18, 26), slice(18, 26))


def _noisy_wrapped() -> np.ndarray:
    rng = np.random.default_rng(0)
    noisy = WRAPPED.copy()
    noisy[NOISY_PATCH] = wrap(noisy[NOISY_PATCH] + rng.normal(0.0, 1.2, (8, 8)))
    return noisy


def _aligned_mse(actual: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    offset = float(np.mean(actual[mask] - reference[mask]))
    return float(np.mean((actual[mask] - offset - reference[mask]) ** 2))


def test_wls_recovers_smooth_phase_and_reports_fit_residual() -> None:
    result, err = wls_unwrap(WRAPPED, return_err=True)

    assert result.shape == WRAPPED.shape
    assert np.allclose(
        result - result[0, 0], TRUE_PHASE - TRUE_PHASE[0, 0], atol=0.01
    )
    assert err == pytest.approx(0.0, abs=1e-3)


def test_wls_does_not_force_integer_offsets_under_noise() -> None:
    noisy = _noisy_wrapped()
    result, err = wls_unwrap(noisy, return_err=True)
    residual = np.mod(result - noisy + np.pi, 2 * np.pi) - np.pi

    assert err > 0.0
    assert not np.allclose(residual, 0.0, atol=1e-3)


def test_wls_quality_weights_limit_error_spread() -> None:
    noisy = _noisy_wrapped()
    quality = np.ones_like(noisy)
    quality[NOISY_PATCH] = 1e-3
    clean = np.ones(noisy.shape, dtype=np.bool_)
    clean[NOISY_PATCH] = False

    weighted, _ = wls_unwrap(noisy, quality, return_err=True)
    unweighted, _ = wls_unwrap(noisy, return_err=True)

    assert _aligned_mse(weighted, TRUE_PHASE, clean) < _aligned_mse(
        unweighted, TRUE_PHASE, clean
    )


def test_unwrap2_forces_integer_offsets_and_keeps_far_field_clean() -> None:
    noisy = _noisy_wrapped()
    quality = np.ones_like(noisy)
    quality[NOISY_PATCH] = 0.05
    result, err = unwrap2(noisy, quality, return_err=True)
    residual = np.mod(result - noisy + np.pi, 2 * np.pi) - np.pi

    assert err == pytest.approx(0.0, abs=1e-10)
    assert np.allclose(residual, 0.0, atol=1e-10)

    far = np.ones(noisy.shape, dtype=np.bool_)
    far[18 - 4 : 26 + 4, 18 - 4 : 26 + 4] = False
    assert _aligned_mse(result, TRUE_PHASE, far) < 0.01


def test_unwrap2_recovers_noise_free_ramp() -> None:
    result = unwrap2(WRAPPED)
    assert np.allclose(result - result[0, 0], TRUE_PHASE - TRUE_PHASE[0, 0], atol=0.01)


def test_default_quality_map_marks_noisy_patch_as_low_quality() -> None:
    quality = default_quality_map(_noisy_wrapped())
    clean = np.ones(quality.shape, dtype=np.bool_)
    clean[NOISY_PATCH] = False

    assert quality.shape == WRAPPED.shape
    assert np.all(np.isfinite(quality)) and np.all(quality >= 0.0)
    assert quality[clean].mean() > quality[NOISY_PATCH].mean()


def test_unwrap_1d_handles_stacks_and_oversized_steps() -> None:
    samples = np.linspace(0.0, 12 * np.pi, 200)
    line = unwrap_1d(wrap(samples))
    assert np.allclose(line, samples, atol=1e-10)

    stack = np.stack([wrap(samples), wrap(samples) + 1.0])
    assert np.allclose(unwrap_1d(stack, axis=1)[1], line + 1.0, atol=1e-10)

    # A step above pi is read as a negative jump: every later sample drifts.
    jump = unwrap_1d(np.array([0.0, 3.5, 3.6]))
    assert jump[1] == pytest.approx(3.5 - 2 * np.pi, abs=1e-10)
    assert jump[2] == pytest.approx(3.6 - 2 * np.pi, abs=1e-10)


def test_unwrap_phase_exposes_new_strategies_without_breaking_default() -> None:
    legacy = unwrap_phase(WRAPPED)
    wls, wls_err = unwrap_phase(WRAPPED, strategy="wls", return_err=True)
    unwrap2_result, unwrap2_err = unwrap_phase(
        WRAPPED, strategy="unwrap2", return_err=True
    )
    one_d, one_d_err = unwrap_phase(WRAPPED, strategy="one_d", return_err=True)

    assert isinstance(legacy, np.ndarray) and legacy.shape == WRAPPED.shape
    assert np.allclose(wls - wls[0, 0], TRUE_PHASE - TRUE_PHASE[0, 0], atol=0.01)
    assert wls_err == pytest.approx(0.0, abs=1e-3)
    assert unwrap2_err == pytest.approx(0.0, abs=1e-10)
    assert one_d_err == pytest.approx(0.0, abs=1e-10)
    assert one_d.shape == WRAPPED.shape


def test_phase_unwrapper_dispatches_new_enum_strategies() -> None:
    for strategy, expected in (
        (UnwrapStrategy.WEIGHTED_LEAST_SQUARES, wls_unwrap(WRAPPED)),
        (UnwrapStrategy.UNWRAP2, unwrap2(WRAPPED)),
        (UnwrapStrategy.ONE_D, unwrap_1d(WRAPPED)),
    ):
        unwrapper = PhaseUnwrapper(resolution=WRAPPED.shape, strategy=strategy)
        assert np.allclose(unwrapper.unwrap(WRAPPED), expected)


@pytest.mark.parametrize(
    "call",
    [
        lambda: wls_unwrap(np.zeros(4)),
        lambda: wls_unwrap(WRAPPED, np.ones((4, 4))),
        lambda: unwrap2(WRAPPED, np.zeros_like(WRAPPED)),
        lambda: herraez_unwrap(np.zeros(4)),
        lambda: herraez_unwrap(WRAPPED, np.ones((4, 4))),
        lambda: herraez_unwrap(WRAPPED, np.full_like(WRAPPED, np.nan)),
    ],
)
def test_new_methods_reject_invalid_inputs(call) -> None:
    with pytest.raises(ValueError):
        call()


def test_herraez_recovers_multi_wrap_ramp_and_reports_zero_err() -> None:
    # Several 2-pi wrap lines per row: catches lost integer offsets along the
    # weighted union-find path (a compressed node must inherit all ancestors).
    grid = np.arange(32, dtype=np.float64)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    true_phase = 2.5 * xx + 0.01 * yy
    result, err = herraez_unwrap(wrap(true_phase), return_err=True)

    assert np.allclose(
        result - result[0, 0], true_phase - true_phase[0, 0], atol=1e-9
    )
    assert err == pytest.approx(0.0, abs=1e-10)
    counts = np.rint((result - wrap(true_phase)) / (2 * np.pi))
    assert np.allclose(result - wrap(true_phase), 2 * np.pi * counts, atol=1e-10)


def test_herraez_reliability_flags_noisy_patch() -> None:
    noisy = _noisy_wrapped()
    unreliability = herraez_unreliability(noisy)
    clean = np.ones(unreliability.shape, dtype=np.bool_)
    clean[NOISY_PATCH] = False
    # Border pixels carry the sentinel because their second differences are
    # undefined, so compare only well inside the array.
    clean[:2, :] = clean[-2:, :] = False
    clean[:, :2] = clean[:, -2:] = False

    assert unreliability.shape == noisy.shape
    assert np.all(np.isfinite(unreliability))
    assert unreliability[clean].mean() < unreliability[NOISY_PATCH].mean()


def test_herraez_quality_map_only_changes_growth_order() -> None:
    noisy = _noisy_wrapped()
    quality = np.ones_like(noisy)
    quality[NOISY_PATCH] = 1e-3
    guided, guided_err = herraez_unwrap(noisy, quality, return_err=True)
    plain, plain_err = herraez_unwrap(noisy, return_err=True)

    assert guided_err == pytest.approx(0.0, abs=1e-10)
    assert plain_err == pytest.approx(0.0, abs=1e-10)
    assert not np.allclose(guided[NOISY_PATCH], plain[NOISY_PATCH])

    far = np.ones(noisy.shape, dtype=np.bool_)
    far[14:30, 14:30] = False
    assert _aligned_mse(guided, TRUE_PHASE, far) < 0.01
    assert _aligned_mse(plain, TRUE_PHASE, far) < 0.01


def test_herraez_unwraps_generated_slm_panel_phase() -> None:
    """Real SLM-panel phase from PatternHelper, wrapped then unwrapped again."""
    helper = PatternHelper((64, 64), bits=10)
    true_phase = helper.generate_focus(focal_length=0.01, lens_radius=100.0)
    wrapped = wrap(true_phase)

    result, err = herraez_unwrap(wrapped, return_err=True)

    assert np.allclose(
        result - result[0, 0], true_phase - true_phase[0, 0], atol=1e-8
    )
    assert err == pytest.approx(0.0, abs=1e-10)


def test_unwrap_phase_and_enum_support_herraez() -> None:
    result, err = unwrap_phase(WRAPPED, strategy="herraez", return_err=True)

    assert np.allclose(
        result - result[0, 0], TRUE_PHASE - TRUE_PHASE[0, 0], atol=1e-9
    )
    assert err == pytest.approx(0.0, abs=1e-10)

    unwrapper = PhaseUnwrapper(
        resolution=WRAPPED.shape, strategy=UnwrapStrategy.HERRAEZ
    )
    assert np.allclose(unwrapper.unwrap(WRAPPED), herraez_unwrap(WRAPPED))
