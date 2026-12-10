"""Tests for the PSF low-pass kernel (stored-parameter vs actual sigma).

The forward's ``sigma_ccd_px`` path builds the Gaussian with denominator
``sigma_ccd_px / 2``, so a stored ``4.33`` produces a kernel whose *actual*
sigma is ``2.165`` px.  The correction path takes an explicit ``(x, y)`` actual
sigma so the measured flat-field width can be configured directly.  These tests
pin the actual sigma each path really produces (the bug that started this:
"configured 4.33" was read as if the kernel were 4.33 px wide).
"""
from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.psf_kernel import (
    DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX,
    DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX,
    GAUSSIAN_FWHM_TO_SIGMA,
    actual_to_stored_sigma_ccd_px,
    blaze_kernel_xy,
    kernel_sigma_ccd_px,
    sigma_from_fwhm_ccd_px,
    stored_to_actual_sigma_ccd_px,
)


def test_fwhm_to_sigma_constant() -> None:
    # FWHM = 2 sqrt(2 ln 2) sigma; the inverse is ~2.3548.
    assert GAUSSIAN_FWHM_TO_SIGMA == pytest.approx(1.0 / 2.35482, rel=1e-4)
    assert sigma_from_fwhm_ccd_px((16.0, 14.0)) == pytest.approx((6.7946, 5.9453), rel=1e-3)


def test_stored_to_actual_is_half() -> None:
    assert stored_to_actual_sigma_ccd_px(4.33) == pytest.approx(2.165)
    # Round trip: stored -> actual -> stored is the identity.
    assert actual_to_stored_sigma_ccd_px(stored_to_actual_sigma_ccd_px(4.33)) == pytest.approx(4.33)


def test_legacy_12_tap_kernel_has_half_sigma() -> None:
    """A stored sigma of 4.33 must measure as an actual sigma of ~2.17 px."""
    kernel = blaze_kernel_xy((stored_to_actual_sigma_ccd_px(4.33),) * 2, half_width=12)
    assert kernel.shape == (25, 25)
    sx, sy = kernel_sigma_ccd_px(kernel)
    assert sx == pytest.approx(2.165, abs=1e-2)
    assert sy == pytest.approx(2.165, abs=1e-2)


def test_deploy_kernel_measures_configured_actual_sigma() -> None:
    """The deploy sigma (6.79, 5.94) must measure within ~0.3% at half_width=24."""
    kernel = blaze_kernel_xy(DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX,
                             half_width=DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX)
    assert kernel.shape == (2 * DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX + 1,) * 2
    sx, sy = kernel_sigma_ccd_px(kernel)
    expect = DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX
    assert sx == pytest.approx(expect[0], rel=3e-3)
    assert sy == pytest.approx(expect[1], rel=3e-3)


def test_deploy_stored_equivalent_matches_report_target() -> None:
    """Stored-parameter equivalent of the deploy sigma: report says ~12-14."""
    sx, sy = (actual_to_stored_sigma_ccd_px(v) for v in DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX)
    assert sx == pytest.approx(13.58, rel=1e-2)
    assert sy == pytest.approx(11.88, rel=1e-2)


def test_kernel_is_separable_and_normalised() -> None:
    kernel = blaze_kernel_xy((3.0, 4.0), half_width=12)
    assert kernel.sum() == pytest.approx(1.0, rel=1e-6)
    assert kernel.shape[0] == kernel.shape[1]
    colsum = kernel.sum(axis=0)
    rowsum = kernel.sum(axis=1)
    # Separable: every column scalar times every row scalar.
    np.testing.assert_allclose(
        kernel,
        np.outer(rowsum, colsum),
        rtol=1e-6,
    )