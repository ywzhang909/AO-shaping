"""Tests for the intensity-similarity family added to ``beam_metrics``.

Covers ``intensity_mae`` / ``intensity_ssim`` / ``frc_ring_curve`` /
``intensity_frcm``: identity values, scale invariance, the strict square
requirement of FRC, small-map SSIM windowing, and the guarantee that
``compute_beam_metrics`` keeps its original keys and values.
"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.utils.image.beam_metrics import compute_beam_metrics
from ao_shaping.utils.image.beam_similarity import (
    frc_ring_curve,
    intensity_frcm,
    intensity_mae,
    intensity_ssim,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20261218)


class TestIntensityMae:
    def test_identity_is_zero(self, rng):
        a = rng.random((32, 32))
        assert intensity_mae(a, a) == 0.0

    def test_scale_invariant(self, rng):
        a = rng.random((24, 24))
        assert intensity_mae(a, a * 7.5) == pytest.approx(0.0, abs=1e-12)

    def test_different_maps_positive(self, rng):
        a = rng.random((24, 24))
        b = rng.random((24, 24))
        assert intensity_mae(a, b) > 0.0

    def test_shape_mismatch_raises(self, rng):
        with pytest.raises(ValueError):
            intensity_mae(rng.random((8, 8)), rng.random((8, 9)))

    def test_non_2d_raises(self, rng):
        with pytest.raises(ValueError):
            intensity_mae(rng.random((4, 4, 2)), rng.random((4, 4, 2)))


class TestIntensitySsim:
    def test_identity_is_one(self, rng):
        a = rng.random((32, 32))
        assert intensity_ssim(a, a) == pytest.approx(1.0)

    def test_scale_invariant(self, rng):
        a = rng.random((32, 32))
        assert intensity_ssim(a, a * 3.0) == pytest.approx(1.0)

    def test_small_map_uses_odd_window(self):
        a = np.ones((3, 3))
        assert intensity_ssim(a, a) == pytest.approx(1.0)

    def test_forced_even_window_becomes_odd(self, rng):
        a = rng.random((16, 16))
        assert intensity_ssim(a, a, win_size=6) == pytest.approx(1.0)

    def test_window_too_small_raises(self):
        with pytest.raises(ValueError):
            intensity_ssim(np.ones((2, 2)), np.ones((2, 2)))


class TestFrcRingCurve:
    def test_length_and_identity(self, rng):
        a = rng.random((32, 32))
        frc = frc_ring_curve(a, a)
        assert frc.shape == (32 // 2 + 1,)
        assert np.allclose(frc, 1.0)

    def test_values_bounded(self, rng):
        a = rng.random((32, 32))
        b = rng.random((32, 32))
        frc = frc_ring_curve(a, b)
        assert np.all(frc >= 0.0) and np.all(frc <= 1.0)

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            frc_ring_curve(np.ones((8, 16)), np.ones((8, 16)))


class TestIntensityFrcm:
    def test_identity_is_zero(self, rng):
        a = rng.random((32, 32))
        assert intensity_frcm(a, a) == pytest.approx(0.0)

    def test_scale_invariant(self, rng):
        a = rng.random((32, 32))
        assert intensity_frcm(a, a * 4.0) == pytest.approx(0.0)

    def test_different_maps_positive(self, rng):
        a = rng.random((32, 32))
        b = rng.random((32, 32))
        assert intensity_frcm(a, b) > 0.0

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            intensity_frcm(np.ones((8, 16)), np.ones((8, 16)))


class TestLegacyKeysPreserved:
    def test_compute_beam_metrics_keys_unchanged(self, rng):
        a = rng.random((20, 20))
        b = rng.random((20, 20))
        assert set(compute_beam_metrics(a, b)) == {"mse", "correlation", "efficiency"}

    def test_compute_beam_metrics_values_unchanged(self, rng):
        a = rng.random((20, 20))
        b = rng.random((20, 20))
        m = a / a.sum()
        t = b / b.sum()
        out = compute_beam_metrics(a, b)
        assert out["mse"] == pytest.approx(float(np.mean((m - t) ** 2)))
        assert out["correlation"] == pytest.approx(
            float(np.corrcoef(m.ravel(), t.ravel())[0, 1])
        )
