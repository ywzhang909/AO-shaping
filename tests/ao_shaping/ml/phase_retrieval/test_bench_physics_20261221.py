"""Offline tests for the bench-physics switches of the far-field forward.

Covers ``ml.phase_retrieval.bench_physics``: grey encoding, the pupil gate, the
detector model and the defocus phase. Every test is CPU-only, touches no device
and no network, and writes nothing outside pytest's temporary directories.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ml.phase_retrieval import bench_physics as bp


def _linear_encoding(max_grey: float) -> bp.GrayEncoding:
    """Build the ``GrayEncoding`` a linear law reports."""
    mode = bp.EncodeMode.LINEAR1023 if max_grey == 1023.0 else bp.EncodeMode.LINEAR993
    return bp.GrayEncoding(mode=mode, used_path=None, gray_for_2pi=max_grey)


def _disk_mask(grid: int, radius_frac: float) -> np.ndarray:
    """Boolean disk mask identical to the one ``gated_amplitude`` builds."""
    idx = np.arange(grid, dtype=np.float64) - (grid - 1) / 2.0
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    return np.sqrt(xx**2 + yy**2) <= radius_frac * grid


# --------------------------------------------------------------------------- #
# 1. Encode defaults / additivity
# --------------------------------------------------------------------------- #


def test_encode_default_maps_zero_to_zero_and_full_span_to_max_grey() -> None:
    """The default law sends 0 -> grey 0 and just-below 2*pi -> the max grey."""
    gray_zero, encoding = bp.encode_phase_to_gray(np.array([0.0]))
    assert encoding.mode is bp.EncodeMode.LINEAR993
    assert encoding.gray_for_2pi == 993.0
    assert gray_zero.dtype == np.uint16
    assert int(gray_zero[0]) == 0

    # 2*pi wraps back to 0 through np.mod, so the maximum sits just below it.
    just_below = np.array([2.0 * np.pi - 1e-9])
    gray_max, _ = bp.encode_phase_to_gray(just_below)
    assert int(gray_max[0]) == int(encoding.gray_for_2pi)

    wrapped, _ = bp.encode_phase_to_gray(np.array([2.0 * np.pi]))
    assert int(wrapped[0]) == 0


@pytest.mark.parametrize("max_grey", [1023.0, 993.0])
def test_encode_without_options_equals_plain_linear_formula(max_grey: float) -> None:
    """No options means the bare formula: round(phase / 2pi * max), clipped."""
    mode = "linear1023" if max_grey == 1023.0 else "linear993"
    phase = np.linspace(0.0, 2.0 * np.pi - 1e-6, 37)

    gray, encoding = bp.encode_phase_to_gray(phase, mode=mode)

    arr = np.mod(phase, 2.0 * np.pi)
    expected = np.clip(np.rint(arr / (2.0 * np.pi) * max_grey), 0, max_grey)
    expected = expected.astype(np.uint16)

    assert encoding.mode is bp.EncodeMode(mode)
    assert encoding.gray_for_2pi == max_grey
    assert encoding.used_path is None
    assert np.array_equal(gray, expected)


# --------------------------------------------------------------------------- #
# 2. gray_to_phase inversion
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("max_grey", [1023.0, 993.0])
def test_gray_to_phase_inverts_linear_law_at_zero(max_grey: float) -> None:
    """Phase 0 round-trips to exactly 0 rad through a linear encoding."""
    encoding = _linear_encoding(max_grey)
    gray, encoded = bp.encode_phase_to_gray(np.array([0.0]), mode=encoding.mode.value)

    recovered = bp.gray_to_phase(gray, encoded)
    assert encoding.mode is encoded.mode
    np.testing.assert_allclose(recovered, 0.0, atol=1e-12)


@pytest.mark.parametrize("max_grey", [1023.0, 993.0])
def test_gray_to_phase_inverts_linear_law_to_quantisation(max_grey: float) -> None:
    """A mid-grey map inverts to ``2*pi * grey / max`` (documented device response)."""
    encoding = _linear_encoding(max_grey)
    gray = np.array([0.0, max_grey / 2.0, max_grey])

    recovered = bp.gray_to_phase(gray, encoding)

    expected = gray / max_grey * (2.0 * np.pi)
    np.testing.assert_allclose(recovered, expected, rtol=0.0, atol=1e-12)

    # The encode/invert pair agrees with the original phase up to one grey step,
    # which is the quantisation floor of the law (half a step either way).
    phase = np.array([0.0, np.pi - 0.01, 2.0 * np.pi - 0.01])
    gray_round, enc_round = bp.encode_phase_to_gray(phase, mode=encoding.mode.value)
    tol = (2.0 * np.pi / max_grey) * 0.5 + 1e-12
    back = bp.gray_to_phase(gray_round, enc_round)
    np.testing.assert_allclose(back, np.mod(phase, 2.0 * np.pi), atol=tol)


# --------------------------------------------------------------------------- #
# 3. EncodeMode.LUT disclosure
# --------------------------------------------------------------------------- #


def _lut_dir_or_skip() -> Path:
    """Return a LUT directory that has both ``lut.npz`` and ``meta.json``, or skip."""
    root = bp.SLM_LUT_ROOT
    if not root.exists():
        pytest.skip(f"no LUT data under {root}")
    candidates = sorted(p for p in root.iterdir() if (p / "lut.npz").exists())
    if not candidates:
        pytest.skip(f"no lut.npz under {root}")
    return candidates[0]


def test_lut_arm_carries_provisional_disclosure() -> None:
    """The LUT output must announce itself as provisional and untrusted."""
    lut_dir = _lut_dir_or_skip()

    _gray, encoding = bp.encode_phase_to_gray(
        np.array([0.1, 1.0]), mode=bp.EncodeMode.LUT, lut_dir=lut_dir
    )

    assert encoding.mode is bp.EncodeMode.LUT
    assert encoding.used_path is not None

    disclosure = encoding.as_dict()["disclosure"]
    folded = disclosure.lower()
    # The shipped panel is ``provisional``; the disclosure must say so and must
    # refuse to present inversion as trustworthy.
    assert "provisional" in folded
    assert "untrustworthy" in folded or "not trusted" in folded
    assert "validated" not in folded

    assert encoding.lut_status != "validated"
    assert encoding.trustworthy is False


def test_encode_lut_absent_directory_raises(tmp_path: Path) -> None:
    """A LUT request with no directory present raises ``ValueError``."""
    missing = tmp_path / "no_such_lut"
    with pytest.raises(ValueError, match="LUT directory not found"):
        bp.encode_phase_to_gray(np.array([0.0]), mode="lut", lut_dir=missing)


# --------------------------------------------------------------------------- #
# 4. gated_amplitude
# --------------------------------------------------------------------------- #


def test_gated_amplitude_keeps_inside_and_blocks_outside() -> None:
    """Inside the disk the input survives; outside it is 0 (:data:`None`)."""
    grid = 64
    amplitude = np.full((grid, grid), 0.7)
    mask = _disk_mask(grid, 0.5)

    gated = bp.gated_amplitude(amplitude, radius_frac=0.5)

    assert gated.shape == amplitude.shape
    assert np.all(gated[mask] == pytest.approx(0.7))
    assert np.all(gated[~mask] == 0.0)


def test_gated_amplitude_outside_amplitude_fills_halo() -> None:
    """A scalar ``outside_amplitude`` fills everything outside the disk."""
    grid = 64
    amplitude = np.full((grid, grid), 0.7)
    mask = _disk_mask(grid, 0.5)

    gated = bp.gated_amplitude(amplitude, radius_frac=0.5, outside_amplitude=0.2)

    assert np.all(gated[mask] == pytest.approx(0.7))
    assert np.all(gated[~mask] == pytest.approx(0.2))


@pytest.mark.parametrize("bad", [0.0, -0.25])
def test_gated_amplitude_rejects_non_positive_radius(bad: float) -> None:
    """A non-positive ``radius_frac`` raises ``ValueError``."""
    with pytest.raises(ValueError, match="radius_frac must be positive"):
        bp.gated_amplitude(np.ones((16, 16)), radius_frac=bad)


# --------------------------------------------------------------------------- #
# 5. CameraModel / camera_sample
# --------------------------------------------------------------------------- #


def test_ccd_px_per_grid_px_is_crop_over_model_grid() -> None:
    """``ccd_px_per_grid_px`` is ``crop_side / MODEL_GRID`` times the binning."""
    model = bp.CameraModel(crop_side=1944)
    assert model.ccd_px_per_grid_px == pytest.approx(1944 / bp.MODEL_GRID)

    binned = bp.CameraModel(crop_side=1944, binning=2)
    assert binned.ccd_px_per_grid_px == pytest.approx(1944 / bp.MODEL_GRID * 2)


def test_camera_sample_is_noop_when_unbinned_and_unblurred() -> None:
    """``binning == 1`` and ``psf_blur is False`` leaves the field bit-identical."""
    intensity = np.random.default_rng(7).random((8, 8)).astype(np.float64)

    out = bp.camera_sample(intensity, model=bp.CameraModel(binning=1, psf_blur=False))

    assert np.array_equal(out, intensity)


def test_camera_sample_binning_two_is_block_mean() -> None:
    """``binning=2`` halves the grid and averages each 2x2 block."""
    intensity = np.random.default_rng(11).random((8, 8)).astype(np.float64)

    out = bp.camera_sample(intensity, model=bp.CameraModel(binning=2))

    assert out.shape == (4, 4)
    expected = intensity.reshape(4, 2, 4, 2).mean(axis=(1, 3))
    assert np.array_equal(out, expected)


def test_camera_sample_rejects_indivisible_grid() -> None:
    """A grid not divisible by the binning raises ``ValueError``."""
    with pytest.raises(ValueError, match="not divisible by binning"):
        bp.camera_sample(np.ones((6, 6)), model=bp.CameraModel(binning=4))


# --------------------------------------------------------------------------- #
# 6. defocus_phase
# --------------------------------------------------------------------------- #


def test_defocus_phase_zero_dz_is_all_ones() -> None:
    """``dz_mm == 0`` returns an all-ones complex field (the pure FFT)."""
    phase = bp.defocus_phase(
        n=16, pixel_pitch_um=bp.SLM_GRID_PITCH_UM, dz_mm=0.0, wavelength_nm=1064.0
    )
    assert phase.shape == (16, 16)
    assert phase.dtype == np.complex128
    assert np.array_equal(phase, np.ones((16, 16), dtype=np.complex128))


def test_defocus_phase_has_unit_modulus() -> None:
    """Non-zero dz yields a unit-modulus phase factor everywhere."""
    phase = bp.defocus_phase(
        n=32, pixel_pitch_um=bp.SLM_GRID_PITCH_UM, dz_mm=4.0, wavelength_nm=1064.0
    )
    np.testing.assert_allclose(np.abs(phase), 1.0, atol=1e-12)


def test_defocus_phase_is_conjugate_under_sign_flip() -> None:
    """``defocus_phase(dz)`` equals the conjugate of ``defocus_phase(-dz)``."""
    kwargs = dict(n=32, pixel_pitch_um=bp.SLM_GRID_PITCH_UM, wavelength_nm=1064.0)
    forward = bp.defocus_phase(dz_mm=5.0, **kwargs)
    backward = bp.defocus_phase(dz_mm=-5.0, **kwargs)
    assert np.array_equal(forward, np.conj(backward))


def test_defocus_phase_intensity_is_sign_symmetric_for_symmetric_pupil() -> None:
    """For a real even pupil the far-field intensity is invariant under dz -> -dz.

    A random pupil does *not* satisfy this: ``|F(+z)|`` and ``|F(-z)|`` are each
    other's conjugate about a symmetric aperture (the twin-image identity). We
    build the pupil the identity actually applies to.
    """
    grid = 32
    idx = np.arange(grid, dtype=np.float64) - (grid - 1) / 2.0
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    amplitude = np.exp(-(xx**2 + yy**2) / (2.0 * 3.0**2))  # real, even-symmetric

    kwargs = dict(n=grid, pixel_pitch_um=bp.SLM_GRID_PITCH_UM, wavelength_nm=1064.0)
    dz = 5.0
    bright = np.abs(np.fft.fft2(amplitude * bp.defocus_phase(dz_mm=dz, **kwargs))) ** 2
    dark = np.abs(np.fft.fft2(amplitude * bp.defocus_phase(dz_mm=-dz, **kwargs))) ** 2

    # Compare against the peak: the far wings sit near 1e-19, where a per-element
    # relative tolerance is meaningless against floating-point round-off.
    assert np.max(np.abs(bright - dark)) <= 1e-6 * np.max(bright)


# --------------------------------------------------------------------------- #
# 7. focal_length_from_scale
# --------------------------------------------------------------------------- #


def test_focal_length_from_scale_is_positive_and_monotonic() -> None:
    """The derived focal length is positive, finite and grows with the PSF width."""
    model = bp.PropagationModel()

    small = model.focal_length_from_scale(1.0)
    large = model.focal_length_from_scale(2.0)

    assert np.isfinite(small) and small > 0.0
    assert np.isfinite(large) and large > 0.0
    assert large > small


def test_focal_length_from_scale_scales_linearly() -> None:
    """The expression is linear in the FWHM, so doubling it doubles ``f``."""
    model = bp.PropagationModel()
    unit = model.focal_length_from_scale(1.0)
    doubled = model.focal_length_from_scale(2.0)
    assert doubled == pytest.approx(2.0 * unit, rel=1e-12)


# --------------------------------------------------------------------------- #
# 8. flat_psf_sigma_grid
# --------------------------------------------------------------------------- #


def test_flat_psf_sigma_grid_is_geometric_mean_over_scale() -> None:
    """The anchor converts to grid pixels as geometric-mean FWHM / (crop/grid)."""
    sigma = bp.flat_psf_sigma_grid()

    a, b = bp.MEASURED_FLAT_FWHM_PX
    scale = 1944 / bp.MODEL_GRID
    expected = float(np.sqrt(a * b)) / scale
    assert sigma == pytest.approx(expected)


def test_flat_psf_sigma_grid_tracks_grid_side() -> None:
    """Doubling the grid halves the CCD-pixels-per-grid-pixel scale, so sigma doubles."""
    base = bp.flat_psf_sigma_grid(grid=bp.MODEL_GRID)
    coarser = bp.flat_psf_sigma_grid(grid=2 * bp.MODEL_GRID)
    assert coarser == pytest.approx(2.0 * base, rel=1e-12)


def test_flat_psf_sigma_grid_rejects_bad_sides() -> None:
    """A non-positive crop side or grid raises ``ValueError``."""
    with pytest.raises(ValueError):
        bp.flat_psf_sigma_grid(crop_side=0)
    with pytest.raises(ValueError):
        bp.flat_psf_sigma_grid(grid=0)
