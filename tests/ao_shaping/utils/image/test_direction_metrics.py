from __future__ import annotations

import math

import numpy as np
import pytest

from ao_shaping.utils.image.direction_metrics import (
    amplitude_ratio,
    block_merge,
    core_net_energy_segment,
    cosine,
    differential_snr,
    direction_dedup,
    effective_directions,
    relative_l2,
    session_resample,
)


def test_cosine_relative_l2_and_zero_vectors() -> None:
    assert cosine([1.0, 2.0], [2.0, 4.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 2.0]) == pytest.approx(0.0)
    assert math.isnan(cosine([0.0, 0.0], [1.0, 0.0]))
    assert relative_l2([2.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert relative_l2([3.0, 4.0], [3.0, 4.0]) == pytest.approx(0.0)
    assert math.isnan(relative_l2([1.0], [0.0]))


def test_amplitude_ratio_hand_computed_and_verdicts() -> None:
    result = amplitude_ratio(
        [2.0, 0.0],
        [1.0, 0.0],
        signal_to_noise=8.0,
        direction_cosine=1.0,
    )
    # beta = (pred . meas) / (meas . meas) = 2 / 1.
    assert result["amplitude_ratio"] == pytest.approx(2.0)
    assert result["relative_amplitude_error"] == pytest.approx(1.0)
    assert result["relative_l2"] == pytest.approx(1.0)
    assert result["verdict"] == "contradict"

    agree = amplitude_ratio(
        [1.0, 2.0],
        [1.0, 2.0],
        block_betas=[0.9, 1.0, 1.1],
        signal_to_noise=6.0,
        direction_cosine=0.8,
    )
    assert agree["beta"] == pytest.approx(1.0)
    assert agree["verdict"] == "agree"
    assert agree["block_repeat"]["count"] == 3
    assert agree["block_repeat"]["standard_deviation"] == pytest.approx(0.1)
    assert agree["block_repeat"]["descriptive_interval"] == [0.9, 1.1]

    nonlinear = amplitude_ratio(
        [1.0], [1.0], block_betas=[0.8, 1.4], signal_to_noise=10.0
    )
    assert nonlinear["verdict"] == "nonlinear"
    insufficient = amplitude_ratio([1.0], [1.0], signal_to_noise=5.9)
    assert insufficient["verdict"] == "insufficient_signal"
    zero = amplitude_ratio([0.0], [0.0])
    assert math.isnan(zero["beta"])
    assert zero["verdict"] == "insufficient_signal"


def test_differential_snr_has_frame_scaling_and_no_blind_sqrt_two() -> None:
    # RMS([3, 4]) = sqrt(12.5); std=2 over four frames gives mean std=1.
    expected = math.sqrt(12.5)
    assert differential_snr([3.0, 4.0], 2.0, n_frames=4) == pytest.approx(expected)
    assert differential_snr(
        [3.0, 4.0], 4.0, n_frames=4, noise_is_variance=True
    ) == pytest.approx(expected)
    assert differential_snr([3.0, 4.0], [2.0, 2.0], n_frames=4) == pytest.approx(
        expected
    )
    assert differential_snr([1.0], 0.0) == math.inf
    assert math.isnan(differential_snr([0.0], 0.0))
    with pytest.raises(ValueError, match="cannot be negative"):
        differential_snr([1.0], -1.0)


def test_core_net_energy_hand_computed_odd_frames_and_sources() -> None:
    # Each of three odd-count frames normalises to 2 counts/ms per pixel.
    frames = np.stack(
        [np.full((2, 2), 3.0), np.full((2, 2), 5.0), np.full((2, 2), 9.0)]
    )
    result = core_net_energy_segment(frames, [1.0, 2.0, 4.0], dark=1.0)
    assert result["n_direction_frames"] == 3
    assert result["F0"] == pytest.approx(8.0)
    assert result["M0"] == pytest.approx(8.0)
    assert result["S0"] == pytest.approx(8.0)
    assert result["units"] == "counts/ms"
    assert result["analysis_crop_source"] == "intensity"
    assert result["full_frame_source"] == "intensity"
    assert result["dark_source"]["full_frame"] == "dark"
    assert "not_diffraction_efficiency_numerator" in result["M0_definition"]

    crop = core_net_energy_segment(
        frames,
        [1.0, 2.0, 4.0],
        dark=1.0,
        analysis_crop=(slice(0, 1), slice(0, 1)),
        full_frame=np.full((3, 1, 1), 5.0),
        full_frame_exposure_ms=2.0,
        dark_full_frame=1.0,
    )
    assert crop["M0"] == pytest.approx(2.0)
    assert crop["F0"] == pytest.approx(2.0)
    assert crop["S0"] == pytest.approx(2.0)
    assert crop["full_frame_source"] == "full_frame"
    assert crop["dark_source"]["full_frame"] == "dark_full_frame"

    with pytest.raises(ValueError, match="strictly positive"):
        core_net_energy_segment(frames, 0.0, dark=1.0)
    negative = core_net_energy_segment(np.zeros((2, 2)), 1.0, dark=1.0)
    assert negative["M0"] == pytest.approx(-4.0)


def test_block_merge_analytic_variance_and_descriptive_interval() -> None:
    blocks = np.array([[[1.0, 3.0]], [[3.0, 5.0]]])
    variances = np.array([[[0.25, 0.25]], [[0.75, 0.75]]])
    result = block_merge(
        blocks,
        variances,
        synthetic_noise=np.sqrt(variances),
        n_synthetic=100,
        seed=4,
    )
    np.testing.assert_allclose(result["difference"], [[2.0, 4.0]])
    np.testing.assert_allclose(result["pair_variance"], [[0.5, 0.5]])
    np.testing.assert_allclose(result["analytic_variance"], [[0.25, 0.25]])
    assert result["n_blocks"] == 2
    assert result["synthetic_noise_crosscheck"]["available"] is True
    assert result["block_descriptive_interval"].shape == (2, 1, 2)
    assert result["cross_session_confidence_interval"] is False

    odd = block_merge(np.array([[[1.0]], [[2.0]], [[4.0]]]))
    np.testing.assert_allclose(odd["difference"], [[7.0 / 3.0]])
    with pytest.raises(ValueError, match="cannot be negative"):
        block_merge(blocks, -variances)


def test_session_resample_is_descriptive_not_cross_session_ci() -> None:
    result = session_resample(
        [np.array([[[1.0]], [[3.0]]]), np.array([[[2.0]], [[4.0]], [[6.0]]])],
        n_resamples=40,
        seed=2,
    )
    np.testing.assert_allclose(result["difference"], [[3.2]])
    assert result["n_sessions"] == 2
    assert result["n_blocks"] == 5
    assert result["resampled_descriptive_interval"].shape == (2, 1, 1)
    assert result["cross_session_confidence_interval"] is False


def test_effective_directions_and_joint_dedup() -> None:
    effective = effective_directions(np.diag([0.90, 0.05, 0.05]))
    assert effective["n_eff"] == 1
    np.testing.assert_allclose(effective["shares"], [0.90, 0.05, 0.05])
    np.testing.assert_allclose(effective["cumulative_shares"], [0.90, 0.95, 1.0])
    assert effective_directions(np.zeros((2, 2)))["n_eff"] == 0
    with pytest.raises(ValueError, match="negative eigenvalue"):
        effective_directions(np.diag([1.0, -0.1]))

    candidates = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    phase_distance = np.linalg.norm(candidates[:, None] - candidates[None, :], axis=2)
    response_similarity = np.array(
        [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    result = direction_dedup(
        candidates,
        phase_distance,
        response_similarity,
        phase_distance_max=1e-12,
        response_similarity_min=0.999,
        noise_stability=[0.1, 0.2, 0.3],
    )
    np.testing.assert_array_equal(result["retained_indices"], [0, 2])
    assert result["duplicates"] == [{"candidate": 1, "retained": 0}]
    assert result["independent_direction_count_before"] == 2
    assert result["independent_direction_count_after"] == 2
    assert result["measured_spectrum"]["singular_values"].shape == (2,)
    assert result["noise_stability"]["after_median"] == pytest.approx(0.2)

    # Phase proximity alone is insufficient: response similarity must also pass.
    not_duplicate = direction_dedup(
        np.array([[1.0, 0.0], [1.0, 1e-13]]),
        np.array([[0.0, 1e-13], [1e-13, 0.0]]),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        phase_distance_max=1e-12,
        response_similarity_min=0.999,
    )
    np.testing.assert_array_equal(not_duplicate["retained_indices"], [0, 1])
