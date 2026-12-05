from __future__ import annotations

import math

import numpy as np
import pytest

from ao_shaping.utils.image.direction_metrics import (
    amplitude_ratio,
    beta_confidence_interval,
    block_merge,
    classify_beta_interval,
    core_net_energy_segment,
    cosine,
    differential_snr,
    direction_dedup,
    effective_directions,
    frame_budget,
    relative_l2,
    resolve_beta_state,
    robust_frame_weights,
    session_resample,
    template_consistency_gate,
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


def test_direction_dedup_response_opposition_antiparallel() -> None:
    """近反平行（余弦接近 -1）方向在响应空间中共线，应被去重。"""
    # 相位系数近（距离小）且响应近反平行（余弦 -1）→ 共线冗余，去重。
    candidates = np.array([[1.0, 0.0], [1.0, 1e-13]])
    phase_distance = np.linalg.norm(candidates[:, None] - candidates[None, :], axis=2)
    antiparallel = np.array([[1.0, -1.0], [-1.0, 1.0]])
    result = direction_dedup(
        candidates,
        phase_distance,
        antiparallel,
        phase_distance_max=1e-6,
        response_similarity_min=0.999999,
        response_opposition_min=0.9,
    )
    np.testing.assert_array_equal(result["retained_indices"], [0])
    assert result["duplicates"] == [{"candidate": 1, "retained": 0}]
    assert result["response_opposition_min"] == 0.9

    # 弱反平行（余弦 -0.5）不满足 <= -0.9，不应被去重。
    partial = np.array([[1.0, -0.5], [-0.5, 1.0]])
    off = direction_dedup(
        candidates,
        phase_distance,
        partial,
        phase_distance_max=1e-6,
        response_similarity_min=0.999999,
        response_opposition_min=0.9,
    )
    np.testing.assert_array_equal(off["retained_indices"], [0, 1])
    assert off["duplicates"] == []

    # 非法阈值应报错。
    with pytest.raises(ValueError, match="invalid dedup thresholds"):
        direction_dedup(
            candidates,
            phase_distance,
            antiparallel,
            phase_distance_max=1e-6,
            response_similarity_min=0.999999,
            response_opposition_min=1.5,
        )

# --------------------------------------------------------------------------- #
# issue #260：解析 CI / 模板门 / 鲁棒帧加权 / 帧预算
# --------------------------------------------------------------------------- #


def test_beta_confidence_interval_matches_closed_form_and_scales_with_noise() -> None:
    pred = np.array([1.0, 2.0, 3.0, 4.0])
    diff = pred.copy()
    sigma2 = 0.04
    result = beta_confidence_interval(diff, pred, np.full(4, sigma2))
    assert result["beta_point"] == pytest.approx(1.0)
    assert result["pred_energy"] == pytest.approx(30.0)
    assert result["beta_se"] == pytest.approx(math.sqrt(sigma2 / 30.0))
    assert result["beta_ci_z"] == pytest.approx(1.96)
    assert result["beta_ci_low"] < 1.0 < result["beta_ci_high"]

    # σ² 翻倍 → SE 乘 √2，CI 宽度同比缩放。
    louder = beta_confidence_interval(diff, pred, np.full(4, 2.0 * sigma2))
    assert louder["beta_se"] == pytest.approx(result["beta_se"] * math.sqrt(2.0))
    assert louder["beta_ci_width"] == pytest.approx(result["beta_ci_width"] * math.sqrt(2.0))

    with pytest.raises(ValueError, match="different sizes"):
        beta_confidence_interval([1.0], [1.0, 2.0], [1.0, 1.0])


def test_classify_beta_interval_three_states() -> None:
    assert classify_beta_interval(0.93, 1.07, (0.75, 1.25)) == "inside"
    assert classify_beta_interval(0.70, 0.80, (0.75, 1.25)) == "low_confidence"
    assert classify_beta_interval(1.20, 1.30, (0.75, 1.25)) == "low_confidence"
    assert classify_beta_interval(0.60, 0.70, (0.75, 1.25)) == "outside"
    assert classify_beta_interval(float("nan"), float("nan"), (0.75, 1.25)) == "low_confidence"


def test_template_gate_and_resolved_beta_state() -> None:
    pred = np.array([1.0, 2.0, 3.0, 4.0])
    ok = template_consistency_gate(pred, pred, 1.0, 1.0, cosine_min=0.8)
    assert ok["state"] == "ok" and ok["valid"] is True
    # 残差恰为零时 cosine() 按约定返回 nan；正交性检查仍判为通过。
    assert math.isnan(ok["residual_cosine"])

    # 余弦不过门 → 模板失配；L2 探针说明必须随失配出现。
    bad = template_consistency_gate(pred, pred, 1.0, 0.5, cosine_min=0.8)
    assert bad["state"] == "template_mismatch"
    assert bad["l2_probe_note"] and "L2" in bad["l2_probe_note"]

    # 残差与 pred 相关（非最小二乘 beta）→ 模板失配。
    tilted = template_consistency_gate(pred * 1.5, pred, 1.0, 0.99, cosine_min=0.8)
    assert tilted["state"] == "template_mismatch"
    assert any("residual" in reason for reason in tilted["reasons"])

    assert resolve_beta_state(
        template_valid=False, ci_state="inside", diff_snr=20.0, snr_min=6.0
    ) == "template_mismatch"
    # 低 SNR 优先于 outside：点估计/窄 CI 都不直接判负。
    assert resolve_beta_state(
        template_valid=True, ci_state="outside", diff_snr=1.5, snr_min=6.0
    ) == "low_confidence"
    assert resolve_beta_state(
        template_valid=True, ci_state="outside", diff_snr=12.0, snr_min=6.0
    ) == "outside"
    assert resolve_beta_state(
        template_valid=True, ci_state="inside", diff_snr=12.0, snr_min=6.0
    ) == "inside"


def test_robust_frame_weights_stable_and_jitter() -> None:
    rng = np.random.default_rng(260)
    base = np.full((4, 4), 10.0)
    stable = np.stack([base + rng.normal(0.0, 0.05, size=(4, 4)) for _ in range(6)])
    stable_result = robust_frame_weights(stable)
    assert stable_result["weights"].shape == (6,)
    # 稳定帧下 MAD 归一化后的 z 只是小样本噪声；不应出现系统性大幅下权。
    assert stable_result["n_downweighted"] <= 1
    assert float(np.min(stable_result["weights"])) > 0.3

    # 一帧峰值跳变 5 倍：该帧被显著下权，其余保持接近 1。
    jitter = np.stack([base.copy() for _ in range(6)])
    jitter[2] *= 5.0
    jitter_result = robust_frame_weights(jitter)
    assert jitter_result["n_downweighted"] == 1
    assert jitter_result["weights"][2] < 0.5
    assert float(np.min(np.delete(jitter_result["weights"], 2))) > 0.9

    with pytest.raises(ValueError, match="must be"):
        robust_frame_weights(np.zeros((2, 2)))


def test_frame_budget_scales_as_snr_squared() -> None:
    budget = frame_budget(current_snr=1.5, target_snr=6.0, frames_per_probe=5)
    assert budget["inflation_factor"] == pytest.approx(16.0)
    assert budget["frames_per_probe_required"] == 80
    assert budget["total_frames_per_block"] == 320
    assert "sqrt(n)" in budget["formula"]
    with pytest.raises(ValueError, match="positive finite"):
        frame_budget(current_snr=float("nan"), target_snr=6.0, frames_per_probe=5)
