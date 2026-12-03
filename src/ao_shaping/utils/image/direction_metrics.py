"""Pure numerical primitives for measured-direction ABBA analysis.

The functions here deliberately do not read manifests, designs, or image files.
Arrays containing several frames or blocks use their first axis as the sample
axis.  No function opens or controls hardware.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


def _array(value: ArrayLike) -> FloatArray:
    return np.asarray(value, dtype=np.float64)


def _rms(value: ArrayLike) -> float:
    array = _array(value)
    return float(np.sqrt(np.mean(np.square(array)))) if array.size else float("nan")


def cosine(a: ArrayLike, b: ArrayLike) -> float:
    """Return the flattened cosine; a zero vector gives NaN."""
    av = _array(a).ravel()
    bv = _array(b).ravel()
    if av.shape != bv.shape:
        raise ValueError(f"cosine inputs have different sizes: {av.shape} vs {bv.shape}")
    denominator = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denominator == 0.0:
        return float("nan")
    return float(np.dot(av, bv) / denominator)


def relative_l2(pred_diff: ArrayLike, meas_diff: ArrayLike) -> float:
    """Return ``||pred-meas||_2 / ||meas||_2`` using the measured norm."""
    predicted = _array(pred_diff)
    measured = _array(meas_diff)
    if predicted.shape != measured.shape:
        raise ValueError(
            f"relative_l2 inputs have different shapes: {predicted.shape} vs {measured.shape}"
        )
    denominator = float(np.linalg.norm(measured))
    if denominator == 0.0:
        return float("nan")
    return float(np.linalg.norm(predicted - measured) / denominator)


def amplitude_ratio(
    pred_diff: ArrayLike,
    meas_diff: ArrayLike,
    *,
    block_betas: Sequence[float] | None = None,
    signal_to_noise: float | None = None,
    direction_cosine: float | None = None,
    min_snr: float = 6.0,
    min_cosine: float = 0.8,
    beta_bounds: tuple[float, float] = (0.75, 1.25),
    nonlinear_tolerance: float = 0.25,
) -> dict[str, Any]:
    """Fit ``pred = beta * meas`` and report a directional agreement verdict.

    This estimator is intentionally distinct from the drift-corrected
    ``two_term_fit(meas = alpha * common + beta * pred)`` used by the offline
    scripts.  The relative amplitude error here is ``abs(beta - 1)``.
    Block ranges are descriptive repeat statistics, not confidence intervals.
    """
    predicted = _array(pred_diff)
    measured = _array(meas_diff)
    if predicted.shape != measured.shape:
        raise ValueError(
            "amplitude_ratio inputs have different shapes: "
            f"{predicted.shape} vs {measured.shape}"
        )
    denominator = float(np.dot(measured.ravel(), measured.ravel()))
    beta = (
        float(np.dot(predicted.ravel(), measured.ravel()) / denominator)
        if denominator > 0.0
        else float("nan")
    )
    finite_blocks = (
        np.asarray([value for value in block_betas if np.isfinite(value)], dtype=np.float64)
        if block_betas is not None
        else np.empty(0, dtype=np.float64)
    )
    if finite_blocks.size:
        block_stats: dict[str, Any] = {
            "count": int(finite_blocks.size),
            "values": finite_blocks.tolist(),
            "median": float(np.median(finite_blocks)),
            "standard_deviation": (
                float(np.std(finite_blocks, ddof=1)) if finite_blocks.size > 1 else 0.0
            ),
            "descriptive_interval": [
                float(np.min(finite_blocks)),
                float(np.max(finite_blocks)),
            ],
            "interval_kind": "observed_block_range",
        }
    else:
        block_stats = {
            "count": 0,
            "values": [],
            "median": float("nan"),
            "standard_deviation": float("nan"),
            "descriptive_interval": None,
            "interval_kind": "observed_block_range",
        }

    insufficient = not np.isfinite(beta)
    if signal_to_noise is not None and not (
        np.isfinite(signal_to_noise) and signal_to_noise >= min_snr
    ):
        insufficient = True
    if direction_cosine is not None and not (
        np.isfinite(direction_cosine) and direction_cosine >= min_cosine
    ):
        insufficient = True
    nonlinear = bool(
        finite_blocks.size > 1
        and float(np.ptp(finite_blocks)) > nonlinear_tolerance
    )
    if insufficient:
        verdict = "insufficient_signal"
    elif nonlinear:
        verdict = "nonlinear"
    elif beta_bounds[0] <= beta <= beta_bounds[1]:
        verdict = "agree"
    else:
        verdict = "contradict"
    return {
        "amplitude_ratio": beta,
        "beta": beta,
        "relative_amplitude_error": abs(beta - 1.0),
        "relative_l2": relative_l2(predicted, measured),
        "block_repeat": block_stats,
        "verdict": verdict,
    }


def differential_snr(
    meas_diff: ArrayLike,
    noise: ArrayLike,
    *,
    n_frames: int = 1,
    noise_is_variance: bool = False,
) -> float:
    """Return RMS differential signal divided by RMS standard error.

    ``noise`` is the standard deviation (or variance when requested) of one
    probe mean.  ``n_frames`` converts per-frame noise to mean noise.  Once
    ``meas_diff`` and its propagated noise are supplied, no additional factor
    of two is applied.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be at least one")
    noise_array = _array(noise)
    if noise_is_variance:
        if np.any(noise_array < 0.0):
            raise ValueError("noise variance cannot be negative")
        variance = noise_array / float(n_frames)
    else:
        if np.any(noise_array < 0.0):
            raise ValueError("noise standard deviation cannot be negative")
        variance = np.square(noise_array) / float(n_frames)
    noise_rms = float(np.sqrt(np.mean(variance)))
    signal_rms = _rms(meas_diff)
    if noise_rms == 0.0:
        return float("inf") if signal_rms > 0.0 else float("nan")
    return signal_rms / noise_rms


def _normalised_net_frames(
    intensity: ArrayLike,
    exposure_ms: ArrayLike,
    dark: ArrayLike,
) -> FloatArray:
    frames = _array(intensity)
    if frames.ndim == 2:
        frames = frames[np.newaxis, ...]
    if frames.ndim != 3 or frames.shape[0] < 1:
        raise ValueError("intensity must have shape (height, width) or (n, height, width)")
    exposures = np.broadcast_to(_array(exposure_ms), (frames.shape[0],))
    if np.any(~np.isfinite(exposures)) or np.any(exposures <= 0.0):
        raise ValueError("exposure_ms must be finite and strictly positive")
    dark_array = _array(dark)
    try:
        net = (frames - dark_array) / exposures[:, np.newaxis, np.newaxis]
    except ValueError as exc:
        raise ValueError("dark is not broadcastable to intensity frames") from exc
    return net


def core_net_energy_segment(
    intensity: ArrayLike,
    exposure_ms: ArrayLike,
    dark: ArrayLike,
    *,
    reference_intensity: ArrayLike | None = None,
    reference_exposure_ms: ArrayLike | None = None,
    reference_dark: ArrayLike | None = None,
    full_frame: ArrayLike | None = None,
    full_frame_exposure_ms: ArrayLike | None = None,
    dark_full_frame: ArrayLike | None = None,
    analysis_crop: tuple[slice, slice] | None = None,
) -> dict[str, Any]:
    """Return flat-reference F0/S0 and same-direction differential M0.

    F0 is the flat-reference net integral over ``analysis_crop`` and S0 is its
    full-frame net integral.  M0 is the same-direction signed ``+/-`` net
    integral over the analysis crop; it is not a diffraction-efficiency
    numerator.  Multiple frames on the first axis are averaged, including an
    odd number of frames.  If no separate reference is supplied, ``intensity``
    is also used for F0/S0, which is useful for synthetic tests.
    """
    crop = analysis_crop or (slice(None), slice(None))
    if len(crop) != 2:
        raise ValueError("analysis_crop must contain row and column slices")
    net_direction_frames = _normalised_net_frames(intensity, exposure_ms, dark)
    net_direction = np.mean(net_direction_frames[:, crop[0], crop[1]], axis=0)

    reference = intensity if reference_intensity is None else reference_intensity
    reference_exposure = exposure_ms if reference_exposure_ms is None else reference_exposure_ms
    reference_dark_value = dark if reference_dark is None else reference_dark
    net_reference_frames = _normalised_net_frames(
        reference, reference_exposure, reference_dark_value
    )
    net_reference_crop = np.mean(
        net_reference_frames[:, crop[0], crop[1]], axis=0
    )
    if full_frame is None:
        net_full = np.mean(net_reference_frames, axis=0)
        full_source = (
            "intensity" if reference_intensity is None else "reference_intensity"
        )
    else:
        full_exposure = (
            reference_exposure
            if full_frame_exposure_ms is None
            else full_frame_exposure_ms
        )
        net_full_frames = _normalised_net_frames(
            full_frame,
            full_exposure,
            reference_dark_value if dark_full_frame is None else dark_full_frame,
        )
        net_full = np.mean(net_full_frames, axis=0)
        full_source = "full_frame"
    return {
        "available": True,
        "F0": float(np.sum(net_reference_crop)),
        "M0": float(np.sum(net_direction)),
        "S0": float(np.sum(net_full)),
        "units": "counts/ms",
        "n_direction_frames": int(net_direction_frames.shape[0]),
        "analysis_crop_source": "intensity",
        "reference_source": (
            "intensity" if reference_intensity is None else "reference_intensity"
        ),
        "full_frame_source": full_source,
        "dark_source": {
            "analysis_crop": "dark",
            "reference": "dark" if reference_dark is None else "reference_dark",
            "full_frame": (
                ("dark" if reference_dark is None else "reference_dark")
                if dark_full_frame is None
                else "dark_full_frame"
            ),
        },
        "analysis_crop": {
            "row_slice": [crop[0].start, crop[0].stop, crop[0].step],
            "column_slice": [crop[1].start, crop[1].stop, crop[1].step],
        },
        "M0_definition": "same_direction_net_integral_not_diffraction_efficiency_numerator",
    }


def block_merge(
    block_diffs: ArrayLike,
    block_variances: ArrayLike | None = None,
    *,
    synthetic_noise: ArrayLike | None = None,
    n_synthetic: int = 512,
    seed: int = 0,
    interval_probability: float = 0.95,
) -> dict[str, Any]:
    """Pool complete ABBA block differences with equal block weights.

    ``pair_variance`` preserves the scripts' average-of-block-variances
    convention; ``analytic_variance`` is the variance of the pooled mean.
    Synthetic noise and block intervals are diagnostics, not cross-session CIs.
    """
    blocks = _array(block_diffs)
    if blocks.ndim < 2 or blocks.shape[0] < 1:
        raise ValueError("block_diffs must have shape (n_blocks, ...)")
    n_blocks = int(blocks.shape[0])
    difference = np.mean(blocks, axis=0)
    if block_variances is None:
        pair_variance = np.full(blocks.shape[1:], np.nan, dtype=np.float64)
        analytic_variance = pair_variance.copy()
    else:
        variances = _array(block_variances)
        if variances.shape != blocks.shape:
            raise ValueError("block_variances must have the same shape as block_diffs")
        if np.any(variances < 0.0):
            raise ValueError("block variances cannot be negative")
        pair_variance = np.mean(variances, axis=0)
        analytic_variance = pair_variance / float(n_blocks)

    synthetic: dict[str, Any] = {"available": False}
    if synthetic_noise is not None:
        if n_synthetic < 2:
            raise ValueError("n_synthetic must be at least two")
        noise = _array(synthetic_noise)
        if np.any(noise < 0.0):
            raise ValueError("synthetic_noise cannot be negative")
        try:
            draws = np.random.default_rng(seed).normal(
                size=(n_synthetic, *blocks.shape)
            ) * noise
        except ValueError as exc:
            raise ValueError("synthetic_noise is not broadcastable to blocks") from exc
        empirical = np.var(np.mean(draws, axis=1), axis=0, ddof=1)
        synthetic = {
            "available": True,
            "n_synthetic": int(n_synthetic),
            "empirical_variance": empirical,
            "analytic_relative_l2": relative_l2(empirical, analytic_variance),
        }
    alpha = (1.0 - interval_probability) / 2.0
    return {
        "difference": difference,
        "pair_variance": pair_variance,
        "analytic_variance": analytic_variance,
        "n_blocks": n_blocks,
        "synthetic_noise_crosscheck": synthetic,
        "block_descriptive_interval": np.quantile(blocks, [alpha, 1.0 - alpha], axis=0),
        "interval_probability": float(interval_probability),
        "interval_kind": "complete_block_empirical_quantiles",
        "cross_session_confidence_interval": False,
    }


def session_resample(
    sessions: Sequence[ArrayLike],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    interval_probability: float = 0.95,
) -> dict[str, Any]:
    """Resample complete blocks within sessions and whole sessions.

    The interval is explicitly descriptive.  In particular, a small number of
    sessions does not license a population or cross-session confidence claim.
    """
    if not sessions:
        raise ValueError("at least one session is required")
    if n_resamples < 2:
        raise ValueError("n_resamples must be at least two")
    arrays = [_array(session) for session in sessions]
    if any(array.ndim < 2 or array.shape[0] < 1 for array in arrays):
        raise ValueError("each session must have shape (n_blocks, ...)")
    shape = arrays[0].shape[1:]
    if any(array.shape[1:] != shape for array in arrays):
        raise ValueError("all sessions must have the same difference shape")
    pooled = np.mean(np.concatenate(arrays, axis=0), axis=0)
    rng = np.random.default_rng(seed)
    resampled = np.empty((n_resamples, *shape), dtype=np.float64)
    for index in range(n_resamples):
        selected_sessions = rng.integers(0, len(arrays), size=len(arrays))
        selected_blocks = []
        for session_index in selected_sessions:
            session = arrays[int(session_index)]
            block_indices = rng.integers(0, session.shape[0], size=session.shape[0])
            selected_blocks.append(session[block_indices])
        resampled[index] = np.mean(np.concatenate(selected_blocks, axis=0), axis=0)
    alpha = (1.0 - interval_probability) / 2.0
    return {
        "difference": pooled,
        "n_sessions": len(arrays),
        "n_blocks": int(sum(array.shape[0] for array in arrays)),
        "n_resamples": int(n_resamples),
        "resampled_descriptive_interval": np.quantile(
            resampled, [alpha, 1.0 - alpha], axis=0
        ),
        "interval_probability": float(interval_probability),
        "interval_kind": "whole_session_and_complete_block_bootstrap",
        "cross_session_confidence_interval": False,
    }


def _normalised_rows(candidates: FloatArray) -> FloatArray:
    norms = np.linalg.norm(candidates, axis=1, keepdims=True)
    return np.divide(candidates, norms, out=np.zeros_like(candidates), where=norms > 0.0)


def effective_directions(gram: ArrayLike) -> dict[str, Any]:
    """Return the 90% cumulative-spectrum direction count and per-dim shares."""
    matrix = _array(gram)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("gram must be a square matrix")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("gram must be symmetric")
    eigenvalues = np.linalg.eigvalsh(matrix)[::-1]
    scale = max(1.0, float(np.max(np.abs(eigenvalues), initial=0.0)))
    if np.any(eigenvalues < -1e-10 * scale):
        raise ValueError("gram has a substantially negative eigenvalue")
    eigenvalues = np.maximum(eigenvalues, 0.0)
    total = float(np.sum(eigenvalues))
    shares = eigenvalues / total if total > 0.0 else np.zeros_like(eigenvalues)
    cumulative = np.cumsum(shares)
    indices = np.flatnonzero(cumulative >= 0.90)
    n_eff = int(indices[0] + 1) if indices.size else 0
    return {
        "n_eff": n_eff,
        "shares": shares,
        "cumulative_shares": cumulative,
        "eigenvalues": eigenvalues,
        "cumulative_share_threshold": 0.90,
    }


def direction_dedup(
    candidates: ArrayLike,
    phase_distance_matrix: ArrayLike,
    response_similarity_matrix: ArrayLike,
    *,
    phase_distance_max: float,
    response_similarity_min: float,
    response_opposition_min: float = 0.9,
    noise_stability: ArrayLike | None = None,
    measured_responses: ArrayLike | None = None,
) -> dict[str, Any]:
    """Greedily deduplicate only when phase AND response criteria both match.

    ``response_similarity_min`` 捕获近同向（余弦接近 +1）的冗余方向；
    ``response_opposition_min`` 捕获近反平行（余弦接近 -1）的冗余方向——
    两者在响应空间中共线，只贡献一个自由度。
    """
    directions = _array(candidates)
    phase_distance = _array(phase_distance_matrix)
    response_similarity = _array(response_similarity_matrix)
    if directions.ndim != 2:
        raise ValueError("candidates must have shape (n_directions, n_coefficients)")
    n_directions = directions.shape[0]
    expected_shape = (n_directions, n_directions)
    if phase_distance.shape != expected_shape or response_similarity.shape != expected_shape:
        raise ValueError("dedup matrices must both have shape (n_directions, n_directions)")
    if (
        phase_distance_max < 0.0
        or not 0.0 <= response_similarity_min <= 1.0
        or not 0.0 <= response_opposition_min <= 1.0
    ):
        raise ValueError("invalid dedup thresholds")
    retained: list[int] = []
    duplicates: list[dict[str, int]] = []
    for index in range(n_directions):
        match = next(
            (
                kept
                for kept in retained
                if phase_distance[index, kept] <= phase_distance_max
                and (
                    response_similarity[index, kept] >= response_similarity_min
                    or response_similarity[index, kept] <= -response_opposition_min
                )
            ),
            None,
        )
        if match is None:
            retained.append(index)
        else:
            duplicates.append({"candidate": index, "retained": match})
    retained_array = np.asarray(retained, dtype=np.int64)
    normalised = _normalised_rows(directions)
    before = effective_directions(normalised @ normalised.T)
    after = effective_directions(normalised[retained] @ normalised[retained].T)
    response_matrix = directions if measured_responses is None else _array(measured_responses)
    if response_matrix.ndim != 2 or response_matrix.shape[0] != n_directions:
        raise ValueError("measured_responses must use candidates as its first axis")
    singular_values = np.linalg.svd(response_matrix, compute_uv=False)
    squared = np.square(singular_values)
    total = float(np.sum(squared))
    spectrum = {
        "singular_values": singular_values,
        "energy_shares": squared / total if total > 0.0 else np.zeros_like(squared),
    }
    if noise_stability is None:
        stability: dict[str, Any] = {
            "available": False,
            "reason": "noise_stability_not_supplied",
        }
    else:
        values = _array(noise_stability)
        if values.shape[0] != n_directions:
            raise ValueError("noise_stability must use candidates as its first axis")
        per_direction = values.reshape(n_directions, -1)
        stability = {
            "available": True,
            "before_median": float(np.median(per_direction)),
            "after_median": float(np.median(per_direction[retained])),
            "before_max": float(np.max(per_direction)),
            "after_max": float(np.max(per_direction[retained])),
        }
    return {
        "retained_indices": retained_array,
        "duplicates": duplicates,
        "independent_direction_count_before": before["n_eff"],
        "independent_direction_count_after": after["n_eff"],
        "effective_directions_before": before,
        "effective_directions_after": after,
        "measured_spectrum": spectrum,
        "noise_stability": stability,
        "phase_distance_max": float(phase_distance_max),
        "response_similarity_min": float(response_similarity_min),
        "response_opposition_min": float(response_opposition_min),
    }


# --------------------------------------------------------------------------- #
# β 解析置信区间 / 模板门 / 鲁棒帧加权 / 帧预算（issue #260 离线部分）
#
# 这些函数只加新口径，不改动上面的 amplitude_ratio / cosine 等既有函数：
# 旧的点估计必须保持逐位一致，便于新旧并列对比。
# --------------------------------------------------------------------------- #

#: 双侧 95% 正态分位数。σ² 由整幅窗口（128×128 像素 × 多帧）池化估计，
#: 有效自由度远大于 30，t 分位与 1.96 的差 < 1%，故固定用 1.96。
BETA_CI_Z_95 = 1.96

#: MAD → 高斯 σ 的换算系数（正态一致估计量）。
_MAD_TO_SIGMA = 1.4826

#: 逐帧离群下权尺度：3σ 规则。固定常数，不按数据回看调整。
ROBUST_MAD_SCALE = 3.0

#: 最小二乘恒等式 residual ⟂ pred 的数值容差；只防实现失控，不作模板判据。
RESIDUAL_ORTHOGONALITY_TOL = 0.1

#: β 区间三态（见 classify_beta_interval）。
BETA_CI_STATES = ("inside", "low_confidence", "outside")


def beta_confidence_interval(
    diff: ArrayLike,
    pred: ArrayLike,
    noise_variance: ArrayLike,
    *,
    z: float = BETA_CI_Z_95,
) -> dict[str, Any]:
    """由噪声协方差传播 β 方差：``Var(β̂) = σ² / ‖pred‖²``。

    ``noise_variance`` 是差分窗口的逐像素方差图（或池化后的标量 σ²）；
    按 issue 口径取窗内均值，即既有 ``noise_rms²``。像素间近似独立，
    因此 ``β̂ = (diff·pred)/(pred·pred)`` 的方差为 σ²/‖pred‖²。
    返回的点估计与 :func:`amplitude_ratio` 之外的脚本 legacy β 同式，
    便于逐位校验。
    """
    measured = _array(diff).ravel()
    template = _array(pred).ravel()
    if measured.shape != template.shape:
        raise ValueError(
            f"beta_confidence_interval inputs have different sizes: "
            f"{measured.shape} vs {template.shape}"
        )
    variance = _array(noise_variance)
    sigma2 = float(np.mean(variance)) if variance.size else float("nan")
    pred_energy = float(template @ template)
    beta = float(measured @ template / pred_energy) if pred_energy > 0.0 else float("nan")
    if pred_energy > 0.0 and math.isfinite(sigma2) and sigma2 >= 0.0:
        beta_se = math.sqrt(sigma2 / pred_energy)
        ci_low = beta - z * beta_se
        ci_high = beta + z * beta_se
        ci_width = 2.0 * z * beta_se
    else:
        beta_se = ci_low = ci_high = ci_width = float("nan")
    return {
        "beta_point": beta,
        "beta_se": beta_se,
        "beta_ci_low": ci_low,
        "beta_ci_high": ci_high,
        "beta_ci_width": ci_width,
        "beta_ci_z": float(z),
        "noise_variance_mean": sigma2,
        "pred_energy": pred_energy,
        "variance_formula": "Var(beta) = sigma^2 / (pred . pred)",
    }


def classify_beta_interval(
    ci_low: float,
    ci_high: float,
    beta_range: tuple[float, float],
) -> str:
    """把 CI 相对 [low, high] 的位置分成三态。

    * ``inside``：CI 整体落入区间 → β 判据通过；
    * ``low_confidence``：CI 跨过区间边界（或不可计算）→ 低置信，待加帧，
      不直接判负；
    * ``outside``：CI 整体在区间外 → 高置信判负。
    """
    low, high = float(beta_range[0]), float(beta_range[1])
    if not (math.isfinite(float(ci_low)) and math.isfinite(float(ci_high))):
        return "low_confidence"
    if float(ci_low) >= low and float(ci_high) <= high:
        return "inside"
    if float(ci_high) < low or float(ci_low) > high:
        return "outside"
    return "low_confidence"


def template_consistency_gate(
    diff: ArrayLike,
    pred: ArrayLike,
    beta: float,
    cosine_vs_predicted: float,
    *,
    cosine_min: float,
) -> dict[str, Any]:
    """先判模板，再判 β：模板失配时 β 无效，并作为 L2 探针上报。

    两个条件：

    1. ``cosine_vs_predicted >= cosine_min``（沿用预注册门限，不按数据回看调整）；
    2. 残差与 pred 不相关。注意 β 用最小二乘估计时 ``residual ⟂ pred`` 是
       恒等式，因此这一项只校验估计器实现没有失控（容差
       :data:`RESIDUAL_ORTHOGONALITY_TOL`），真正的模板失配由余弦门判定。
    """
    measured = _array(diff)
    template = _array(pred)
    residual = measured - float(beta) * template
    residual_cos = cosine(residual, template)
    cos_value = float(cosine_vs_predicted)
    cos_ok = math.isfinite(cos_value) and cos_value >= float(cosine_min)
    orth_ok = math.isnan(residual_cos) or abs(residual_cos) <= RESIDUAL_ORTHOGONALITY_TOL
    valid = bool(cos_ok and orth_ok)
    reasons: list[str] = []
    if not cos_ok:
        reasons.append(f"cosine {cos_value} < {cosine_min}")
    if not orth_ok:
        reasons.append(
            f"residual 与 pred 相关 {residual_cos:.3g} "
            f"> {RESIDUAL_ORTHOGONALITY_TOL:g}"
        )
    return {
        "valid": valid,
        "state": "ok" if valid else "template_mismatch",
        "cosine_min": float(cosine_min),
        "residual_cosine": residual_cos,
        "residual_rms": _rms(residual),
        "reasons": reasons,
        "l2_probe_note": (
            "模板失配是 L2（调制体制改变）探针：上报硬件排查，不据此调阈值"
            if not valid
            else None
        ),
    }


def resolve_beta_state(
    *,
    template_valid: bool,
    ci_state: str,
    diff_snr: float,
    snr_min: float,
) -> str:
    """合并模板门、SNR 与 CI 三态，得到 β 的最终状态。

    ``low_confidence`` 优先于 ``outside``：低 SNR 下 CI 的方差模型
    （独立像素高斯噪声）不成立，不能把点估计或窄 CI 当成高置信判负依据。
    """
    if not template_valid:
        return "template_mismatch"
    if not math.isfinite(float(diff_snr)) or float(diff_snr) < float(snr_min):
        return "low_confidence"
    if ci_state not in BETA_CI_STATES:
        raise ValueError(f"unknown ci_state: {ci_state}")
    return ci_state


def robust_frame_weights(
    frames: ArrayLike,
    *,
    mad_scale: float = ROBUST_MAD_SCALE,
) -> dict[str, Any]:
    """按逐帧窗口总能量与峰值的 MAD 偏离给帧下权（Huber/Cauchy 型）。

    ``d_i = max(|sum_i - median(sum)|, |peak_i - median(peak)|) / (1.4826·MAD)``，
    ``w_i = 1 / (1 + (d_i / 3)²)``。3 是固定 3σ 规则，不按数据回看调整；
    MAD=0（全帧一致）时权重全为 1。
    """
    stack = _array(frames)
    if stack.ndim != 3:
        raise ValueError(f"frames must be (n, h, w), got {stack.shape}")

    def _zscores(values: np.ndarray) -> np.ndarray:
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median))) * _MAD_TO_SIGMA
        if mad <= 0.0:
            # 超过半数帧完全相同时 MAD 退化：用相对中位数的平均绝对偏差兜底，
            # 否则单个离群帧会因为 MAD=0 被误当成正常帧。
            mad = float(np.mean(np.abs(values - median)))
        if mad <= 0.0:
            return np.zeros_like(values)
        return np.abs(values - median) / mad

    sums = stack.reshape(stack.shape[0], -1).sum(axis=1)
    peaks = stack.reshape(stack.shape[0], -1).max(axis=1)
    z_scores = np.maximum(_zscores(sums), _zscores(peaks))
    scale = float(mad_scale)
    if scale <= 0.0:
        raise ValueError("mad_scale must be positive")
    weights = 1.0 / (1.0 + np.square(z_scores / scale))
    return {
        "weights": weights,
        "z_scores": z_scores,
        "n_downweighted": int(np.count_nonzero(weights < 0.5)),
        "mad_scale": scale,
        "frame_sum": sums,
        "frame_peak": peaks,
    }


def frame_budget(
    *,
    current_snr: float,
    target_snr: float,
    frames_per_probe: int,
    probes_per_block: int = 4,
) -> dict[str, Any]:
    """每探针帧预算：逐帧噪声独立时 SNR ∝ √n，故 n ∝ SNR²。

    ``n_target = n_now × (SNR_target / SNR_now)²``。这是采集前预算依据，
    不是把低 SNR 块事后救成通过。
    """
    now = float(current_snr)
    target = float(target_snr)
    n_now = int(frames_per_probe)
    if not (math.isfinite(now) and now > 0.0 and math.isfinite(target) and target > 0.0):
        raise ValueError("current_snr and target_snr must be positive finite")
    if n_now <= 0:
        raise ValueError("frames_per_probe must be positive")
    inflation = (target / now) ** 2
    n_target = int(math.ceil(n_now * inflation))
    return {
        "current_snr": now,
        "target_snr": target,
        "frames_per_probe_now": n_now,
        "frames_per_probe_required": n_target,
        "inflation_factor": inflation,
        "total_frames_per_block": int(probes_per_block) * n_target,
        "formula": (
            "n_target = n_now * (SNR_target / SNR_now)^2 "
            "(per-frame noise independent, SNR ~ sqrt(n))"
        ),
    }
