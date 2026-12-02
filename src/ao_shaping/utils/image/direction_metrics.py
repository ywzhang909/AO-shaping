"""Pure numerical primitives for measured-direction ABBA analysis.

The functions here deliberately do not read manifests, designs, or image files.
Arrays containing several frames or blocks use their first axis as the sample
axis.  No function opens or controls hardware.
"""

from __future__ import annotations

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
