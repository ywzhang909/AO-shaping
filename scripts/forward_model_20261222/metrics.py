"""冻结口径的正向预测指标实现（与 plan.md 一一对应）。"""
from __future__ import annotations

from typing import Any

import numpy as np
from skimage.metrics import structural_similarity as ssim

CCD_CROP = 128
RADIAL_EDGES = np.array([0.0, 8.0, 16.0, 32.0, 64.0])
RNG_SEED = 20261203


def _finite(value: float | None) -> float | None:
    """Return None for non-finite metrics instead of a misleading score."""
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def radial_distribution(image: np.ndarray) -> np.ndarray:
    """Four annulus energy fractions around the frozen crop centre."""
    yy, xx = np.mgrid[:CCD_CROP, :CCD_CROP]
    radius = np.hypot(yy - (CCD_CROP / 2 - 0.5), xx - (CCD_CROP / 2 - 0.5))
    hist, _ = np.histogram(radius, bins=RADIAL_EDGES, weights=image)
    total = float(hist.sum())
    return hist / total if total > 0 else np.full(4, np.nan)


def one_sample(predicted: np.ndarray, measured: np.ndarray) -> dict[str, float | None]:
    """Compute all frozen metrics for one normalized image pair."""
    pred = np.asarray(predicted, dtype=np.float64)
    meas = np.asarray(measured, dtype=np.float64)
    mean_meas = float(meas.mean())
    nrmse = float(np.sqrt(np.mean((pred - meas) ** 2)) / mean_meas) if mean_meas > 0 else None
    mae = float(np.mean(np.abs(pred - meas)))
    data_range = float(meas.max())  # 冻结口径：plan.md 定义 data_range=max(I_meas)
    ssim_value = ssim(pred, meas, data_range=data_range, win_size=7, gaussian_weights=False)
    pearson = float(np.corrcoef(pred.ravel(), meas.ravel())[0, 1])
    q_pred = radial_distribution(pred)
    q_meas = radial_distribution(meas)
    tv = float(0.5 * np.sum(np.abs(q_pred - q_meas)))
    total_p = float(pred.sum())
    total_m = float(meas.sum())
    cy_p, cx_p = np.mgrid[:CCD_CROP, :CCD_CROP]
    py = float((cy_p * pred).sum() / total_p)
    px = float((cx_p * pred).sum() / total_p)
    my = float((cy_p * meas).sum() / total_m)
    mx = float((cx_p * meas).sum() / total_m)
    gy_p, gx_p = np.gradient(pred)
    gy_m, gx_m = np.gradient(meas)
    gp = np.hypot(gy_p, gx_p).ravel()
    gm = np.hypot(gy_m, gx_m).ravel()
    grad_pearson = float(np.corrcoef(gp, gm)[0, 1]) if gp.std() > 0 and gm.std() > 0 else None
    delta_pred = (pred - pred.mean()).ravel()
    delta_meas = (meas - meas.mean()).ravel()
    denom = float(np.linalg.norm(delta_pred) * np.linalg.norm(delta_meas))
    cosine = float(delta_pred @ delta_meas / denom) if denom > 0 else None
    return {
        "nrmse": _finite(nrmse),
        "mae": _finite(mae),
        "ssim": _finite(ssim_value),
        "pearson": _finite(pearson),
        "energy_tv": _finite(tv),
        "centroid_error_px": _finite(float(np.hypot(py - my, px - mx))),
        "gradient_pearson": _finite(grad_pearson),
        "difference_cosine": _finite(cosine),
        **{f"energy_bin_{i}": _finite(float(q_meas[i])) for i in range(4)},
        **{f"energy_bin_{i}_pred": _finite(float(q_pred[i])) for i in range(4)},
    }


def summarize(values: list[dict[str, float | None]]) -> dict[str, float | None]:
    """Median of per-pattern metrics; None values are retained as None."""
    out: dict[str, float | None] = {}
    for key in values[0]:
        seq = np.array([v[key] for v in values if v[key] is not None], dtype=np.float64)
        out[key] = float(np.median(seq)) if seq.size else None
    return out


def paired_effect(values_a: list[dict[str, float | None]], values_b: list[dict[str, float | None]], key: str, *, lower_better: bool) -> dict[str, Any]:
    """Paired bootstrap effect of ``b`` over ``a``, positive means improvement.

    ``values_a`` is the reference and ``values_b`` the candidate. Following the
    frozen criterion (``data/debug/sim2f_issue272_effect_20261221/plan.md``),
    the paired difference ``Δ`` is oriented so that positive is beneficial:
    ``b - a`` when higher is better, ``a - b`` when lower is better.
    """
    rng = np.random.default_rng(RNG_SEED)
    diff = np.array(
        [
            (b[key] - a[key]) if not lower_better else (a[key] - b[key])
            for a, b in zip(values_a, values_b)
            if a[key] is not None and b[key] is not None
        ],
        dtype=np.float64,
    )
    if diff.size < 2:
        return {"n": int(diff.size), "mean": None, "ci_low": None, "ci_high": None, "paired_std": None}
    boot = rng.choice(diff, size=(2000, diff.size), replace=True).mean(axis=1)
    ci_low, ci_high = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    std = float(diff.std(ddof=1))
    return {
        "n": int(diff.size),
        "mean": float(diff.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "paired_std": std,
        "effective": bool(diff.mean() > 2.0 * std and ci_low > 0.0),
        "harmful": bool(ci_high < 0.0),
    }
