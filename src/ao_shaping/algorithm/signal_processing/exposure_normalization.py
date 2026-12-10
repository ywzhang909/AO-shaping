"""Exposure normalization for measured far-field frames.

The physical forward models irradiance, and exposure enters only through the
additive ``bias_counts / exposure_ms`` term (``FrozenDefocusForward.predict``).
The measurement side therefore normalizes counts by exposure time to compare
frames taken at different exposures.  The 2026-12-09 bench batch showed the
camera is *not* perfectly linear: the flat field at 0.20 ms carries only 0.801
of the 0.05 ms total flux when both are normalized per millisecond
(``report/shape_trials/forward_recalib_offline_20261210/`` §3.2).  That is a
~20% camera nonlinearity: a per-ms comparison is still the right starting
point, but cross-exposure ratios must be checked and flagged instead of
assumed to be 1.0.

Convention (matches the report tables): dark is subtracted as the median dark
counts (15 counts on the 20261209 batch) times the pixel count -- a uniform
pedestal, *not* a per-pixel dark frame -- and the subtraction is not clipped,
so the reported flux ``sum(frame) - dark_pedestal * n_pixels`` reproduces the
report's 465,928 / 1,492,217 rows exactly.
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

#: Median dark level of the 2026-12-09 bench batch (counts).  The dark frames
#: of that run read a flat median of 15 counts at full resolution.
DARK_MEDIAN_COUNTS: float = 15.0

#: Cross-exposure per-ms total-flux ratio says "ok" inside this band.  The
#: 20261209 batch measured 0.801, which falls in the warn band below.
EXPOSURE_OK_BAND: tuple[float, float] = (0.85, 1.0 / 0.85)

#: Ratios outside this band mean the two frames are not comparable per-ms
#: (files swapped, exposure metadata wrong) and must be rejected.
EXPOSURE_REJECT_BAND: tuple[float, float] = (0.6, 1.0 / 0.6)


def dark_pedestal_counts(frame: npt.NDArray[np.floating]) -> float:
    """Median dark level of a frame, as a scalar pedestal in counts."""
    return float(np.median(np.asarray(frame, dtype=np.float64)))


def dark_subtracted_flux(
    frame: npt.NDArray[np.floating],
    dark_counts: float = DARK_MEDIAN_COUNTS,
) -> float:
    """Total flux after subtracting a uniform dark pedestal (not clipped).

    ``sum(frame) - dark_counts * n_pixels``.  No clipping: it reproduces the
    report's convenience exactly and a per-pixel negative (a pixel below the
    pedestal) cancels in the sum.
    """
    arr = np.asarray(frame, dtype=np.float64)
    return float(arr.sum()) - float(dark_counts) * float(arr.size)


def per_ms_flux(
    frame: npt.NDArray[np.floating],
    exposure_ms: float,
    dark_counts: float = DARK_MEDIAN_COUNTS,
) -> float:
    """Per-millisecond normalized total flux of one frame."""
    exposure = float(exposure_ms)
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError(f"exposure_ms must be finite and positive, got {exposure_ms!r}")
    return dark_subtracted_flux(frame, dark_counts=dark_counts) / exposure


def cross_exposure_ratio(
    low_exposure_flux_per_ms: float,
    high_exposure_flux_per_ms: float,
) -> float:
    """Per-ms normalized flux ratio ``high / low`` (≈1.0 for a linear camera)."""
    if low_exposure_flux_per_ms <= 0:
        raise ValueError("low-exposure per-ms flux must be positive")
    return float(high_exposure_flux_per_ms) / float(low_exposure_flux_per_ms)


def check_cross_exposure_ratio(
    ratio: float,
    *,
    ok_band: tuple[float, float] = EXPOSURE_OK_BAND,
    reject_band: tuple[float, float] = EXPOSURE_REJECT_BAND,
) -> tuple[str, str]:
    """Classify a cross-exposure per-ms ratio as ok / warn / reject.

    Returns ``(level, message)`` where ``level`` is one of ``"ok"``, ``"warn"``
    or ``"reject"``:

    * ``ok``: the ratio sits inside ``ok_band`` -- the two frames agree
      per-ms within measurement noise;
    * ``warn``: inside ``reject_band`` but outside ``ok_band`` -- camera
      nonlinearity comparable to the measured 0.801 is present, so the
      absolute per-ms scale is biased (``diff_snr`` calibration), but the
      structural (β / cosine) comparison is still meaningful;
    * ``reject``: outside ``reject_band`` -- the frames are not comparable at
      all (wrong exposure metadata, swapped files).
    """
    ratio = float(ratio)
    if not np.isfinite(ratio):
        return "reject", f"cross-exposure ratio is not finite: {ratio!r}"
    lo, hi = (float(ok_band[0]), float(ok_band[1]))
    if lo <= ratio <= hi:
        return "ok", f"per-ms flux ratio {ratio:.3f} inside ok band [{lo:.3f}, {hi:.3f}]"
    rlo, rhi = (float(reject_band[0]), float(reject_band[1]))
    if rlo <= ratio <= rhi:
        return "warn", (
            f"per-ms flux ratio {ratio:.3f} outside ok band [{lo:.3f}, {hi:.3f}] "
            f"-- camera nonlinearity ({ratio*100:.0f}% of expectation); "
            "per-ms absolute scale biased, structural comparison still valid"
        )
    return "reject", (
        f"per-ms flux ratio {ratio:.3f} outside reject band [{rlo:.3f}, {rhi:.3f}] "
        "-- frames not comparable per-ms (exposure metadata or file mix-up)"
    )


def cross_exposure_ledger(
    frames_by_exposure: dict[float, npt.NDArray[np.floating]],
    *,
    dark_counts: float = DARK_MEDIAN_COUNTS,
    ok_band: tuple[float, float] = EXPOSURE_OK_BAND,
    reject_band: tuple[float, float] = EXPOSURE_REJECT_BAND,
) -> dict[str, float | str]:
    """Per-ms flux ledger across exposures plus the consistency verdict.

    ``frames_by_exposure`` maps ``exposure_ms`` to a frame (one frame per
    exposure; the first array of a multi-frame batch suffices).  Returns a
    run-record dict with, per exposure, the dark-subtracted flux and the per-ms
    flux, plus ``ratio_high_over_low`` (larger exposure / smaller exposure) and
    ``consistency_level`` / ``consistency_message`` from
    :func:`check_cross_exposure_ratio`.  When fewer than two exposures are
    given, the ratio and verdict are ``None`` / ``"ok"`` (nothing to compare).
    """
    out: dict[str, float | str] = {}
    fluxes: dict[float, float] = {}
    for exposure, frame in frames_by_exposure.items():
        exp = float(exposure)
        frozen = per_ms_flux(frame, exp, dark_counts=dark_counts)
        fluxes[exp] = frozen
        out[f"flux_per_ms_{exp:g}ms"] = frozen
    if len(fluxes) >= 2:
        ordered = sorted(fluxes)
        low, high = ordered[0], ordered[-1]
        ratio = cross_exposure_ratio(fluxes[low], fluxes[high])
        level, message = check_cross_exposure_ratio(
            ratio, ok_band=ok_band, reject_band=reject_band
        )
        out["ratio_high_over_low"] = ratio
        out["consistency_level"] = level
        out["consistency_message"] = message
    else:
        out["ratio_high_over_low"] = None
        out["consistency_level"] = "ok"
        out["consistency_message"] = "single exposure: nothing to compare"
    return out