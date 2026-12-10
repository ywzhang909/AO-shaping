"""Tests for the exposure-normalization helpers.

The 2026-12-09 bench batch measured the real 0.05 ms and 0.20 ms flat fields:
dark median 15 counts, per-ms total-flux ratio 0.801 (≈20% camera
nonlinearity).  These tests reproduce those exact rows -- the report's
465,928 / 1,492,217 and the 0.801 ratio -- and pin the ok/warn/reject bands so
a future hardware run flags a cross-exposure mismatch instead of silently
scaling by exposure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.exposure_normalization import (
    DARK_MEDIAN_COUNTS,
    EXPOSURE_OK_BAND,
    EXPOSURE_REJECT_BAND,
    check_cross_exposure_ratio,
    cross_exposure_ledger,
    cross_exposure_ratio,
    dark_subtracted_flux,
    per_ms_flux,
)

ROOT = Path(__file__).resolve().parents[4]
RUN_BASE = ROOT / "data/debug/target_phase_bench_capture_20261209/run_20261209T032833Z"
FLAT_LOW = RUN_BASE / "probe/01_flat.npy"
FLAT_HIGH = RUN_BASE / "flat_pre.npy"

pytestmark = pytest.mark.skipif(
    not (FLAT_LOW.exists() and FLAT_HIGH.exists()),
    reason="need the 20261209 real flat fields in data/debug",
)


def _real_frames() -> tuple[np.ndarray, np.ndarray]:
    return np.load(FLAT_LOW), np.load(FLAT_HIGH)


def test_real_frames_reproduce_report_rows() -> None:
    """The real 0.05/0.20 ms flats give the report's exact total-flux rows."""
    low, high = _real_frames()
    # Dark median is 15 counts on both flat fields.
    assert float(np.median(low)) == pytest.approx(DARK_MEDIAN_COUNTS)
    assert float(np.median(high)) == pytest.approx(DARK_MEDIAN_COUNTS)
    # Report §3.2: 465,928 and 1,492,217 (dark-pedestal subtracted, not clipped).
    assert dark_subtracted_flux(low, dark_counts=DARK_MEDIAN_COUNTS) == pytest.approx(465928.0)
    assert dark_subtracted_flux(high, dark_counts=DARK_MEDIAN_COUNTS) == pytest.approx(1492217.0)


def test_per_ms_flux_and_ratio_match_report() -> None:
    low, high = _real_frames()
    per_low = per_ms_flux(low, 0.05)
    per_high = per_ms_flux(high, 0.20)
    assert per_low == pytest.approx(9_318_560.0)
    assert per_high == pytest.approx(7_461_085.0)
    ratio = cross_exposure_ratio(per_low, per_high)
    assert ratio == pytest.approx(0.8015, rel=2e-3)


def test_cross_exposure_ratio_is_warned_not_rejected() -> None:
    """0.801 is outside the ok band but inside the reject band: warn."""
    level, message = check_cross_exposure_ratio(0.8015)
    assert level == "warn"
    assert "nonlinearity" in message


def test_ok_and_reject_bands() -> None:
    ok, _ = check_cross_exposure_ratio(1.0)
    assert ok == "ok"
    ok, _ = check_cross_exposure_ratio(EXPOSURE_OK_BAND[0] * 1.01)
    assert ok == "ok"
    warn, _ = check_cross_exposure_ratio(0.7)
    assert warn == "warn"
    reject, _ = check_cross_exposure_ratio(0.3)
    assert reject == "reject"
    reject, _ = check_cross_exposure_ratio(1.0 / 0.3)
    assert reject == "reject"


def test_cross_exposure_ledger_verdict() -> None:
    low, high = _real_frames()
    ledger = cross_exposure_ledger({0.05: low, 0.20: high})
    assert ledger["flux_per_ms_0.05ms"] == pytest.approx(9_318_560.0)
    assert ledger["flux_per_ms_0.2ms"] == pytest.approx(7_461_085.0)
    assert ledger["ratio_high_over_low"] == pytest.approx(0.8015, rel=2e-3)
    assert ledger["consistency_level"] == "warn"


def test_bad_exposure_raises() -> None:
    frame = np.zeros((4, 4))
    with pytest.raises(ValueError):
        per_ms_flux(frame, 0.0)
    with pytest.raises(ValueError):
        per_ms_flux(frame, -1.0)


def test_reject_band_constant_is_stricter_than_ok_band() -> None:
    assert EXPOSURE_REJECT_BAND[0] < EXPOSURE_OK_BAND[0]
    assert EXPOSURE_REJECT_BAND[1] > EXPOSURE_OK_BAND[1]