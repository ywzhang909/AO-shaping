"""Offline contract tests for the run-success verdict (no hardware).

Pins the F10 separation:

* ``rounds == 0`` and a ``-10002`` occurrence are both ``no_success``;
* the cache speedup is reported from the same call but never changes the
  verdict and never becomes a combined "benefit" number;
* the release/reopen interval (``--post-acquire-delay-s 210``) is its own gate.
"""

from __future__ import annotations

import pytest

from ao_shaping.utils.io.run_success import (
    DEFAULT_RELEASE_REOPEN_INTERVAL_S,
    NO_SUCCESS,
    SLM_ABSENT_CODE,
    SLM_ABSENT_WAITABLE,
    SUCCESS,
    run_success_verdict,
)

CACHE = {
    "build_ms_before": 935.0,
    "build_ms_after": 245.0,
    "total_ms_before": 2504.0,
    "total_ms_after": 1659.0,
}


def test_zero_rounds_is_not_success() -> None:
    verdict = run_success_verdict(0, [], CACHE)

    assert verdict.verdict == NO_SUCCESS
    assert verdict.success is False
    assert verdict.device_success is False
    assert verdict.device.rounds == 0
    assert verdict.device.rounds_gate_ok is False
    assert any("rounds_recorded=0" in reason for reason in verdict.reasons)


def test_an_empty_round_sequence_is_also_zero_rounds() -> None:
    verdict = run_success_verdict([], [], CACHE)

    assert verdict.verdict == NO_SUCCESS
    assert verdict.device.rounds == 0


def test_slm_absent_code_is_not_success_and_not_waitable() -> None:
    verdict = run_success_verdict(11, [SLM_ABSENT_CODE], CACHE)

    assert verdict.verdict == NO_SUCCESS
    assert verdict.success is False
    assert verdict.device.slm_absent_seen is True
    assert verdict.device.slm_absent_waitable is False
    assert SLM_ABSENT_WAITABLE is False
    assert any("waitable" in reason for reason in verdict.reasons)


def test_slm_absent_is_recognised_inside_a_logged_error_message() -> None:
    verdict = run_success_verdict(
        10,
        ["SantecError: 无法打开SLM #1 (错误码: -10002, 未找到USB设备)"],
        CACHE,
    )

    assert verdict.verdict == NO_SUCCESS
    assert verdict.device.slm_absent_seen is True
    assert verdict.device.usb_error_codes == (-10002,)


def test_a_clean_run_is_success() -> None:
    verdict = run_success_verdict(11, [], CACHE)

    assert verdict.verdict == SUCCESS
    assert verdict.success is True
    assert verdict.reasons == ()


def test_cache_speed_and_device_outcome_are_separate_fields() -> None:
    verdict = run_success_verdict(0, [], CACHE)

    # Device side: no round landed.
    assert verdict.device.success is False
    assert verdict.device_success is False

    # Cache side: model refit numbers are still reported.
    assert verdict.cache.available is True
    assert verdict.cache.build_speedup == pytest.approx(935.0 / 245.0)
    assert verdict.cache.total_speedup == pytest.approx(2504.0 / 1659.0)
    assert verdict.cache_build_speedup == pytest.approx(935.0 / 245.0)

    payload = verdict.as_dict()
    assert set(payload) == {"verdict", "success", "device", "cache", "reasons"}
    assert "benefit" not in payload
    assert payload["device"]["success"] is False
    assert payload["cache"]["build_speedup"] == pytest.approx(935.0 / 245.0)


@pytest.mark.parametrize(
    ("interval", "gate_ok", "expected_verdict"),
    [
        (209.0, False, NO_SUCCESS),
        (210.0, True, SUCCESS),
        (210.4, True, SUCCESS),
    ],
)
def test_release_reopen_interval_is_its_own_gate(
    interval: float, gate_ok: bool, expected_verdict: str
) -> None:
    verdict = run_success_verdict(11, [], CACHE, release_reopen_interval_s=interval)

    assert verdict.device.release_reopen_gate_ok is gate_ok
    assert verdict.device.release_reopen_required_s == DEFAULT_RELEASE_REOPEN_INTERVAL_S
    assert verdict.verdict == expected_verdict


def test_an_unmeasured_release_reopen_interval_is_reported_as_none() -> None:
    verdict = run_success_verdict(11, [], CACHE)

    assert verdict.device.release_reopen_gate_ok is None
    assert verdict.device.release_reopen_interval_s is None
    assert verdict.device.release_reopen_required_s == 210.0
    assert verdict.success is True


def test_missing_cache_stats_yield_an_unavailable_report() -> None:
    verdict = run_success_verdict(1)

    assert verdict.cache.available is False
    assert verdict.cache.build_speedup is None
    assert verdict.success is True


def test_precomputed_cache_speedup_is_accepted_without_timings() -> None:
    verdict = run_success_verdict(1, [], {"build_speedup": 3.8, "entries": 3})

    assert verdict.cache.available is True
    assert verdict.cache.build_speedup == pytest.approx(3.8)
    assert verdict.cache.entries == 3
