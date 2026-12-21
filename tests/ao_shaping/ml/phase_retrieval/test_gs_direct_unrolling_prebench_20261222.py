"""Offline tests for the GS direct unrolling device-free pre-bench gate entry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase_retrieval import prebench_gate_gs_direct_unrolling_20261222 as entry  # noqa: E402


def test_upstream_frcm_reference_matches_our_frcm_on_random_pairs() -> None:
    """Our FRCM equals the faithful upstream-formula port on arbitrary pairs."""
    from ml.phase_retrieval.metrics import frcm_phase

    rng = np.random.default_rng(7)
    for n in (16, 32):
        a = rng.uniform(-np.pi, np.pi, size=(n, n)).astype(np.float32)
        b = rng.uniform(-np.pi, np.pi, size=(n, n)).astype(np.float32)
        ours = frcm_phase(a, b)
        reference = entry.upstream_frcm_reference(a, b)
        assert ours == pytest.approx(reference, abs=1e-6)


def test_upstream_frcm_reference_is_symmetric_and_self_zero() -> None:
    a = np.linspace(-np.pi, np.pi, 32 * 32, dtype=np.float32).reshape(32, 32)
    assert entry.upstream_frcm_reference(a, a) == pytest.approx(0.0, abs=1e-6)
    assert entry.upstream_frcm_reference(a, a) == pytest.approx(
        entry.upstream_frcm_reference(a, a.copy()), abs=1e-9
    )


def test_entry_is_device_free_and_reports_nogo() -> None:
    """The entry must be device-free and enforce the frozen NO-GO verdict."""
    report = entry.build_report(entry.DEFAULT_REPRO_ROOT)
    assert report["device_free"] is True
    assert report["dry_run_only"] is True
    assert report["algorithm"] == "gs_direct_unrolling"
    assert report["blocking_gates"]["frozen_simulation_gate"] == "NO-GO"
    assert report["overall_decision"] == "NO-GO"
    assert report["auto_stop_before_device"] is True


def test_capture_hash_gate_is_blocked_not_partially_passed() -> None:
    """13 retained frames must not be mistaken for a passed 20-frame gate."""
    capture = entry.audit_capture_hash_gate()
    assert capture["frame_count"] == 13
    assert capture["expected_frame_count"] == 20
    assert capture["decision"] == "NO-GO"
    assert capture["hash_verified"] == 13
    assert capture["hash_failed"] == 0
    assert any("frame_count" in reason for reason in capture["reasons"])


def test_frozen_gate_values_are_unmodified() -> None:
    frozen = entry.audit_frozen_gate(entry.DEFAULT_REPRO_ROOT)
    assert frozen["mae"] == pytest.approx(0.027098166281357406)
    assert frozen["ssim"] == pytest.approx(0.9651869700487157)
    assert frozen["frcm"] == pytest.approx(0.3102200735641328)
    assert frozen["passed"] is False
    assert frozen["gate"] == {"mae_max": 0.05, "ssim_min": 0.9, "frcm_max": 0.2}
