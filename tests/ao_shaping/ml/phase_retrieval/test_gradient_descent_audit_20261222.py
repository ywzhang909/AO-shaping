"""Offline audit tests for the Yan (2026) gradient-descent phase fitting baseline.

These tests pin the audited upstream-faithful contract: zero-phase initialisation,
upstream Fresnel parameters, Adam/StepLR/MSE fitting, the frozen reconstruction
gate that cannot be relaxed, and the identity of the real transfer shaping phase
plates used as bench control. No device, USB or camera access is performed.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from ml.phase_retrieval import registry as ml_registry
from ml.phase_retrieval.adapters import FresnelConfig, GradientDescentAdapter
from ml.phase_retrieval.propagation import propagate

REPO_ROOT = Path(__file__).resolve().parents[4]
REPRO_REPORT = (
    REPO_ROOT / "data" / "debug" / "yan2026_gradient_descent_20261222" / "repro_report.json"
)


def _synthetic_pair(grid: int = 32, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic upstream-forward (intensity, source) pair."""
    rng = np.random.default_rng(seed)
    source = np.ones((grid, grid), dtype=np.float32)
    truth = rng.uniform(0.0, 2.0, size=(grid, grid)).astype(np.float32)
    cfg = FresnelConfig()
    field = torch.as_tensor(source, dtype=torch.float32) * torch.exp(
        1j * torch.as_tensor(truth, dtype=torch.float32)
    )
    propagated = propagate(field, cfg.gridsize, cfg.wavelength, cfg.prop_dist)
    intensity = (propagated.abs() ** 2).cpu().numpy().astype(np.float32)
    return intensity, source


def _captured_initial_phase(adapter: GradientDescentAdapter, intensity: np.ndarray) -> torch.Tensor:
    """Capture the optimised phase parameter before the first Adam step."""
    captured: list[torch.Tensor] = []
    real_adam = torch.optim.Adam

    def _recording_adam(params, *args, **kwargs):
        for param in params:
            captured.append(param.detach().clone())
        return real_adam(params, *args, **kwargs)

    with patch("torch.optim.Adam", side_effect=_recording_adam):
        adapter.recover_phase(intensity)
    assert len(captured) == 1
    return captured[0]


def test_gradient_descent_starts_from_upstream_zero_phase() -> None:
    """Upstream ``machine.phase_object.zero_()`` makes zero phase the valid start."""
    intensity, source = _synthetic_pair()
    adapter = GradientDescentAdapter(seed=22, iterations=2, device="cpu")
    initial = _captured_initial_phase(adapter, intensity)
    assert initial.shape == intensity.shape
    assert float(initial.abs().max()) == 0.0


def test_gradient_descent_upstream_forward_parameters() -> None:
    """FresnelConfig defaults match the upstream Fresnel_propagator attributes."""
    cfg = FresnelConfig()
    assert cfg.gridsize == 256e-6
    assert cfg.wavelength == 1e-10
    assert cfg.prop_dist == 0.1
    assert GradientDescentAdapter(seed=22, iterations=30, device="cpu").iterations == 30
    assert GradientDescentAdapter(seed=22, iterations=200, lr=1e-3, device="cpu").lr == 1e-3


def test_gradient_descent_more_iterations_never_increases_training_loss() -> None:
    """The optimiser is monotone on the fitted intensity MSE at fixed seed."""
    intensity, source = _synthetic_pair()
    results = {}
    for iterations in (30, 200):
        adapter = GradientDescentAdapter(seed=22, iterations=iterations, device="cpu")
        results[iterations] = adapter.recover_phase(intensity, source_intensity=source)
        assert np.isfinite(results[iterations].phase).all()
    assert results[30].meta["loss"] >= results[200].meta["loss"] - 1e-7


def test_gradient_descent_is_deterministic_at_fixed_seed() -> None:
    """Two identical calls with the same seed give bitwise equal phases."""
    intensity, source = _synthetic_pair()
    adapter = GradientDescentAdapter(seed=22, iterations=6, device="cpu")
    first = adapter.recover_phase(intensity, source_intensity=source).phase
    second = adapter.recover_phase(intensity, source_intensity=source).phase
    assert np.array_equal(first, second)


@pytest.mark.parametrize(
    ("mae", "ssim", "frcm", "expected_pass", "expected_reasons"),
    [
        (0.050, 0.900, 0.200, True, 0),
        (0.078049, 0.869293, 0.222099, False, 3),
        (0.077885, 0.869508, 0.148025, False, 2),
    ],
)
def test_frozen_phase_reconstruction_gate_is_not_relaxable(
    tmp_path: Path, mae: float, ssim: float, frcm: float, expected_pass: bool, expected_reasons: int
) -> None:
    """Frozen thresholds are applied strictly by ``sim_verdict``."""
    assert ml_registry.EFFECTIVE_MAE_MAX == 0.050
    assert ml_registry.EFFECTIVE_SSIM_MIN == 0.900
    assert ml_registry.EFFECTIVE_FRCM_MAX == 0.200
    summary_dir = tmp_path / "phasegan" / "gradient_descent"
    summary_dir.mkdir(parents=True)
    payload = {
        "metrics": {
            "mae": {"mean": mae},
            "ssim": {"mean": ssim},
            "frcm": {"mean": frcm},
        }
    }
    (summary_dir / "metrics_summary.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    verdict = ml_registry.sim_verdict("gradient_descent", repro_root=tmp_path)
    assert verdict.passed is expected_pass
    assert len(verdict.reasons) == expected_reasons


@pytest.mark.skipif(not REPRO_REPORT.exists(), reason="offline reproduction report not generated")
def test_offline_reproduction_report_preserves_frozen_verdict_and_control_identity() -> None:
    """Saved offline diagnostics must keep frozen verdicts and real transfer control."""
    report = json.loads(REPRO_REPORT.read_text(encoding="utf-8"))
    assert report["offline_only"] is True
    by_iterations = {run["iterations"]: run for run in report["runs"]}
    assert set(by_iterations) >= {30, 200}
    for run in by_iterations.values():
        assert run["frozen_phase_gate"]["passed"] is False
        assert run["amplitude"]["pred_std_mean"] < run["amplitude"]["truth_std_mean"]
        assert run["per_sample"]["pass_mae_le_0p05"] == 37
    control = report["real_transfer_control"]
    assert control["measurement_status"] == "实测确认"
    assert control["frozen_e0"] == 76686202.0
    for plate in control["plates"].values():
        assert plate["identical"] is True
        assert plate["final_sha256"] == plate["transfer_sha256"]
    assert set(control["r262_transfer_frozen_metrics"]) == {"cross", "star"}
