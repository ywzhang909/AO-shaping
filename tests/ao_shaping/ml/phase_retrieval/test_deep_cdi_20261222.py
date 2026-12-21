"""Focused offline tests for the Deep-CDI phase-retrieval method.

The frozen verdict is pinned exactly so that a later code change cannot
silently move MAE / SSIM / FRCM, the gate reason, or the adapter rejection.
Metric faithfulness is checked against the saved per-sample arrays, and the
faithful upstream port is pinned by its parameter count and output shape.
No device, driver or network access is used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.phase_retrieval import (
    AlgorithmUnavailableError,
    build_effective_adapter,
    sim_verdict,
    wrap_phase,
)
from ml.phase_retrieval import registry as ml_registry
from ml.phase_retrieval.metrics import frcm_phase, mae_phase, ssim_phase
from ml.phase_retrieval.ports.deepcdi_upstream import DeepCDIUpstreamNet

ROOT = Path(__file__).resolve().parents[4]
REPRO_ROOT = ml_registry.DEFAULT_REPRO_ROOT
METHOD_DIR = REPRO_ROOT / "phasegan" / "deep_cdi"

#: Exact frozen values from ``metrics_summary.json`` (reproduced 2026-12-22).
FROZEN_MAE = 0.04006069952622056
FROZEN_SSIM = 0.8788643596059371
FROZEN_FRCM = 0.1837278458620101
FROZEN_N_PARAMS = 2776144
FAITHFUL_N_PARAMS = 9445408


def _has_frozen_evidence() -> bool:
    return (METHOD_DIR / "metrics_summary.json").exists() and (
        METHOD_DIR / "phase_pred.npy"
    ).exists()


def test_deep_cdi_frozen_gate_exact_numbers() -> None:
    """The frozen deep-CDI verdict is MAE/FRCM pass, SSIM-only fail."""
    if not _has_frozen_evidence():
        pytest.skip("frozen deep-CDI evidence not present")
    verdict = sim_verdict("deep_cdi", REPRO_ROOT)
    assert verdict.mae == pytest.approx(FROZEN_MAE, abs=1e-12)
    assert verdict.ssim == pytest.approx(FROZEN_SSIM, abs=1e-12)
    assert verdict.frcm == pytest.approx(FROZEN_FRCM, abs=1e-12)
    assert verdict.passed is False
    assert verdict.reasons == ("ssim 0.8789 < 0.9",)


def test_deep_cdi_frozen_summary_matches_verdict() -> None:
    """The saved summary is the single source of the frozen numbers."""
    if not (METHOD_DIR / "metrics_summary.json").exists():
        pytest.skip("frozen deep-CDI summary not present")
    summary = json.loads((METHOD_DIR / "metrics_summary.json").read_text("utf-8"))
    assert summary["algorithm"] == "deep_cdi"
    assert summary["metrics"]["mae"]["mean"] == pytest.approx(FROZEN_MAE, abs=1e-12)
    assert summary["metrics"]["ssim"]["mean"] == pytest.approx(FROZEN_SSIM, abs=1e-12)
    assert summary["metrics"]["frcm"]["mean"] == pytest.approx(FROZEN_FRCM, abs=1e-12)


def test_deep_cdi_metric_faithfulness_on_saved_pairs() -> None:
    """Recomputed MAE/SSIM/FRCM match the saved per-sample arrays."""
    if not _has_frozen_evidence():
        pytest.skip("frozen deep-CDI evidence not present")
    if not all(
        (METHOD_DIR / f"metrics_{name}.npy").exists()
        for name in ("mae", "ssim", "frcm")
    ):
        pytest.skip("frozen deep-CDI per-sample metrics not present")

    sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))
    from phasegan_data import manifest_files

    import h5py

    predictions = np.load(METHOD_DIR / "phase_pred.npy")
    saved = {
        name: np.load(METHOD_DIR / f"metrics_{name}.npy")
        for name in ("mae", "ssim", "frcm")
    }
    test_files = manifest_files("test")
    n = min(5, len(predictions), len(test_files), len(saved["mae"]))
    assert n > 0

    for i in range(n):
        with h5py.File(test_files[i], "r") as handle:
            real = np.asarray(handle["ph"]["real"][:], dtype=np.float32)
            imag = np.asarray(handle["ph"]["imag"][:], dtype=np.float32)
        target = wrap_phase(np.arctan2(imag, real))
        pred = wrap_phase(predictions[i])
        assert mae_phase(pred, target) == pytest.approx(
            float(saved["mae"][i]), abs=1e-6
        )
        assert ssim_phase(pred, target) == pytest.approx(
            float(saved["ssim"][i]), abs=1e-6
        )
        assert frcm_phase(pred, target) == pytest.approx(
            float(saved["frcm"][i]), abs=1e-6
        )


def test_deep_cdi_build_effective_adapter_rejects() -> None:
    """The SSIM-failed gate blocks the effective-adapter factory."""
    if not _has_frozen_evidence():
        pytest.skip("frozen deep-CDI evidence not present")
    with pytest.raises(AlgorithmUnavailableError):
        build_effective_adapter("deep_cdi", repro_root=REPRO_ROOT, device="cpu")


def test_deep_cdi_frozen_port_is_simplified() -> None:
    """The frozen adapter has the reduced parameter count, not the full port."""
    if not (METHOD_DIR / "config.json").exists():
        pytest.skip("frozen deep-CDI config not present")
    config = json.loads((METHOD_DIR / "config.json").read_text("utf-8"))
    assert int(config["n_params"]) == FROZEN_N_PARAMS
    assert FROZEN_N_PARAMS != FAITHFUL_N_PARAMS


def test_deep_cdi_faithful_port_shape_and_params() -> None:
    """The faithful upstream port has the full parameter count and valid I/O."""
    model = DeepCDIUpstreamNet(base_channels=16, dropout=0.2).eval()
    assert sum(p.numel() for p in model.parameters()) == FAITHFUL_N_PARAMS
    x = torch.zeros(1, 1, 256, 256, dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 1, 256, 256)
    assert torch.isfinite(y).all()
