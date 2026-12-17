"""Tests for the pinned upstream PINN-shaper reproduction.

The reproduction script is deliberately standalone, so these tests load it by
path and exercise only its pure parts. The local artefact gate is invoked as a
subprocess; it skips when the (gitignored) captured outputs are not present.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "slm" / "pinn_upstream_repro_20261216.py"
VERIFY = ROOT / "scripts" / "slm" / "verify_pinn_upstream_repro_20261216.py"


@pytest.fixture(scope="module")
def repro():
    spec = importlib.util.spec_from_file_location("pinn_upstream_repro_20261216", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_upstream_pin_and_weights_exist(repro):
    assert repro.UPSTREAM_COMMIT == "fc0339866bbe3dac3ad537e3c2ead5230476296f"
    assert str(repro.UPSTREAM).endswith("pinn-shapre")
    for target in ("dt", "star"):
        assert (repro.UPSTREAM / repro.TARGETS[target]["image"]).is_file()
        assert (repro.UPSTREAM / repro.TARGETS[target]["weights"]).is_file()


def test_notebook_parameters_are_pinned(repro):
    common = repro.COMMON
    assert common["extent_source_um"] == 1000.0
    assert common["w_I_um"] == pytest.approx(253.0)
    assert common["wavelength_um"] == 1.0
    assert common["num_features"] == 150
    assert common["phi_scale"] == 8
    assert common["residual_power"] == 1.5
    assert common["loss_weights"] == [100.0, 1.0, 1.0]
    assert common["gs_num_iter"] == 60
    assert common["gs_random_seed"] == 1
    assert repro.TARGETS["dt"]["hidden_layers"] == 4
    assert repro.TARGETS["dt"]["lbfgs_iters"] == (4000, 2800)
    assert repro.TARGETS["star"]["hidden_layers"] == 3
    assert repro.TARGETS["star"]["lbfgs_iters"] == (1000, 800)


def test_least_squares_rescale_is_unbiased_for_scaled_target(repro):
    pred = np.array([1.0, 2.0, 3.0, 4.0])
    target = np.array([2.0, 4.0, 6.0, 8.0])
    mask = np.array([True, True, False, False])
    scaled, scale = repro.least_squares_rescale(pred, target, mask)
    assert scale == pytest.approx(2.0)
    np.testing.assert_allclose(scaled[mask], target[mask])
    np.testing.assert_allclose(scaled[~mask], pred[~mask] * 2.0)


def test_farfield_metrics_use_notebook_threshold_and_region(repro):
    alpha = np.linspace(-1.0, 1.0, 5)
    beta = np.linspace(-1.0, 1.0, 4)
    target = np.zeros((len(beta), len(alpha)))
    target[1, 2] = 1.0
    pred = target * 0.5
    metrics = repro.farfield_metrics(pred, target, alpha, beta, 1.0)
    d_alpha = abs(alpha[1] - alpha[0])
    d_beta = abs(beta[1] - beta[0])
    assert metrics["support_area"] == pytest.approx(d_alpha * d_beta)
    assert metrics["eta"] == pytest.approx(0.5 * d_alpha * d_beta)
    assert metrics["scale"] == pytest.approx(2.0)
    assert metrics["rms"] == pytest.approx(0.0)


def test_local_artefact_gate_if_present():
    if not (ROOT / "data" / "debug" / "pinn_upstream_repro_20261216" / "summary.json").exists():
        pytest.skip("gitignored reproduction artefacts are not present on this machine")
    result = subprocess.run([sys.executable, str(VERIFY)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout
