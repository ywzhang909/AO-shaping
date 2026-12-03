"""Offline unit checks for differential local residual models."""
from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.local_residual_models import (
    LocalLinearResidual,
    LocalQuadraticResidual,
    SmallMLPResidual,
    compare_residual_models,
)


def _corpus(samples: int = 48, seed: int = 7, *, include_quadratic: bool = True) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.uniform(-0.5, 0.5, size=(samples, 2))
    physical = rng.uniform(0.8, 1.2, size=(samples, 3, 3))
    basis = rng.normal(size=(3, 3, 3))
    linear = 0.04 * (a[:, 0, None, None] * basis[0] + a[:, 1, None, None] * basis[1])
    quadratic = 0.025 * ((a[:, 0] ** 2)[:, None, None] * basis[2]
                         + (a[:, 0] * a[:, 1])[:, None, None] * basis[0])
    measured = physical + linear + (quadratic if include_quadratic else 0.0)
    return {
        "coefficients": a,
        "physical_predictions": physical,
        "measured_images": measured,
        "reference_images": np.repeat(physical[:1], samples, axis=0),
        "reference_physical_predictions": np.repeat(physical[:1], samples, axis=0),
    }


def _split(samples: int) -> dict[str, np.ndarray]:
    return {
        "train": np.arange(0, samples - 12),
        "validation": np.arange(samples - 12, samples - 6),
        "test": np.arange(samples - 6, samples),
    }


def test_linear_and_quadratic_recover_known_synthetic_maps() -> None:
    data = _corpus()
    split = _split(48)
    linear_data = _corpus(include_quadratic=False)
    linear = LocalLinearResidual(rank=3, ridge=0.0).fit(
        linear_data["coefficients"], linear_data["measured_images"], linear_data["physical_predictions"],
        train_indices=split["train"],
    )
    linear_prediction = linear.predict(
        linear_data["coefficients"][split["test"]], linear_data["physical_predictions"][split["test"]],
    )
    assert np.mean((linear_prediction - linear_data["measured_images"][split["test"]]) ** 2) < 1e-20

    quadratic = LocalQuadraticResidual(rank=3, ridge=0.0).fit(
        data["coefficients"], data["measured_images"], data["physical_predictions"],
        train_indices=split["train"],
    )
    quadratic_prediction = quadratic.predict(
        data["coefficients"][split["test"]], data["physical_predictions"][split["test"]],
    )
    assert np.mean((quadratic_prediction - data["measured_images"][split["test"]]) ** 2) < 1e-20


def test_zero_coefficient_reproduces_physical_prediction_bit_consistently() -> None:
    data = _corpus()
    zeros = np.zeros((4, 2))
    physical = data["physical_predictions"][:4]
    for model in (LocalLinearResidual(rank=3), LocalQuadraticResidual(rank=3)):
        model.fit(
            data["coefficients"], data["measured_images"], data["physical_predictions"],
            train_indices=np.arange(40),
        )
        np.testing.assert_array_equal(model.predict(zeros, physical), physical)


def test_mlp_runs_and_reports_initialization_seed_variance() -> None:
    pytest.importorskip("torch")
    data = _corpus()
    split = _split(48)
    model = SmallMLPResidual(
        rank=3, hidden_units=(16, 16), seeds=(0, 1, 2, 3, 4),
        max_steps=20, early_stop_patience=8,
    ).fit(
        data["coefficients"], data["measured_images"], data["physical_predictions"],
        train_indices=split["train"], validation_indices=split["validation"],
    )
    prediction, variance = model.predict(
        data["coefficients"][split["test"]], data["physical_predictions"][split["test"]],
        return_variance=True,
    )
    assert prediction.shape == variance.shape == data["measured_images"][split["test"]].shape
    assert np.mean(variance) > 0.0
    assert len(model.per_seed_optimization_steps_) == 5
    assert model.integrated_optimization_steps_ == sum(model.per_seed_optimization_steps_)
    np.testing.assert_array_equal(model.predict(np.zeros((2, 2)), data["physical_predictions"][:2]), data["physical_predictions"][:2])


def test_harness_accounts_for_budget_parameters_and_simulation_scope() -> None:
    data = _corpus()
    result = compare_residual_models(
        data, ("linear", "quadratic"), _split(48),
        {"rank": 3, "ridge": 0.0, "max_steps": 11, "early_stop_patience": 4},
    )
    assert result["simulation_only"] is True
    assert result["hardware_used"] is False
    assert result["hardware_claim"] is False
    assert result["promotion_decision"] == "not_evaluated_offline_pre_research"
    assert result["selection_performed"] is False
    linear = result["models"][0]
    assert linear["optimization_steps"] == 1
    assert linear["parameter_count"] == 9
    assert linear["basis_parameter_count_common"] == 27
    assert linear["convergence_status"] == "closed_form"
    assert linear["runtime_seconds"] >= 0.0
    for key in ("relative_l2", "differential_cosine", "beta", "core_relative_l2", "tail_relative_l2", "energy_error"):
        assert np.isfinite(linear[key])


def test_harness_refuses_hardware_promotion_claim() -> None:
    with pytest.raises(ValueError, match="cannot claim hardware promotion"):
        compare_residual_models({}, (), {}, {}, claim_hardware_promotion=True)
