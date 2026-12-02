"""Low-dimensional differential residual models for offline forward-model studies.

The common prediction contract is ``physical(a, s) + r0 + B[g(a, s)-g(0, s)]``.
The frozen reference residual ``r0`` is zero in this pre-research implementation,
so a zero coefficient vector reproduces the supplied physical prediction exactly.
``B`` and all input scaling are fitted on training rows only.  No device, model
checkpoint, acceptance threshold, or promotion policy is used here.
"""
from __future__ import annotations

import importlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class ResidualDataset:
    """Images and physical predictions sharing low-dimensional coefficients.

    Reference images are optional.  When present they define the measured and
    physical differentials used by :func:`compare_residual_models`.
    """

    coefficients: np.ndarray
    measured_images: np.ndarray
    physical_predictions: np.ndarray
    session_conditions: np.ndarray | None = None
    reference_images: np.ndarray | None = None
    reference_physical_predictions: np.ndarray | None = None
    core_mask: np.ndarray | None = None


def _torch() -> Any:
    """Import torch only when the neural residual family is actually used."""
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError("SmallMLPResidual requires the optional torch dependency") from exc


def _as_2d_coefficients(values: Any, name: str = "coefficients") -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must have shape (samples, dimensions)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _flatten_images(values: Any, name: str) -> tuple[np.ndarray, tuple[int, ...]]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim < 2 or array.shape[0] == 0:
        raise ValueError(f"{name} must have shape (samples, ...)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array.reshape(array.shape[0], -1), array.shape


def _validate_indices(indices: Any, size: int, name: str) -> np.ndarray:
    result = np.asarray(indices, dtype=np.int64).reshape(-1)
    if result.size == 0:
        raise ValueError(f"split[{name!r}] must not be empty")
    if np.any(result < 0) or np.any(result >= size):
        raise ValueError(f"split[{name!r}] contains an out-of-range row")
    if np.unique(result).size != result.size:
        raise ValueError(f"split[{name!r}] contains duplicate rows")
    return result


def _coerce_dataset(dataset: ResidualDataset | Mapping[str, Any]) -> ResidualDataset:
    if isinstance(dataset, ResidualDataset):
        return dataset
    if not isinstance(dataset, Mapping):
        raise TypeError("dataset must be ResidualDataset or a mapping")
    aliases = {"a": "coefficients", "images": "measured_images", "conditions": "session_conditions"}
    values = {aliases.get(key, key): value for key, value in dataset.items()}
    return ResidualDataset(**values)


class _LocalResidualBase:
    """Shared train-only scaling, SVD basis and exact zero-anchor semantics."""

    name = "local_residual"

    def __init__(self, *, rank: int = 8, ridge: float = 1e-8) -> None:
        if rank < 1:
            raise ValueError("rank must be positive")
        if ridge < 0:
            raise ValueError("ridge must be non-negative")
        self.rank = int(rank)
        self.ridge = float(ridge)
        self._fitted = False
        self.optimization_steps_ = 0
        self.convergence_status_ = "not_fitted"
        self.training_runtime_seconds_ = 0.0

    def _prepare_fit(
        self,
        coefficients: Any,
        measured_images: Any,
        physical_predictions: Any,
        *,
        session_conditions: Any | None,
        train_indices: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = _as_2d_coefficients(coefficients)
        measured, self.image_shape_ = _flatten_images(measured_images, "measured_images")
        physical, physical_shape = _flatten_images(physical_predictions, "physical_predictions")
        if physical_shape != self.image_shape_ or measured.shape != physical.shape:
            raise ValueError("measured_images and physical_predictions must have identical shapes")
        if a.shape[0] != measured.shape[0]:
            raise ValueError("coefficients and images must have the same sample count")
        if session_conditions is None:
            conditions = np.empty((a.shape[0], 0), dtype=np.float64)
        else:
            conditions = _as_2d_coefficients(session_conditions, "session_conditions")
            if conditions.shape[0] != a.shape[0]:
                raise ValueError("session_conditions and coefficients must have matching rows")
        self.coefficient_dim_ = a.shape[1]
        self.condition_dim_ = conditions.shape[1]
        raw_inputs = np.concatenate((a, conditions), axis=1)
        train = _validate_indices(train_indices, a.shape[0], "train")
        self.input_mean_ = raw_inputs[train].mean(axis=0)
        self.input_scale_ = raw_inputs[train].std(axis=0)
        self.input_scale_[self.input_scale_ < 1e-12] = 1.0
        inputs = (raw_inputs - self.input_mean_) / self.input_scale_
        residual = measured - physical
        # B is deliberately train-only.  r0 is fixed to zero to preserve the
        # historical physical prediction at a=0 without an adaptation budget.
        _, _, vt = np.linalg.svd(residual[train], full_matrices=False)
        self.basis_ = vt[: min(self.rank, vt.shape[0])]
        self.residual_rank_ = self.basis_.shape[0]
        scores = residual @ self.basis_.T
        self.baseline_residual_ = np.zeros(residual.shape[1], dtype=np.float64)
        self.basis_parameter_count_ = int(self.basis_.size)
        self._fitted = True
        return inputs, scores, train

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("fit must be called before predict")

    def _inputs(self, coefficients: Any, session_conditions: Any | None) -> np.ndarray:
        self._check_fitted()
        a = _as_2d_coefficients(coefficients)
        if a.shape[1] != self.coefficient_dim_:
            raise ValueError("coefficient dimension differs from the fitted data")
        if session_conditions is None:
            conditions = np.empty((a.shape[0], 0), dtype=np.float64)
        else:
            conditions = _as_2d_coefficients(session_conditions, "session_conditions")
        if conditions.shape[1] != self.condition_dim_ or conditions.shape[0] != a.shape[0]:
            raise ValueError("session_conditions differ from the fitted data")
        raw = np.concatenate((a, conditions), axis=1)
        return (raw - self.input_mean_) / self.input_scale_

    def _restore(self, flat: np.ndarray) -> np.ndarray:
        return flat.reshape((flat.shape[0], *self.image_shape_[1:]))

    def parameter_count(self) -> int:
        """Return trainable residual-map parameters, excluding the common B."""
        self._check_fitted()
        raise NotImplementedError

    def fit(
        self,
        coefficients: Any,
        measured_images: Any,
        physical_predictions: Any,
        *,
        session_conditions: Any | None = None,
        train_indices: Any | None = None,
        validation_indices: Any | None = None,
    ) -> _LocalResidualBase:
        """Fit the residual map; subclasses implement the concrete regressor."""
        raise NotImplementedError

    def predict(
        self,
        coefficients: Any,
        physical_predictions: Any,
        *,
        session_conditions: Any | None = None,
        return_variance: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict images with an exactly anchored zero-coefficient baseline."""
        raise NotImplementedError


class LocalLinearResidual(_LocalResidualBase):
    """Linear map from standardized direction/session inputs to SVD scores."""

    name = "linear"

    def _design(self, inputs: np.ndarray) -> np.ndarray:
        return np.concatenate((np.ones((inputs.shape[0], 1)), inputs), axis=1)

    def fit(
        self,
        coefficients: Any,
        measured_images: Any,
        physical_predictions: Any,
        *,
        session_conditions: Any | None = None,
        train_indices: Any | None = None,
        validation_indices: Any | None = None,
    ) -> LocalLinearResidual:
        """Fit the regularized linear map by one closed-form solve."""
        del validation_indices
        started = time.perf_counter()
        if train_indices is None:
            train_indices = np.arange(len(coefficients))
        inputs, scores, train = self._prepare_fit(
            coefficients, measured_images, physical_predictions,
            session_conditions=session_conditions, train_indices=train_indices,
        )
        design = self._design(inputs[train])
        penalty = np.eye(design.shape[1]) * self.ridge
        penalty[0, 0] = 0.0
        self.weights_ = np.linalg.solve(
            design.T @ design + penalty, design.T @ scores[train],
        )
        self.optimization_steps_ = 1
        self.convergence_status_ = "closed_form"
        self.training_runtime_seconds_ = time.perf_counter() - started
        return self

    def parameter_count(self) -> int:
        self._check_fitted()
        return int(self.weights_.size)

    def predict(
        self,
        coefficients: Any,
        physical_predictions: Any,
        *,
        session_conditions: Any | None = None,
        return_variance: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        if return_variance:
            raise ValueError("linear residuals have no initialization ensemble")
        coefficient_array = _as_2d_coefficients(coefficients)
        zero_rows = np.all(coefficient_array == 0.0, axis=1)
        inputs = self._inputs(coefficient_array, session_conditions)
        physical, shape = _flatten_images(physical_predictions, "physical_predictions")
        if shape[1:] != self.image_shape_[1:] or physical.shape[0] != inputs.shape[0]:
            raise ValueError("physical_predictions differ from the fitted data")
        zero_inputs = inputs.copy()
        zero_inputs[:, : self.coefficient_dim_] = -self.input_mean_[: self.coefficient_dim_] / self.input_scale_[: self.coefficient_dim_]
        score_delta = (self._design(inputs) - self._design(zero_inputs)) @ self.weights_
        prediction = physical + self.baseline_residual_ + score_delta @ self.basis_
        restored = self._restore(prediction)
        if np.any(zero_rows):
            restored[zero_rows] = self._restore(physical)[zero_rows]
        return restored


class LocalQuadraticResidual(LocalLinearResidual):
    """Linear-in-parameters quadratic residual with all cross terms."""

    name = "quadratic"

    def _design(self, inputs: np.ndarray) -> np.ndarray:
        linear = super()._design(inputs)
        quadratic = [inputs[:, i] * inputs[:, j]
                     for i in range(inputs.shape[1]) for j in range(i, inputs.shape[1])]
        if not quadratic:
            return linear
        return np.concatenate((linear, np.stack(quadratic, axis=1)), axis=1)

    def fit(
        self,
        coefficients: Any,
        measured_images: Any,
        physical_predictions: Any,
        *,
        session_conditions: Any | None = None,
        train_indices: Any | None = None,
        validation_indices: Any | None = None,
    ) -> LocalQuadraticResidual:
        """Fit all linear, square and pairwise-cross terms in one solve."""
        super().fit(
            coefficients, measured_images, physical_predictions,
            session_conditions=session_conditions, train_indices=train_indices,
            validation_indices=validation_indices,
        )
        return self


class SmallMLPResidual(_LocalResidualBase):
    """Five-seed, two-hidden-layer MLP ensemble on the same residual basis."""

    name = "small_mlp"

    def __init__(
        self,
        *,
        rank: int = 8,
        hidden_units: tuple[int, int] = (16, 16),
        seeds: Sequence[int] = (0, 1, 2, 3, 4),
        max_steps: int = 300,
        early_stop_patience: int = 40,
        learning_rate: float = 0.01,
    ) -> None:
        super().__init__(rank=rank)
        if len(hidden_units) != 2 or not all(16 <= units <= 32 for units in hidden_units):
            raise ValueError("hidden_units must contain two widths in [16, 32]")
        if not seeds:
            raise ValueError("at least one initialization seed is required")
        if max_steps < 1 or early_stop_patience < 1 or learning_rate <= 0:
            raise ValueError("invalid MLP optimization budget")
        self.hidden_units = tuple(int(value) for value in hidden_units)
        self.seeds = tuple(int(value) for value in seeds)
        self.max_steps = int(max_steps)
        self.early_stop_patience = int(early_stop_patience)
        self.learning_rate = float(learning_rate)

    def fit(
        self,
        coefficients: Any,
        measured_images: Any,
        physical_predictions: Any,
        *,
        session_conditions: Any | None = None,
        train_indices: Any | None = None,
        validation_indices: Any | None = None,
    ) -> SmallMLPResidual:
        """Fit each seed with the same split, early stopping and step budget.

        Seeds quantify optimization sensitivity; they are not independent data
        replicates and their costs are therefore also reported as an integral.
        """
        started = time.perf_counter()
        if train_indices is None:
            train_indices = np.arange(len(coefficients))
        if validation_indices is None:
            validation_indices = train_indices
        inputs, scores, train = self._prepare_fit(
            coefficients, measured_images, physical_predictions,
            session_conditions=session_conditions, train_indices=train_indices,
        )
        validation = _validate_indices(validation_indices, inputs.shape[0], "validation")
        torch = _torch()
        x_train = torch.as_tensor(inputs[train], dtype=torch.float64)
        y_train = torch.as_tensor(scores[train], dtype=torch.float64)
        x_validation = torch.as_tensor(inputs[validation], dtype=torch.float64)
        y_validation = torch.as_tensor(scores[validation], dtype=torch.float64)
        self.networks_ = []
        self.per_seed_optimization_steps_ = []
        self.per_seed_convergence_status_ = []
        self.per_seed_validation_loss_ = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            network = torch.nn.Sequential(
                torch.nn.Linear(inputs.shape[1], self.hidden_units[0], dtype=torch.float64),
                torch.nn.Tanh(),
                torch.nn.Linear(self.hidden_units[0], self.hidden_units[1], dtype=torch.float64),
                torch.nn.Tanh(),
                torch.nn.Linear(self.hidden_units[1], scores.shape[1], dtype=torch.float64),
            )
            optimizer = torch.optim.Adam(network.parameters(), lr=self.learning_rate)
            best_loss = float("inf")
            best_state = None
            stale_steps = 0
            status = "budget_exhausted"
            steps = 0
            for step in range(1, self.max_steps + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.mean((network(x_train) - y_train) ** 2)
                loss.backward()
                optimizer.step()
                steps = step
                with torch.no_grad():
                    validation_loss = float(torch.mean((network(x_validation) - y_validation) ** 2))
                if validation_loss < best_loss - 1e-12:
                    best_loss = validation_loss
                    best_state = {key: value.detach().clone() for key, value in network.state_dict().items()}
                    stale_steps = 0
                else:
                    stale_steps += 1
                if stale_steps >= self.early_stop_patience:
                    status = "early_stopped"
                    break
            if best_state is not None:
                network.load_state_dict(best_state)
            network.eval()
            self.networks_.append(network)
            self.per_seed_optimization_steps_.append(steps)
            self.per_seed_convergence_status_.append(status)
            self.per_seed_validation_loss_.append(best_loss)
        self.optimization_steps_ = max(self.per_seed_optimization_steps_)
        self.integrated_optimization_steps_ = sum(self.per_seed_optimization_steps_)
        self.convergence_status_ = (
            "converged_all_seeds" if all(value == "early_stopped" for value in self.per_seed_convergence_status_)
            else "budget_exhausted_one_or_more_seeds"
        )
        self.training_runtime_seconds_ = time.perf_counter() - started
        return self

    def parameter_count(self) -> int:
        self._check_fitted()
        return int(sum(parameter.numel() for parameter in self.networks_[0].parameters()))

    def predict(
        self,
        coefficients: Any,
        physical_predictions: Any,
        *,
        session_conditions: Any | None = None,
        return_variance: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        coefficient_array = _as_2d_coefficients(coefficients)
        zero_rows = np.all(coefficient_array == 0.0, axis=1)
        inputs = self._inputs(coefficient_array, session_conditions)
        physical, shape = _flatten_images(physical_predictions, "physical_predictions")
        if shape[1:] != self.image_shape_[1:] or physical.shape[0] != inputs.shape[0]:
            raise ValueError("physical_predictions differ from the fitted data")
        zero = np.zeros((inputs.shape[0], self.coefficient_dim_), dtype=np.float64)
        zero_inputs = _as_2d_coefficients(zero)
        if self.condition_dim_:
            raw_conditions = inputs[:, self.coefficient_dim_:] * self.input_scale_[self.coefficient_dim_:] + self.input_mean_[self.coefficient_dim_:]
            zero_raw = np.concatenate((zero_inputs, raw_conditions), axis=1)
        else:
            zero_raw = zero_inputs
        zero_inputs = (zero_raw - self.input_mean_) / self.input_scale_
        torch = _torch()
        predictions = []
        with torch.no_grad():
            for network in self.networks_:
                current_scores = network(torch.as_tensor(inputs, dtype=torch.float64)).numpy()
                zero_scores = network(torch.as_tensor(zero_inputs, dtype=torch.float64)).numpy()
                flat = physical + self.baseline_residual_ + (current_scores - zero_scores) @ self.basis_
                predictions.append(self._restore(flat))
        ensemble = np.stack(predictions, axis=0)
        # Preserve the historical baseline bit-for-bit, including physical
        # predictions so small that ensemble accumulation rounds off the zero.
        if np.any(zero_rows):
            ensemble[:, zero_rows] = self._restore(physical)[zero_rows][None]
        mean = ensemble.mean(axis=0)
        if np.any(zero_rows):
            mean[zero_rows] = self._restore(physical)[zero_rows]
        if return_variance:
            return mean, ensemble.var(axis=0, ddof=1) if len(predictions) > 1 else np.zeros_like(mean)
        return mean


def _default_core_mask(image_shape: tuple[int, ...]) -> np.ndarray:
    spatial = image_shape[1:]
    mask = np.zeros(spatial, dtype=bool)
    if len(spatial) != 2:
        mask.reshape(-1)[max(0, mask.size // 4): max(1, 3 * mask.size // 4)] = True
        return mask
    rows = (np.arange(spatial[0]) >= spatial[0] // 4) & (np.arange(spatial[0]) < (3 * spatial[0] + 3) // 4)
    columns = (np.arange(spatial[1]) >= spatial[1] // 4) & (np.arange(spatial[1]) < (3 * spatial[1] + 3) // 4)
    mask[np.ix_(rows, columns)] = True
    return mask


def _metric_bundle(
    prediction: np.ndarray,
    measured: np.ndarray,
    reference_prediction: np.ndarray,
    reference_measured: np.ndarray,
    physical: np.ndarray,
    core_mask: np.ndarray,
) -> dict[str, float]:
    error = prediction - measured
    denominator = np.linalg.norm(measured, axis=1)
    relative = np.linalg.norm(error, axis=1) / np.maximum(denominator, 1e-12)
    core = core_mask.reshape(-1).astype(bool)
    tail = ~core
    core_error = np.linalg.norm(error[:, core], axis=1) / np.maximum(np.linalg.norm(measured[:, core], axis=1), 1e-12)
    tail_error = np.linalg.norm(error[:, tail], axis=1) / np.maximum(np.linalg.norm(measured[:, tail], axis=1), 1e-12)
    energy = prediction.sum(axis=1)
    measured_energy = measured.sum(axis=1)
    energy_error = np.abs(energy - measured_energy) / np.maximum(np.abs(measured_energy), 1e-12)
    predicted_delta = prediction - reference_prediction
    measured_delta = measured - reference_measured
    pd = predicted_delta.reshape(-1)
    md = measured_delta.reshape(-1)
    predicted_norm = float(pd @ pd)
    measured_norm = float(md @ md)
    cosine = float(pd @ md / np.sqrt(max(predicted_norm * measured_norm, 1e-24)))
    beta = float(pd @ md / max(predicted_norm, 1e-24))
    physical_error = float(np.mean(np.linalg.norm(physical - measured, axis=1) / np.maximum(denominator, 1e-12)))
    return {
        "relative_l2": float(relative.mean()),
        "differential_cosine": cosine,
        "beta": beta,
        "core_relative_l2": float(core_error.mean()),
        "tail_relative_l2": float(tail_error.mean()),
        "energy_error": float(energy_error.mean()),
        "physical_baseline_relative_l2": physical_error,
    }


def compare_residual_models(
    dataset: ResidualDataset | Mapping[str, Any],
    model_candidates: Sequence[_LocalResidualBase | str],
    split: Mapping[str, Any],
    budgets: Mapping[str, Any],
    *,
    core_mask: Any | None = None,
    claim_hardware_promotion: bool = False,
) -> dict[str, Any]:
    """Compare residual families on one frozen split without model promotion.

    ``split`` requires disjoint ``train``, ``validation`` and ``test`` indices.
    Common budgets include ``rank``, ``ridge``, ``max_steps``,
    ``early_stop_patience``, ``learning_rate``, ``hidden_units`` and ``seeds``.
    The returned record is explicitly simulation-only and contains no winner,
    acceptance threshold, hardware conclusion, or E3 promotion decision.
    """
    if claim_hardware_promotion:
        raise ValueError("offline residual comparison cannot claim hardware promotion")
    data = _coerce_dataset(dataset)
    measured, image_shape = _flatten_images(data.measured_images, "measured_images")
    physical, physical_shape = _flatten_images(data.physical_predictions, "physical_predictions")
    coefficients = _as_2d_coefficients(data.coefficients)
    if physical_shape != image_shape or measured.shape[0] != coefficients.shape[0]:
        raise ValueError("dataset coefficient/image shapes are inconsistent")
    train = _validate_indices(split["train"], measured.shape[0], "train")
    validation_key = "validation" if "validation" in split else "val"
    validation = _validate_indices(split[validation_key], measured.shape[0], "validation")
    test = _validate_indices(split["test"], measured.shape[0], "test")
    if np.intersect1d(train, validation).size or np.intersect1d(train, test).size or np.intersect1d(validation, test).size:
        raise ValueError("train, validation and test splits must be disjoint")
    if data.reference_images is None:
        reference_measured = np.zeros_like(measured[test])
    else:
        reference_measured = _flatten_images(data.reference_images, "reference_images")[0][test]
    if data.reference_physical_predictions is None:
        reference_physical = np.zeros_like(physical[test])
    else:
        reference_physical = _flatten_images(data.reference_physical_predictions, "reference_physical_predictions")[0][test]
    if reference_measured.shape != measured[test].shape or reference_physical.shape != physical[test].shape:
        raise ValueError("reference arrays must match the measured-image shape")
    if core_mask is not None:
        mask = np.asarray(core_mask, dtype=bool)
    elif data.core_mask is not None:
        mask = np.asarray(data.core_mask, dtype=bool)
    else:
        mask = _default_core_mask(image_shape)
    if mask.shape != image_shape[1:]:
        raise ValueError("core_mask must match one image")
    factories = {
        "linear": LocalLinearResidual,
        "quadratic": LocalQuadraticResidual,
        "small_mlp": SmallMLPResidual,
        "mlp": SmallMLPResidual,
    }
    records = []
    started_all = time.perf_counter()
    for candidate in model_candidates:
        model = factories[candidate]() if isinstance(candidate, str) else candidate
        if not isinstance(model, _LocalResidualBase):
            raise TypeError(f"unsupported residual candidate: {candidate!r}")
        for key in ("rank", "ridge", "max_steps", "early_stop_patience", "learning_rate", "hidden_units", "seeds"):
            if key in budgets and hasattr(model, key):
                value = budgets[key]
                setattr(model, key, tuple(value) if key in ("hidden_units", "seeds") else value)
        model.fit(
            coefficients, data.measured_images, data.physical_predictions,
            session_conditions=data.session_conditions, train_indices=train,
            validation_indices=validation,
        )
        test_conditions = None if data.session_conditions is None else data.session_conditions[test]
        if isinstance(model, SmallMLPResidual):
            prediction, variance = model.predict(
                coefficients[test], data.physical_predictions[test],
                session_conditions=test_conditions, return_variance=True,
            )
        else:
            prediction = model.predict(
                coefficients[test], data.physical_predictions[test],
                session_conditions=test_conditions,
            )
            variance = None
        metrics = _metric_bundle(
            prediction.reshape(test.size, -1), measured[test], reference_physical,
            reference_measured, physical[test], mask,
        )
        record: dict[str, Any] = {
            "model": model.name,
            **metrics,
            "parameter_count": model.parameter_count(),
            "basis_parameter_count_common": int(model.basis_.size),
            "optimization_steps": int(model.optimization_steps_),
            "runtime_seconds": float(model.training_runtime_seconds_),
            "convergence_status": model.convergence_status_,
        }
        if isinstance(model, SmallMLPResidual):
            record.update({
                "seed_count": len(model.seeds),
                "seeds": list(model.seeds),
                "seed_repetitions_are_independent_experiments": False,
                "per_seed_optimization_steps": list(model.per_seed_optimization_steps_),
                "per_seed_validation_loss": [float(value) for value in model.per_seed_validation_loss_],
                "per_seed_prediction_variance_mean": float(np.mean(variance)),
                "integrated_training_cost": {
                    "optimization_steps": int(model.integrated_optimization_steps_),
                    "runtime_seconds": float(model.training_runtime_seconds_),
                    "parameter_count_all_seeds": model.parameter_count() * len(model.seeds),
                },
            })
        records.append(record)
    return {
        "evidence_scope": "synthetic_simulation_only",
        "simulation_only": True,
        "hardware_used": False,
        "hardware_claim": False,
        "promotion_decision": "not_evaluated_offline_pre_research",
        "selection_performed": False,
        "seed_repetition_note": "Initialization seeds measure optimization sensitivity, not independent experiments.",
        "split": {key: value.tolist() for key, value in (("train", train), ("validation", validation), ("test", test))},
        "budgets": dict(budgets),
        "models": records,
        "runtime_seconds": time.perf_counter() - started_all,
    }
