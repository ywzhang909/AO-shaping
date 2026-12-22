"""Frozen simulation-effectiveness gate and trained-weight loading (issue #270).

Two responsibilities, both driven by saved evidence rather than hard-coded
verdicts:

* :func:`sim_verdict` re-applies the frozen diagnostic gate of the issue-270
  protocol (``report/beam-shaping/logs/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md``
  section 1.8) to a saved ``metrics_summary.json``.
* :func:`load_trained_weights` / :func:`build_effective_adapter` attach the
  frozen PhaseGAN weight file to an adapter.

MAE / SSIM / FRCM are reconstruction diagnostics only. Being "simulation
effective" means the recovery agrees with the held-out phase; it is not a
beam-shaping quality claim, and it never substitutes for a bench measurement.

The gate numbers below are the ones frozen in the protocol record before the
reduced PhaseGAN run; they are not tuned per result.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.phase_retrieval.adapters import ADAPTER_REGISTRY, ALGORITHM_ORDER
from ml.phase_retrieval.base import AlgorithmUnavailableError

#: Frozen gate (protocol section 1.8): all three must hold for a pass.
EFFECTIVE_MAE_MAX = 0.050
EFFECTIVE_SSIM_MIN = 0.900
EFFECTIVE_FRCM_MAX = 0.200

#: Default evidence root shared with the reproduction scripts.
DEFAULT_REPRO_ROOT = Path(
    os.environ.get("AO_PHASE_RETRIEVAL_REPRO_ROOT")
    or (
        Path(__file__).resolve().parents[3]
        / "data"
        / "debug"
        / "yan2026_phase_retrieval"
        / "repro"
    )
)

#: Neural adapters carry a ``weights`` keyword; the fitting ones do not.
NEURAL_ALGORITHMS = tuple(
    name
    for name in ALGORITHM_ORDER
    if name in {"fourier_gsnet", "gs_direct_unrolling", "sisprnet", "deep_cdi"}
)

_WEIGHTED_INIT_SEEDS = {
    "fourier_gsnet": 22,
    "gs_direct_unrolling": 22,
    "sisprnet": 123,
    "deep_cdi": 22,
}


@dataclass(frozen=True)
class SimulationVerdict:
    """Outcome of the frozen gate for one algorithm."""

    algorithm: str
    metrics_path: str | None
    mae: float | None
    ssim: float | None
    frcm: float | None
    passed: bool
    reasons: tuple[str, ...]

    def passed_gate(self) -> bool:
        return self.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "metrics_path": self.metrics_path,
            "mae": self.mae,
            "ssim": self.ssim,
            "frcm": self.frcm,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "gate": {
                "mae_max": EFFECTIVE_MAE_MAX,
                "ssim_min": EFFECTIVE_SSIM_MIN,
                "frcm_max": EFFECTIVE_FRCM_MAX,
            },
        }


def metrics_path_for(algorithm: str, repro_root: Path | str | None = None) -> Path:
    """Path of the saved diagnostic summary, whether or not it exists."""
    root = Path(repro_root) if repro_root is not None else DEFAULT_REPRO_ROOT
    return root / "phasegan" / algorithm / "metrics_summary.json"


def sim_verdict(
    algorithm: str,
    repro_root: Path | str | None = None,
) -> SimulationVerdict:
    """Apply the frozen gate to the saved summary of ``algorithm``.

    A missing summary is a failure, not a pass: an algorithm with no measured
    evidence cannot be declared simulation-effective.
    """
    path = metrics_path_for(algorithm, repro_root)
    if not path.exists():
        return SimulationVerdict(
            algorithm=algorithm,
            metrics_path=None,
            mae=None,
            ssim=None,
            frcm=None,
            passed=False,
            reasons=("metrics_summary.json not found",),
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    mae = float(metrics["mae"]["mean"])
    ssim = float(metrics["ssim"]["mean"])
    frcm = float(metrics["frcm"]["mean"])
    reasons: list[str] = []
    if not mae <= EFFECTIVE_MAE_MAX:
        reasons.append(f"mae {mae:.6f} > {EFFECTIVE_MAE_MAX}")
    if not ssim >= EFFECTIVE_SSIM_MIN:
        reasons.append(f"ssim {ssim:.4f} < {EFFECTIVE_SSIM_MIN}")
    if not frcm <= EFFECTIVE_FRCM_MAX:
        reasons.append(f"frcm {frcm:.6f} > {EFFECTIVE_FRCM_MAX}")
    return SimulationVerdict(
        algorithm=algorithm,
        metrics_path=str(path),
        mae=mae,
        ssim=ssim,
        frcm=frcm,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def all_verdicts(repro_root: Path | str | None = None) -> dict[str, SimulationVerdict]:
    """Apply the gate to every algorithm, in canonical order."""
    return {name: sim_verdict(name, repro_root) for name in ALGORITHM_ORDER}


def effective_algorithms(repro_root: Path | str | None = None) -> tuple[str, ...]:
    """Algorithms that pass the frozen gate, in canonical order."""
    return tuple(
        name for name, verdict in all_verdicts(repro_root).items() if verdict.passed
    )


def weights_path_for(algorithm: str, repro_root: Path | str | None = None) -> Path:
    root = Path(repro_root) if repro_root is not None else DEFAULT_REPRO_ROOT
    return root / "phasegan" / algorithm / "weights.pth"


def load_trained_weights(
    algorithm: str,
    repro_root: Path | str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load a frozen PhaseGAN ``state_dict`` plus its provenance record.

    Returns plain ``state_dict`` tensors on CPU so the caller can build the
    architecture on any device before transferring.
    """
    path = weights_path_for(algorithm, repro_root)
    if not path.exists():
        raise AlgorithmUnavailableError(
            f"no trained weights for {algorithm!r} at {path}; run the PhaseGAN training script first"
        )
    state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise AlgorithmUnavailableError(f"{path} does not hold a state_dict")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance = {
        "weights_path": str(path),
        "weights_loaded": True,
        "weights_sha256": digest,
        "init_seed": _WEIGHTED_INIT_SEEDS.get(algorithm, 22),
    }
    return state, provenance


def build_effective_adapter(
    algorithm: str,
    *,
    repro_root: Path | str | None = None,
    device: str | torch.device = "cuda:0",
    require_weights: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Build the adapter for an algorithm that passed the frozen gate.

    Raises :class:`AlgorithmUnavailableError` for an algorithm that failed the
    gate, so a caller cannot quietly run an "ineffective" method as if it were
    validated. Set ``require_weights=False`` only for explicit ablations, which
    must be labelled as untrained in their own output.
    """
    verdict = sim_verdict(algorithm, repro_root)
    if not verdict.passed:
        raise AlgorithmUnavailableError(
            f"{algorithm!r} fails the frozen simulation gate: {'; '.join(verdict.reasons)}"
        )
    if algorithm not in ADAPTER_REGISTRY:
        raise AlgorithmUnavailableError(
            f"no adapter registered for {algorithm!r}; known adapters: {sorted(ADAPTER_REGISTRY)}"
        )
    cls = ADAPTER_REGISTRY[algorithm]
    kwargs: dict[str, Any] = {
        "seed": _WEIGHTED_INIT_SEEDS.get(algorithm, 22),
        "device": device,
    }
    info: dict[str, Any] = {"gate": verdict.to_dict(), "weights_loaded": False}
    if algorithm in NEURAL_ALGORITHMS and require_weights:
        state, provenance = load_trained_weights(algorithm, repro_root)
        kwargs["weights"] = state
        info.update(provenance)
    return cls(**kwargs), info


#: Bare network architectures, keyed by algorithm. A bare model has no
#: initial phase / condition tensors baked in, so it can run on any grid the
#: user supplies instead of only the 256x256 PhaseGAN training grid.
BARE_MODELS = ("sisprnet", "deep_cdi")


def build_trained_model(
    algorithm: str,
    *,
    repro_root: Path | str | None = None,
    device: str | torch.device = "cuda:0",
) -> tuple[Any, dict[str, Any]]:
    """Build the bare network of an effective algorithm with its frozen weights.

    Only for the architectures that accept a single intensity input
    (:data:`BARE_MODELS`). The phase-unrolling models (FourierGSNet, GS direct
    unrolling) embed initial phase/condition tensors at construction and are
    built through :func:`build_effective_adapter` instead.

    Returns the model in ``eval()`` mode plus a provenance record; the record's
    ``gate`` field repeats the frozen-gate verdict so a caller can store it
    with any downstream result.
    """
    if algorithm not in BARE_MODELS:
        raise AlgorithmUnavailableError(
            f"{algorithm!r} has no bare model builder; use build_effective_adapter"
        )
    verdict = sim_verdict(algorithm, repro_root)
    if not verdict.passed:
        raise AlgorithmUnavailableError(
            f"{algorithm!r} fails the frozen simulation gate: {'; '.join(verdict.reasons)}"
        )
    state, provenance = load_trained_weights(algorithm, repro_root)
    if algorithm == "sisprnet":
        from ml.phase_retrieval.ports.sisprnet_upstream import SiSPRNet

        model: Any = SiSPRNet()
    else:  # deep_cdi
        from ml.phase_retrieval.adapters import DeepCDINet

        model = DeepCDINet()
    model.load_state_dict(state, strict=False)
    model.to(torch.device(device)).eval()
    info = dict(provenance)
    info["gate"] = verdict.to_dict()
    return model, info


@torch.no_grad()
def bare_model_phase(
    model: Any,
    algorithm: str,
    intensity: Any,
    device: str | torch.device | None = None,
) -> Any:
    """Run a bare model on one intensity map and return ``(H, W)`` phase in rad.

    ``intensity`` may be a NumPy array or a ``(H, W)`` / ``(1, H, W)`` tensor;
    the models take ``(1, 1, H, W)`` and return a ``(1, 1, H, W)`` phase. The
    output is the network's raw angle prediction, not wrapped for display: the
    SLM encoder does the wrapping.
    """
    tensor = torch.as_tensor(intensity, dtype=torch.float32)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() != 4:
        raise ValueError(
            f"intensity must be 2-D, 3-D or 4-D, got shape {tuple(tensor.shape)}"
        )
    target = (
        torch.device(device) if device is not None else next(model.parameters()).device
    )
    tensor = tensor.to(target)
    # The saved weights were trained on PhaseGAN samples in ``[0, 1]``; the
    # reproduction scripts normalise identically before the forward pass.
    peak = float(tensor.max())
    if peak > 1.0:
        tensor = tensor / peak
    out = model(tensor)
    if isinstance(out, (tuple, list)):
        out = out[0]
    phase = out[0, 0] if out.dim() == 4 else out
    return phase.detach().cpu().numpy().astype(np.float32)


__all__ = [
    "ALGORITHM_ORDER",
    "BARE_MODELS",
    "DEFAULT_REPRO_ROOT",
    "EFFECTIVE_FRCM_MAX",
    "EFFECTIVE_MAE_MAX",
    "EFFECTIVE_SSIM_MIN",
    "NEURAL_ALGORITHMS",
    "SimulationVerdict",
    "all_verdicts",
    "bare_model_phase",
    "build_effective_adapter",
    "build_trained_model",
    "effective_algorithms",
    "load_trained_weights",
    "metrics_path_for",
    "sim_verdict",
    "weights_path_for",
]
