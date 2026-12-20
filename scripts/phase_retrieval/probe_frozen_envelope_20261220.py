"""Offline falsification probe for the frozen FourierGSNet effective certification.

Question answered here (no device, CPU or GPU):

Does the frozen ``fourier_gsnet`` operator actually behave like a phase-recovery
model on a *Fourier far-field* measurement (the geometry the bench would give
it), or is the frozen gate result confined to the PhaseGAN test split?

Evidence written to JSON:

1. ``null_predictor`` - MAE/SSIM/FRCM of the zero-phase predictor on the frozen
   100-sample test split (shows whether the frozen gate thresholds are passable
   without any model).
2. ``gate_split_model_vs_null`` - the frozen model on the same split, per sample,
   counted against the zero-phase predictor.
3. ``native_forward_probes`` - the three frozen known-phase probes propagated
   with the exact forward operator the model assumes (``|fftshift(fft2)|^2`` on
   the 256 grid, uniform and Gaussian source), model MAE vs zero-phase null.
4. ``input_sensitivity`` - model output for three very different far fields
   (two amplitude scales of the same probe, and a near-zero field). If the
   output barely moves while the input changes, the measurement is not driving
   the prediction.
5. ``dataset_consistency`` - correlation between the PhaseGAN split's
   ``intensity`` field and ``|fftshift(fft2(real + 1j*imag))|^2``. The FFT
   constraint the port uses is only physically consistent if this is high.

Reading of the result is in ``docs/dev/plans/issue270_frozen_envelope_20261220.md``.
This script never opens the SLM, the camera or the bench lock.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.phase_retrieval.frozen_probe_phases import (  # noqa: E402
    MODEL_GRID,
    PROBE_ORDER,
    _coordinates,
    known_phases,
)

ALGORITHM = "fourier_gsnet"
GATE_THRESHOLDS = {"mae_max": 0.050, "ssim_min": 0.900, "frcm_max": 0.200}
GATE_RECORDED = {"mae": 0.024557, "ssim": 0.969208, "frcm": 0.132284}
DEFAULT_OUT = (
    ROOT
    / "data"
    / "debug"
    / "yan2026_phase_retrieval"
    / "offline"
    / "frozen_envelope_20261220.json"
)


def _wrap(phase: np.ndarray) -> np.ndarray:
    arr = np.asarray(phase, dtype=np.float64)
    return np.mod(arr + np.pi, 2.0 * np.pi) - np.pi


def _disk() -> np.ndarray:
    return _coordinates()[2]


def _mae(recovered: np.ndarray, known: np.ndarray) -> float:
    return float(np.mean(np.abs(_wrap(np.asarray(recovered) - np.asarray(known)))))


def _far_field(phase: np.ndarray, amplitude: np.ndarray) -> np.ndarray:
    field = (amplitude.astype(np.complex64)) * np.exp(1j * np.asarray(phase, np.float32))
    far = np.abs(np.fft.fftshift(np.fft.fft2(field.astype(np.complex64)))) ** 2
    return (far / far.max()).astype(np.float32)


def _base_probe(grid: int = MODEL_GRID) -> np.ndarray:
    """Unit-peak quadratic defocus probe on the frozen disk, amplitude-free."""
    idx = np.arange(grid, dtype=np.float64) - (grid - 1) / 2.0
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    rho = np.sqrt(xx**2 + yy**2) / (0.5 * grid)
    theta = np.arctan2(yy, xx)
    base = np.where(rho <= 1.0, np.clip(rho, 0.0, 1.0) ** 2 * np.cos(2.0 * theta), 0.0)
    return (base / float(np.abs(base).max())).astype(np.float32)


def probe(device: str, limit: int) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))
    from eval_lib import metrics_for_batch  # noqa: PLC0415
    from phasegan_data import load_split  # noqa: PLC0415

    from ml.gsnet.dataset import make_source_intensity  # noqa: PLC0415
    from ml.phase_retrieval.registry import build_effective_adapter  # noqa: PLC0415

    adapter, gate_info = build_effective_adapter(
        ALGORITHM, device=device, require_weights=True
    )
    out: dict[str, Any] = {
        "algorithm": ALGORITHM,
        "device": str(device),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gate_thresholds": GATE_THRESHOLDS,
        "gate_recorded": GATE_RECORDED,
        "gate_info": gate_info,
    }

    split = load_split("test", device="cpu")
    truth = split.phase.numpy()
    intensity = split.intensity.numpy()
    real = split.real.numpy()
    imag = split.imag.numpy()

    rows = metrics_for_batch(np.zeros_like(truth), truth)
    out["null_predictor"] = {
        "n": int(truth.shape[0]),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "ssim": float(np.mean([row["ssim"] for row in rows])),
        "frcm": float(np.mean([row["frcm"] for row in rows])),
        "truth_mean_rad": float(truth.mean()),
        "frac_truth_below_0p05rad": float(np.mean(truth < 0.05)),
        "passes_gate": {
            "mae": bool(np.mean([row["mae"] for row in rows]) <= GATE_THRESHOLDS["mae_max"]),
            "ssim": bool(np.mean([row["ssim"] for row in rows]) >= GATE_THRESHOLDS["ssim_min"]),
            "frcm": bool(np.mean([row["frcm"] for row in rows]) <= GATE_THRESHOLDS["frcm_max"]),
        },
    }

    per_sample: list[dict[str, float]] = []
    for index in range(int(min(limit, truth.shape[0]))):
        recovered = adapter.recover_phase(intensity[index]).phase
        per_sample.append(
            {
                "index": index,
                "model_mae": _mae(recovered, truth[index]),
                "null_mae": _mae(np.zeros_like(truth[index]), truth[index]),
                "truth_mean_rad": float(truth[index].mean()),
            }
        )
    out["gate_split_model_vs_null"] = {
        "n": len(per_sample),
        "model_mae_mean": float(np.mean([row["model_mae"] for row in per_sample])),
        "null_mae_mean": float(np.mean([row["null_mae"] for row in per_sample])),
        "model_beats_null": int(
            sum(row["model_mae"] < row["null_mae"] for row in per_sample)
        ),
        "samples": per_sample,
    }

    consistency: list[dict[str, float]] = []
    for index in range(int(min(5, truth.shape[0]))):
        field = (real[index] + 1j * imag[index]).astype(np.complex64)
        far = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
        consistency.append(
            {
                "index": index,
                "corr_intensity_vs_far_field": float(
                    np.corrcoef(intensity[index].ravel(), far.ravel())[0, 1]
                ),
                "intensity_mean": float(intensity[index].mean()),
                "far_field_mean": float(far.mean()),
            }
        )
    out["dataset_consistency"] = consistency

    phases = known_phases()
    amplitudes = {
        "uniform": np.ones((MODEL_GRID, MODEL_GRID), dtype=np.float32),
        "gaussian": np.sqrt(
            np.maximum(make_source_intensity(MODEL_GRID, "gaussian"), 0.0)
        ).astype(np.float32),
    }
    probes_block: dict[str, Any] = {}
    for label, amplitude in amplitudes.items():
        per_probe: dict[str, Any] = {}
        for name in PROBE_ORDER:
            far = _far_field(phases[name], amplitude)
            recovered = adapter.recover_phase(far).phase
            per_probe[name] = {
                "model_mae": _mae(recovered, phases[name]),
                "null_mae": _mae(np.zeros_like(phases[name]), phases[name]),
                "model_beats_null": bool(
                    _mae(recovered, phases[name]) < _mae(np.zeros_like(phases[name]), phases[name])
                ),
            }
        probes_block[label] = per_probe
    out["native_forward_probes"] = probes_block

    base = _base_probe()
    grid = MODEL_GRID
    rng = np.random.default_rng(0)
    inputs = {
        "near_zero": np.full((grid, grid), 1e-3, dtype=np.float32),
        "far_small": _far_field(base * 0.2, amplitudes["uniform"]),
        "far_large": _far_field(base * 1.5, amplitudes["uniform"]),
        "uniform_noise": (rng.random((grid, grid))).astype(np.float32),
    }
    outputs = {key: adapter.recover_phase(value).phase for key, value in inputs.items()}
    pairwise: dict[str, float] = {}
    keys = list(outputs)
    for i, first in enumerate(keys):
        for second in keys[i + 1 :]:
            pairwise[f"{first}__vs__{second}"] = _mae(outputs[first], outputs[second])
    out["input_sensitivity"] = {
        "output_mean_abs_rad": {
            key: float(np.mean(np.abs(outputs[key]))) for key in keys
        },
        "output_pairwise_mae_rad": pairwise,
        "speckle_pair_mae_rad": pairwise.get("far_small__vs__far_large"),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=20, help="test samples for the model")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    payload = probe(args.device, int(args.limit))
    target = Path(args.out).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(
        {
            "out": target.as_posix(),
            "null_predictor": {
                key: payload["null_predictor"][key]
                for key in ("mae", "ssim", "frcm", "passes_gate")
            },
            "gate_split_model_vs_null": {
                key: payload["gate_split_model_vs_null"][key]
                for key in ("n", "model_mae_mean", "null_mae_mean", "model_beats_null")
            },
            "native_forward_probes": payload["native_forward_probes"],
            "speckle_pair_mae_rad": payload["input_sensitivity"]["speckle_pair_mae_rad"],
            "dataset_consistency": payload["dataset_consistency"],
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
