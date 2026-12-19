"""Evaluation helpers for the PhaseGAN reduced-protocol reproduction."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.phase_retrieval.base import wrap_phase
from ml.phase_retrieval.metrics import frcm_phase, mae_phase, ssim_phase

from phasegan_data import manifest_files
from models import forward_phase


def metrics_for_batch(pred: np.ndarray, truth: np.ndarray) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for i in range(pred.shape[0]):
        p = wrap_phase(pred[i])
        t = wrap_phase(truth[i])
        rows.append(
            {
                "mae": mae_phase(p, t),
                "ssim": ssim_phase(p, t),
                "frcm": frcm_phase(p, t),
            }
        )
    return rows


@torch.no_grad()
def evaluate_neural_model(
    model: torch.nn.Module,
    algorithm: str,
    test_intensity: torch.Tensor,
    test_phase: torch.Tensor,
    *,
    sample_names: list[str],
    out_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a trained model on the frozen 100-sample test split.

    Timing is measured per sample with ``torch.cuda.synchronize`` around the
    forward pass only (batch size 1 for every algorithm, no metric work
    inside the timed region).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    device = test_intensity.device
    n = int(test_intensity.shape[0])
    preds: list[np.ndarray] = []
    times_ms: list[float] = []
    for i in range(n):
        x = test_intensity[i : i + 1]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = forward_phase(model, algorithm, x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        preds.append(out.squeeze(0).detach().cpu().numpy().astype(np.float32))

    pred_arr = np.stack(preds, axis=0)
    truth_arr = test_phase.detach().cpu().numpy().astype(np.float32)
    metric_rows = metrics_for_batch(pred_arr, truth_arr)
    for i, row in enumerate(metric_rows):
        row["file"] = sample_names[i]
        row["inference_ms"] = times_ms[i]

    csv_path = out_dir / "metrics_per_sample.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["file", "mae", "ssim", "frcm", "inference_ms"]
        )
        writer.writeheader()
        writer.writerows(metric_rows)

    np.save(
        out_dir / "metrics_mae.npy",
        np.asarray([r["mae"] for r in metric_rows], dtype=np.float64),
    )
    np.save(
        out_dir / "metrics_ssim.npy",
        np.asarray([r["ssim"] for r in metric_rows], dtype=np.float64),
    )
    np.save(
        out_dir / "metrics_frcm.npy",
        np.asarray([r["frcm"] for r in metric_rows], dtype=np.float64),
    )
    np.save(out_dir / "inference_ms.npy", np.asarray(times_ms, dtype=np.float64))
    np.save(out_dir / "phase_pred.npy", pred_arr)

    def _stat(key: str) -> dict[str, float]:
        vals = np.asarray([r[key] for r in metric_rows], dtype=np.float64)
        return {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }

    summary = {
        "algorithm": algorithm,
        "n_samples": n,
        "metrics": {
            "mae": _stat("mae"),
            "ssim": _stat("ssim"),
            "frcm": _stat("frcm"),
            "inference_ms_per_sample": _stat("inference_ms"),
        },
        "timing": {
            "batch_size": 1,
            "device": str(device),
            "cuda_synchronized": bool(device.type == "cuda"),
            "total_seconds": float(sum(times_ms) / 1000.0),
            "mean_ms_per_sample": float(np.mean(times_ms)),
        },
        "config": config,
        "prediction_range": [float(pred_arr.min()), float(pred_arr.max())],
        "note": (
            "MAE/SSIM/FRCM are phase-reconstruction diagnostics only and are "
            "not beam-shaping quality. Timing is same-GPU only; absolute ms "
            "is not compared to the paper's RTX 4090 numbers."
        ),
    }
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def test_names() -> list[str]:
    return [p.name for p in manifest_files("test")]
