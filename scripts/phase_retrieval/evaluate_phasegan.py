"""Evaluate the two non-neural fitting methods on the frozen PhaseGAN test split.

Frozen protocol (issue #270):
* gradient descent: 30 Adam iterations, lr=1e-3, weight_decay=1e-4, zero phase
  init, MSE on propagated intensity. Source intensity is the near-field
  intensity ``real**2 + imag**2`` from the h5 pair.
* Newton-Raphson: offline extension adapter (upstream only has an InShaPe
  implementation); 20 directional Newton iterations. Reported separately as a
  paper-unreported combination, never as a paper reproduction.

Usage:
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\evaluate_phasegan.py --method gd
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\evaluate_phasegan.py --method newton
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from eval_lib import metrics_for_batch
from ml.phase_retrieval.adapters import (
    GradientDescentAdapter,
    NewtonRaphsonAdapter,
)
from phasegan_data import OUT_ROOT, dataset_hashes, load_split, manifest_files

METHODS = {"gd": "gradient_descent", "newton": "newton_raphson"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=list(METHODS))
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    algorithm = METHODS[args.method]
    out_dir = (
        Path(args.out_dir) if args.out_dir else OUT_ROOT / "phasegan" / algorithm
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    iterations = args.iterations
    if iterations is None:
        iterations = 30 if algorithm == "gradient_descent" else 20

    test = load_split("test", device="cpu")
    names = [p.name for p in manifest_files("test")]
    n = int(test.intensity.shape[0])
    intensity = test.intensity.numpy()
    source = (test.real.numpy() ** 2 + test.imag.numpy() ** 2).astype(np.float32)
    truth = test.phase.numpy().astype(np.float32)

    if algorithm == "gradient_descent":
        adapter = GradientDescentAdapter(
            seed=22, iterations=iterations, lr=1e-3, device=args.device
        )
    else:
        adapter = NewtonRaphsonAdapter(
            seed=22, iterations=iterations, device=args.device
        )

    print(f"[eval] method={args.method} iterations={iterations} n={n}", flush=True)

    preds = np.empty_like(truth)
    times_ms: list[float] = []
    t_all = time.perf_counter()
    for i in range(n):
        t0 = time.perf_counter()
        result = adapter.recover_phase(intensity[i], source_intensity=source[i])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        preds[i] = result.phase
        if (i + 1) % 10 == 0 or i == n - 1:
            print(
                f"[eval] {i + 1}/{n} elapsed={time.perf_counter() - t_all:.1f}s "
                f"mean_ms={np.mean(times_ms):.1f}",
                flush=True,
            )

    metric_rows = metrics_for_batch(preds, truth)
    for i, row in enumerate(metric_rows):
        row["file"] = names[i]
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
    np.save(out_dir / "phase_pred.npy", preds)

    def _stat(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    summary = {
        "algorithm": algorithm,
        "issue": 270,
        "role": (
            "frozen fitting baseline (30 Adam iterations per protocol)"
            if algorithm == "gradient_descent"
            else "offline extension (paper has no PhaseGAN/Fresnel Newton result); not a paper reproduction"
        ),
        "protocol": {
            "train_samples": 0,
            "test_samples": n,
            "iterations": iterations,
            "lr": 1e-3 if algorithm == "gradient_descent" else None,
            "seed": 22,
            "source_intensity": "real**2 + imag**2 from h5 pair",
            "loss": "MSE on propagated far-field intensity",
            "test_selection": "sealed; no fitting hyperparameter chosen on test",
            "upstream_note": (
                "Upstream Fresnel_GradientDescent.py uses 200 iterations and lr=1e-3; "
                "this frozen run uses 30 iterations per the frozen protocol."
                if algorithm == "gradient_descent"
                else "Upstream ships Newton-Raphson only for InShaPe; this is a documented offline extension."
            ),
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": __import__("torch").__version__,
            "numpy": np.__version__,
            "device": args.device,
        },
        "data_hashes": {
            "test": {k: v["sha256"] for k, v in dataset_hashes("test").items()},
        },
        "metrics": {
            "mae": _stat([r["mae"] for r in metric_rows]),
            "ssim": _stat([r["ssim"] for r in metric_rows]),
            "frcm": _stat([r["frcm"] for r in metric_rows]),
            "inference_ms_per_sample": _stat(times_ms),
        },
        "timing": {
            "device": args.device,
            "batch_size": 1,
            "total_seconds": float(time.perf_counter() - t_all),
            "note": "per-sample fit time including optimization loop, same hardware only",
        },
        "config": {
            "algorithm": algorithm,
            "iterations": iterations,
            "lr": 1e-3 if algorithm == "gradient_descent" else None,
            "seed": 22,
        },
        "note": (
            "MAE/SSIM/FRCM are phase-reconstruction diagnostics only and are "
            "not beam-shaping quality."
        ),
    }
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
