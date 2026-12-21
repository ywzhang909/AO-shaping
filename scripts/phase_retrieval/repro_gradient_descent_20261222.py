"""Offline reproduction and diagnosis of the Yan (2026) gradient-descent fitting baseline.

This script is strictly offline: it never opens SLM, USB, camera or any acquisition
lock. It re-runs the sealed PhaseGAN evaluation at the frozen protocol iteration
count (30) and at the upstream default (200), then records amplitude-collapse
diagnostics, the frozen phase-reconstruction gate, and the identity of the real
transfer shaping phase plates used as bench control.

Run from the repository root:
    .venv\\Scripts\\python.exe scripts/phase_retrieval/repro_gradient_descent_20261222.py
    .venv\\Scripts\\python.exe scripts/phase_retrieval/repro_gradient_descent_20261222.py --analyze-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ml.phase_retrieval.registry import (
    EFFECTIVE_FRCM_MAX,
    EFFECTIVE_MAE_MAX,
    EFFECTIVE_SSIM_MIN,
)
from phasegan_data import load_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "data" / "debug" / "yan2026_gradient_descent_20261222"
EVALUATOR = REPO_ROOT / "scripts" / "phase_retrieval" / "evaluate_phasegan.py"
PHASE_MANIFEST = REPO_ROOT / "data" / "debug" / "target_phase_offzero_20261211" / "phases" / "manifest.json"
BENCH_ANALYSIS = (
    REPO_ROOT
    / "data"
    / "debug"
    / "target_phase_bench_capture_20261210"
    / "multi_20261210"
    / "analysis.json"
)
UPSTREAM_TRAIN = (
    REPO_ROOT
    / "data"
    / "debug"
    / "yan2026_phase_retrieval"
    / "upstream"
    / "FourierGSNet"
    / "Benchmarked_Phase_Retrieval_Methods"
    / "Medium-complexity_forward_path-NearField_Xray_Imaging-Fresnel"
    / "GradientDescent_Fresnel"
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _frozen_gate(summary: dict[str, Any]) -> dict[str, Any]:
    """Re-apply the frozen phase-reconstruction gate without modifying it."""
    metrics = summary["metrics"]
    mae = float(metrics["mae"]["mean"])
    ssim = float(metrics["ssim"]["mean"])
    frcm = float(metrics["frcm"]["mean"])
    reasons: list[str] = []
    if mae > EFFECTIVE_MAE_MAX:
        reasons.append(f"mae {mae:.6f} > {EFFECTIVE_MAE_MAX}")
    if ssim < EFFECTIVE_SSIM_MIN:
        reasons.append(f"ssim {ssim:.6f} < {EFFECTIVE_SSIM_MIN}")
    if frcm > EFFECTIVE_FRCM_MAX:
        reasons.append(f"frcm {frcm:.6f} > {EFFECTIVE_FRCM_MAX}")
    return {
        "passed": not reasons,
        "mae": mae,
        "ssim": ssim,
        "frcm": frcm,
        "reasons": reasons,
        "thresholds": {
            "mae_max": EFFECTIVE_MAE_MAX,
            "ssim_min": EFFECTIVE_SSIM_MIN,
            "frcm_max": EFFECTIVE_FRCM_MAX,
        },
        "scope": "phase-reconstruction diagnostic only; not a beam-shaping verdict",
    }


def _diagnose(out_dir: Path, iterations: int) -> dict[str, Any]:
    """Collect frozen metrics plus amplitude-collapse evidence from one run."""
    summary = json.loads((out_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    pred = np.load(out_dir / "phase_pred.npy")
    mae = np.load(out_dir / "metrics_mae.npy")
    truth = load_split("test", device="cpu").phase.numpy().astype(np.float32)
    truth_std = np.std(truth, axis=(1, 2)).astype(np.float64)
    corr = float(np.corrcoef(mae.astype(np.float64), truth_std)[0, 1])
    pooled_corr = float(
        np.corrcoef(pred.astype(np.float64).ravel(), truth.astype(np.float64).ravel())[0, 1]
    )
    return {
        "iterations": iterations,
        "out_dir": str(out_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "frozen_phase_gate": _frozen_gate(summary),
        "timing": summary["timing"],
        "environment": summary["environment"],
        "data_hashes": summary["data_hashes"],
        "amplitude": {
            "truth_std_mean": float(truth_std.mean()),
            "pred_std_mean": float(np.std(pred, axis=(1, 2)).mean()),
            "truth_absmax_mean": float(np.abs(truth).max(axis=(1, 2)).mean()),
            "pred_absmax_mean": float(np.abs(pred).max(axis=(1, 2)).mean()),
            "pred_min": float(pred.min()),
            "pred_max": float(pred.max()),
            "truth_min": float(truth.min()),
            "truth_max": float(truth.max()),
            "pooled_corr_pred_truth": pooled_corr,
        },
        "per_sample": {
            "pass_mae_le_0p05": int(np.count_nonzero(mae <= EFFECTIVE_MAE_MAX)),
            "total": int(mae.size),
            "corr_mae_truth_std": corr,
        },
    }


def _upstream_stats() -> dict[str, Any]:
    """Read the upstream shipped evaluation statistics when available."""
    stats: dict[str, Any] = {}
    for name in ("mae", "ssim", "frcm", "runtime"):
        path = UPSTREAM_TRAIN / f"{name}.npy"
        if path.exists():
            arr = np.load(path)
            stats[name] = {"mean": float(np.mean(arr)), "size": int(arr.size)}
    evaluation = UPSTREAM_TRAIN / "evaluation.txt"
    if evaluation.exists():
        stats["evaluation_sha256"] = sha256_file(evaluation)
    return stats


def _transfer_control() -> dict[str, Any]:
    """Confirm final=transfer plate identity and record R262 bench frozen metrics."""
    manifest = json.loads(PHASE_MANIFEST.read_text(encoding="utf-8"))
    plates: dict[str, Any] = {}
    for shape in ("cross", "star"):
        final = PHASE_MANIFEST.parent / f"{shape}_final_phase_rad.npy"
        transfer = PHASE_MANIFEST.parent / f"{shape}_transfer_phase_rad.npy"
        final_hash = sha256_file(final)
        transfer_hash = sha256_file(transfer)
        plates[shape] = {
            "final_sha256": final_hash,
            "transfer_sha256": transfer_hash,
            "identical": final_hash == transfer_hash,
        }
    analysis = json.loads(BENCH_ANALYSIS.read_text(encoding="utf-8"))
    r262 = analysis["radii"]["R262"]["shapes"]
    bench = {
        shape: {
            key: float(r262[shape]["transfer_stats"][key]["mean"])
            for key in ("ee_roi_frozen_e0", "core_cv", "target_pearson")
        }
        for shape in ("cross", "star")
    }
    return {
        "measurement_status": "实测确认",
        "frozen_e0": float(analysis["frozen_e0"]),
        "plates": plates,
        "r262_transfer_frozen_metrics": bench,
        "note": (
            "Real bench frozen three metrics for the transfer shaping final plates; "
            "not computed from gradient-descent predicted phases."
        ),
    }


def main() -> int:
    """Run the offline reproduction and write a single diagnostics JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, nargs="+", default=[30, 200])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    commands: list[str] = []
    for iterations in args.iterations:
        out_dir = root / f"phasegan_gd_{iterations}"
        cmd = [
            sys.executable,
            str(EVALUATOR),
            "--method",
            "gd",
            "--iterations",
            str(iterations),
            "--device",
            args.device,
            "--out-dir",
            str(out_dir),
        ]
        commands.append(" ".join(cmd))
        if not args.analyze_only:
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    runs = [_diagnose(root / f"phasegan_gd_{it}", it) for it in args.iterations]
    report = {
        "mode": "analyze-only" if args.analyze_only else "reproduce",
        "offline_only": True,
        "commands": commands,
        "runs": runs,
        "upstream_stats": _upstream_stats(),
        "real_transfer_control": _transfer_control(),
        "verdict_scope": {
            "frozen_phase_gate": (
                "MAE/SSIM/FRCM are frozen phase-reconstruction diagnostics; "
                "all gradient-descent runs reported here fail that gate."
            ),
            "beam_shaping": (
                "Frozen three metrics EE_ROI / core CV / Pearson are quoted only from "
                "real bench transfer shaping final plates; no gradient-descent phase "
                "plate has been measured on the bench, so no beam-shaping verdict is "
                "claimed for gradient descent."
            ),
        },
    }
    out_path = root / "repro_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[repro] wrote {out_path.relative_to(REPO_ROOT)}")
    for run in runs:
        gate = run["frozen_phase_gate"]
        print(
            f"[repro] iterations={run['iterations']} passed={gate['passed']} "
            f"mae={gate['mae']:.6f} ssim={gate['ssim']:.6f} frcm={gate['frcm']:.6f} "
            f"pred_std_mean={run['amplitude']['pred_std_mean']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
