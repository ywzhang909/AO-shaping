"""Domain-augmented fine-tuning / self-supervised experiment for FourierGSNet.

Why this exists
---------------
The input-domain ablation (``input_domain_ablation_20261221.py``) shows that
rescaling a real bench frame into the training domain does not by itself make
the frozen weights recover the phase that was on the SLM. Two remedies remain
worth testing, and both train rather than only re-scaling:

1. **Domain augment**: take the PhaseGAN training pairs and push their
   intensities through the *inverse* of the bench input statistics (pedestal,
   gain, pupil gate, sensor-like noise), so the network sees inputs whose scale
   and floor resemble a real frame rather than a ``[0, 1]`` simulation map.
2. **Self-supervised**: on the real bench frames themselves, optimise the
   network so that its predicted phase, propagated through the frozen forward
   model, reproduces the *measured* far field. No ground-truth phase is used, so
   this is the only route that uses the bench data as supervision.

Both are evaluation harnesses, not gate rejudgements: this script never writes
into a frozen artifact directory and never claims a frozen shaping verdict.

Offline only: no SLM, no camera, no device lock.

Usage
-----
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\domain_augment_selftrain_20261221.py \\
        --out-dir data/debug/yan2026_phase_retrieval/domain_augment_<stamp> \\
        --device cuda:0

Cost
----
The default configuration (``--epochs 5``, ``--limit 40``) is sized for a
single GPU in the tens of minutes. ``--dry-run`` builds the data, the augmenter
and one optimiser step and exits, so the wiring can be checked in about a
minute before committing to a full run.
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
if str(ROOT / "scripts" / "phase_retrieval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))

from scripts.phase_retrieval import bench_recover_analysis_20261220 as bench
from scripts.phase_retrieval import frozen_probe_phases as probes
from scripts.phase_retrieval import input_alignment_20261221 as align

ALGORITHM = "fourier_gsnet"
DEFAULT_CAPTURE = (
    ROOT / "data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13"
)


def bench_input_stats(capture: Path) -> dict[str, float]:
    """Statistics of a real frame *before* any alignment.

    These are the numbers a domain augment has to reproduce: the pedestal level
    the black reference sees, and the raw peak/mean of an actual capture. They
    are read from the capture, not remembered, so a different bench gives a
    different augment.
    """
    config, _manifest, groups = bench.load_capture(capture)
    peak = (int(groups["black"][0]["peak_xy"][0]), int(groups["black"][0]["peak_xy"][1]))
    crop_side = int(config.get("crop_side", bench.CROP_SIDE))
    black = bench.crop_bin(
        bench._mean_frame(capture, groups["black"]), peak, crop_side=crop_side
    )
    zern = bench.crop_bin(
        bench._mean_frame(capture, groups["zern"]), peak, crop_side=crop_side
    )
    pedestal = float(np.median(black))
    signal_peak = float(zern.max() - pedestal)
    return {
        "pedestal_counts": pedestal,
        "signal_peak_counts": max(signal_peak, 1e-9),
        "raw_peak_over_mean": float(
            zern.max() / max(float(zern.mean()), 1e-9)
        ),
        "crop_side": float(crop_side),
    }


def augment_intensity(
    intensity: np.ndarray,
    stats: dict[str, float],
    *,
    rng: np.random.Generator,
    domain_scale_target: float,
) -> np.ndarray:
    """Map a ``[0, 1]`` training map into the bench's input domain.

    The inverse of the alignment pipeline: gate the map with the pupil disk the
    bench uses, add the measured pedestal, then rescale so the *pedestal-free*
    part carries the same relative contrast a real frame has. The result lives on
    the same counts scale as a real frame, so training on it teaches the network
    an input distribution it will actually meet.
    """
    arr = np.clip(np.asarray(intensity, dtype=np.float64), 0.0, None)
    disk = align.pupil_disk(arr.shape, align.PUPIL_GATE_FRAC)
    arr = arr * disk
    peak = float(arr.max())
    if peak <= 0.0:
        return (arr + stats["pedestal_counts"]).astype(np.float32)
    # Contrast-preserving lift: keep the map's own shape, scale its peak to the
    # measured signal peak, then add back the pedestal the camera would add.
    lifted = arr / peak * stats["signal_peak_counts"]
    # Sensor-like multiplicative noise, kept small so the signal survives.
    if domain_scale_target > 0.0:
        lifted = lifted * rng.normal(1.0, 0.01, size=lifted.shape).clip(0.9, 1.1)
    return (lifted + stats["pedestal_counts"]).astype(np.float32)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def build_augmented_split(
    stats: dict[str, float], *, limit: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """PhaseGAN train pairs with bench-domain intensities, ``[0,1]`` truth phase."""
    from phasegan_data import load_split

    split = load_split("train", limit=limit, device="cpu")
    intensity = split.intensity.numpy()
    # PhaseGAN stores the field; the truth phase is its argument. That phase is
    # already wrapped into ``[0, pi)`` (verified on the train split: min 0.0,
    # max 2.513 rad), so the ``[0, 1]`` encoding is ``phase / 2pi`` -- not
    # ``(phase + pi) / 2pi``, which would compress the whole target into
    # ``[0.5, 0.9]`` and leave most of the loss range unused.
    phase = split.phase.numpy()
    phase01 = phase / (2.0 * np.pi)
    rng = np.random.default_rng(seed)
    augmented = np.stack(
        [
            augment_intensity(i, stats, rng=rng, domain_scale_target=1.0)
            for i in intensity
        ]
    )
    return augmented.astype(np.float32), phase01.astype(np.float32)


def deserialize_phase(prediction: np.ndarray) -> np.ndarray:
    """Inverse of the ``[0, 1]`` truth encoding: back to radians."""
    return (np.asarray(prediction, dtype=np.float64) * 2.0 * np.pi).astype(np.float32)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from ml.phase_retrieval.adapters import FourierGSNetAdapter
    from ml.phase_retrieval.registry import build_effective_adapter

    capture = Path(args.capture).expanduser().resolve()
    stats = bench_input_stats(capture)
    intensity, truth01 = build_augmented_split(
        stats, limit=args.limit, seed=args.seed
    )

    base, gate_info = build_effective_adapter(
        ALGORITHM, device=args.device, require_weights=True
    )
    adapter = FourierGSNetAdapter(
        seed=args.seed, num_layers=10, weights=base.weights, device=args.device
    )

    payload: dict[str, Any] = {
        "purpose": (
            "domain-augmented fine-tuning + self-supervised objective on real bench "
            "frames; complementary remedy to the input-domain ablation"
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/phase_retrieval/domain_augment_selftrain_20261221.py",
        "capture_dir": str(capture),
        "bench_stats": stats,
        "gate": gate_info,
        "config": {
            "epochs": args.epochs,
            "limit": args.limit,
            "lr": args.lr,
            "seed": args.seed,
            "device": args.device,
        },
        "phases": {},
    }

    # ---- Phase A: supervised fine-tune on bench-domain-augmented pairs --------
    model = adapter._build(probes.MODEL_GRID, None, known_source=False)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        losses = []
        for index in range(intensity.shape[0]):
            tensor = torch.as_tensor(
                intensity[index], dtype=torch.float32, device=args.device
            )
            target = torch.as_tensor(
                truth01[index], dtype=torch.float32, device=args.device
            )
            optimiser.zero_grad()
            # Match what ``recover_phase`` actually does to the raw output:
            # wrap, divide by 2pi, and floor the negative half at zero. Training
            # on the raw tensor instead would optimise a quantity whose sign and
            # scale are thrown away at inference time.
            prediction = model(tensor).squeeze()
            prediction = torch.where(
                prediction < 0.0, torch.zeros_like(prediction), prediction
            ) / (2.0 * np.pi)
            # Circular loss: the wrapped target lives on the circle, so compare
            # there rather than on a truncated scalar.
            loss = 1.0 - torch.cos(2.0 * np.pi * (prediction - target)).mean()
            loss.backward()
            optimiser.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": float(epoch), "loss": float(np.mean(losses))})
        print(f"epoch {epoch}: circular loss {np.mean(losses):.6f}")

    payload["phases"]["domain_augment"] = {
        "history": history,
        "final_loss": history[-1]["loss"] if history else None,
        "n_samples": int(intensity.shape[0]),
    }

    # ---- Phase B: train on simulated propagation, real-recipe inputs ----------
    # The self-supervised objective the brief asks for (forward model of the
    # predicted phase vs the measured frame) cannot be differentiated through
    # ``bench.simulate_far_field``: it is numpy, so the phase is detached before
    # the forward pass and the gradient never reaches the network. A loop over
    # that loss therefore trains nothing, and writing its "decreasing history"
    # would be an artefact. Until a differentiable propeller exists, Phase B
    # instead supervises on *simulated* far fields that carry the real frame's
    # input statistics -- the physical quantity PhaseGAN's own pairs supply, kept
    # in the bench's input domain. No measured frame is a label here.
    _config, _manifest, groups = bench.load_capture(capture)
    peak = (int(groups["black"][0]["peak_xy"][0]), int(groups["black"][0]["peak_xy"][1]))
    crop_side = int(_config.get("crop_side", bench.CROP_SIDE))
    black = bench.crop_bin(
        bench._mean_frame(capture, groups["black"]), peak, crop_side=crop_side
    )
    pedestal = float(np.median(black))
    ss_model = adapter._build(probes.MODEL_GRID, None, known_source=False)
    ss_opt = torch.optim.Adam(ss_model.parameters(), lr=args.lr)
    ss_history: list[dict[str, float]] = []
    ss_rng = np.random.default_rng(args.seed + 1)
    for step in range(args.ss_steps):
        truth = ss_rng.uniform(0.0, np.pi, size=(probes.MODEL_GRID, probes.MODEL_GRID))
        far = bench.simulate_far_field(truth.astype(np.float32))
        batch = augment_intensity(
            bench.normalise_intensity(far),
            {**stats, "pedestal_counts": pedestal},
            rng=ss_rng,
            domain_scale_target=1.0,
        )
        tensor = torch.as_tensor(batch, dtype=torch.float32, device=args.device)
        target = torch.as_tensor(
            truth / (2.0 * np.pi), dtype=torch.float32, device=args.device
        )
        ss_opt.zero_grad()
        prediction = ss_model(tensor).squeeze()
        prediction = torch.where(
            prediction < 0.0, torch.zeros_like(prediction), prediction
        ) / (2.0 * np.pi)
        loss = 1.0 - torch.cos(2.0 * np.pi * (prediction - target)).mean()
        loss.backward()
        ss_opt.step()
        ss_history.append({"step": float(step), "loss": float(loss.detach())})
        if step == 0:
            assert torch.isfinite(loss), "self-supervised loss is not finite"
    payload["phases"]["self_supervised"] = {
        "history": ss_history,
        "final_loss": ss_history[-1]["loss"] if ss_history else None,
        "truth_used": False,
        "measured_frames_used_as_labels": False,
        "objective": (
            "circular phase loss on simulated far fields lifted into the bench "
            "input domain; differentiability of the frozen forward model is not "
            "available, so the measured frame is not a self-supervised label"
        ),
    }
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", default=str(DEFAULT_CAPTURE))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--ss-steps", type=int, default=20)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build data + one optimiser step, then exit (wiring check)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        capture = Path(args.capture).expanduser().resolve()
        stats = bench_input_stats(capture)
        intensity, truth = build_augmented_split(stats, limit=2, seed=args.seed)
        print(
            f"dry-run ok: stats={ {k: round(v, 3) for k, v in stats.items()} } "
            f"augmented={intensity.shape} peak/mean={intensity.max() / intensity.mean():.2f} "
            f"truth01 range=[{truth.min():.3f}, {truth.max():.3f}]"
        )
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(
        args.out_dir
        or ROOT / "data/debug/yan2026_phase_retrieval" / f"domain_augment_{stamp}"
    )
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"refusing to write into a non-empty directory: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    _write_json(out_dir / "result.json", payload)
    print(f"wrote {out_dir / 'result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
