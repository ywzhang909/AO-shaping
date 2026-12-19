"""Train and evaluate one neural phase-retrieval algorithm on PhaseGAN.

Frozen reduced protocol (issue #270): 240 training samples, 100 frozen test
samples, 30 epochs, Adam lr=2e-4 (FourierGSNet/GS/ICLR/SiSPRNet upstream),
StepLR(step_size=2, gamma=0.5), batch size 2, MSE on wrapped phase
``atan2(imag, real)``. Test set is never used for model selection: only the
last epoch is saved and evaluated.

Usage:
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\train_phasegan.py --algorithm sisprnet
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn

from eval_lib import evaluate_neural_model, test_names
from models import DEFAULT_SEEDS, build_trainable_model, forward_phase
from phasegan_data import OUT_ROOT, dataset_hashes, load_split


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        "--algorithm",
        dest="algorithm",
        required=True,
        choices=[
            "fourier_gsnet",
            "gs_direct_unrolling",
            "sisprnet",
            "deep_cdi",
            "gsnet",
            "iclr",
            "deepcdi",
        ],
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--step-size", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=10)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--time-budget-min", type=float, default=15.0)
    args = parser.parse_args()

    algorithm = {
        "gsnet": "fourier_gsnet",
        "iclr": "gs_direct_unrolling",
        "deepcdi": "deep_cdi",
    }.get(args.algorithm, args.algorithm)
    seed = int(args.seed if args.seed is not None else DEFAULT_SEEDS[algorithm])
    device = torch.device(args.device)
    out_dir = (
        Path(args.out_dir) if args.out_dir else OUT_ROOT / "phasegan" / algorithm
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    print(f"[train] algorithm={algorithm} seed={seed} device={device}", flush=True)

    t_load = time.perf_counter()
    train = load_split("train", limit=args.limit_train, device=device)
    test = load_split("test", limit=args.limit_test, device=device)
    train_phase = train.phase
    test_phase = test.phase
    load_seconds = time.perf_counter() - t_load
    n_train = int(train.intensity.shape[0])
    n_test = int(test.intensity.shape[0])
    print(
        f"[train] loaded train={n_train} test={n_test} in {load_seconds:.1f}s "
        f"(intensity mean={float(train.intensity.mean()):.4f})",
        flush=True,
    )

    torch.manual_seed(seed)
    model = build_trainable_model(
        algorithm,
        seed=seed,
        num_layers=args.num_layers,
        base_channels=args.base_channels,
        device=device,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.step_size, gamma=args.gamma
    )

    config = {
        "algorithm": algorithm,
        "issue": 270,
        "protocol": {
            "train_samples": n_train,
            "test_samples": n_test,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": "adam",
            "lr": args.lr,
            "scheduler": f"StepLR(step_size={args.step_size}, gamma={args.gamma})",
            "loss": "MSE on wrapped phase atan2(imag, real)",
            "seed": seed,
            "num_layers": args.num_layers
            if algorithm in ("fourier_gsnet", "gs_direct_unrolling")
            else None,
            "base_channels": args.base_channels if algorithm == "deep_cdi" else None,
            "test_selection": "sealed; final epoch only, no test-based checkpoint selection",
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "cpu",
            "numpy": np.__version__,
        },
        "n_params": int(n_params),
        "data_hashes": {
            "train": {k: v["sha256"] for k, v in dataset_hashes("train").items()},
            "test": {k: v["sha256"] for k, v in dataset_hashes("test").items()},
        },
        "load_seconds": load_seconds,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    train_times: list[float] = []
    epoch_losses: list[float] = []
    stopped_reason = "completed"
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    t_train = time.perf_counter()

    log_path = out_dir / "train_log.jsonl"
    with open(log_path, "w", encoding="utf-8") as log_handle:
        for epoch in range(args.epochs):
            epoch_t0 = time.perf_counter()
            model.train()
            order = torch.randperm(n_train, generator=generator).to(device)
            batch_losses: list[float] = []
            n_batches = (n_train + args.batch_size - 1) // args.batch_size
            optimizer.zero_grad(set_to_none=True)
            for b in range(n_batches):
                idx = order[b * args.batch_size : (b + 1) * args.batch_size]
                if int(idx.numel()) == 0:
                    continue
                x = train.intensity[idx]
                y = train_phase[idx]
                out = forward_phase(model, algorithm, x)
                loss = criterion(out, y)
                (loss / max(1, len(idx)) if False else loss).backward()
                # Gradient accumulation is over batches; each batch already
                # averages over its own samples via MSELoss mean.
                if (b + 1) % 1 == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                batch_losses.append(float(loss.item()))
            scheduler.step()
            epoch_time = time.perf_counter() - epoch_t0
            train_times.append(epoch_time)
            mean_loss = float(np.mean(batch_losses))
            epoch_losses.append(mean_loss)
            record = {
                "epoch": epoch + 1,
                "train_mse": mean_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": epoch_time,
                "elapsed_seconds": time.perf_counter() - t_train,
            }
            log_handle.write(json.dumps(record) + "\n")
            log_handle.flush()
            print(
                f"[train] epoch {epoch + 1}/{args.epochs} loss={mean_loss:.6f} "
                f"lr={record['lr']:.2e} time={epoch_time:.1f}s",
                flush=True,
            )
            if (time.perf_counter() - t_train) / 60.0 > args.time_budget_min:
                stopped_reason = f"time_budget_exceeded_{args.time_budget_min}min"
                print(f"[train] stop: {stopped_reason}", flush=True)
                break

    total_train_seconds = time.perf_counter() - t_train
    weight_path = out_dir / "weights.pth"
    torch.save(model.state_dict(), weight_path)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    train_summary = {
        "algorithm": algorithm,
        "stopped_reason": stopped_reason,
        "epochs_completed": len(epoch_losses),
        "epochs_requested": args.epochs,
        "final_train_mse": epoch_losses[-1] if epoch_losses else None,
        "best_train_mse": min(epoch_losses) if epoch_losses else None,
        "total_train_seconds": total_train_seconds,
        "mean_epoch_seconds": float(np.mean(train_times)) if train_times else None,
        "weights_path": str(weight_path.relative_to(ROOT)),
        "peak_gpu_memory_mb": (
            float(torch.cuda.max_memory_allocated() / (1024**2))
            if torch.cuda.is_available()
            else 0.0
        ),
        "all_epochs_completed": stopped_reason == "completed"
        and len(epoch_losses) == args.epochs,
    }

    if not args.skip_eval:
        eval_summary = evaluate_neural_model(
            model,
            algorithm,
            test.intensity,
            test_phase,
            sample_names=test_names()[:n_test],
            out_dir=out_dir,
            config=config,
        )
        train_summary["test_summary"] = eval_summary["metrics"]
    (out_dir / "train_summary.json").write_text(
        json.dumps(train_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(train_summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
