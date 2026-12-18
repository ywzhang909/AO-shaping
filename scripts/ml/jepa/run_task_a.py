"""Run the learning arms of task A (A4/A5/A6 and the three A6 ablations).

The script is a thin CLI over :mod:`ml.jepa.bench.arms_a` and
:class:`ml.jepa.bench.runner_a.ArmRunner`: it builds the bench
(:class:`ml.jepa.bench.task_a.TaskAEnv`), runs each requested arm over one split
through the runner, and writes, under ``data/debug/jepa/<run-id>/``,

* ``<arm>/rows.json`` and ``<arm>/rows.csv`` -- one row per scenario in the
  frozen metric order, with the arm's own ``info`` fields;
* ``<arm>/summary.json`` -- ``ArmRunner`` statistics (mean/median/std plus
  per-family and per-size-tier means);
* ``tasks.jsonl`` -- one completion record per arm (wall clock, peak VRAM);
* ``config.json`` -- the run manifest (config, seed, split, counts,
  ``split_sha256``, label cache used, torch/device facts);
* ``report.md`` -- a human-readable table for the run's headline numbers.

Nothing here defines a metric: every row is
:func:`ml.jepa.bench.eval.task_a_row`.  The default output directory is unique
per invocation so a run can never overwrite ``task_a_baseline`` or an earlier
run's evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from ml.jepa.bench.arms_a import ARM_NAMES, ArmsAConfig, build_arm
from ml.jepa.bench.common import DEFAULT_ROOT, resolve_device, sha256_of
from ml.jepa.bench.runner_a import ArmRunner, summarise
from ml.jepa.bench.task_a import TaskAConfig, TaskAEnv

HEADLINE: tuple[str, ...] = (
    "shape_sum_delta",
    "pib_term",
    "uniformity",
    "correlation",
    "efficiency",
)


def _default_label_cache(seed: int) -> Path | None:
    path = DEFAULT_ROOT / "task_a_data" / f"labels_seed{seed}.npz"
    return path if path.exists() else None


def _peak_vram_mb(device: str) -> float:
    if device != "cuda" or not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))


def _write_rows(arm_dir: Path, result: dict[str, Any]) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    rows = result["rows"]
    (arm_dir / "rows.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not rows:
        return
    order: list[str] = []
    for row in rows:
        for key in row:
            if key not in order:
                order.append(key)
    with (arm_dir / "rows.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=order)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| arm | n | " + " | ".join(HEADLINE) + " | iters_to_threshold (hits/n) | wall_s |",
        "|---|---|" + "---|" * (len(HEADLINE) + 2),
    ]
    for record in results:
        summary = record["summary"]
        cells = [f"{summary[k]['mean']:.4f}" for k in HEADLINE]
        it = record.get("iters_to_threshold_mean")
        hits = record.get("iters_to_threshold_hits")
        if it is None or not np.isfinite(it):
            it_s = f"- (0/{summary['n']})"
        else:
            it_s = f"{it:.1f} ({hits}/{summary['n']})"
        lines.append(
            f"| {record['arm']} | {summary['n']} | " + " | ".join(cells)
            + f" | {it_s} | {record['wall_s']:.1f} |"
        )
    return "\n".join(lines)


def run_arm(
    arm_name: str,
    *,
    config: ArmsAConfig,
    env: TaskAEnv,
    split: str,
    seed: int,
    limit: int | None,
    device: str,
) -> dict[str, Any]:
    """Run one arm end to end and return its record."""
    arm = build_arm(arm_name, replace(config, device=device))
    runner = ArmRunner(env=env)

    def progress(done: int, total: int) -> None:
        if done == total or done % 6 == 0:
            logger.info("{}: {}/{} scenarios", arm.name, done, total)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = runner.run(arm, split=split, seed=seed, limit=limit, progress=progress)
    wall_s = time.perf_counter() - started
    peak = _peak_vram_mb(device)
    rows = result["rows"]
    it_vals = [
        float(r["iters_to_threshold"])
        for r in rows
        if isinstance(r.get("iters_to_threshold"), (int, float))
        and np.isfinite(float(r["iters_to_threshold"]))
    ]
    record = {
        "arm": result["arm"],
        **result,
        "wall_s": wall_s,
        "peak_vram_mb": peak,
        "iters_to_threshold_mean": float(np.mean(it_vals)) if it_vals else None,
        "iters_to_threshold_hits": len(it_vals),
        "summary": summarise(rows),
    }
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["A4_supervised_unet", "A5_jepa_probe", "A6_jepa_world_model"],
        choices=list(ARM_NAMES),
        help="arms to run (repeat, or 'all' is not allowed: be explicit)",
    )
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--label-cache", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=None, help="override every step count")
    ap.add_argument("--n-train", type=int, default=None, help="smoke: shrink the train split")
    ap.add_argument("--n-test", type=int, default=None, help="smoke: shrink the test split")
    ap.add_argument(
        "--phy-every",
        type=int,
        default=None,
        help="A4: run the physics leg every Nth step (1 = every step)",
    )
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    label_cache = args.label_cache or _default_label_cache(args.seed)
    if label_cache is not None and not Path(label_cache).exists():
        logger.warning("label cache {} does not exist; the arm will build labels", label_cache)
        label_cache = None

    task_cfg = TaskAConfig(seed=int(args.seed))
    if args.n_train is not None or args.n_test is not None:
        task_cfg = replace(
            task_cfg,
            n_train=int(args.n_train if args.n_train is not None else task_cfg.n_train),
            n_test=int(args.n_test if args.n_test is not None else task_cfg.n_test),
        )
    env = TaskAEnv(task_cfg, device=device)
    counts = env.counts()
    if args.split not in counts:
        raise SystemExit(f"split {args.split!r} is empty for this config: {counts}")

    config = ArmsAConfig(
        seed=int(args.seed),
        label_cache=str(label_cache) if label_cache is not None else None,
        device=device,
        baseline_root=str(args.root),
    )
    if args.steps is not None:
        config = replace(
            config,
            unet_steps=int(args.steps),
            ijepa_steps=int(args.steps),
            ac_steps=int(args.steps),
        )
    if args.phy_every is not None:
        config = replace(config, unet_phy_every=int(args.phy_every))

    run_id = args.run_id or (
        f"task_a_arms_{_tags(args.arms)}_{args.split}_seed{args.seed}_"
        f"{time.strftime('%Y%m%d-%H%M%S')}"
    )
    run_dir = Path(args.root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("run {} -> {} (device {}, split {})", run_id, run_dir, device, args.split)

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "arm_names": list(args.arms),
        "seed": int(args.seed),
        "split": args.split,
        "limit": args.limit,
        "device": device,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "task_config": asdict(task_cfg),
        "arms_config": asdict(config),
        "counts": counts,
        "split_sha256": env.split_sha256(),
        "label_cache": str(label_cache) if label_cache is not None else None,
        "label_cache_sha256": sha256_of(Path(label_cache)) if label_cache is not None else None,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    (run_dir / "config.json").write_text(
        json.dumps({"started": manifest["started"], **manifest}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    results: list[dict[str, Any]] = []
    tasks_path = run_dir / "tasks.jsonl"
    for name in dict.fromkeys(args.arms):
        record = run_arm(
            name,
            config=config,
            env=env,
            split=args.split,
            seed=int(args.seed),
            limit=args.limit,
            device=device,
        )
        _write_rows(run_dir / record["arm"], record)
        results.append(record)
        manifest["arms_running"] = [
            {"arm": r["arm"], "wall_s": r["wall_s"], "peak_vram_mb": r["peak_vram_mb"]}
            for r in results
        ]
        (run_dir / "config.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with tasks_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "arm": record["arm"],
                        "wall_s": record["wall_s"],
                        "peak_vram_mb": record["peak_vram_mb"],
                        "n": record["summary"]["n"],
                        "split_sha256": record.get("split_sha256"),
                        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["arms"] = [
        {
            "arm": r["arm"],
            "wall_s": r["wall_s"],
            "peak_vram_mb": r["peak_vram_mb"],
            "summary": r["summary"],
            "iters_to_threshold_mean": r["iters_to_threshold_mean"],
            "iters_to_threshold_hits": r["iters_to_threshold_hits"],
        }
        for r in results
    ]
    (run_dir / "config.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "report.md").write_text(
        "\n".join(
            [
                f"# task A arms run `{run_id}`",
                "",
                f"- split `{args.split}`, seed {args.seed}, device `{device}`, "
                f"n={len(env.select(args.split, limit=args.limit))}",
                f"- `split_sha256` = `{manifest['split_sha256']}`",
                f"- label cache: `{manifest['label_cache']}`",
                "",
                _markdown_table(results),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(_markdown_table(results))
    print(f"\nrun dir: {run_dir}")
    return 0


def _tags(arms: list[str]) -> str:
    tags = []
    for arm in dict.fromkeys(arms):
        tags.append(arm.replace("A6_ablate_", "A6x").replace("_jepa_world_model", ""))
    return "-".join(t.replace("A4_supervised_unet", "A4").replace("A5_jepa_probe", "A5")
                    .replace("A6_jepa", "A6") for t in tags)


if __name__ == "__main__":
    raise SystemExit(main())
