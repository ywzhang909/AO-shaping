"""Run the frozen JEPA experiment's task B arms and record the evidence.

A thin CLI over :mod:`ml.jepa.bench.baselines_b` (B0/B1/B2),
:mod:`ml.jepa.bench.arms_b` (B3/B4) and
:class:`ml.jepa.bench.runner_b.ArmRunner`.  For every requested arm it writes,
under ``data/debug/jepa/<run-id>/``:

* ``<arm>/rows.json``, ``<arm>/rows.csv`` -- one row per scenario, in the frozen
  metric order, with the arm's own ``info`` fields;
* ``<arm>/summary.json`` -- ``ArmRunner`` statistics, incl. the per-family and
  per-tier means;
* ``rows.json``/``rows.csv``/``summary.json`` -- the same records for every arm
  in one flat file, so a cross-arm table reads without globbing directories;
* ``tasks.jsonl`` -- one completion record per arm (wall clock, peak VRAM);
* ``config.json`` -- the run manifest: arm configs, seed, split, counts,
  ``split_sha256``, torch/device facts and the codec fingerprint;
* ``report.md`` -- the headline table.

Nothing here defines a metric: every row is
:func:`ml.jepa.bench.runner_b.row_from_result`.  The run directory is unique per
invocation (``--run-id`` is refused if it already exists), so a run can never
overwrite an earlier run's evidence.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

logger.remove()

from ml.jepa.bench.arms_b import ArmsBConfig, default_arms
from ml.jepa.bench.baselines_b import BaselinesBConfig, default_baselines
from ml.jepa.bench.common import DEFAULT_ROOT, resolve_device
from ml.jepa.bench.runner_b import (
    ArmRunner,
    codec_fingerprint,
    sha256_file,
    write_run,
)
from ml.jepa.bench.task_b import TaskBConfig, TaskBEnv

ARM_NAMES: tuple[str, ...] = (
    "B0_flat",
    "B1_spgd",
    "B2_random_search",
    "B3_acjepa",
    "B4_ablation_no_action",
)


def _peak_vram_mb() -> float | None:
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    return None


def build_arms(
    names: list[str],
    *,
    baseline_cfg: BaselinesBConfig,
    arms_cfg: ArmsBConfig,
) -> list[Any]:
    """The requested arms, in the canonical order of :data:`ARM_NAMES`."""
    wanted = [n for n in ARM_NAMES if n in set(names)]
    unknown = sorted(set(names) - set(ARM_NAMES))
    if unknown:
        raise ValueError(f"unknown arm(s): {unknown}; choose from {list(ARM_NAMES)}")
    pool = {a.name: a for a in default_baselines(baseline_cfg)}
    pool.update({a.name: a for a in default_arms(arms_cfg)})
    return [pool[n] for n in wanted]


def run(
    *,
    seed: int = 0,
    arms: list[str] | None = None,
    device: str = "cpu",
    split: str = "test",
    limit: int | None = None,
    run_id: str = "",
    root: Path = DEFAULT_ROOT,
    baseline_cfg: BaselinesBConfig | None = None,
    arms_cfg: ArmsBConfig | None = None,
    splits: dict[str, Any] | None = None,
) -> Path:
    device = resolve_device(device)
    baseline_cfg = baseline_cfg or BaselinesBConfig()
    arms_cfg = arms_cfg or ArmsBConfig(device=device)
    arms_cfg = ArmsBConfig(**{**asdict(arms_cfg), "device": device})
    out = Path(root) / (run_id or time.strftime("task_b_%Y%m%d_%H%M%S"))
    if out.exists():
        raise FileExistsError(f"run directory already exists: {out}")

    env = TaskBEnv(TaskBConfig(seed=int(seed)), device=device, splits=splits)
    runner = ArmRunner(env)
    chosen = build_arms(
        list(arms) if arms else list(ARM_NAMES),
        baseline_cfg=baseline_cfg,
        arms_cfg=arms_cfg,
    )

    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    per_arm: dict[str, Any] = {}
    tasks: list[dict[str, Any]] = []
    for arm in chosen:
        started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        result = runner.run(arm, split=split, seed=seed, limit=limit)
        elapsed = time.perf_counter() - started
        write_run(out / arm.name, records=result["rows"], summary=result["summary"], config={})
        all_rows.extend(result["rows"])
        summaries[arm.name] = result["summary"]
        per_arm[arm.name] = {
            "n": result["n"],
            "seconds": result["seconds"],
            "by_family": result["by_family"],
            "by_tier": result["by_tier"],
            "summary": result["summary"],
        }
        tasks.append(
            {
                "arm": arm.name,
                "seconds": round(float(elapsed), 3),
                "n": int(result["n"]),
                "peak_vram_mb": _peak_vram_mb(),
            }
        )
        print(
            "%-24s n=%-3d %7.2fs  strehl %.4f  delta %+.4f  calls %.1f"
            % (
                arm.name,
                result["n"],
                elapsed,
                result["summary"].get("strehl", float("nan")),
                result["summary"].get("delta_strehl", float("nan")),
                result["summary"].get("calls", float("nan")),
            )
        )

    files = write_run(out, records=all_rows, summary=summaries, config={})
    (out / "tasks.jsonl").write_text(
        "\n".join(json.dumps(t, sort_keys=True) for t in tasks) + "\n", encoding="utf-8"
    )
    manifest = {
        "task": "B",
        "seed": int(seed),
        "split": split,
        "limit": limit,
        "device": device,
        "run_id": out.name,
        "n_records": len(all_rows),
        "arms": [a.name for a in chosen],
        "counts": env.counts(),
        "split_sha256": env.split_sha256(),
        "codec_fingerprint": codec_fingerprint(env.codec()),
        "baselines_config": asdict(baseline_cfg),
        "arms_config": asdict(arms_cfg),
        "env_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in env.cfg.__dict__.items()},
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "per_arm": per_arm,
        "files": files,
    }
    (out / "config.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    (out / "tasks.jsonl").write_text(
        "\n".join(
            json.dumps({**t, "files_sha256": {k: sha256_file(out / k) for k in files}}, sort_keys=True)
            for t in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(render_report(manifest), encoding="utf-8")
    return out


def render_report(manifest: dict[str, Any]) -> str:
    cols = (
        "strehl",
        "delta_strehl",
        "residual_rms_rad",
        "final_objective",
        "calls",
        "hit_rate_0.80",
    )
    lines = [
        f"# Task B run `{manifest['run_id']}`",
        "",
        f"- seed `{manifest['seed']}`, split `{manifest['split']}`, limit `{manifest['limit']}`, "
        f"device `{manifest['device']}`",
        f"- scenarios: {manifest['counts']}, records: {manifest['n_records']}",
        f"- `split_sha256`: `{manifest['split_sha256']}`",
        f"- codec: `{manifest['codec_fingerprint']}`",
        "",
        "| arm | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, info in manifest["per_arm"].items():
        s = info["summary"]
        cells = []
        for c in cols:
            v = s.get(c, float("nan"))
            cells.append("nan" if v is None else f"{float(v):.4f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Truth-scored columns (`strehl`, `delta_strehl`, `residual_rms_rad`) are "
        "computed by the runner only; `final_objective` and `calls` are the arm's "
        "own reward and sensor budget.  `hit_rate_0.80` is the share of runs whose "
        "truth Strehl crossed 0.80 (the matching `iters_to_strehl_0.80` column is "
        "`null` on a miss and is averaged over hits only).",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arms", nargs="*", default=list(ARM_NAMES), choices=list(ARM_NAMES))
    p.add_argument("--device", default="cpu", help="cpu | cuda | cuda:0 | auto")
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--run-id", default="")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--budget-steps", type=int, default=24)
    p.add_argument("--rollouts", type=int, default=None, help="B3/B4 training rollouts")
    p.add_argument("--epochs", type=int, default=None, help="B3/B4 training epochs")
    p.add_argument("--splits", type=Path, default=None, help="frozen splits.json to load")
    args = p.parse_args(argv)

    baseline_cfg = BaselinesBConfig(budget_steps=int(args.budget_steps))
    arms_kwargs: dict[str, Any] = {"budget_steps": int(args.budget_steps), "device": args.device}
    if args.rollouts is not None:
        arms_kwargs["rollouts"] = int(args.rollouts)
    if args.epochs is not None:
        arms_kwargs["epochs"] = int(args.epochs)
    arms_cfg = ArmsBConfig(**arms_kwargs)
    splits = None
    if args.splits is not None:
        splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))

    out = run(
        seed=args.seed,
        arms=list(args.arms),
        device=args.device,
        split=args.split,
        limit=args.limit,
        run_id=args.run_id,
        root=args.root,
        baseline_cfg=baseline_cfg,
        arms_cfg=arms_cfg,
        splits=splits,
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
