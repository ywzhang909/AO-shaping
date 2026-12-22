"""Budget-scaling extension of the frozen Task B (DM blind-wavefront) experiment.

Frozen protocol: ``report/beam-shaping/logs/daily/jepa_budget_scaling_protocol_20261221.md``.

Only ``budget_steps`` changes (24 -> 48 -> 96); environment, split, scoring,
arms, hyper-parameters and the frozen B3/B4 weights are inherited from the
frozen runner and the disturbance supplement.  The 24-call block must
reproduce the frozen ``supplement_task_b_disturbances/clean`` rows within 1e-9
(same seed-0 weights), otherwise the run aborts before writing any 48/96
product.

Outputs (under ``--out``, refused if already non-empty unless ``--overwrite``):

* ``<budget>/<arm>/rows.json``, ``rows.csv``, ``summary.json`` -- 20 scenarios x
  ``n_seeds`` evaluation seeds pooled, each row tagged ``eval_seed``/``budget``;
* ``<budget>/<arm>/traces.json`` -- per-episode truth traces keyed ``<seed>:<key>``;
* ``<budget>/<arm_seed>/summary.json`` -- per-seed blocks for provenance;
* ``summary.json`` -- root aggregate; ``config.json`` -- run manifest; ``run.log``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
HERE = Path(__file__).resolve().parent
for _p in (str(SRC), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from loguru import logger

from ml.jepa.bench.arms_b import ArmsBConfig
from ml.jepa.bench.baselines_b import BaselinesBConfig

from supplement_task_b_disturbances import (
    ARM_ORDER,
    BENCH_DIR,
    EXPECTED_SPLIT_SHA,
    FROZEN_CONFIG,
    HERE as HERE_SUPP,
    MANIFEST_PATH,
    SPLITS_PATH,
    _filter_dataclass_fields,
    _run_arm_on_scenarios,
    _sha256_file,
    _summarise_arm,
    _write_arm_outputs,
    _write_rows_csv,
    build_arm,
    build_env,
)

DEFAULT_OUT = ROOT / "data" / "debug" / "jepa" / "budget_scaling_task_b"
DEFAULT_BUDGETS = "24,48,96"
DEFAULT_SEEDS = "0,1,2,3,4"
# Anchor: the frozen supplement's clean condition, which loads the frozen
# seed-0 weights (manifest_seed0.json) — the same weights this run uses. The
# original main-report runner (task_b_seed0_rerun) trained B3/B4 in-process, so
# its rows differ for the learned arms while B0/B1/B2 match exactly.
FROZEN_ROW_ROOTS = {
    24: ROOT / "data" / "debug" / "jepa" / "supplement_task_b_disturbances" / "clean",
}
ANCHOR_ATOL = 1e-9


def _load_manifest_weights() -> dict[str, dict[str, Any]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    weight_arms: dict[str, dict[str, Any]] = {}
    for w in manifest.get("weights", []):
        if w.get("arm") not in ("B3_acjepa", "B4_ablation_no_action"):
            continue
        p = ROOT / str(w["path"])
        actual = _sha256_file(p)
        if actual != w["sha256"]:
            raise RuntimeError(f"weight sha mismatch for {w['arm']}: {actual} != {w['sha256']}")
        if w.get("split_sha256") != EXPECTED_SPLIT_SHA:
            raise RuntimeError(
                f"weight {w['arm']} split sha {w.get('split_sha256')} != expected {EXPECTED_SPLIT_SHA}"
            )
        weight_arms[str(w["arm"])] = {
            "name": str(w["arm"]),
            "abs_path": str(p),
            "relative_path": str(p.relative_to(ROOT)),
            "sha256": actual,
            "manifest_sha256": w["sha256"],
            "manifest_split_sha256": w.get("split_sha256"),
            "bytes": int(w["bytes"]),
        }
    return weight_arms


def _write_summary_json(path: Path, payload: dict[str, Any]) -> None:
    """Trimmed, JSON-safe arm summary for the analysis loader."""
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )


def _anchor_check(budget: int, budget_dir: Path, arms: list[str]) -> dict[str, Any]:
    """Compare the 24-call / seed-0 rows with the frozen runner's rows."""
    report: dict[str, Any] = {}
    for arm in arms:
        rows = json.loads((budget_dir / arm / "rows.json").read_text(encoding="utf-8"))
        seed0 = {str(r["key"]): r for r in rows if int(r.get("eval_seed", -1)) == 0}
        frozen = json.loads((FROZEN_ROW_ROOTS[budget] / arm / "rows.json").read_text(encoding="utf-8"))
        deltas = []
        for f in frozen:
            k = str(f["key"])
            if k not in seed0:
                raise RuntimeError(f"anchor check: key {k} missing for {arm}")
            r = seed0[k]
            deltas.append(
                max(
                    abs(float(r["delta_strehl"]) - float(f["delta_strehl"])),
                    abs(float(r["final_objective"]) - float(f["final_objective"])),
                    abs(float(r["calls"]) - float(f["calls"])),
                )
            )
        worst = float(max(deltas)) if deltas else 0.0
        report[arm] = {"n": len(frozen), "max_abs_delta": worst, "atol": ANCHOR_ATOL}
        if worst > ANCHOR_ATOL:
            raise RuntimeError(
                f"anchor reproduction failed for budget={budget} arm={arm}: max_abs_delta={worst}"
            )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--splits", default=str(SPLITS_PATH))
    parser.add_argument("--weights", default=str(MANIFEST_PATH.parent))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--budgets", default=DEFAULT_BUDGETS)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--arms", default=",".join(ARM_ORDER))
    parser.add_argument("--limit", type=int, default=None, help="limit test scenarios (smoke)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms_requested = [a.strip() for a in args.arms.split(",") if a.strip()]
    arms_names = [a for a in ARM_ORDER if a in set(arms_requested)]
    if not arms_names:
        raise SystemExit("no arms selected")

    out_dir = Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"output directory exists and is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} {level} {message}", level="INFO")
    logger.add(
        str(out_dir / "run.log"),
        format="{time:YYYY-MM-DD HH:mm:ss} {level} {message}",
        level="DEBUG",
        mode="w",
    )

    splits_path = Path(args.splits)
    frozen_cfg = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    splits_table = json.loads(splits_path.read_text(encoding="utf-8"))
    weight_arms = _load_manifest_weights()
    for name in arms_names:
        if name in ("B3_acjepa", "B4_ablation_no_action") and name not in weight_arms:
            raise RuntimeError(f"missing weight entry for {name}")

    arm_cfg_values = _filter_dataclass_fields(ArmsBConfig, frozen_cfg["arms_config"])
    arm_cfg_values["device"] = args.device
    arms_base = ArmsBConfig(**arm_cfg_values)
    baseline_base = BaselinesBConfig(
        **_filter_dataclass_fields(BaselinesBConfig, frozen_cfg["baselines_config"])
    )
    base_env_values = dict(frozen_cfg["env_config"])

    run_start = time.perf_counter()
    summary_all: dict[str, Any] = {}
    anchor_report: dict[str, Any] = {}
    config_budgets: dict[str, Any] = {}

    for budget in budgets:
        budget_dir = out_dir / str(budget)
        budget_dir.mkdir(parents=True, exist_ok=True)
        baseline_cfg = replace(baseline_base, budget_steps=int(budget))
        arms_cfg = replace(arms_base, budget_steps=int(budget))
        logger.info("budget {}: baselines budget_steps={} arms budget_steps={}",
                    budget, baseline_cfg.budget_steps, arms_cfg.budget_steps)

        rows_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_names}
        traces_by_arm: dict[str, dict[str, Any]] = {a: {} for a in arms_names}
        per_seed_summary: dict[str, dict[str, Any]] = {}

        env = build_env(
            "clean", base_env_values, device=args.device, splits=splits_table, seed=seeds[0]
        )
        sha = env.split_sha256()
        if sha != EXPECTED_SPLIT_SHA:
            raise RuntimeError(f"split_sha256 mismatch: got {sha}, expected {EXPECTED_SPLIT_SHA}")
        scenarios = env.select("test")
        if args.limit is not None:
            scenarios = scenarios[: int(args.limit)]
        logger.info("budget {}: n_scenarios={} seeds={}", budget, len(scenarios), seeds)

        for seed in seeds:
            for arm_name in arms_names:
                t0 = time.perf_counter()
                arm = build_arm(
                    arm_name,
                    baseline_cfg=baseline_cfg,
                    arms_cfg=arms_cfg,
                    weight_arms=weight_arms,
                    env=env,
                )
                payload = _run_arm_on_scenarios(
                    arm,
                    env,
                    condition="clean",
                    scenarios=scenarios,
                    seed=seed,
                    split_sha256=sha,
                )
                rows = payload["rows"]
                for r in rows:
                    r["budget"] = int(budget)
                    r["eval_seed"] = int(seed)
                rows_by_arm[arm_name].extend(rows)
                for k, v in payload["traces"].items():
                    traces_by_arm[arm_name][f"{seed}:{k}"] = v
                s_sum = _summarise_arm(rows, "clean", arm_name)
                s_sum["budget"] = int(budget)
                s_sum["eval_seed"] = int(seed)
                per_seed_summary.setdefault(arm_name, {})[str(seed)] = {
                    "n": s_sum["n"],
                    "median_delta_strehl": s_sum["delta_strehl"]["median"],
                    "positive_count": s_sum["delta_strehl"]["positive_count"],
                    "median_latency_ms": s_sum["per_step_latency_ms"]["median"],
                }
                deltas = [float(x["delta_strehl"]) for x in rows]
                logger.info(
                    "done budget={} seed={} arm={}: n={} median_delta={:.4f} positive={}/{} wall={:.1f}s",
                    budget,
                    seed,
                    arm_name,
                    len(rows),
                    float(np.median(deltas)) if deltas else float("nan"),
                    sum(1 for d in deltas if d > 0.0),
                    len(deltas),
                    time.perf_counter() - t0,
                )

        summary_all[str(budget)] = {}
        for arm_name in arms_names:
            rows = rows_by_arm[arm_name]
            traces = traces_by_arm[arm_name]
            summary = _summarise_arm(rows, "clean", arm_name)
            summary["budget"] = int(budget)
            summary["n_seeds"] = len(seeds)
            summary["seed_medians"] = per_seed_summary.get(arm_name, {})
            _write_arm_outputs(budget_dir / arm_name, rows, traces, summary)
            summary_all[str(budget)][arm_name] = {
                k: summary[k]
                for k in (
                    "condition",
                    "arm",
                    "budget",
                    "n",
                    "n_seeds",
                    "delta_strehl",
                    "strehl",
                    "start_strehl",
                    "residual_rms_rad",
                    "calls",
                    "n_episode_calls",
                    "per_step_latency_ms",
                    "solve_wall_s",
                    "iters_to_strehl",
                    "seed_medians",
                )
            }
            # Rewrite the pooled summary as trimmed, JSON-safe content: the raw
            # summary holds NaN bounds that strict JSON readers reject.
            _write_summary_json(
                budget_dir / arm_name / "summary.json", summary_all[str(budget)][arm_name]
            )
            for seed in seeds:
                seed_rows = [r for r in rows if int(r["eval_seed"]) == int(seed)]
                _write_arm_outputs(
                    budget_dir / arm_name / f"seed{seed}",
                    seed_rows,
                    {k: v for k, v in traces.items() if k.startswith(f"{seed}:")},
                    _summarise_arm(seed_rows, "clean", arm_name),
                )
            # Keep the pooled arm directory flat: drop the nested seed outputs' reproduction cost
            # by relying on the parent rows; nested dirs are per-seed evidence only.

        if budget in FROZEN_ROW_ROOTS and args.limit is None:
            anchor_report[str(budget)] = _anchor_check(budget, budget_dir, arms_names)
            logger.info("anchor check budget {} passed: {}", budget, anchor_report[str(budget)])
            written = json.dumps(anchor_report, sort_keys=True, ensure_ascii=False)
            (out_dir / "anchor_check.json").write_text(written, encoding="utf-8")

        config_budgets[str(budget)] = {
            "budget_steps": int(budget),
            "arms_config": asdict(arms_cfg),
            "baselines_config": asdict(baseline_cfg),
        }

    config = {
        "purpose": "Task B black-box budget scaling (frozen protocol 2026-12-21)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": args.device,
        "seed": seeds[0],
        "eval_seeds": seeds,
        "budgets": budgets,
        "split": "test",
        "split_path": str(splits_path),
        "split_sha256": EXPECTED_SPLIT_SHA,
        "frozen_config_path": str(FROZEN_CONFIG.relative_to(ROOT)),
        "frozen_config_sha256": _sha256_file(FROZEN_CONFIG),
        "splits_path_sha256": _sha256_file(splits_path),
        "arms": arms_names,
        "arms_config": asdict(arms_base),
        "baselines_config": asdict(baseline_base),
        "env_config": base_env_values,
        "weights": {k: v for k, v in weight_arms.items() if k in arms_names},
        "weights_manifest_path": str(MANIFEST_PATH.relative_to(ROOT)),
        "weights_manifest_sha256": _sha256_file(MANIFEST_PATH),
        "frozen_sources": {
            p.name: _sha256_file(p)
            for p in (
                BENCH_DIR / "task_b.py",
                BENCH_DIR / "runner_b.py",
                BENCH_DIR / "baselines_b.py",
                BENCH_DIR / "arms_b.py",
                HERE_SUPP / "jepa_weight_store.py",
                HERE_SUPP / "supplement_task_b_disturbances.py",
                Path(__file__).resolve(),
            )
        },
        "budget_overrides": config_budgets,
        "anchor_check": anchor_report,
        "notes": {
            "paired_unit": "same (scenario key, eval_seed); n=20 scenarios x n_seeds",
            "b3_b4_weights": "frozen seed-0 weights reused across all evaluation seeds",
            "wall_total_s": float(time.perf_counter() - run_start),
        },
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary_all, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    logger.info("all budgets done in {:.1f}s", time.perf_counter() - run_start)
    print(json.dumps({"out": str(out_dir), "budgets": budgets, "seeds": seeds}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
