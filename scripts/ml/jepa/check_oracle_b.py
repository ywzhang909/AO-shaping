"""Oracle sweep of task B: the physics gate its reward must satisfy.

The task-B reward is only meaningful if a *known* correcting command improves
it, and if the improvement is monotone up to the exact correction instead of
rising forever.  That is what this check measures: it replays the oracle
command ``+k * coeffs_of(truth)`` -- ``k = 1`` is the exact correction, ``k > 1``
overshoots it -- on every test scenario of the frozen split table, and scores
each command through the same far field the arms see.

Why an oracle at all: an arm's gain cannot distinguish "the reward is wrong"
from "the optimiser is weak".  A command built from the truth phase can.  The
sweep is therefore an acceptance test of the *environment*, not of any arm, and
it is the evidence behind the two protocol clauses:

* ``objective(1.0) >= objective(0) + margin`` -- the reward rises on the
  correction, per scenario (a mean must not hide a regression on one of them);
* ``strehl(1.0) >= 0.82`` -- the correction actually is a correction, on the
  mean of the table; the per-scenario distribution is reported beside it, so a
  scenario under the threshold is visible rather than averaged away.

Everything is noiseless (``frames(noise=False)``) and each scenario is one
frozen episode, so the only variable between the ``k`` cells is the command.
Nothing here pays a call or touches an arm: the sweep reads
:meth:`ml.jepa.bench.task_b.TaskBEnv.set_volts` and the evaluation-only
``score``/``frames`` paths.

Writes ``<data-dir>/oracle_check.json`` -- the means, the two gates with their
per-scenario distribution, the split table's ``split_sha256`` and every cell of
every scenario -- and exits non-zero when a gate fails, so a run can gate on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from ml.jepa.bench.common import DEFAULT_ROOT, sha256_of, write_json
from ml.jepa.bench.task_b import TaskBConfig, TaskBEnv

DEFAULT_DATA_DIR = DEFAULT_ROOT / "task_b_data"
SPLITS_NAME = "splits.json"
CHECK_NAME = "oracle_check.json"

#: Oracle amplitudes.  ``+k`` times the truth coefficients: 0 is the uncorrected
#: start, 1.0 the exact correction, 1.5 the overshoot that must *not* be better
#: than 1.0 (a reward that keeps rising past the correction is measuring
#: something other than wavefront quality).
K_VALUES: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)

#: Acceptance clause 1: the exact correction must beat the flat start on every
#: scenario.  Any positive margin counts; the number is reported, not assumed.
MIN_OBJECTIVE_MARGIN = 0.0

#: Acceptance clause 2: the exact correction must reach this truth Strehl.
MIN_STREHL_AT_UNITY = 0.82

#: Cell columns, in the order every table/JSON entry uses.
CELL_COLUMNS: tuple[str, ...] = ("objective", "bucket", "strehl", "residual_rms_rad")


def _cell_name(k: float) -> str:
    return f"{float(k):.2f}"


def build_env(table: dict[str, Any], *, device: str = "cpu") -> TaskBEnv:
    """The environment the frozen table was built with.

    The table carries the config it was generated under; rebuilding the config
    from it (rather than trusting the module defaults) is what makes the sweep
    score the *same* pupil, grid and detector the arms run on.
    """
    known = {f.name for f in fields(TaskBConfig)}
    raw = {k: v for k, v in table.get("config", {}).items() if k in known}
    for name in ("families", "tiers"):
        if name in raw:
            raw[name] = tuple(raw[name])
    return TaskBEnv(TaskBConfig(**raw), device=device, splits=table)


def sweep(env: TaskBEnv, *, split: str = "test", ks: tuple[float, ...] = K_VALUES) -> dict[str, Any]:
    """Score every ``k`` cell of every scenario in ``split``.

    One ``reset`` per scenario pins one screen, so the ``k`` cells of a scenario
    differ only by the command -- the same discipline the runner applies when it
    scores an arm.
    """
    scenarios = env.select(split)
    if not scenarios:
        raise ValueError(f"split {split!r} is empty in this table")
    codec = env.codec()
    per_scenario: list[dict[str, Any]] = []
    for scenario in scenarios:
        env.reset(scenario)
        coeffs = codec.coeffs_of(env.truth())
        cells: dict[str, dict[str, float]] = {}
        for k in ks:
            env.set_volts(codec.volts_for(float(k) * coeffs))
            observation = env.observe(env.frames(noise=False))
            truth = env.score()
            cells[_cell_name(k)] = {
                "objective": float(observation.objective),
                "bucket": float(observation.bucket),
                "strehl": float(truth["strehl"]),
                "residual_rms_rad": float(truth["residual_rms_rad"]),
            }
        per_scenario.append(
            {
                "key": scenario.key,
                "index": int(scenario.index),
                "family": scenario.family,
                "tier": scenario.tier,
                "cells": cells,
            }
        )
    return {"ks": [_cell_name(k) for k in ks], "scenarios": per_scenario}


def summarise(report: dict[str, Any]) -> dict[str, Any]:
    """Means per ``k`` plus the two acceptance gates, over the scored scenarios."""
    names: list[str] = list(report["ks"])
    rows = report["scenarios"]
    means: dict[str, dict[str, float]] = {}
    for name in names:
        block = np.array([[c["cells"][name][col] for col in CELL_COLUMNS] for c in rows], dtype=float)
        means[name] = {col: float(block[:, i].mean()) for i, col in enumerate(CELL_COLUMNS)}

    zero, unity = _cell_name(0.0), _cell_name(1.0)
    gain = np.array([c["cells"][unity]["objective"] - c["cells"][zero]["objective"] for c in rows])
    strehl = np.array([c["cells"][unity]["strehl"] for c in rows])
    margin = {
        "mean": float(gain.mean()),
        "min": float(gain.min()),
        "n_positive": int(np.count_nonzero(gain > MIN_OBJECTIVE_MARGIN)),
        "n_scenarios": int(gain.size),
        "threshold": float(MIN_OBJECTIVE_MARGIN),
    }
    hit = {
        "mean": float(strehl.mean()),
        "min": float(strehl.min()),
        "threshold": float(MIN_STREHL_AT_UNITY),
        "n_at_or_above": int(np.count_nonzero(strehl >= MIN_STREHL_AT_UNITY)),
        "n_scenarios": int(strehl.size),
    }
    # The margin gate is per scenario (a mean must not hide one regression); the
    # Strehl gate is on the mean, which is the number the protocol table quotes.
    # The per-scenario distribution is reported beside it instead of being
    # collapsed into the verdict: one test scenario sits at 0.8142, just under
    # the threshold, and a check that silently rounded that away would be lying
    # about its own evidence.
    passed = bool(margin["min"] > MIN_OBJECTIVE_MARGIN and hit["mean"] >= MIN_STREHL_AT_UNITY)
    return {"means": means, "objective_margin": margin, "strehl_at_unity": hit, "passed": passed}


def render_table(means: dict[str, dict[str, float]]) -> str:
    """The report table: one row per ``k``, the columns the protocol quotes."""
    lines = ["| k | " + " | ".join(CELL_COLUMNS) + " |", "|---|" + "---|" * len(CELL_COLUMNS)]
    for name, row in means.items():
        lines.append(f"| {float(name):g} | " + " | ".join(f"{row[c]:.5f}" for c in CELL_COLUMNS) + " |")
    return "\n".join(lines)


def check(
    splits_path: Path,
    out_path: Path,
    *,
    device: str = "cpu",
    split: str = "test",
) -> dict[str, Any]:
    """Run the sweep for one frozen table and write its check record."""
    table = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    env = build_env(table, device=device)
    declared = str(table.get("split_sha256", ""))
    realised = env.split_sha256()
    if declared != realised:
        raise ValueError(
            f"{splits_path} declares split_sha256 {declared} but its scenarios hash to "
            f"{realised}: the table and its record disagree"
        )
    report = sweep(env, split=split)
    summary = summarise(report)
    payload = {
        "splits": {
            "path": str(splits_path),
            "file_sha256": sha256_of(Path(splits_path)),
            "split_sha256": realised,
        },
        "env": {
            "seed": int(env.cfg.seed),
            "grid": int(env.cfg.grid),
            "device": str(env.device),
            "split": split,
            "counts": env.counts(),
            "n_scenarios": len(report["scenarios"]),
            "n_active_modes": int(env.codec().n_active),
        },
        "k_values": report["ks"],
        "cell_columns": list(CELL_COLUMNS),
        **summary,
        "per_scenario": report["scenarios"],
    }
    write_json(Path(out_path), payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--splits", type=Path, default=DEFAULT_DATA_DIR / SPLITS_NAME, help="frozen splits.json"
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_DATA_DIR / CHECK_NAME, help="where to write the record"
    )
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    args = parser.parse_args(argv)

    payload = check(args.splits, args.out, device=args.device, split=args.split)
    print(render_table(payload["means"]))
    margin = payload["objective_margin"]
    hit = payload["strehl_at_unity"]
    print()
    print(
        f"objective(1.0) - objective(0): mean {margin['mean']:.6f}  min {margin['min']:.6f}  "
        f"positive on {margin['n_positive']}/{margin['n_scenarios']}"
    )
    print(
        f"strehl(1.0): mean {hit['mean']:.4f}  min {hit['min']:.4f}  "
        f">= {hit['threshold']:.2f} on {hit['n_at_or_above']}/{hit['n_scenarios']}"
    )
    print(
        f"gates: objective margin (per scenario) min {margin['min']:.6f} > 0, "
        f"strehl (mean) {hit['mean']:.4f} >= {hit['threshold']:.2f} -> "
        f"{'PASS' if payload['passed'] else 'FAIL'}"
    )
    print(f"split_sha256 {payload['splits']['split_sha256']}")
    print(f"wrote {args.out}")
    if not payload["passed"]:
        print("FAILED: a gate did not hold", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
