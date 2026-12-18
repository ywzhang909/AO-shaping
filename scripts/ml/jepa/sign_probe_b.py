"""Direction probe for task B: which sign of the truth projection raises Strehl.

Run this before anyone reads an arm result on the frozen task-B split: it
answers, for a couple of scenarios, whether ``dm = +truth`` (the ``total = dm -
truth`` convention's correction) or ``dm = -truth`` (the overshoot direction the
oracle's ``+k`` sweep actually covered) raises the truth Strehl, and at which
strength.  It is the arithmetic the oracle sweep and every arm share.

Uses the environment's own evaluation path only: ``reset`` / ``set_volts`` /
``score``.  No arm, no paid call, no device.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np


def build_env(table, *, device="cpu"):
    from ml.jepa.bench.task_b import TaskBConfig, TaskBEnv

    known = {f.name for f in fields(TaskBConfig)}
    raw = {k: v for k, v in table.get("config", {}).items() if k in known}
    for name in ("families", "tiers"):
        if name in raw:
            raw[name] = tuple(raw[name])
    return TaskBEnv(TaskBConfig(**raw), device=device, splits=table)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/debug/jepa/task_b_data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args(argv)

    table = json.loads(io.open(Path(args.data_dir) / "splits.json", encoding="utf-8").read())
    env = build_env(table, device="cpu")
    scenarios = env.select(args.split)[: args.limit]
    strengths = (0.0, 0.5, 1.0, 2.0)

    for sc in scenarios:
        env.reset(sc)
        truth = np.asarray(env.truth(), dtype=np.float64)[env.support]
        truth = truth - truth.mean()
        infl = env._influence()
        coef, *_ = np.linalg.lstsq(infl, truth, rcond=None)
        n_act = env.n_actuators
        header = f"{sc.key} (truth_rms={np.sqrt(np.mean(truth**2)):.3f} rad)"
        print(header)
        print("   sign / s      " + "  ".join(f"s={s:<4}" for s in strengths))
        for label, cmd in (("+coef (dm=+truth)", coef), ("-coef (dm=-truth)", -coef)):
            cells = []
            for s in strengths:
                v = np.clip(s * cmd, env.cfg.dm_volts_min, env.cfg.dm_volts_max)
                env.set_volts(v)
                cells.append(env.score()["strehl"])
            print(f"   {label:<22}" + "  ".join(f"{c:.4f}" for c in cells))
        env.set_volts(np.zeros(n_act))
        print(f"   flat = {env.score()['strehl']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
