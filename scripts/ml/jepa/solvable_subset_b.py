"""How many frozen task-B scenarios a *legal* DM command can actually improve.

Task B's reward is peak concentration, and the oracle sweep showed that its
``+k * truth`` command (which is the *overshoot* direction -- ``total = dm -
truth``, so the exact correction is ``k = -1``) lowers Strehl on every
scenario.  Before any arm result is read, the question the protocol needs
answered is the environment's own: **does a command from the mirror's voltage
box exist that raises Strehl above the flat (0 V) start, on this frozen
split?**

This script answers it by search, not by assumption:

* the signal subspace is the mirror's own influence span, computed from
  :meth:`ml.jepa.bench.task_b.TaskBEnv._influence` (no truth used);
* each scenario's residual is taken at flat volts on the scenario's own frozen
  screen realization (the same ``reset`` discipline the runner scores with);
* a least-squares fit is then clipped to the voltage box, re-fitted on the
  survivors, and a bounded trust-region search (strength sweep + coordinate
  coordinate descent) refines the best feasible command;
* the command is scored through the environment's own evaluation path
  (``set_volts`` + ``score()``), i.e. the same Strehl the oracle reports.

Everything is noiseless and evaluation-only: nothing pays a call, no arm runs,
no device is touched.  Writes ``<data-dir>/solvable_subset.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

SPLITS_NAME = "splits.json"
OUT_NAME = "solvable_subset.json"

#: Command strengths tried when refining the least-squares direction.
STRENGTHS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.6, 3.5, 5.0)

#: Coordinate-descent passes over the actuator box at the best strength.
CD_PASSES = 3

#: A scenario counts as solvable when the best legal command lifts Strehl above
#: the flat start by at least this much (noise floor of the noiseless metric).
SOLVABLE_MARGIN = 1e-3


def build_env(table: dict[str, Any], *, device: str = "cpu") -> Any:
    from ml.jepa.bench.task_b import TaskBConfig, TaskBEnv

    known = {f.name for f in fields(TaskBConfig)}
    raw = {k: v for k, v in table.get("config", {}).items() if k in known}
    for name in ("families", "tiers"):
        if name in raw:
            raw[name] = tuple(raw[name])
    return TaskBEnv(TaskBConfig(**raw), device=device, splits=table)


def _score_cmd(env: Any, volts: np.ndarray) -> dict[str, float]:
    env.set_volts(np.asarray(volts, dtype=np.float64))
    return env.score()


def _refine(env: Any, base_volts: np.ndarray, vmin: float, vmax: float) -> tuple[np.ndarray, float]:
    """Best feasible command along ``base_volts`` plus a box coordinate descent."""
    best = np.zeros_like(base_volts)
    best_strehl = _score_cmd(env, best)["strehl"]
    for s in STRENGTHS:
        cand = np.clip(s * base_volts, vmin, vmax)
        try:
            st = _score_cmd(env, cand)["strehl"]
        except Exception:  # noqa: BLE001 - an infeasible command is just skipped
            continue
        if st > best_strehl:
            best, best_strehl = cand, st
    step = max(1.0, 0.25 * float(np.abs(base_volts).max(initial=1.0)))
    for _ in range(CD_PASSES):
        improved = False
        for i in range(best.shape[0]):
            for delta in (+step, -step):
                cand = best.copy()
                cand[i] = float(np.clip(cand[i] + delta, vmin, vmax))
                if cand[i] == best[i]:
                    continue
                try:
                    st = _score_cmd(env, cand)["strehl"]
                except Exception:  # noqa: BLE001
                    continue
                if st > best_strehl + 1e-6:
                    best, best_strehl = cand, st
                    improved = True
        if not improved:
            step *= 0.5
    return best, best_strehl


def solve_scenario(env: Any, scenario: Any) -> dict[str, Any]:
    """Flat / LSQ / refined Strehl and the mirror's coverage of this residual."""
    vmin, vmax = float(env.cfg.dm_volts_min), float(env.cfg.dm_volts_max)
    env.reset(scenario)
    flat = _score_cmd(env, np.zeros(env.n_actuators))
    truth = np.asarray(env.truth(), dtype=np.float64)[env.support]
    truth = truth - truth.mean()
    infl = env._influence()  # (n_pix, n_act); evaluation-neutral read of the mirror
    # Coverage: share of the residual's energy the influence span can express.
    coef, *_ = np.linalg.lstsq(infl, truth, rcond=None)
    proj = infl @ coef
    cov_energy = float(np.dot(proj, proj) / max(np.dot(truth, truth), 1e-30))
    cov_rms = float(np.linalg.norm(proj) / max(np.linalg.norm(truth), 1e-30))
    # Least-squares command for total = dm - truth = 0  ->  dm = +truth.
    lsq = -coef
    lsq_clipped = np.clip(lsq, vmin, vmax)
    st_lsq = _score_cmd(env, lsq_clipped)["strehl"]
    best, st_best = _refine(env, lsq_clipped, vmin, vmax)
    env.set_volts(np.zeros(env.n_actuators))
    return {
        "key": scenario.key,
        "index": int(scenario.index),
        "family": scenario.family,
        "tier": scenario.tier,
        "split": scenario.split,
        "truth_rms_rad": float(np.sqrt(np.mean(truth**2))),
        "coverage_energy": cov_energy,
        "coverage_rms": cov_rms,
        "strehl_flat": float(flat["strehl"]),
        "strehl_lsq_clipped": float(st_lsq),
        "strehl_best": float(st_best),
        "gain_best": float(st_best - flat["strehl"]),
        "solvable": bool(st_best - flat["strehl"] >= SOLVABLE_MARGIN),
        "lsq_clipped_fraction": float(np.mean(np.abs(lsq) > vmax) if vmax > 0 else 0.0),
        "best_volts_absmax": float(np.abs(best).max(initial=0.0)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/debug/jepa/task_b_data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    table = json.loads(io.open(data_dir / SPLITS_NAME, encoding="utf-8").read())
    env = build_env(table, device=args.device)
    scenarios = env.select(args.split)
    if args.limit:
        scenarios = scenarios[: args.limit]

    rows = [solve_scenario(env, s) for s in scenarios]
    solvable = [r for r in rows if r["solvable"]]
    gains = np.array([r["gain_best"] for r in rows], dtype=np.float64)
    covs = np.array([r["coverage_energy"] for r in rows], dtype=np.float64)
    out = {
        "split": args.split,
        "split_sha256": table.get("split_sha256"),
        "n_scenarios": len(rows),
        "n_solvable": len(solvable),
        "solvable_keys": [r["key"] for r in solvable],
        "solvable_margin": SOLVABLE_MARGIN,
        "coverage_energy_median": float(np.median(covs)) if covs.size else None,
        "gain_best_median": float(np.median(gains)) if gains.size else None,
        "gain_best_max": float(gains.max()) if gains.size else None,
        "volts_box": [float(env.cfg.dm_volts_min), float(env.cfg.dm_volts_max)],
        "rows": rows,
    }
    (data_dir / OUT_NAME).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"split={args.split} n={len(rows)} solvable={len(solvable)} "
        f"coverage_median={out['coverage_energy_median']:.3f} "
        f"gain_median={out['gain_best_median']:+.4f} gain_max={out['gain_best_max']:+.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
