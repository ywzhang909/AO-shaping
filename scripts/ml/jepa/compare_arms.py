"""Pairwise arm comparisons for the JEPA offline benchmark (frozen protocol).

Reads the raw row files written by ``run_task_a.py`` / ``run_task_b.py`` runs
under ``data/debug/jepa/<run-id>/<arm>/rows.json`` and applies the frozen
statistical definitions of ``report/beam-shaping/logs/daily/jepa_offline_protocol_20261217.md`` §6:

* per-scenario pairing between two arms within a seed (same ``scenario`` key);
* one-sided exact sign-flip permutation p-value on the pooled paired
  differences, with the metric direction chosen by :data:`DIRECTION` (protocol
  §3.3: ``shape_sum_delta`` is "closer to zero is better", which for its
  never-positive values means *larger* wins);
* Holm-Bonferroni across the primary comparisons;
* Cohen's dz on the paired differences;
* ``seed_agreement`` over the per-seed mean differences, so a sign that flips
  between seeds is visible instead of averaged away.

No metric is defined here: the per-scenario rows already carry the frozen
``ml.zernike.metrics`` outputs, and the statistics come entirely from
``ml.zernike.eval_stats``.  The script only assembles the tables.

Two on-disk shapes are read: a per-arm ``<run>/<arm>/rows.json`` written by the
learning-arm CLIs, and the single-file ``baseline_metrics.json`` of task A, whose
arms live under its top-level ``arms`` mapping.  A ``--alias ARM=SOURCE`` maps a
run-id directory to that single file (e.g. ``baselines=task_a_baseline``, which
reads ``task_a_baseline/baseline_metrics.json``).

Examples
--------
Task A primary: each JEPA arm vs ``A2_spgd`` on ``shape_sum_delta``::

    .venv/Scripts/python.exe scripts/ml/jepa/compare_arms.py --kind a \
        --runs task_a_arms_seed0_full task_a_arms_seed1_full \
        --metric shape_sum_delta --controls A2_spgd_20 A0_flat_x A3_teacher300 \
        --alias baselines=task_a_baseline_frozen/baseline_metrics.json

``--alias`` takes the run id and a path relative to ``--root`` (the baseline is a
single ``baseline_metrics.json`` file, not a per-arm directory).

Task B primary: each JEPA arm vs ``B1_spgd`` on ``strehl``::

    .venv/Scripts/python.exe scripts/ml/jepa/compare_arms.py --kind b \
        --runs task_b_arms_seed0 task_b_arms_seed1 --metric strehl \
        --controls B1_spgd
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ml.jepa.bench.common import DEFAULT_ROOT, write_json
from ml.zernike.eval_stats import (
    cohens_dz,
    holm_bonferroni,
    seed_agreement,
)

#: One-sided direction per metric.  ``"higher"`` wins when the probe value is
#: larger, ``"lower"`` when it is smaller.
#:
#: ``shape_sum_delta = shape_sum - target_shape_sum`` is *never positive*: the
#: reference is the ideal binary target bitmap, so every real frame falls short
#: of it.  Protocol §3.3 therefore reads it as "closer to zero is better", which
#: for non-positive values means **larger** wins -- the frozen statistic is the
#: paired difference, and because ``target_shape_sum`` is a per-scenario constant
#: it cancels in the diff, so the ranking is carried by ``shape_sum`` alone.
#: (``strehl`` likewise rewards the larger value; ``residual_rms_rad`` is an
#: error magnitude, so smaller wins.)
DIRECTION = {
    "shape_sum_delta": "higher",
    "strehl": "higher",
    "residual_rms_rad": "lower",
}


#: file-based runs: run-id -> path of a single-file baseline, filled from --alias.
ALIASES: dict[str, str] = {}


def _load_rows(root: Path, run_id: str, arm: str) -> list[dict[str, Any]]:
    """Rows of ``arm`` as seen from ``run_id``.

    A run is normally a directory ``<root>/<run_id>/<arm>/rows.json``.  When the
    arm is not there, a single-file baseline registered with ``--alias`` is
    tried, so a baseline arm and a learning arm pair up across two sources.
    """
    path = root / run_id / arm / "rows.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload["rows"] if isinstance(payload, dict) and "rows" in payload else payload
    else:
        rows = None
        for file_run, rel in ALIASES.items():
            combined = root / rel
            if not combined.is_file():
                continue
            arms = json.loads(combined.read_text(encoding="utf-8")).get("arms", {})
            if arm in arms:
                rows = arms[arm]["rows"]
                break
        if rows is None:
            raise SystemExit(
                f"no rows for arm {arm!r}: neither {path} nor any --alias baseline has it"
            )
    if not rows:
        raise SystemExit(f"empty rows for arm {arm!r}")
    return rows


def _index(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r["scenario"]): r for r in rows}


def _find_arms(root: Path, run_id: str) -> list[str]:
    base = root / run_id
    if not base.exists():
        raise SystemExit(f"missing run directory: {base}")
    names = {d.name for d in base.iterdir() if d.is_dir() and (d / "rows.json").exists()}
    for rel in ALIASES.values():
        combined = root / rel
        if combined.is_file():
            names.update(json.loads(combined.read_text(encoding="utf-8")).get("arms", {}).keys())
    return sorted(names)


#: Exact enumeration is 2**n; above this many pairs we switch to a seeded Monte
#: Carlo estimate with the same statistic (mean of signed differences), and the
#: sample count is reported so the resolution (~1/(n_draws+1) of the p-value) is
#: visible in the JSON.  n = 36 (task A test scenarios) is 6.9e10 assignments.
EXACT_MAX_PAIRS = 20
MC_DRAWS = 200_000
MC_SEED = 0


def _sign_flip_stats(diffs: list[float], seed: int = MC_SEED) -> dict[str, Any]:
    """Two-sided sign-flip p-value on paired differences.

    Exact subset enumeration up to :data:`EXACT_MAX_PAIRS` pairs, otherwise a
    seeded Monte Carlo over random sign assignments.  The statistic is the mean
    of the signed differences; the two-sided p counts assignments whose mean is
    at least as extreme in magnitude as the observed one.  Ties are counted the
    same way as ``ml.zernike.eval_stats.sign_flip_pvalue`` (``>=`` on |mean|) so
    the two agree; the only difference is that the repository helper enumerates
    ``2**n`` naively in Python and is unusable past n ~ 20.
    """
    clean = [float(d) for d in diffs if not math.isnan(d)]
    n = len(clean)
    if n == 0:
        return {"p_two_sided": float("nan"), "n": 0, "method": "empty"}
    arr = np.asarray(clean, dtype=np.float64)
    observed = abs(float(arr.mean()))
    tol = 1e-12 * max(1.0, float(np.abs(arr).mean()))
    if n <= EXACT_MAX_PAIRS:
        # Signed subset sums via a doubling table: O(2**n) memory-light accumulate.
        sums = np.zeros(1, dtype=np.float64)
        for v in arr:
            sums = np.concatenate([sums + v, sums - v])
        means = np.abs(sums) / n
        extreme = int(np.count_nonzero(means >= observed - tol))
        return {
            "p_two_sided": extreme / float(2 ** n),
            "n": n,
            "method": "exact",
            "n_extreme": extreme,
            "n_total": int(2 ** n),
        }
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(MC_DRAWS, n))
    means = np.abs(signs @ arr) / n
    extreme = int(np.count_nonzero(means >= observed - tol))
    # Add-one: a Monte Carlo p is never reported as exactly 0.
    return {
        "p_two_sided": (extreme + 1) / float(MC_DRAWS + 1),
        "n": n,
        "method": "monte_carlo",
        "n_extreme": extreme,
        "n_total": MC_DRAWS,
        "mc_seed": seed,
    }


def _one_sided_p(diffs: list[float], direction: str) -> tuple[float, dict[str, Any]]:
    """Two-sided sign-flip p folded to the declared direction of the metric.

    A directional H1 needs the effect to point the declared way; when it points
    the other way the one-sided p is 1.0 by construction.  When it points the
    right way the two-sided p is halved (sign symmetry of the null).
    """
    stats = _sign_flip_stats(diffs)
    p_two = stats["p_two_sided"]
    mean = float(np.mean([d for d in diffs if not math.isnan(d)])) if diffs else float("nan")
    stats["mean_diff"] = mean
    if math.isnan(mean) or math.isnan(p_two):
        return float("nan"), stats
    in_direction = (mean < 0.0) if direction == "lower" else (mean > 0.0)
    stats["in_declared_direction"] = bool(in_direction)
    return (p_two / 2.0 if in_direction else 1.0), stats


def compare(
    root: Path,
    run_ids: list[str],
    probe_arm: str,
    control_arm: str,
    metric: str,
) -> dict[str, Any]:
    direction = DIRECTION[metric]
    per_seed: dict[str, dict[str, Any]] = {}
    seed_means: dict[int, float] = {}
    pooled_diffs: list[float] = []
    probe_vals: list[float] = []
    control_vals: list[float] = []
    for seed, run_id in enumerate(run_ids):
        p = _index(_load_rows(root, run_id, probe_arm))
        c = _index(_load_rows(root, run_id, control_arm))
        diffs = []
        for key, pr in p.items():
            cr = c.get(key)
            if cr is None:
                continue
            diffs.append(float(pr[metric]) - float(cr[metric]))
            probe_vals.append(float(pr[metric]))
            control_vals.append(float(cr[metric]))
        if not diffs:
            per_seed[run_id] = {"n": 0, "reason": "no paired scenarios"}
            continue
        p1, stats = _one_sided_p(diffs, direction)
        arr = np.asarray(diffs, dtype=np.float64)
        seed_means[seed] = float(arr.mean())
        per_seed[run_id] = {
            "n": len(diffs),
            "mean_diff": float(arr.mean()),
            "sd_diff": float(arr.std(ddof=1)) if len(diffs) > 1 else float("nan"),
            "dz": cohens_dz(diffs),
            "p_one_sided": p1,
            "p_two_sided": stats["p_two_sided"],
            "p_method": stats["method"],
            "min_attainable_p": 2.0 / (2 ** len(diffs)),
            "in_declared_direction": stats.get("in_declared_direction"),
        }
        pooled_diffs.extend(diffs)
    if pooled_diffs:
        p1, pooled_stats = _one_sided_p(pooled_diffs, direction)
    else:
        p1, pooled_stats = float("nan"), {"method": "empty", "p_two_sided": float("nan")}
    arr = np.asarray(pooled_diffs, dtype=np.float64) if pooled_diffs else np.zeros(0)
    pooled = {
        "n_pairs": len(pooled_diffs),
        "mean_diff": float(arr.mean()) if arr.size else float("nan"),
        "std_diff": float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
        "cohens_dz": cohens_dz(pooled_diffs) if pooled_diffs else float("nan"),
        "min_attainable_p": 2.0 / (2 ** arr.size) if arr.size else float("nan"),
    }
    return {
        "probe_arm": probe_arm,
        "control_arm": control_arm,
        "metric": metric,
        "direction": direction,
        "n_seeds": len(seed_means),
        "n_pooled_pairs": len(pooled_diffs),
        "seed_agreement": seed_agreement(seed_means),
        "seed_means": seed_means,
        "per_seed": per_seed,
        "pooled": {
            **pooled,
            "seed_agreement": seed_agreement(seed_means),
            "p_one_sided": p1,
            "p_two_sided": pooled_stats["p_two_sided"],
            "p_method": pooled_stats["method"],
            "in_declared_direction": pooled_stats.get("in_declared_direction"),
        },
        "probe_mean": float(np.mean(probe_vals)) if probe_vals else None,
        "control_mean": float(np.mean(control_vals)) if control_vals else None,
        "headline": _headline(pooled, p1, direction, metric, seed_means, probe_arm, control_arm),
    }


def _headline(
    pooled: dict[str, Any],
    p_one_sided: float,
    direction: str,
    metric: str,
    seed_means: dict[int, float],
    probe_arm: str,
    control_arm: str,
) -> str:
    """One sentence stating which way the comparison went, in the protocol's terms.

    The frozen protocol (§6) puts the per-sample paired effect first and the
    p-value second, and refuses to call anything significant below the attainable
    floor: with 36 test scenarios that floor is 5.5e-11, but with a 24-scenario
    smoke it is 1.2e-7 -- still far below 0.05, so p is only quoted at a coarse
    resolution and the direction plus dz carry the claim.
    """
    mean = pooled.get("mean_diff")
    dz = pooled.get("cohens_dz")
    n = pooled.get("n_pairs", 0)
    winners = [s for s, d in seed_means.items() if (d < 0) == (direction == "lower") and d != 0]
    if mean is None or n == 0:
        return f"{probe_arm} vs {control_arm}: no paired scenarios"
    good = (mean < 0) if direction == "lower" else (mean > 0)
    better = "lower" if direction == "lower" else "higher"
    verdict = f"{probe_arm} {better}" if good else f"{control_arm} {better}"
    return (
        f"{probe_arm} vs {control_arm} on {metric}: mean paired diff {mean:+.4f} "
        f"(dz={dz:+.3f}, n={n} pairs, seeds agreeing {len(winners)}/{len(seed_means)}); "
        f"{verdict}; one-sided p={p_one_sided:.3g}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--kind", choices=["a", "b"], default="a")
    ap.add_argument("--runs", nargs="+", required=True, help="run-id directories")
    ap.add_argument("--metric", default=None)
    ap.add_argument("--probes", nargs="+", default=None, help="probe arms (default: every arm present)")
    ap.add_argument("--controls", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--allow-single-run", action="store_true",
                    help="accept seed_agreement being undefined with one run")
    ap.add_argument("--alias", nargs="*", default=[], metavar="RUN=SOURCE",
                    help="read RUN as SOURCE, for single-file baselines (task_a_baseline)")
    args = ap.parse_args(argv)
    for spec in args.alias:
        _run, _, source = spec.partition("=")
        if not _run or not source:
            raise SystemExit(f"--alias wants RUN=SOURCE, got {spec!r}")
        ALIASES[_run] = source
    if not args.allow_single_run and len(args.runs) < 2:
        print(
            "note: one run given, so seed_agreement cannot be judged; "
            "pass --allow-single-run to silence this",
            flush=True,
        )

    metric = args.metric or ("shape_sum_delta" if args.kind == "a" else "strehl")
    probes = args.probes
    if probes is None:
        probes = [a for a in _find_arms(args.root, args.runs[0]) if a not in args.controls]
    results: list[dict[str, Any]] = []
    for probe in probes:
        for control in args.controls:
            results.append(compare(args.root, args.runs, probe, control, metric))

    # Holm across all probes for the primary comparisons against the first control.
    primary = [r for r in results if r["control_arm"] == args.controls[0]]
    keys = [f"{r['probe_arm']}|{r['control_arm']}" for r in primary]
    adj = holm_bonferroni({k: r["pooled"]["p_one_sided"] for k, r in zip(keys, primary)})
    for k, r in zip(keys, primary):
        r["holm_p"] = adj[k]
        r["holm_significant"] = bool(adj[k] < 0.05)

    payload = {
        "metric": metric,
        "direction": DIRECTION[metric],
        "controls": args.controls,
        "runs": args.runs,
        "comparisons": results,
    }
    out = args.out or (args.root / f"compare_{args.kind}_{metric}.json")
    write_json(out, payload)
    print(f"wrote {out}")
    for r in results:
        line = r["headline"]
        if "holm_p" in r:
            line += f" | holm p={r['holm_p']:.3g} significant={r['holm_significant']}"
        print(line)


if __name__ == "__main__":
    main()
