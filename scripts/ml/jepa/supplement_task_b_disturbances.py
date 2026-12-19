"""Supplement Task B (DM blind-wavefront correction) with disturbance conditions.

Offline-only experiment: runs the frozen blind arms B1 (SPGD) and B3
(AC-JEPA) plus the frozen diagnostic controls B0 (flat), B2 (random search)
and B4 (no-action ablation) across deterministic disturbance / detector
variants on the frozen 20-scenario test split.  All five arms are run in the
frozen runner's canonical order so the ``clean`` condition reproduces the
frozen ``task_b_seed0_rerun`` rows exactly.  Nothing in
``ml.jepa.bench.task_b`` (or any other frozen module) is modified; all
variants are config overrides or a subclass of ``TaskBEnv``.

Conditions
----------
``clean``                  frozen env config (noise=True, exposure 0.2 ms,
                           cn2_static=cn2_dynamic=1e-12), frozen screen per
                           episode.
``noise_exposure_0p05``    exposure_ms=0.05, noise=True.
``noise_exposure_1p0``     exposure_ms=1.0, noise=True.
``noise_off``              noise=False (noise-free diagnostic).
``strong_static_1e-10``    cn2_static=1e-10 (cn2_dynamic stays 1e-12).
``dynamic_screen``         screen evolves one precomputed deterministic frame
                           per paid closed-loop step (see ``DynamicScreenEnv``).

Truth-alignment note (why a custom loop is used for scoring)
------------------------------------------------------------
The frozen ``ArmRunner.run`` assumes one screen per episode and replays a
scenario's recorded commands through ``env.strehl_for`` without a per-step
screen index.  Under ``dynamic_screen`` that would score every history step on
whichever screen the env happens to be standing on.  This script therefore uses
its own scenario loop (still calling the frozen ``row_from_result`` for the row
layout and ``iters_to_strehl_*`` scoring): for every history observation it
selects that observation's own screen (``step`` cursor), applies the recorded
command, and reads the truth score; start and end are scored on screen 0 and
the last paid step's screen respectively.  For the static-screen conditions
this is numerically identical to ``ArmRunner.run`` (checked against the frozen
``task_b_seed0_rerun`` rows).

Each scenario row carries its closed-loop convergence trace (truth Strehl,
residual RMS, and the online ``objective``/``bucket`` per step) in the ``trace``
field of ``rows.json`` and in ``traces.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
HERE = Path(__file__).resolve().parent
for _p in (str(SRC), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from loguru import logger

from ml.jepa.bench.arms_b import ArmsBConfig
from ml.jepa.bench.baselines_b import BaselinesBConfig, FlatArm, RandomSearchArm, SpgdArm
from ml.jepa.bench.runner_b import (
    OBJECTIVE_THRESHOLDS,
    THRESHOLDS,
    by_group,
    row_from_result,
    summarise,
)
from ml.jepa.bench.task_b import Observation, TaskBConfig, TaskBEnv

EXPECTED_SPLIT_SHA = "4d50b9253cc6192b9f849b4c9f5d9a0fb9b5cb344c5d70cc08e6c004ecc50022"
BENCH_DIR = ROOT / "src" / "ml" / "jepa" / "bench"
FROZEN_CONFIG = ROOT / "data" / "debug" / "jepa" / "task_b_seed0_rerun" / "config.json"
SPLITS_PATH = ROOT / "data" / "debug" / "jepa" / "task_b_data" / "splits.json"
WEIGHTS_DIR = ROOT / "report" / "shape_trials" / "jepa_offline_supplement_20261219" / "weights"
MANIFEST_PATH = WEIGHTS_DIR / "manifest_seed0.json"
DEFAULT_OUT = ROOT / "data" / "debug" / "jepa" / "supplement_task_b_disturbances"

ARM_ORDER = (
    "B0_flat",
    "B1_spgd",
    "B2_random_search",
    "B3_acjepa",
    "B4_ablation_no_action",
)
DEFAULT_ARMS = ARM_ORDER

CONDITIONS: dict[str, dict[str, Any]] = {
    "clean": {
        "kind": "frozen_env",
        "env_overrides": {},
        "description": "frozen env config (noise=True, exposure_ms=0.2, cn2=1e-12/1e-12); screen frozen per episode",
    },
    "noise_exposure_0p05": {
        "kind": "frozen_env",
        "env_overrides": {"exposure_ms": 0.05},
        "description": "low exposure: exposure_ms=0.05, noise=True, other env values frozen",
    },
    "noise_exposure_1p0": {
        "kind": "frozen_env",
        "env_overrides": {"exposure_ms": 1.0},
        "description": "high exposure: exposure_ms=1.0, noise=True, other env values frozen",
    },
    "noise_off": {
        "kind": "frozen_env",
        "env_overrides": {"noise": False},
        "description": "noise-free diagnostic: noise=False, exposure_ms=0.2, other env values frozen",
    },
    "strong_static_1e-10": {
        "kind": "frozen_env",
        "env_overrides": {"cn2_static": 1e-10},
        "description": "stronger static turbulence: cn2_static=1e-10 (cn2_dynamic stays 1e-12), noise=True, exposure_ms=0.2; screen frozen per episode",
    },
    "dynamic_screen": {
        "kind": "dynamic_screen",
        "env_overrides": {},
        "description": (
            "screen evolves one precomputed deterministic frame per paid step "
            "(cursor reset to 0 on reset, incremented before each paid step_apply); "
            "cn2_static=cn2_dynamic=1e-12, noise=True, exposure_ms=0.2"
        ),
        "sequence": (
            "per (scenario, episode) one SimDisturbance(mode='dynamic', cn2=tier cn2, "
            "seed=frozen episode seed + condition_seed*1000000007) draws screens sequentially; "
            "screen 0 equals the frozen clean screen for the same scenario/episode"
        ),
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _filter_dataclass_fields(cls: Any, values: dict[str, Any]) -> dict[str, Any]:
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in values.items() if k in names}


# ------------------------------------------------------------------ conditions
class _ScreenSequence:
    """Lazily generated deterministic screen sequence for one episode."""

    def __init__(self, base_cfg: Any, disturbance_cls: Any, cn2: float, seed: int,
                 grid: int, beam_w0: float) -> None:
        cfg_type = type(base_cfg)
        dcfg = cfg_type(
            **{
                **base_cfg.__dict__,
                "mode": "dynamic",
                "cn2": float(cn2),
                "seed": int(seed),
            }
        )
        self.cn2 = float(cn2)
        self.seed = int(seed)
        self._d = disturbance_cls(dcfg, (int(grid), int(grid)), beam_w0=float(beam_w0))
        self._screens: list[np.ndarray] = []

    def at(self, index: int) -> np.ndarray:
        k = int(index)
        if k < 0:
            raise ValueError(f"screen index must be >= 0, got {k}")
        while len(self._screens) <= k:
            self._screens.append(np.asarray(self._d.phase(), dtype=np.float64).copy())
        return self._screens[k]


class _CursorScreen:
    """Disturbance view pinned to one evaluated screen (same object per step)."""

    def __init__(self, sequence: _ScreenSequence, cursor: int) -> None:
        self._sequence = sequence
        self._cursor = int(cursor)

    def phase(self) -> np.ndarray:
        return self._sequence.at(self._cursor)


class DynamicScreenEnv(TaskBEnv):
    """Frozen TaskBEnv with a deterministic per-paid-step evolving screen.

    * ``reset`` (fresh or re-bind) sets the cursor to 0.
    * every paid ``step_apply`` advances the cursor by one *before* the action
      is applied, so step ``k``'s observation, its truth score and the final
      end-of-episode truth (at the last step's cursor) all read the same screen.
    * ``set_screen_cursor`` lets the scoring pass line up each recorded history
      observation with its own screen.
    """

    def __init__(self, cfg: TaskBConfig | None = None, *, device: str = "cpu",
                 splits: dict[str, Any] | None = None, condition_seed: int = 0) -> None:
        self._cursor = 0
        self._condition_seed = int(condition_seed)
        self._seqs: dict[str, _ScreenSequence] = {}
        self._seq_key: str | None = None
        super().__init__(cfg, device=device, splits=splits)

    def _disturbance_real(self, scenario: Any) -> Any:
        key = (
            f"{scenario.key}|{scenario.tier}|{int(scenario.phase_seed)}"
            f"|{int(self._resets)}|{self._condition_seed}"
        )
        seq = self._seqs.get(key)
        if seq is None:
            if self._seq_key is not None and self._seq_key != key:
                # Only the current episode's sequence is needed across a
                # solve + scoring re-bind; drop older episodes to bound memory.
                self._seqs.clear()
            self._seq_key = key
            cn2 = self.cfg.cn2_static if scenario.tier == "static" else self.cfg.cn2_dynamic
            seed = (
                int(scenario.phase_seed) * 1000003
                + int(scenario.index) * 10007
                + int(self._resets)
                + int(self._condition_seed) * 1000000007
            )
            seq = _ScreenSequence(
                self._disturbance_cfg,
                self._disturbance_cls,
                cn2=cn2,
                seed=seed,
                grid=self.grid,
                beam_w0=self.cfg.beam_w0_px,
            )
            self._seqs[key] = seq
        return _CursorScreen(seq, self._cursor)

    # The frozen class binds ``_disturbance_for = _disturbance_real`` at class
    # definition time, so overriding ``_disturbance_real`` alone is not reached
    # through ``_disturbance_for``; re-bind the alias here.
    _disturbance_for = _disturbance_real

    def reset(self, scenario: Any = None, *, episode: int | None = None) -> Observation:
        self._cursor = 0
        return super().reset(scenario, episode=episode)

    def step_apply(self, action: Any, info: Any, *, noise: bool | None = None,
                   preview: bool = False) -> Any:
        if not preview:
            self._cursor += 1
        return super().step_apply(action, info, noise=noise, preview=preview)

    def set_screen_cursor(self, index: int) -> None:
        k = int(index)
        if k < 0:
            raise ValueError(f"screen cursor must be >= 0, got {k}")
        self._cursor = k

    @property
    def screen_cursor(self) -> int:
        return int(self._cursor)


def build_env(condition: str, base_env_values: dict[str, Any], *,
              device: str, splits: dict[str, Any], seed: int) -> TaskBEnv:
    spec = CONDITIONS[condition]
    if spec["kind"] not in ("frozen_env", "dynamic_screen"):
        raise ValueError(f"unknown condition kind: {spec['kind']}")
    values = {**base_env_values, **spec["env_overrides"]}
    cfg_values = _filter_dataclass_fields(TaskBConfig, values)
    if cfg_values.get("seed") is not None:
        cfg_values["seed"] = int(base_env_values["seed"])
    cfg = TaskBConfig(**cfg_values)
    if spec["kind"] == "dynamic_screen":
        return DynamicScreenEnv(cfg, device=device, splits=splits, condition_seed=seed)
    return TaskBEnv(cfg, device=device, splits=splits)


# ------------------------------------------------------------------ arms
def build_arm(name: str, *, baseline_cfg: BaselinesBConfig, arms_cfg: Any,
              weight_arms: dict[str, dict[str, Any]], env: TaskBEnv) -> Any:
    if name == "B0_flat":
        return FlatArm(baseline_cfg)
    if name == "B1_spgd":
        return SpgdArm(baseline_cfg)
    if name == "B2_random_search":
        return RandomSearchArm(baseline_cfg)
    if name in ("B3_acjepa", "B4_ablation_no_action"):
        from jepa_weight_store import load_arm

        info = weight_arms[name]
        return load_arm(Path(info["abs_path"]), arms_cfg, env)
    raise ValueError(f"unknown arm: {name}")


# ------------------------------------------------------------------ scoring
def _trace_metrics(trace: list[dict[str, Any]]) -> dict[str, Any]:
    strehls = [float(t["strehl"]) for t in trace if t.get("strehl") is not None]
    finite_s = [v for v in strehls if math.isfinite(v)]
    resids = [
        float(t["residual_rms_rad"])
        for t in trace
        if t.get("residual_rms_rad") is not None and math.isfinite(float(t["residual_rms_rad"]))
    ]
    out: dict[str, Any] = {
        "trace_steps": len(trace),
        "trace_n_finite_strehl": len(finite_s),
        "trace_n_nan_strehl": len(strehls) - len(finite_s),
        "strehl_trace_start": finite_s[0] if finite_s else None,
        "strehl_trace_final": finite_s[-1] if finite_s else None,
        "strehl_trace_std": float(np.std(finite_s)) if finite_s else None,
        "residual_rms_trace_mean": float(np.mean(resids)) if resids else None,
        "residual_rms_trace_std": float(np.std(resids)) if resids else None,
        "residual_rms_trace_var": float(np.var(resids)) if resids else None,
        "residual_rms_trace_final": resids[-1] if resids else None,
        "tracking_error_mean_rad": float(np.mean(resids)) if resids else None,
        "tracking_error_final_rad": resids[-1] if resids else None,
    }
    if len(finite_s) >= 2:
        diffs = np.abs(np.diff(np.asarray(finite_s, dtype=np.float64)))
        out["strehl_step_absdiff_mean"] = float(diffs.mean())
        out["strehl_step_absdiff_max"] = float(diffs.max())
    else:
        out["strehl_step_absdiff_mean"] = 0.0 if finite_s else None
        out["strehl_step_absdiff_max"] = 0.0 if finite_s else None
    return out


def _run_arm_on_scenarios(
    arm: Any,
    env: TaskBEnv,
    *,
    condition: str,
    scenarios: list[Any],
    seed: int,
    split_sha256: str,
) -> dict[str, Any]:
    arm.prepare(env, seed=seed)
    is_dynamic = hasattr(env, "set_screen_cursor")
    rows: list[dict[str, Any]] = []
    traces: dict[str, list[dict[str, Any]]] = {}
    started_all = time.perf_counter()
    for scenario in scenarios:
        arm_seed = int(seed) * 100003 + int(scenario.index)
        t0 = time.perf_counter()
        result = arm.solve(scenario, env, seed=arm_seed)
        solve_wall_s = float(time.perf_counter() - t0)
        episode = int(env.episode)
        env_calls_after_solve = int(env.episode_calls)
        steps_after_solve = int(env.step_index)
        start_obs = result.history[0]
        start_objective = float(start_obs.objective)

        # Re-bind the arm's own episode at flat volts (frozen ArmRunner logic).
        env.reset(scenario, episode=episode)
        if is_dynamic:
            env.set_screen_cursor(0)
        start_truth = env.score()
        start_strehl = float(start_truth["strehl"])

        stamped: list[Observation] = []
        trace: list[dict[str, Any]] = []
        for obs in result.history:
            step = int(obs.step)
            if is_dynamic:
                env.set_screen_cursor(step)
            env.set_volts(np.asarray(obs.volts, dtype=np.float64))
            applied = np.asarray(env.volts, dtype=np.float64)
            if not np.allclose(applied, np.asarray(obs.volts, dtype=np.float64), atol=1e-6):
                strehl = float("nan")
                residual: float | None = None
            else:
                score_row = env.score()
                strehl = float(score_row["strehl"])
                residual = float(score_row["residual_rms_rad"])
            stamped.append(replace(obs, strehl=strehl))
            trace.append(
                {
                    "step": step,
                    "strehl": strehl,
                    "residual_rms_rad": residual,
                    "objective": float(obs.objective),
                    "bucket": float(obs.bucket),
                    "volts_max_abs": float(np.abs(np.asarray(obs.volts)).max())
                    if obs.volts is not None
                    else 0.0,
                }
            )

        # End-of-episode truth at the arm's final command on the last step's
        # screen (the final command is what the mirror is left holding).
        last_step = int(result.history[-1].step)
        if is_dynamic:
            env.set_screen_cursor(last_step)
        env.set_volts(np.asarray(result.volts, dtype=np.float64))
        t_score = time.perf_counter()
        truth = env.score()
        final_obs = env.observe(env.frames())
        score_wall_s = float(time.perf_counter() - t_score)
        truth["end_objective"] = float(final_obs.objective)
        truth["end_bucket"] = float(final_obs.bucket)
        truth["start_strehl"] = start_strehl
        truth["delta_strehl"] = float(truth["strehl"]) - start_strehl
        truth["start_objective"] = start_objective

        row = row_from_result(
            scenario,
            result,
            truth,
            thresholds=THRESHOLDS,
            objective_thresholds=OBJECTIVE_THRESHOLDS,
            split_sha256=split_sha256,
            history=stamped,
        )
        # The frozen runner's reset() re-bind zeros ``episode_calls`` before
        # score() reads it, so its ``n_episode_calls`` column is always 0; keep
        # that readback for provenance and record the actual solve interaction
        # count under ``n_episode_calls`` / ``env_episode_calls_solve``.
        row["n_episode_calls_frozen_score"] = row.get("n_episode_calls", 0.0)
        row["n_episode_calls"] = float(env_calls_after_solve)
        row["env_episode_calls_solve"] = int(env_calls_after_solve)
        row["steps_after_solve"] = int(steps_after_solve)
        row["solve_wall_s"] = solve_wall_s
        row["score_wall_s"] = score_wall_s
        paid_steps = max(int(env_calls_after_solve), 1)
        row["per_step_latency_ms"] = 1000.0 * solve_wall_s / paid_steps
        row["condition"] = condition
        row["arm"] = arm.name
        row.update(_trace_metrics(trace))
        final_strehl_trace = row.get("strehl_trace_final")
        row["final_vs_last_trace_strehl_diff"] = (
            float(row["strehl"]) - float(final_strehl_trace)
            if final_strehl_trace is not None
            else None
        )
        row["trace"] = trace
        rows.append(row)
        traces[scenario.key] = trace

    elapsed = float(time.perf_counter() - started_all)
    return {"rows": rows, "traces": traces, "seconds": elapsed}


# ------------------------------------------------------------------ summaries
def _stat_block(values: list[float]) -> dict[str, Any]:
    vals = [
        float(v)
        for v in values
        if v is not None and math.isfinite(float(v))
    ]
    if not vals:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "q25": None,
            "q75": None,
        }
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
    }


def _summarise_arm(rows: list[dict[str, Any]], condition: str, arm: str) -> dict[str, Any]:
    deltas = [float(r["delta_strehl"]) for r in rows if r.get("delta_strehl") is not None]
    positive = sum(1 for d in deltas if d > 0.0)
    positive_1e6 = sum(1 for d in deltas if d > 1e-6)
    iters: dict[str, Any] = {}
    for th in THRESHOLDS:
        key = f"iters_to_strehl_{th:.2f}"
        vals = [r[key] for r in rows if r.get(key) is not None]
        block = _stat_block(vals)
        block["n_hit"] = len(vals)
        block["hit_rate"] = float(len(vals) / len(rows)) if rows else None
        iters[f"{th:.2f}"] = block
    stability_cols = (
        "strehl_trace_std",
        "strehl_step_absdiff_mean",
        "strehl_step_absdiff_max",
        "residual_rms_trace_mean",
        "residual_rms_trace_std",
        "residual_rms_trace_var",
        "tracking_error_mean_rad",
        "tracking_error_final_rad",
    )
    summary = {
        "condition": condition,
        "arm": arm,
        "n": len(rows),
        "delta_strehl": {
            **_stat_block(deltas),
            "positive_count": int(positive),
            "positive_fraction": float(positive / len(deltas)) if deltas else None,
            "positive_gt_1e-6_count": int(positive_1e6),
            "positive_gt_1e-6_fraction": float(positive_1e6 / len(deltas)) if deltas else None,
        },
        "strehl": _stat_block([r["strehl"] for r in rows]),
        "start_strehl": _stat_block([r["start_strehl"] for r in rows]),
        "residual_rms_rad": _stat_block([r["residual_rms_rad"] for r in rows]),
        "iters_to_strehl": iters,
        "calls": _stat_block([r["calls"] for r in rows]),
        "n_episode_calls": _stat_block([r["n_episode_calls"] for r in rows]),
        "solve_wall_s": {
            **_stat_block([r["solve_wall_s"] for r in rows]),
            "total": float(sum(float(r["solve_wall_s"]) for r in rows)),
        },
        "per_step_latency_ms": _stat_block([r["per_step_latency_ms"] for r in rows]),
        "stability": {k: _stat_block([r.get(k) for r in rows]) for k in stability_cols},
        "frozen_summary": summarise(rows),
        "by_family": {k: summarise([r for r in rows if r["family"] == k]) for k in sorted({r["family"] for r in rows})} if rows else {},
        "by_tier": {k: summarise([r for r in rows if r["tier"] == k]) for k in sorted({r["tier"] for r in rows})} if rows else {},
    }
    return summary


# ------------------------------------------------------------------ io
def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted(
        {
            k
            for r in rows
            for k, v in r.items()
            if not isinstance(v, (dict, list))
        }
    )
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            out = {}
            for k in keys:
                v = r.get(k)
                out[k] = "" if v is None else v
            writer.writerow(out)


def _write_arm_outputs(out_dir: Path, rows: list[dict[str, Any]], traces: dict[str, Any],
                       summary: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    _write_rows_csv(out_dir / "rows.csv", rows)
    (out_dir / "traces.json").write_text(
        json.dumps(traces, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--conditions",
        default=",".join(CONDITIONS),
        help="comma-separated subset of: " + ",".join(CONDITIONS),
    )
    parser.add_argument(
        "--arms",
        default=",".join(DEFAULT_ARMS),
        help="comma-separated subset of: " + ",".join(ARM_ORDER),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="limit test scenarios (smoke)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--split", default="test")
    args = parser.parse_args(argv)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    arms_requested = [a.strip() for a in args.arms.split(",") if a.strip()]
    for c in conditions:
        if c not in CONDITIONS:
            raise SystemExit(f"unknown condition {c!r}; choose from {sorted(CONDITIONS)}")
    for a in arms_requested:
        if a not in ARM_ORDER:
            raise SystemExit(f"unknown arm {a!r}; choose from {list(ARM_ORDER)}")
    # Keep the canonical order regardless of CLI order so episode counters follow
    # the frozen runner's arm sequence.
    arms_names = [a for a in ARM_ORDER if a in set(arms_requested)]
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"output directory exists and is not empty: {out_dir} (use --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} {level} {message}", level="INFO")
    logger.add(str(out_dir / "run.log"), format="{time:YYYY-MM-DD HH:mm:ss} {level} {message}",
               level="DEBUG", mode="w")

    frozen_cfg = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    splits_table = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    weight_arms: dict[str, dict[str, Any]] = {}
    for w in manifest.get("weights", []):
        if w.get("arm") in ("B3_acjepa", "B4_ablation_no_action"):
            p = ROOT / str(w["path"])
            actual = _sha256_file(p)
            if actual != w["sha256"]:
                raise RuntimeError(f"weight sha mismatch for {w['arm']}: {actual} != {w['sha256']}")
            weight_arms[str(w["arm"])] = {
                "name": str(w["arm"]),
                "abs_path": str(p),
                "relative_path": str(p.relative_to(ROOT)),
                "sha256": actual,
                "manifest_sha256": w["sha256"],
                "manifest_split_sha256": w.get("split_sha256"),
                "bytes": int(w["bytes"]),
            }
    for name in arms_names:
        if name in ("B3_acjepa", "B4_ablation_no_action"):
            if name not in weight_arms:
                raise RuntimeError(f"missing weight entry for {name} in {MANIFEST_PATH}")
            if weight_arms[name]["manifest_split_sha256"] != EXPECTED_SPLIT_SHA:
                raise RuntimeError(
                    f"weight {name} split sha {weight_arms[name]['manifest_split_sha256']} "
                    f"!= expected {EXPECTED_SPLIT_SHA}"
                )

    arm_cfg_values = _filter_dataclass_fields(ArmsBConfig, frozen_cfg["arms_config"])
    if "device" in arm_cfg_values:
        arm_cfg_values["device"] = args.device
    arms_cfg = ArmsBConfig(**arm_cfg_values)
    baseline_cfg = BaselinesBConfig(
        **_filter_dataclass_fields(BaselinesBConfig, frozen_cfg["baselines_config"])
    )
    base_env_values = dict(frozen_cfg["env_config"])

    env_config_used: dict[str, Any] = {}
    run_start = time.perf_counter()
    summary_all: dict[str, Any] = {}
    config_conditions: dict[str, Any] = {}
    for condition in conditions:
        spec = CONDITIONS[condition]
        env = build_env(
            condition,
            base_env_values,
            device=args.device,
            splits=splits_table,
            seed=args.seed,
        )
        sha = env.split_sha256()
        if sha != EXPECTED_SPLIT_SHA:
            raise RuntimeError(
                f"split_sha256 mismatch: got {sha}, expected {EXPECTED_SPLIT_SHA}"
            )
        scenarios = env.select(args.split)
        if args.limit is not None:
            scenarios = scenarios[: int(args.limit)]
        env_config_used[condition] = {
            **asdict(env.cfg),
            "kind": spec["kind"],
            "effective_env": {
                k: env.cfg.__dict__[k] for k in sorted(env.cfg.__dict__)
            },
        }
        config_conditions[condition] = {
            **spec,
            "effective_env": {k: env.cfg.__dict__[k] for k in sorted(env.cfg.__dict__)},
        }
        logger.info(
            "condition {}: kind={} n_scenarios={} exposure_ms={} noise={} cn2_static={:g} cn2_dynamic={:g}",
            condition,
            spec["kind"],
            len(scenarios),
            env.cfg.exposure_ms,
            env.cfg.noise,
            env.cfg.cn2_static,
            env.cfg.cn2_dynamic,
        )
        summary_all[condition] = {"n_scenarios": len(scenarios), "arms": {}}
        for arm_name in arms_names:
            arm = build_arm(
                arm_name,
                baseline_cfg=baseline_cfg,
                arms_cfg=arms_cfg,
                weight_arms=weight_arms,
                env=env,
            )
            logger.info("  run {}/{} ({})...", condition, arm_name, type(arm).__name__)
            t0 = time.perf_counter()
            res = _run_arm_on_scenarios(
                arm,
                env,
                condition=condition,
                scenarios=scenarios,
                seed=args.seed,
                split_sha256=sha,
            )
            rows = res["rows"]
            if condition == "dynamic_screen" and arm_name == "B0_flat":
                max_abs_delta = max(abs(float(r["delta_strehl"])) for r in rows)
                if max_abs_delta > 1e-9:
                    raise RuntimeError(
                        f"dynamic_screen flat-arm fake gain detected: max |delta_strehl|={max_abs_delta}"
                    )
                logger.info(
                    "  dynamic_screen flat-arm control ok: max |delta_strehl|={:.3e}",
                    max_abs_delta,
                )
            summary = _summarise_arm(rows, condition, arm_name)
            arm_dir = out_dir / condition / arm_name
            _write_arm_outputs(arm_dir, rows, res["traces"], summary)
            summary_all[condition]["arms"][arm_name] = summary
            logger.info(
                "  done {}/{}: n={} median_delta={:.4f} positive={}/{} median_latency_ms={:.2f} wall={:.1f}s",
                condition,
                arm_name,
                len(rows),
                summary["delta_strehl"]["median"] if summary["delta_strehl"]["median"] is not None else float("nan"),
                summary["delta_strehl"]["positive_count"],
                len(rows),
                summary["per_step_latency_ms"]["median"]
                if summary["per_step_latency_ms"]["median"] is not None
                else float("nan"),
                time.perf_counter() - t0,
            )

    total_wall = float(time.perf_counter() - run_start)
    config_doc = {
        "purpose": "task B (DM blind wavefront correction) supplementary disturbance conditions, offline only",
        "device": args.device,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "seed": int(args.seed),
        "split": args.split,
        "split_path": str(SPLITS_PATH.relative_to(ROOT)),
        "split_sha256": EXPECTED_SPLIT_SHA,
        "frozen_config_path": str(FROZEN_CONFIG.relative_to(ROOT)),
        "frozen_config_sha256": _sha256_file(FROZEN_CONFIG),
        "splits_path_sha256": _sha256_file(SPLITS_PATH),
        "conditions": config_conditions,
        "condition_order": conditions,
        "arms": arms_names,
        "arms_config": asdict(arms_cfg),
        "baselines_config": asdict(baseline_cfg),
        "weights": {
            name: info
            for name, info in weight_arms.items()
            if name in arms_names
        },
        "weights_manifest_path": str(MANIFEST_PATH.relative_to(ROOT)),
        "weights_manifest_sha256": _sha256_file(MANIFEST_PATH),
        "frozen_sources": {
            p.name: _sha256_file(p)
            for p in (
                BENCH_DIR / "task_b.py",
                BENCH_DIR / "runner_b.py",
                BENCH_DIR / "baselines_b.py",
                BENCH_DIR / "arms_b.py",
                HERE / "jepa_weight_store.py",
            )
        },
        "runner_semantics": (
            "custom scenario loop matching frozen ArmRunner.run for static-screen conditions; "
            "each history observation is truth-scored at its own observation.step screen "
            "(dynamic_screen wraps deterministic precomputed screen sequence); end truth scored "
            "at final command on the last step's screen; start truth on screen 0"
        ),
        "notes": {
            "n_episode_calls": "actual env.episode_calls after arm.solve; frozen score readback kept as n_episode_calls_frozen_score (always 0 after reset re-bind)",
            "iters_to_strehl": "frozen row_from_result / iters_to_strehl truth Strehl band crossings",
            "latency": "solve_wall_s measured around arm.solve (includes inference/placeholder computation); per_step_latency_ms = 1000*solve_wall_s/n_episode_calls",
            "trace": "per (condition, arm, scenario) step list in rows.json trace field and traces.json",
            "dynamic_screen": CONDITIONS["dynamic_screen"]["sequence"],
        },
        "wall_s": total_wall,
        "limit": args.limit,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_doc, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "split_sha256": EXPECTED_SPLIT_SHA,
                "seed": int(args.seed),
                "device": args.device,
                "limit": args.limit,
                "wall_s": total_wall,
                "conditions": summary_all,
            },
            indent=2,
            sort_keys=True,
            default=str,
        ),
        encoding="utf-8",
    )
    logger.info("all done in {:.1f}s -> {}", total_wall, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
