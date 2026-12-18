"""Arm protocol, records and the per-scenario loop for task B.

Mirrors :mod:`ml.jepa.bench.runner_a` on purpose: the runner is dumb, it owns
the loop, the call counter and the record layout, and every arm plugs in through
a small protocol so B0-B4 cannot get different treatment downstream.  What is
different here is *what an arm may touch*:

* an arm sees the environment only through :meth:`TaskBEnv.step` (which returns an
  :class:`~ml.jepa.bench.task_b.Observation`) and :meth:`TaskBEnv.reset`;
* the truth-only methods (``truth``/``pupil_phase``/``score``) exist for the
  runner and are never passed into an arm's loop, and the test suite asserts that
  structurally (none of those names may appear in a class the arm calls);
* every closed-loop step is exactly one forward call, so an arm's cost is its
  step count -- the frozen budget is stated in steps, and the runner refuses to
  hand an arm more than it declares.

``iters_to_strehl_*`` is a genuine truth Strehl crossing: the runner stamps the
truth Strehl of each step onto copies of the arm's history (via the frame's own
recorded volts) and reports the first *paid* step at or above the band.  A run
that never reaches the band reports ``null``, not a saturated step count, and
the summary carries ``hit_rate_*``/``n_hit_*`` beside the mean over hits.
``obj_iters_to_*`` stays reward-side (the arm's own ``objective``) and is never
null.  ``iters_to_threshold`` is the first closed-loop step at which the
*observation's own* bucket fraction reaches the threshold; it is 0 when the
starting frame already clears it and ``max_steps`` (a miss) otherwise, so a row
always carries a number rather than a nullable.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from ml.jepa.bench.task_b import ActionCodec, Observation, TaskBEnv

#: Reward thresholds an arm's ``iters_to_threshold`` is evaluated against.  They
#: are *Strehl* values (the protocol's primary metric, evaluated only by the
#: runner from the injected truth), on the frozen scenario list every frame moves
#: in: a flat start is 0.62-0.77 and the codec's exact correction reaches
#: 0.80-0.91 (see ``THRESHOLD_NOTE``).  A threshold has to be a level an arm can
#: actually reach from the frame; PIB inside a fixed annulus is *not* one -- a
#: disc target's light legitimately leaves that annulus when the frame sharpens.
THRESHOLDS: tuple[float, ...] = (0.75, 0.80, 0.82)
THRESHOLD_NOTE = (
    "Strehl bands measured on the frozen list at RMS_SEED_RAD=0.08: flat start "
    "0.62-0.77 (mean 0.71), codec exact correction 0.80-0.91 (mean 0.87); "
    "0.75/0.80/0.82 lie between 'do nothing' and the mirror's reachability ceiling"
)

#: The scalar an arm maximises, read off its own frame: PIB inside the
#: *scenario's target region* (the disc for a disc family, the annulus for a ring
#: family), in [0, 1].  Fixed per scenario and identical for every arm, so it is a
#: fair reward; the truth-scored columns stay in the runner.
OBJECTIVE_NOTE = (
    "objective = PIB fraction inside the target's own region; the observation "
    "carries the same number for the fixed annulus as a comparison channel"
)

#: Bands on the arm's own reward (target-region PIB), same role as ``THRESHOLDS``
#: but nothing in them needs truth.  Measured on the frozen list at
#: ``RMS_SEED_RAD``: flat start 0.34 (ring) / 0.86 (disc), exact correction 0.36 /
#: 0.94; the ring's headroom is small (it is a narrow annulus around a hole) and
#: the disc's is large, so a single fraction cannot serve both families -- the
#: per-family bands are what a row carries.
OBJECTIVE_THRESHOLDS: tuple[float, ...] = (0.40, 0.60, 0.85)

#: One arm on one split is capped at this many closed-loop steps per scenario.
DEFAULT_BUDGET_STEPS = 24


@dataclass
class ArmResult:
    """What an arm returns for one scenario."""

    #: DM volts it ended on, shape ``(n_act,)``.
    volts: np.ndarray
    #: Every observation it was allowed to see (no truth is in here).
    history: list[Observation] = field(default_factory=list)
    #: Free-form, JSON-able: arm-internal counters, model size, etc.
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def calls(self) -> int:
        return len(self.history)


@runtime_checkable
class TaskBArm(Protocol):
    name: str

    def prepare(self, env: TaskBEnv, *, seed: int) -> None: ...

    def solve(self, scenario: Any, env: TaskBEnv, *, seed: int) -> ArmResult: ...


# --------------------------------------------------------------------------- loop helpers
def drive(
    env: TaskBEnv,
    policy: Callable[[Observation, int], np.ndarray],
    *,
    budget: int = DEFAULT_BUDGET_STEPS,
) -> ArmResult:
    """Closed-loop rollout: ``policy(obs, t) -> coeffs`` for ``budget`` steps.

    The policy only ever receives the :class:`Observation` and the step index;
    the environment's current volts travel back in the result, not through the
    policy, so a stateless policy and a stateful one are the same interface.
    """
    if budget < 0:
        raise ValueError("budget must be non-negative")
    history: list[Observation] = []
    obs = env.reset()
    history.append(obs)
    for t in range(int(budget)):
        action = np.asarray(policy(obs, t), dtype=np.float64).ravel()
        res = env.step(action)
        obs = res.observation
        history.append(obs)
        if res.done:
            break
    return ArmResult(volts=env.volts, history=history)


def _fill_step_strehl(env: Any, scenario: Any, history: list[Observation]) -> list[Observation]:
    """Stamp each history entry with the truth Strehl at that step (eval only).

    An arm's :class:`~ml.jepa.bench.task_b.Observation` carries only what the
    detector sees, so the scoring runner attaches its own metric afterwards: the
    entry records the DM volts that produced its frame (``Observation.volts``,
    a mirror-command record rather than a measurement), and the runner replays
    those volts through the same forward model to score the step.  Index 0 is the
    free start frame (flat volts).  The stamped copies are returned and the arm's
    history is left untouched.

    The mirror is left wherever the replay finished; the caller re-applies the
    arm's final command (``result.volts``) before scoring.

    The replay only *re-reads* the screen the arm already measured against: the
    current ``self._disturbances`` draws are still bound to this scenario (a
    dynamic tier redraws on every uncached ``phase()``), so a stamped step scores
    the same disturbance its frame did.  Misses are recorded as
    ``float('nan')`` and never count as a hit (``iters_to_strehl`` skips NaN).
    """
    if not history:
        return list(history)
    out: list[Observation] = []
    for i, obs in enumerate(history):
        if obs.strehl is not None:
            out.append(obs)
            continue
        if i == 0 or obs.volts is None:
            out.append(replace(obs, strehl=float(env.strehl_for(scenario, start=True))))
            continue
        if np.array_equal(np.asarray(obs.volts), env.volts):
            out.append(replace(obs, strehl=float(env.strehl_for(scenario, start=False))))
            continue
        env.set_volts(np.asarray(obs.volts, dtype=np.float64))
        # A command the mirror cannot hold (railed away from its volts) was never
        # the state its frame showed, so it is a miss, not a stamp.
        applied = np.asarray(env.volts, dtype=np.float64)
        if not np.allclose(applied, np.asarray(obs.volts, dtype=np.float64), atol=1e-6):
            out.append(replace(obs, strehl=float("nan")))
            continue
        out.append(replace(obs, strehl=float(env.strehl_for(scenario, start=False))))
    return out


def iters_to_strehl(
    history: list[Observation], truth: dict[str, float], threshold: float
) -> int | None:
    """First *paid* step at which the run's truth Strehl reaches ``threshold``.

    This is a **Strehl** count: it is read off the runner's own truth-scored
    per-step trajectory, never off the arm's reward.  The older version rescaled
    the arm's ``objective`` rise to the run's total Strehl rise and called the
    result "iters to strehl" -- that number was a reward coordinate, not a step
    at which a Strehl band was crossed, and it silently saturated at
    ``len(history)`` on runs that never got there (issue ③).

    The environment records the truth Strehl at every step
    (``Observation.strehl``, truth-scored and eval-only).  A run that never
    reaches the band returns ``None`` and is written as JSON ``null``, so a miss
    is distinguishable from a real count and the mean is over hits only
    (``hit_rate_*`` in the summary reports the denominator).
    """
    if not history:
        return None
    if float(truth.get("start_strehl", 0.0)) >= float(threshold):
        # Index 0 is the free start frame: the arm did not achieve it.
        return None
    for i, obs in enumerate(history):
        if i > 0 and obs.strehl is not None and obs.strehl == obs.strehl and float(obs.strehl) >= float(threshold):
            return int(i)
    return None


def iters_to_objective(history: list[Observation], threshold: float) -> int:
    """First *paid* step at which the target-region PIB reaches ``threshold``.

    Index 0 of the history is the free start frame, so a start frame that already
    clears the band has not been achieved by the arm and is *not* reported as 0:
    the count is ``1 +`` the first history index above the band.  A miss reports
    ``len(history)``, i.e. more than any hit, so a larger number always means
    "slower" and no row is null.
    """
    for i, obs in enumerate(history):
        if i > 0 and float(obs.objective) >= float(threshold):
            return int(i)
    return int(max(len(history), 1))


def row_from_result(
    scenario: Any,
    result: ArmResult,
    truth: dict[str, float],
    *,
    thresholds: tuple[float, ...] = THRESHOLDS,
    objective_thresholds: tuple[float, ...] = OBJECTIVE_THRESHOLDS,
    split_sha256: str = "",
    history: list[Observation] | None = None,
) -> dict[str, Any]:
    """One flat record: arm outcome + truth-scored metrics + threshold fields.

    ``history`` overrides ``result.history`` for the per-step reads: the runner
    passes the copies it stamped with truth Strehl (see :func:`_fill_step_strehl`)
    so ``iters_to_strehl_*`` can be scored without the arm ever seeing that field.
    """
    # ``history`` starts at the environment's state: the free start frame is
    # step 0, the first *paid* closed-loop step is index 1.
    h = list(result.history if history is None else history)
    keys = [f"iters_to_strehl_{th:.2f}" for th in thresholds]
    iters = {k: iters_to_strehl(h, truth, th) for k, th in zip(keys, thresholds)}
    row: dict[str, Any] = {
        "scenario": scenario.index,
        "key": scenario.key,
        "family": scenario.family,
        "tier": scenario.tier,
        "split": scenario.split,
        "calls": int(result.calls),
        "start_objective": float(h[0].objective) if h else 0.0,
        # ``truth`` carries the end-of-episode reward read at the arm's own final
        # volts on the scoring draw (``ArmRunner.run``); the history's last entry
        # is only used when it is absent.
        "final_objective": float(
            truth.get("end_objective", h[-1].objective if h else 0.0)
        ),
        "start_bucket": float(h[0].bucket) if h else 0.0,
        "final_bucket": float(truth.get("end_bucket", h[-1].bucket if h else 0.0)),
        "split_sha256": split_sha256,
    }
    for k, v in truth.items():
        row[k] = float(v)
    # ``iters_to_*`` are Strehl bands (protocol primary metric, truth-scored by the
    # runner); ``obj_iters_to_*`` are the same counts on the arm's own reward.
    for k, th in zip(keys, thresholds):
        row[k] = iters[k]
    for th in objective_thresholds:
        row[f"obj_iters_to_{th:.2f}"] = iters_to_objective(h, th)
    row["volts_max_abs"] = float(np.abs(np.asarray(result.volts)).max()) if result.volts.size else 0.0
    row["info"] = json.dumps(result.info, sort_keys=True) if result.info else "{}"
    return row


# --------------------------------------------------------------------------- runner
@dataclass
class ArmRunner:
    """Drive an arm over a split, score every scenario, keep the wall clock."""

    env: TaskBEnv

    def run(
        self,
        arm: TaskBArm,
        *,
        split: str = "test",
        seed: int = 0,
        limit: int | None = None,
        thresholds: tuple[float, ...] = THRESHOLDS,
        objective_thresholds: tuple[float, ...] = OBJECTIVE_THRESHOLDS,
    ) -> dict[str, Any]:
        rows = self.env.select(split, limit=limit)
        arm.prepare(self.env, seed=seed)
        sha = self.env.split_sha256()
        started = time.perf_counter()
        records: list[dict[str, Any]] = []
        for scenario in rows:
            arm_seed = int(seed) * 100003 + int(scenario.index)
            # The arm's ``solve`` opens the episode itself (its first look is
            # ``env.reset(scenario)``), so the runner must not open one first: two
            # resets are two episodes, and the arm's frames then stand on a screen
            # the scoring re-bind does not share (measured: B3's end objective fell
            # to 0.0129 on a scenario whose own ``best_objective`` was 0.0303).
            result = arm.solve(scenario, self.env, seed=arm_seed)
            episode = self.env.episode
            start_obs = result.history[0]
            start = float(start_obs.objective)
            # Re-bind *the arm's own episode*: same screen, same noise key, so the
            # start, the replayed steps and the end are one draw.  The re-bind
            # flattens the mirror, which is exactly the start state, so the flat
            # truth row is read here before the arm's command goes back on.
            self.env.reset(scenario, episode=episode)
            start_truth = self.env.score()
            start_strehl = float(start_truth["strehl"])
            # The arm's final command, then the step-Strehl replay (which moves the
            # mirror), then the command again: the true end-of-episode metric is the
            # state the arm left behind, not wherever the replay finished.
            self.env.set_volts(np.asarray(result.volts, dtype=np.float64))
            stamped = _fill_step_strehl(self.env, scenario, result.history)
            self.env.set_volts(np.asarray(result.volts, dtype=np.float64))
            # One scoring look at that command, noise included.  It is *not* added
            # to ``result.calls``: the budget column stays what the arm spent.
            # The observation is read straight off the state just set: ``step_info``
            # cannot be used here, because ``n_modes == n_actuators`` makes a
            # command-shaped array ambiguous and it resolves it as *coefficients*
            # (measured: B3's end objective read 0.0182 against its own
            # ``best_objective`` 0.0299, since the volts were re-encoded as if they
            # were modal coefficients).
            truth = self.env.score()
            final_obs = self.env.observe(self.env.frames())
            truth["end_objective"] = float(final_obs.objective)
            truth["end_bucket"] = float(final_obs.bucket)
            truth["start_strehl"] = start_strehl
            truth["delta_strehl"] = float(truth["strehl"]) - start_strehl
            truth["start_objective"] = start
            records.append(
                row_from_result(
                    scenario,
                    result,
                    truth,
                    thresholds=thresholds,
                    objective_thresholds=objective_thresholds,
                    split_sha256=sha,
                    history=stamped,
                )
            )
        elapsed = time.perf_counter() - started
        return {
            "arm": arm.name,
            "split": split,
            "seed": int(seed),
            "n": len(records),
            "seconds": float(elapsed),
            "split_sha256": sha,
            "thresholds": list(thresholds),
            "objective_thresholds": list(objective_thresholds),
            "rows": records,
            "summary": summarise(records),
            "by_family": by_group(records, "family"),
            "by_tier": by_group(records, "tier"),
        }


#: Metrics the summary averages.  ``strehl*`` and ``residual_rms_rad`` are
#: truth-scored columns (scoring only); ``objective*``/``bucket`` are the arm's
#: own reward, kept beside them so a reader can see the two agree.
SUMMARY_METRICS: tuple[str, ...] = (
    "strehl",
    "start_strehl",
    "delta_strehl",
    "residual_rms_rad",
    "start_objective",
    "final_objective",
    "start_bucket",
    "final_bucket",
    "calls",
    "iters_to_strehl_0.75",
    "iters_to_strehl_0.80",
    "iters_to_strehl_0.82",
    "obj_iters_to_0.40",
    "obj_iters_to_0.60",
    "obj_iters_to_0.85",
)


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Column means, plus ``hit_rate_*`` / ``n_hit_*`` denominators.

    ``iters_to_strehl_*`` is ``null`` on a run that never reached the band (see
    :func:`iters_to_strehl`), so averaging it over every row would hide misses.
    Each such column therefore reports its mean **over hits** and the share of
    rows that hit (``hit_rate_*``) and the hit count (``n_hit_*``); every other
    column keeps the plain mean.
    """
    if not rows:
        return {}
    out: dict[str, Any] = {}
    for k in SUMMARY_METRICS:
        if k not in rows[0]:
            continue
        vals = [r[k] for r in rows if r.get(k) is not None]
        if k.startswith("iters_to_strehl_"):
            out[k] = float(np.mean([float(v) for v in vals])) if vals else None
            out[f"hit_rate_{k.removeprefix('iters_to_strehl_')}"] = float(len(vals) / len(rows))
            out[f"n_hit_{k.removeprefix('iters_to_strehl_')}"] = int(len(vals))
        else:
            out[k] = float(np.mean([float(r[k]) for r in rows if r.get(k) is not None]))
    return out


def by_group(rows: list[dict[str, Any]], field_name: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for group in sorted({r[field_name] for r in rows}):
        subset = [r for r in rows if r[field_name] == group]
        out[group] = summarise(subset)
    return out


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_run(
    out_dir: Path,
    *,
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, str]:
    """Write ``rows.json``/``rows.csv``/``summary.json``/``config.json`` + sha256s."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
    columns = sorted({k for r in records for k in r if not isinstance(r[k], dict)})
    if records:
        lines = [",".join(columns)]
        for r in records:
            lines.append(",".join(_csv_cell(r.get(c, "")) for c in columns))
        (out / "rows.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=_jsonable), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=_jsonable), encoding="utf-8")
    return {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}


def _csv_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.9g}"
    return str(value)


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(f"not JSON-able: {type(v)!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def codec_fingerprint(codec: ActionCodec) -> str:
    """Stable hash of the frozen action basis (so runs share a codec)."""
    h = hashlib.sha256()
    h.update(np.asarray(codec.basis, dtype=np.float64).tobytes())
    h.update(np.asarray(codec.mode_volts, dtype=np.float64).tobytes())
    return h.hexdigest()
