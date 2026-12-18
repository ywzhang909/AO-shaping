"""CPU smoke tests for the task-B environment, arms and runner.

These lock the *mechanism* of the frozen Task B protocol, not any benchmark
number:

* the environment hands every arm the same :class:`Observation` and hides the
  truth phase behind a separate scoring path -- structurally, the arms cannot
  reach it even if they wanted to;
* the action encoding turns coefficients into DM volts and back, and the
  volts stay inside the device rails;
* the budget is a real call count: every look at the sensor costs one, so the
  model-free arms and the two learned arms are comparable;
* each of the five arms implements ``TaskBArm`` and produces a valid
  ``ArmResult`` for a tiny CPU run;
* ``row_from_result`` carries the threshold columns without truth leaking into
  the arm-facing record.

The bench is built tiny (``n_train=2``, ``n_test=1``) so the whole file runs on
the CPU in seconds, never touches ``data/debug/jepa/task_b_data`` and writes
no file outside the pytest ``tmp_path``.  The simulator's turbulence screen is
stubbed out so the tests never need the OOPAO backend.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import ml.jepa.bench.task_b as tb
from ml.jepa.bench.arms_b import AcJepaArm, NoActionAblationArm, default_arms
from ml.jepa.bench.baselines_b import BaselinesBConfig, default_baselines
from ml.jepa.bench.runner_b import (
    OBJECTIVE_THRESHOLDS,
    THRESHOLDS,
    ArmResult,
    ArmRunner,
    drive,
    row_from_result,
)
from ml.jepa.bench.task_b import TaskBConfig, TaskBEnv

#: A zero disturbance keeps the tests about the protocol, not about a
#: particular screen: the environment still runs its full physics path.
_ZERO_DISTURBANCE = SimpleNamespace(phase=lambda: np.zeros((64, 64)))


@pytest.fixture(scope="module", autouse=True)
def _stub_disturbance() -> None:
    tb.TaskBEnv._disturbance_for = lambda self, sc: _ZERO_DISTURBANCE


@pytest.fixture(scope="module")
def env() -> TaskBEnv:
    """Tiny frozen bench: two train and one test scenario per cell."""
    cfg = TaskBConfig(seed=0, n_train=2, n_test=1)
    return TaskBEnv(cfg, device="cpu")


@pytest.fixture(scope="module")
def baseline_cfg() -> BaselinesBConfig:
    return BaselinesBConfig(budget_steps=6)


def _tiny_arms_config() -> "object":
    from ml.jepa.bench.arms_b import ArmsBConfig

    return ArmsBConfig(
        budget_steps=4,
        rollouts=3,
        rollout_steps=2,
        epochs=1,
        batch_size=2,
        planning_candidates=2,
        planning_horizon=2,
        goal_frames=1,
        device="cpu",
    )


def test_observation_is_the_only_interface() -> None:
    """``Observation`` carries no truth field, and ``frame`` is a fixed tensor."""
    fields = set(tb.Observation.__dataclass_fields__)
    assert "frame" in fields and "objective" in fields and "bucket" in fields
    # ``volts`` is the *command* that produced the frame (an encoder record, not a
    # measurement) and ``strehl`` is stamped by the scoring runner only; the
    # injected truth (phase maps, the truth field itself) is never carried.
    for leak in ("truth", "phase", "dm_phase", "truth_phase"):
        assert leak not in fields
    obs = tb.Observation(frame=np.zeros((2, 64, 64), np.float32), mean_counts=0.0, step=0)
    assert obs.frame.shape == (2, 64, 64)
    # A frame built by the environment itself never carries a truth score.
    assert obs.strehl is None


def test_truth_is_only_reachable_through_the_scoring_path(env: TaskBEnv) -> None:
    """The arms' state is opaque; the truth path is a separate method."""
    scenario = env.select("test")[0]
    env.reset(scenario)
    obs = env.reset(scenario)
    truth = env.truth()
    assert truth.shape == (64, 64)
    # The observation is a frame; the phase it came from never travels back.
    assert isinstance(obs.frame, np.ndarray)
    assert obs.frame.shape == (2, int(env.cfg.ccd_px), int(env.cfg.ccd_px))


def test_action_encoding_is_reversible_and_inside_the_rails(env: TaskBEnv) -> None:
    codec = env.codec()
    coeffs = np.zeros(codec.n_modes, dtype=np.float64)
    coeffs[0] = 1.0
    volts = codec.volts_for(coeffs)
    assert volts.shape == (env.n_actuators,)
    assert volts.min() >= float(env.cfg.dm_volts_min) - 1e-9
    assert volts.max() <= float(env.cfg.dm_volts_max) + 1e-9
    # The volts actually produce a phase map of the right shape.
    env.reset(env.select("test")[0])
    phase = env.phase_from_volts(volts)
    assert phase.shape == (64, 64)
    assert np.isfinite(phase).all()


def test_step_rewards_with_the_target_objective_and_counts_calls(env: TaskBEnv) -> None:
    scenario = env.select("test")[0]
    obs = env.reset(scenario)
    assert 0.0 <= obs.objective <= 1.0
    assert env.episode_calls == 0
    result = env.step(np.zeros(env.codec().n_modes))
    # ``step.calls`` is the *forward-model* cost of setting the DM (zero here:
    # volts are free to apply); the sensor look is what ``episode_calls`` counts.
    assert result.calls == 0
    assert result.reward == pytest.approx(result.observation.objective)
    assert env.episode_calls == 1
    env.step(np.zeros(env.codec().n_modes))
    assert env.episode_calls == 2


def test_drive_budget_counts_exactly_one_call_per_step(env: TaskBEnv) -> None:
    scenario = env.select("test")[0]
    env.reset(scenario)
    result = drive(env, policy=lambda obs, t: np.zeros(env.codec().n_modes), budget=3)
    # history[0] is the free start frame, then one observation per paid step.
    assert len(result.history) == 1 + 3
    assert result.calls == 1 + 3
    with pytest.raises(ValueError):
        drive(env, policy=lambda obs, t: np.zeros(env.codec().n_modes), budget=-1)


def test_row_has_strehl_thresholds_and_objective_thresholds(env: TaskBEnv) -> None:
    """``row_from_result`` carries both threshold families, without truth keys."""
    scenario = env.select("test")[0]
    env.reset(scenario)
    result = ArmResult(
        volts=np.zeros(env.n_actuators),
        history=[env.reset(scenario), env.step(np.zeros(env.codec().n_modes)).observation],
    )
    row = row_from_result(scenario, result, env.score(), split_sha256=env.split_sha256())
    for th in THRESHOLDS:
        assert f"iters_to_strehl_{th:.2f}" in row
    for th in OBJECTIVE_THRESHOLDS:
        assert f"obj_iters_to_{th:.2f}" in row
    # No raw truth payload leaks into the record; the truth-scored columns are
    # the frozen metric names the runner owns.
    for key in row:
        assert not key.startswith("truth")
    assert "strehl" in row
    # ``iters_to_strehl_*`` is the truth crossing: ``None`` (JSON ``null``) on a
    # miss rather than a saturated step count, so it survives ``json.dumps``.
    for th in THRESHOLDS:
        assert row[f"iters_to_strehl_{th:.2f}"] is None
    assert json.loads(json.dumps(row))[f"iters_to_strehl_{THRESHOLDS[-1]:.2f}"] is None
    # The reward-side columns stay counts (never null) so the summary mean works.
    for th in OBJECTIVE_THRESHOLDS:
        assert isinstance(row[f"obj_iters_to_{th:.2f}"], int)


@pytest.mark.parametrize("name", ["B0_flat", "B1_spgd", "B2_random_search"])
def test_baseline_arms_produce_valid_results(
    env: TaskBEnv, baseline_cfg: BaselinesBConfig, name: str
) -> None:
    runner = ArmRunner(env)
    arm = {a.name: a for a in default_baselines(baseline_cfg)}[name]
    out = runner.run(arm, split="test", seed=0, limit=1)
    row = out["rows"][0]
    assert out["n"] == 1
    assert 0.0 <= row["strehl"] <= 1.0
    assert row["calls"] <= float(baseline_cfg.budget_steps) + 1.0
    assert np.isfinite(row["residual_rms_rad"])


def test_learned_arms_share_one_protocol_and_ablate_the_action(
    env: TaskBEnv, baseline_cfg: BaselinesBConfig
) -> None:
    """B3 and B4 differ only in whether the action input is fed to the model."""
    cfg = _tiny_arms_config()
    runner = ArmRunner(env)
    arms = {a.name: a for a in default_arms(cfg)}
    assert set(arms) == {"B3_acjepa", "B4_ablation_no_action"}
    assert arms["B3_acjepa"].use_action is True
    assert arms["B4_ablation_no_action"].use_action is False

    for arm in (arms["B3_acjepa"], arms["B4_ablation_no_action"]):
        arm.prepare(env, seed=0)
        scenario = env.select("test")[0]
        result = arm.solve(scenario, env, seed=1)
        assert isinstance(result, ArmResult)
        assert result.volts.shape == (env.n_actuators,)
        assert len(result.history) >= 1
        assert json.loads(json.dumps(result.info, sort_keys=True))  # info is JSON-able
        assert "use_action" in result.info
        # The learned arm's calls stay inside its budget.
        assert result.calls <= float(cfg.budget_steps) + 1.0


def test_runner_carries_split_sha256_and_writes_a_run(
    env: TaskBEnv, baseline_cfg: BaselinesBConfig, tmp_path
) -> None:
    from ml.jepa.bench.runner_b import write_run

    runner = ArmRunner(env)
    arm = default_baselines(baseline_cfg)[0]
    out = runner.run(arm, split="test", seed=0, limit=1)
    files = write_run(tmp_path / "run", records=out["rows"], summary=out["summary"], config={})
    for name in ("rows.json", "rows.csv", "summary.json", "config.json"):
        assert name in files
    summary = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) >= {"strehl", "calls", "start_strehl", "delta_strehl", "final_objective"}
    # ``iters_to_strehl_*`` is a nullable truth crossing, so the summary carries
    # its own denominator instead of silently averaging misses away.
    assert {"hit_rate_0.82", "n_hit_0.82"} <= set(summary)


# --------------------------------------------------------------------- fix assertions
def test_the_screen_is_frozen_for_the_whole_episode(
    env: TaskBEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reward must be a function of the command, not of the read count.

    ``SimDisturbance.phase()`` returns a *fresh* screen per call in ``dynamic``
    mode, so the environment used to redraw the disturbance on every ``phase()``
    read: two consecutive noiseless reads at one command differed (measured
    0.027461 vs 0.027871 on ``disc_dynamic_000``), which made every arm's
    "improvement" a comparison between two different disturbances.  This test
    drives the real disturbance class (bypassing the module's zero stub) and
    requires one command to read one frame, while a new episode still draws a
    new realization.
    """
    real = tb.TaskBEnv.__dict__["_disturbance_real"]
    monkeypatch.setattr(tb.TaskBEnv, "_disturbance_for", real, raising=True)
    scenario = env.select("test")[0]
    coeffs = env.codec().coeffs_of(env.truth())
    volts = env.codec().volts_for(0.4 * coeffs)
    env.reset(scenario)
    env.set_volts(volts)
    first = env.observe(env._frame(noise=False))
    second = env.observe(env._frame(noise=False))
    assert first.objective == second.objective
    assert first.bucket == second.bucket
    # A new episode replaces the keyed screen, so the state is no longer the same.
    before = env._truth_phase()
    env.reset(scenario)
    after = env._truth_phase()
    # The realization is keyed by (scenario, episode counter), so the phase must
    # actually be a different array -- the Zernike part is shared, the screen is not.
    # Pointwise, so a pin sentinel (``nan`` on the rejected support) cannot make
    # two different realizations compare equal through a single NaN difference.
    assert not np.array_equal(
        before - env._zernike_map(scenario),
        after - env._zernike_map(scenario),
        equal_nan=True,
    )


def test_noise_follows_the_optical_state_not_the_call_count(env: TaskBEnv) -> None:
    """A repeated look at one command reads the same noise realization.

    The realization is keyed by the screen and the command bytes, not by
    ``step_index``: with a step-indexed draw a noiseless re-score of an arm's
    address disagreed with the paid look that chose it (measured on a smoke run:
    best look 0.028168 vs re-score 0.028002), so the table could rank an arm below
    its own measurement.
    """
    scenario = env.select("test")[0]
    env.reset(scenario)
    coeffs = env.codec().coeffs_of(env.truth())
    env.set_volts(env.codec().volts_for(0.4 * coeffs))
    a = env._observe(env._frame(noise=True))
    b = env._observe(env._frame(noise=True))
    assert a.objective == b.objective
    c = env._observe(env._frame(noise=False))
    assert c.objective != a.objective  # the noise is still there


def _oracle_row(env: TaskBEnv, scenario: Any, k: float) -> dict[str, float]:
    """Drive the *codec's exact correction* times ``k`` and read the truth row.

    One draw for the scoring: the environment pins one screen per episode (see
    :meth:`TaskBEnv._disturbance_for`), so every ``k`` of a scenario is scored
    against the same disturbance -- the sweep is a comparison of commands, not of
    screens.  The tests stub the screen to zero, which only makes the row cheaper.
    """
    env.reset(scenario)
    env.set_volts(env.codec().volts_for(k * env.codec().coeffs_of(env.truth())))
    obs = env._observe(env._frame(noise=False))
    row = env.score()
    row["objective"] = float(obs.objective)
    row["bucket"] = float(obs.bucket)
    return row


def test_oracle_reward_is_strictly_increasing_toward_the_exact_correction(env: TaskBEnv) -> None:
    """Issue ①/②: the truth-free reward must rise with correction, not fall.

    Before the fix ``objective`` was target-region PIB on a fixed disc, which sat
    outside the 0th-order spot and therefore *decreased* as the frame sharpened
    (0.3935 -> 0.3856 at the exact correction while Strehl rose 0.6994 -> 0.8867).
    The objective is now peak concentration on a fixed-exposure frame; on every
    frozen scenario it must strictly increase up to the exact correction and the
    acceptance table must clear ``objective(1.0) >= objective(0) + margin``.
    The tests stub the turbulence screen to zero, so the only aberration is the
    scenario's Zernike map -- a deterministic, fully codec-visible disturbance.
    """
    ks = (0.0, 0.25, 0.5, 0.75, 1.0)
    for scenario in env.select("test"):
        rows = [_oracle_row(env, scenario, k) for k in ks]
        objs = [r["objective"] for r in rows]
        assert all(a < b for a, b in zip(objs, objs[1:])), (scenario.key, objs)
        assert objs[-1] >= objs[0] + 0.003, (scenario.key, objs)
        assert rows[-1]["strehl"] >= 0.82, (scenario.key, rows[-1]["strehl"])
        assert rows[-1]["residual_rms_rad"] < rows[0]["residual_rms_rad"]


@pytest.mark.parametrize("name", ["B1_spgd", "B2_random_search"])
def test_every_arm_spends_its_budget_in_real_volts(
    env: TaskBEnv, baseline_cfg: BaselinesBConfig, name: str
) -> None:
    """Issue ④: an arm must command the mirror, at *any* budget.

    ``SpgdArm`` used to gate its update loop on ``left >= 2 * spgd_modes`` (16
    calls at the frozen ``spgd_modes=8``), so at ``budget_steps=6`` it never
    entered and returned the 0 V command it started on: ``volts_max_abs`` and
    ``dm_phase_rms_rad`` both read 0.  The contract is therefore that an arm
    *drives* the mirror and spends its budget on real looks -- not that it hits
    the step count exactly: one call of the budget is the start frame's look,
    which is not a paid command, so a blind arm can legitimately end one call
    short (it does not command what it cannot afford to re-measure).
    """
    arm = {a.name: a for a in default_baselines(baseline_cfg)}[name]
    out = ArmRunner(env).run(arm, split="test", seed=0, limit=1)
    row = out["rows"][0]
    assert row["calls"] >= int(baseline_cfg.budget_steps) - 1, (name, row["calls"])
    assert row["volts_max_abs"] > 0.0, (name, row["volts_max_abs"])
    assert row["dm_phase_rms_rad"] > 0.0, (name, row["dm_phase_rms_rad"])


def test_iters_to_strehl_is_null_when_the_band_is_never_reached(env: TaskBEnv) -> None:
    """Issue ③: a Strehl miss is ``None`` (JSON ``null``), not a saturated step."""
    from ml.jepa.bench.runner_b import _fill_step_strehl, iters_to_strehl

    scenario = env.select("test")[0]
    env.reset(scenario)
    T0 = env.codec().coeffs_of(env.truth())
    result = drive(env, policy=lambda obs, t: T0 if t == 0 else np.zeros(env.codec().n_modes), budget=3)
    history = _fill_step_strehl(env, scenario, result.history)
    truth = env.score()
    truth["start_strehl"] = env.strehl_for(scenario, start=True)
    # A flat-volts start never reaches a high band: a miss, not a saturated step.
    assert iters_to_strehl(history, truth, 0.99) is None
    assert iters_to_strehl(list(history), truth, 1.01) is None
    # Every stamped step carries a real truth Strehl, and a band the run reaches
    # is reported as the *paid* step that crossed it (never the free start).
    assert all(h.strehl is not None for h in history)
    start = float(history[0].strehl)
    paid = [float(h.strehl) for h in history[1:]]
    band = max(paid)
    if band > start + 1e-12:
        crossing = next(
            i for i, h in enumerate(history) if i > 0 and float(h.strehl) >= band - 1e-9
        )
        assert iters_to_strehl(history, truth, band - 1e-9) == crossing
        assert crossing > 0  # never the free reset frame
    else:
        # A one-mode probe ramp can miss the optimum on a noisy frame: the run
        # then never rises, and every band above its best is a miss.
        assert iters_to_strehl(history, truth, band + 1e-9) is None
    assert iters_to_strehl(history, truth, band + 1e-9) is None


def test_run_task_b_cli_smoke(env: TaskBEnv, tmp_path) -> None:
    """The CLI runs end-to-end on the CPU with the tiny config."""
    from ml.jepa.bench.arms_b import ArmsBConfig

    from scripts.ml.jepa.run_task_b import run

    out = run(
        seed=0,
        arms=["B0_flat", "B3_acjepa"],
        device="cpu",
        split="test",
        limit=1,
        run_id="cli_smoke",
        root=tmp_path,
        baseline_cfg=BaselinesBConfig(budget_steps=3),
        arms_cfg=ArmsBConfig(
            budget_steps=3, rollouts=3, rollout_steps=2, epochs=1,
            planning_candidates=2, device="cpu",
        ),
    )
    assert out.is_dir()
    manifest = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert manifest["split_sha256"]
    assert manifest["arms"] == ["B0_flat", "B3_acjepa"]
    assert (out / "report.md").exists()
    assert (out / "rows.csv").exists()
    # A second run never overwrites the first.
    with pytest.raises(FileExistsError):
        run(seed=0, arms=["B0_flat"], device="cpu", split="test", limit=1,
            run_id="cli_smoke", root=tmp_path, baseline_cfg=BaselinesBConfig())
