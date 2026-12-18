"""CPU smoke tests for the task-A learning arms (A4, A5, A6 and the ablations).

These tests lock the *mechanism* of the learning arms, not any benchmark
number:

* every arm implements the ``TaskAArm`` protocol and only reads what the
  protocol allows it to read (no teacher phase reaches an encoder, and
  ``solve`` never touches a test label);
* the ablations are structural -- dropping the EMA encoder, dropping the action
  conditioning and dropping the Zernike action basis each change what the
  module can see, so they cannot be no-ops;
* the closed-loop arm reports a real ``iters_to_threshold`` / budget count.

The bench is built tiny (``grid=64``, ``ccd_px=64``, one train one val one test
scenario per cell) so the whole file runs on the CPU in seconds and never
touches ``data/debug/jepa/task_a_data``.  No file is written outside the
pytest ``tmp_path``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ml.jepa.bench import arms_a
from ml.jepa.bench.arms_a import (
    ACTION_MODES,
    ARM_NAMES,
    ArmsAConfig,
    JepaWorldModelArm,
    build_arm,
)
from ml.jepa.bench.runner_a import ArmRunner, split_digest
from ml.jepa.bench.task_a import TaskAConfig, TaskAEnv


@pytest.fixture(scope="module")
def env() -> TaskAEnv:
    """Tiny frozen bench: a handful of train / val / test scenarios at 64 px.

    ``grid=ccd_px=64`` keeps the twin (and the U-Net's 2**depth stride) valid;
    ``n_train=4`` leaves room for the snapshot of train rows the env hands to
    validation, so every split is non-empty without pulling in the real table.
    """
    cfg = TaskAConfig(seed=0, grid=64, ccd_px=64, n_train=4, n_test=1)
    return TaskAEnv(cfg, device="cpu")


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> ArmsAConfig:
    return ArmsAConfig(
        seed=0,
        device="cpu",
        unet_steps=2,
        unet_batch=2,
        unet_width=8,
        unet_depth=3,
        unet_val_every=1,
        ijepa_steps=2,
        ijepa_batch=2,
        ijepa_embed=32,
        ijepa_depth=1,
        ijepa_heads=2,
        probe_epochs=1,
        ac_steps=2,
        ac_batch=2,
        ac_rollout=2,
        mpc_rounds=2,
        mpc_candidates=8,
        close_loop_iters=2,
        eval_batch=2,
        label_cache=str(tmp_path_factory.mktemp("labels") / "none.npz"),
    )


def test_arm_names_are_the_frozen_protocol_set() -> None:
    assert ARM_NAMES == (
        "A4_supervised_unet",
        "A5_jepa_probe",
        "A6_jepa_world_model",
        "A6_ablate_ema",
        "A6_ablate_action",
        "A6_ablate_physical_prior",
    )
    for name in ARM_NAMES:
        assert build_arm(name, ArmsAConfig()).name == name


def test_unknown_arm_is_rejected(config: ArmsAConfig) -> None:
    with pytest.raises(ValueError):
        build_arm("A9_nope", config)


def test_probe_reads_no_piston_or_tilt() -> None:
    assert 1 not in arms_a.MODE_INDICES
    assert 2 not in arms_a.MODE_INDICES
    assert 3 not in arms_a.MODE_INDICES
    assert len(arms_a.MODE_INDICES) == 14


@pytest.mark.parametrize("arm_name", ["A4_supervised_unet", "A5_jepa_probe"])
def test_open_loop_arms_produce_a_valid_row(
    env: TaskAEnv, config: ArmsAConfig, arm_name: str
) -> None:
    arm = build_arm(arm_name, config)
    arm.prepare(env, seed=0)
    scenario = env.select("test")[0]
    result = arm.solve(scenario, env, seed=1)
    assert result.phase.shape == (env.sim.grid, env.sim.grid)
    assert np.isfinite(result.phase).all()
    assert result.frame.shape == (env.sim.ccd_px, env.sim.ccd_px)
    assert np.isfinite(result.frame).all()
    # A4 must be trained on labels; A5 must have a frozen probe.
    if arm_name == "A4_supervised_unet":
        assert arm.net is not None
        assert "val_mse" in result.info
    else:
        assert arm.probe is not None
        # The encoder must not learn after pretraining; only the probe head may.
        assert all(
            not p.requires_grad for p in arm.probe.encoder.parameters()
        )
        assert any(p.requires_grad for p in arm.probe.head.parameters())
        # Reconstructed command must stay a beam-shaping phase, not an
        # unclipped probe extrapolation (which previously hit ~2e3 rad RMS).
        assert float(np.sqrt((result.phase**2).mean())) < 20.0
        # It reads the scenario's own input, not a constant frame.
        assert not np.allclose(result.phase, 0.0)


@pytest.mark.parametrize(
    "arm_name",
    ["A6_jepa_world_model", "A6_ablate_ema", "A6_ablate_action", "A6_ablate_physical_prior"],
)
def test_world_model_arm_reports_threshold_and_budget(
    env: TaskAEnv, config: ArmsAConfig, arm_name: str
) -> None:
    arm = build_arm(arm_name, config)
    assert isinstance(arm, JepaWorldModelArm)
    arm.prepare(env, seed=0)
    scenario = env.select("test")[0]
    result = arm.solve(scenario, env, seed=1)
    info = result.info
    for key in (
        "iters_to_threshold",
        "final_shape_sum_delta",
        "teacher_ref_pred",
        "threshold_pred",
        "eval_calls",
    ):
        assert key in info, key
    assert np.isfinite(info["final_shape_sum_delta"])
    assert np.isfinite(info["teacher_ref_pred"])
    # The threshold is 0.9 of the predicted teacher level, as frozen.
    assert info["threshold_pred"] == pytest.approx(0.9 * info["teacher_ref_pred"])
    # Every real evaluation is paid for through the BudgetedEvaluator.
    assert 1.0 <= info["eval_calls"] <= float(config.close_loop_iters) + 2


def test_ablations_change_what_the_module_can_see(config: ArmsAConfig) -> None:
    encoder = arms_a._encoder_config(config, image_size=64)
    full = arms_a._TransitionModel(config, encoder, action_dim=ACTION_MODES)
    no_ema = arms_a._TransitionModel(
        replace(config, ema_target=False), encoder, action_dim=ACTION_MODES
    )
    no_action = arms_a._TransitionModel(
        replace(config, action_conditioning=False), encoder, action_dim=ACTION_MODES
    )

    # EMA ablated: there is no target encoder to update or to read.
    assert full.core.target_encoder is not None and full.use_ema
    assert no_ema.core.target_encoder is None and not no_ema.use_ema
    no_ema.update_target()  # must be a no-op, not an AttributeError

    # Action ablated: two different actions must give the same prediction.
    frames = torch.rand(2, 2, 64, 64)
    a = torch.randn(2, ACTION_MODES)
    b = torch.randn(2, ACTION_MODES)
    with torch.no_grad():
        latent = no_action.encode(frames)
        p_a = no_action.predict(latent, a)
        p_b = no_action.predict(latent, b)
    assert torch.allclose(p_a, p_b), "action-free model still reacts to the action"

    # Action basis: the prior is a Zernike subspace, its absence is not.
    tiny = TaskAEnv(TaskAConfig(seed=0, grid=64, ccd_px=64, n_train=4, n_test=1), device="cpu")
    prior = arms_a._action_basis(tiny, replace(config, physical_prior=True))
    raw = arms_a._action_basis(tiny, replace(config, physical_prior=False))
    assert prior.shape == raw.shape == (ACTION_MODES, 64, 64)
    assert np.count_nonzero(prior[:, 0, 0]) == 0, "Zernike basis must vanish off the disc"
    assert np.count_nonzero(raw) == ACTION_MODES, "raw basis is one pixel per action"


def test_runner_row_carries_no_test_label_reference(env: TaskAEnv, config: ArmsAConfig) -> None:
    """A test row must not expose a teacher phase, only the arm's own numbers."""
    arm = build_arm("A6_jepa_world_model", config)
    rows = env.select("test")
    result = ArmRunner(env=env).run(arm, split="test", seed=0)
    assert result["split_sha256"] == split_digest(rows)
    row = result["rows"][0]
    # Runner-owned columns plus the arm's scalar info; no label array anywhere.
    for forbidden in ("phases", "intensities", "teacher_phase", "label"):
        assert forbidden not in row
    assert "shape_sum_delta" in row


def test_teacher_reference_is_a_train_family_mean_not_age_label() -> None:
    """The closed-loop reference comes from train+val labels and the baseline."""
    rows = [
        SimpleNamespace(family="disc", index=0),
        SimpleNamespace(family="disc", index=1),
        SimpleNamespace(family="ring", index=2),
    ]
    targets = np.zeros((3, 8, 8), np.float32)
    y = np.asarray([-0.4, -0.2, 0.1], np.float32)
    ref = arms_a._TeacherReference()
    ref.fit(rows, targets, y)
    assert ref.n_fit == 3
    assert ref.predict(rows[0]) == pytest.approx(-0.3)
    assert ref.predict(rows[2]) == pytest.approx(0.1)
    # An unseen family falls back to the overall train mean, not to a test value.
    assert ref.predict(SimpleNamespace(family="unknown", index=99)) == pytest.approx(y.mean())


def test_teacher_reference_reads_frozen_baseline_without_labels(tmp_path) -> None:
    """The baseline attach is a plain JSON read of the frozen A3_teacher rows."""
    run = tmp_path / "task_a_baseline"
    run.mkdir()
    blob = {
        "arms": {
            "A3_teacher300": {
                "rows": [
                    {"family": "disc", "shape_sum_delta": -0.15},
                    {"family": "disc", "shape_sum_delta": -0.17},
                    {"family": "ring", "shape_sum_delta": -0.11},
                ]
            }
        }
    }
    (run / "baseline_metrics.json").write_text(json.dumps(blob), encoding="utf-8")
    ref = arms_a._TeacherReference()
    ref.fit([SimpleNamespace(family="disc", index=0)], np.zeros((1, 4, 4), np.float32), np.zeros(1))
    ref.attach_baseline(tmp_path)
    assert ref.baseline["disc"] == pytest.approx(-0.16)
    info = ref.info(SimpleNamespace(family="disc", index=0))
    assert info["teacher_ref_baseline_delta"] == pytest.approx(-0.16)
    assert info["teacher_ref_source"] == 1.0
