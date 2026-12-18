"""Task B arms B3 (action-JEPA) and B4 (no-action ablation).

Both arms are *learned controllers*: they train a small latent world model on
the ``train`` split of the frozen Task B list and then run a real closed loop on
whatever scenario the runner hands them.  They never see a truth phase, a
turbulence screen or a Strehl: the only state they are given is the
:class:`~ml.jepa.bench.task_b.Observation` produced by the environment, and the
only scalar reward they optimise is the observation's own ``objective``.

The two arms differ in exactly one thing -- whether the world model is
conditioned on the action -- which is what makes B4 an ablation of B3 rather
than a second baseline:

* ``B3_acjepa``  : ``ActionJEPA`` (encoder + action-conditioned predictor),
  trained on ``(frame_t, coeffs_t, frame_{t+1})`` rollouts, used to *imagine*
  candidate action sequences and pick the sequence whose predicted latent is
  closest to a good latent.
* ``B4_ablation_no_action`` : the same encoder and the same data, but the
  predictor is fed a zero action, so it can only model "the frame changes over
  time" and every candidate sequence must be told apart by the encoder geometry
  alone.  If B4 matches B3 the action conditioning is doing no work.

Planning target (the "goal latent")
-----------------------------------
A latent-space controller needs a latent that belongs to a *good* frame, and a
controller may not build one from truth.  It builds it from real sensor frames
instead: during ``prepare`` the arm rolls the model-free zoo of random commands
on the ``train`` split, scores every resulting frame by its own ``objective``
and keeps the mean latent of the best-scoring frames.  That is a legitimate
offline use of sensor data (no truth, no scenario of the test split), and it is
how the policy knows what "focused" looks like in latent space.

Compute budget
--------------
Planning is done in latent space only; a real call is spent for the frame that
seeds the plan and for each executed step.  ``planning_candidates`` rollouts per
step, each ``planning_horizon`` long, cost no sensor calls -- the physics forward
runs one per executed action, exactly like the model-free baselines.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ml.jepa.acjepa import ActionJEPA
from ml.jepa.bench.baselines_b import _CallBudget, _Trajectory, _coeffs_bounds
from ml.jepa.bench.runner_b import DEFAULT_BUDGET_STEPS, ArmResult
from ml.jepa.bench.task_b import Observation, TaskBEnv
from ml.jepa.config import ActionJepaConfig, EncoderConfig

#: The latent model sees a fixed 128x128 square: the observation is 64x64, so it
#: is nearest-neighbour upsampled.  Upsampling (rather than shrinking the encoder
#: grid) keeps ``EncoderConfig``'s default and the model comparable with the
#: rest of the hand-written JEPA family.
MODEL_SIZE = 128

#: Rollouts on the ``train`` split used to fit the world model.  A rollout is a
#: few random commands applied to a flat start, which costs real forwards in the
#: simulator but no *scenario's* test-time budget.
DEFAULT_TRAIN_ROLLOUTS = 96
DEFAULT_ROLLOUT_STEPS = 4


@dataclass
class ArmsBConfig:
    """Hyper-parameters of the two learned arms (the ablation shares them all)."""

    budget_steps: int = DEFAULT_BUDGET_STEPS
    #: Random commands per training rollout and how many rollouts to build.
    rollouts: int = DEFAULT_TRAIN_ROLLOUTS
    rollout_steps: int = DEFAULT_ROLLOUT_STEPS
    #: Optimisation of the transition model.
    epochs: int = 12
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    #: Candidate action sequences drawn per closed-loop step and their horizon.
    planning_candidates: int = 32
    planning_horizon: int = 2  # one action per latent step
    #: Std of the per-mode coefficient increment a candidate sequence proposes.
    proposal_sigma: float = 0.45
    #: Frames (best by own ``objective``) averaged into the goal latent.
    goal_frames: int = 8
    #: Trainer seed offset, so B3 and B4 draw the same data and initialisation.
    train_seed: int = 7
    device: str = "auto"


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _encoder_config() -> EncoderConfig:
    return EncoderConfig(image_size=MODEL_SIZE, patch_size=8, in_channels=2)


def _to_model(frame: np.ndarray, device: torch.device) -> Tensor:
    """An observation -> ``(1, 2, 128, 128)`` model input.

    Accepts either the ``(2, 64, 64)`` observation frame (normalised primary
    channel + blurred channel) or a raw single-channel bench frame.
    """
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim == 3:
        t = torch.as_tensor(np.ascontiguousarray(arr), device=device)[None]
    elif arr.ndim == 2:
        t = torch.as_tensor(np.ascontiguousarray(arr), device=device)[None, None]
    else:
        raise ValueError(f"frame must be 2-D or (channels, H, W), got {arr.shape}")
    return torch.nn.functional.interpolate(t, size=(MODEL_SIZE, MODEL_SIZE), mode="nearest")


def _frame_channels(frame: np.ndarray) -> np.ndarray:
    """Observation of a raw bench frame: ``(2, H, W)`` normalised + blurred."""
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim == 3:
        return np.asarray(arr, dtype=np.float32)  # already an observation frame
    f = np.maximum(arr, 0.0)
    total = float(f.sum())
    norm = (f / total if total > 0 else f).astype(np.float32)
    k = int(4 * 1.0 + 1) | 1
    blurred = torch.nn.functional.avg_pool2d(
        torch.as_tensor(norm)[None, None], k, stride=1, padding=k // 2, count_include_pad=False
    )[0, 0].numpy().astype(np.float32)
    return np.stack([norm, blurred])


def _objective_of(frame: np.ndarray, grid: np.ndarray) -> float:
    """The target-region power fraction of a raw bench frame or observation."""
    f = np.asarray(frame, dtype=np.float64)
    if f.ndim == 3:
        f = f[0]
    total = float(f.sum())
    if total <= 0.0:
        return 0.0
    return float((f * grid).sum() / total)


class _WorldModel:
    """A trained ``ActionJEPA`` plus the thin glue the planner needs."""

    def __init__(self, cfg: ArmsBConfig, *, action_dim: int, use_action: bool,
                 device: torch.device) -> None:
        self.cfg = cfg
        self.use_action = bool(use_action)
        self.device = device
        self.net = ActionJEPA(
            ActionJepaConfig(encoder=_encoder_config(), action_dim=int(action_dim))
        ).to(device)
        self.action_dim = int(action_dim)
        self.train_wall_s = 0.0

    # ------------------------------------------------------------------ data
    def build_dataset(
        self, env: TaskBEnv, *, seed: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Random-command rollouts on the ``train`` split -> ``(f_t, a_t, f_next)``.

        The start state of each rollout is the environment's flat start, so the
        data covers the state distribution a controller actually sees: a
        disturbed frame, then a command and the frame it produces.
        """
        cfg = self.cfg
        rng = np.random.default_rng(int(seed))
        scenarios = env.select("train")
        if not scenarios:
            raise RuntimeError("task_b: the train split is empty, cannot fit a model")
        codec = env.codec()
        c_lo, c_hi = _coeffs_bounds(env)
        frames_t: list[np.ndarray] = []
        frames_n: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        for r in range(int(cfg.rollouts)):
            scenario = scenarios[r % len(scenarios)]
            env.reset(scenario)
            coeffs = np.zeros(codec.n_modes, dtype=np.float64)
            for _ in range(int(cfg.rollout_steps)):
                delta = rng.normal(size=codec.n_modes) * float(cfg.proposal_sigma)
                nxt = np.clip(coeffs + delta, c_lo, c_hi)
                before = env.render()
                after = env.frames(nxt)
                frames_t.append(before)
                frames_n.append(after)
                actions.append((nxt - coeffs).astype(np.float32))
                coeffs = nxt
        x = torch.stack([_to_model(_frame_channels(f), self.device)[0] for f in frames_t])
        y = torch.stack([_to_model(_frame_channels(f), self.device)[0] for f in frames_n])
        a = torch.as_tensor(np.asarray(actions, dtype=np.float32), device=self.device)
        if not self.use_action:
            a = torch.zeros_like(a)
        return x, a, y

    # ------------------------------------------------------------------ fit
    def fit(self, env: TaskBEnv, *, seed: int) -> dict[str, Any]:
        x, a, y = self.build_dataset(env, seed=seed)
        opt = torch.optim.AdamW(
            self.net.parameters(), lr=float(self.cfg.lr), weight_decay=float(self.cfg.weight_decay)
        )
        n = int(x.shape[0])
        bs = max(1, int(self.cfg.batch_size))
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        start = time.perf_counter()
        self.net.train()
        losses: list[float] = []
        for _ in range(int(self.cfg.epochs)):
            perm = torch.randperm(n, generator=gen).to(self.device)
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                out = self.net(x[idx], a[idx], y[idx])
                opt.zero_grad(set_to_none=True)
                out["total"].backward()
                opt.step()
                losses.append(float(out["total"].detach()))
            self.net.update_target()
        self.train_wall_s = time.perf_counter() - start
        self.net.eval()
        return {
            "pairs": n,
            "loss_first": losses[0] if losses else float("nan"),
            "loss_last": float(np.mean(losses[-max(1, len(losses) // max(1, int(self.cfg.epochs))):])),
            "train_wall_s": self.train_wall_s,
        }

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def latent(self, frames: Tensor) -> Tensor:
        """``(n, 2, 128, 128)`` frames -> ``(n, dim)`` latents."""
        return self.net.encode(frames)

    @torch.no_grad()
    def imagine(self, latent: Tensor, actions: Tensor) -> Tensor:
        """Latent after one action; ``latent`` ``(n, dim)``, ``actions`` ``(n, action_dim)``."""
        action = actions
        if not self.use_action:
            action = torch.zeros_like(actions)
        return self.net.predict_latent(latent, action)


def _goal_latent(
    model: _WorldModel, env: TaskBEnv, *, cfg: ArmsBConfig, rng: np.random.Generator
) -> tuple[Tensor, dict[str, Any]]:
    """Mean latent of the best-scoring real frames from random commands.

    Offline, on the ``train`` split: every frame is scored by its own
    ``objective``, so no truth enters the goal.
    """
    scenarios = env.select("train")
    codec = env.codec()
    c_lo, c_hi = _coeffs_bounds(env)
    scored: list[tuple[float, np.ndarray]] = []
    probes = max(int(cfg.goal_frames) * 3, 12)
    for i in range(probes):
        scenario = scenarios[i % len(scenarios)]
        env.reset(scenario)
        grid = env.objective_grid()
        coeffs = np.clip(
            np.zeros(codec.n_modes) + rng.normal(size=codec.n_modes) * float(cfg.proposal_sigma),
            c_lo,
            c_hi,
        )
        frame = env.frames(coeffs)
        scored.append((_objective_of(frame, grid), frame))
    scored.sort(key=lambda p: p[0], reverse=True)
    best = [f for _, f in scored[: int(cfg.goal_frames)]]
    stacked = torch.stack([_to_model(_frame_channels(f), model.device)[0] for f in best])
    z = model.latent(stacked).mean(dim=0, keepdim=True)
    return z, {"goal_objective": float(scored[0][0]) if scored else 0.0}


class _LatentPlannerArm:
    """Shared closed loop of B3 and B4; the subclass only flips ``use_action``."""

    name = "B3_acjepa"
    use_action = True

    def __init__(self, config: ArmsBConfig | None = None) -> None:
        self.cfg = config or ArmsBConfig()
        self.model: _WorldModel | None = None
        self.goal: Tensor | None = None
        self.fit_info: dict[str, Any] = {}

    def prepare(self, env: TaskBEnv, *, seed: int) -> None:
        if self.model is not None:
            return
        device = _resolve_device(self.cfg.device)
        codec = env.codec()
        self.model = _WorldModel(
            self.cfg, action_dim=codec.n_modes, use_action=self.use_action, device=device
        )
        train_seed = int(self.cfg.train_seed) + int(seed) * 0
        self.fit_info = self.model.fit(env, seed=train_seed)
        rng = np.random.default_rng(train_seed + 1)
        goal, goal_info = _goal_latent(self.model, env, cfg=self.cfg, rng=rng)
        self.goal = goal
        self.fit_info.update(goal_info)

    # ------------------------------------------------------------------ solve
    def solve(self, scenario: Any, env: TaskBEnv, *, seed: int) -> ArmResult:
        self.prepare(env, seed=seed)
        assert self.model is not None and self.goal is not None
        cfg = self.cfg
        model = self.model
        goal = self.goal
        rng = np.random.default_rng(int(seed) + 7919)
        codec = env.codec()
        c_lo, c_hi = _coeffs_bounds(env)
        n_modes = int(codec.n_modes)

        budget = _CallBudget(int(cfg.budget_steps))
        traj = _Trajectory()
        obs = env.reset(scenario)
        traj.add(obs)
        coeffs = np.zeros(n_modes, dtype=np.float64)
        best_coeffs = coeffs.copy()
        best = float(obs.objective)
        steps = 0
        while budget.left() > 0:
            # Grid search over candidate sequences: roll each one forward in
            # latent space and keep the step whose imagined latent is nearest the
            # goal latent *and* below the current one -- so the imagined horizon
            # is not thrown away after a single step.
            n_cand = max(1, int(cfg.planning_candidates))
            horizon = max(1, int(cfg.planning_horizon))
            base = torch.as_tensor(coeffs, dtype=torch.float32, device=model.device)[None]
            noise = torch.as_tensor(
                rng.normal(size=(n_cand, horizon, n_modes)) * float(cfg.proposal_sigma),
                dtype=torch.float32,
                device=model.device,
            )
            seq = torch.clamp(
                base[None] + torch.cumsum(noise, dim=1),
                torch.as_tensor(c_lo, dtype=torch.float32, device=model.device),
                torch.as_tensor(c_hi, dtype=torch.float32, device=model.device),
            )
            deltas = torch.diff(
                torch.cat([base[None].expand(n_cand, 1, n_modes), seq], dim=1), dim=1
            )
            # Roll each candidate sequence forward in latent space and score the
            # *best* step it reaches, so a horizon longer than one favours
            # sequences that keep improving instead of only looking one move ahead.
            with torch.no_grad():
                z0 = model.latent(_to_model(obs.frame, model.device))
                z_now = torch.linalg.vector_norm(z0 - goal, dim=-1)[0]
                z = z0.expand(n_cand, -1)
                per_step: list[Tensor] = []
                for k in range(horizon):
                    z = model.imagine(z, deltas[:, k, :])
                    per_step.append(torch.linalg.vector_norm(z - goal, dim=-1))
                score = torch.stack(per_step, dim=1)  # (n_cand, horizon)
            # Prefer a step that is imagined better than staying put; among those
            # the earliest one, so the plan keeps re-anchoring on real frames.
            flat = score.flatten()
            improved = flat < z_now
            if bool(improved.any()):
                masked = torch.where(improved, flat, torch.full_like(flat, float("inf")))
                pick = int(torch.argmin(masked).item())
            else:
                pick = int(torch.argmin(flat).item())
            cand, k_step = divmod(pick, horizon)
            nxt = seq[cand, k_step].detach().cpu().numpy().astype(np.float64)
            if budget.left() <= 0:
                break
            obs = traj.add(env.step(nxt).observation)
            budget.spend()
            steps += 1
            coeffs = nxt
            j = float(obs.objective)
            if j > best:
                best, best_coeffs = j, coeffs.copy()
        # Commit to the *best* command found, not the last one explored: the
        # planner keeps drawing candidates after it has found a good point, and
        # returning ``env.volts`` (the last ``env.step``) reported a command whose
        # objective was far below the arm's own ``best_objective`` (measured on a
        # smoke run: best 0.0282 but final 0.0138, so the scoreboard read a
        # random walk's tail instead of the search's answer).
        best_volts = codec.volts_for(np.clip(best_coeffs, c_lo, c_hi))
        return traj.result(
            env,
            {
                "arm": self.name,
                "use_action": bool(self.use_action),
                "budget": int(cfg.budget_steps),
                "steps": int(steps),
                "best_objective": float(best),
                "best_coeffs_rms": float(np.sqrt(np.mean(np.square(best_coeffs)))),
                **{k: v for k, v in self.fit_info.items() if isinstance(v, (int, float))},
            },
            volts=best_volts,
        )


class AcJepaArm(_LatentPlannerArm):
    """B3: action-conditioned latent planning (``ActionJEPA``)."""

    name = "B3_acjepa"
    use_action = True


class NoActionAblationArm(_LatentPlannerArm):
    """B4: identical pipeline with the action input zeroed (ablation of B3)."""

    name = "B4_ablation_no_action"
    use_action = False


def default_arms(config: ArmsBConfig | None = None) -> list[Any]:
    """The two learned arms, ready for :class:`~ml.jepa.bench.runner_b.ArmRunner`."""
    cfg = config or ArmsBConfig()
    return [AcJepaArm(cfg), NoActionAblationArm(cfg)]
