"""Baseline controllers for task A: flat, Gerchberg-Saxton, SPGD.

Each arm implements :class:`ml.jepa.bench.runner_a.TaskAArm` (``name``,
``prepare``, ``solve``); the runner owns the per-scenario loop, the budget trace
and the frozen metric call.  No arm ever sees a teacher label.

Analytic propagation conventions (copied from ``Sim2f.field`` so the analytic
GS model and the twin cannot disagree about pixels):

* the pupil sample is ``(grid, grid)``, optical axis at the array centre;
* it is zero-padded to ``fft_n`` with ``pad_lo = (fft_n - grid) // 2``;
* the transform is ``fftshift(fft2(ifftshift(.), norm="ortho"))``;
* the camera frame is the centre ``ccd_px x ccd_px`` window of ``|field|**2``;
* the incident amplitude is ``Sim2f.nominal_illumination`` (the twin's own
  profile, not a uniform disc).

The ideal twin has no panel/LUT stage, so a GS iteration is
``A -> focal -> A_target * exp(i*angle) -> pupil -> A * exp(i*phase)`` and the
command phase entering ``Sim2f.forward`` is exactly the one GS returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from torch import Tensor

from ml.jepa.bench.evaluator import BudgetedEvaluator
from ml.jepa.bench.runner_a import ArmResult, frame_objective


def _pad(sim: Any, pupil: np.ndarray) -> tuple[np.ndarray, int]:
    pad = sim.fft_n - sim.grid
    lo = pad // 2
    return pupil, lo


def pupil_to_focal(sim: Any, pupil: np.ndarray) -> np.ndarray:
    """Pupil field ``(grid, grid)`` complex -> focal field ``(fft_n, fft_n)``."""
    _, lo = _pad(sim, pupil)
    pad = sim.fft_n - sim.grid
    u = np.pad(pupil, ((lo, pad - lo), (lo, pad - lo)))
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u), norm="ortho"))


def focal_to_pupil(sim: Any, focal: np.ndarray) -> np.ndarray:
    """Focal field ``(fft_n, fft_n)`` -> pupil field ``(grid, grid)``."""
    grid, fft_n = sim.grid, sim.fft_n
    lo = (fft_n - grid) // 2
    u = np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(focal), norm="ortho"))
    return u[lo : lo + grid, lo : lo + grid]


def camera_window(sim: Any) -> tuple[slice, slice]:
    """Centre ``ccd_px`` window of the ``fft_n`` focal grid."""
    lo = sim.fft_n // 2 - sim.ccd_px // 2
    return slice(lo, lo + sim.ccd_px), slice(lo, lo + sim.ccd_px)


def bench_amplitude(sim: Any) -> np.ndarray:
    """Incident amplitude on the pupil grid (twin's ``nominal_illumination``)."""
    ill = sim.nominal_illumination
    if ill is None:
        mask = sim.pupil_mask.detach().cpu().numpy()[0, 0] > 0
        return mask.astype(np.float32)
    return np.asarray(ill.detach().cpu().numpy()[0, 0], np.float32)


def flat_phase(sim: Any) -> np.ndarray:
    return np.zeros((sim.grid, sim.grid), np.float32)


@dataclass
class FlatArm:
    """Zero phase: the floor every arm has to beat."""

    name: str = "A0_flat"

    def prepare(self, env: Any, *, seed: int) -> None:  # noqa: D102 - protocol
        return None

    def solve(self, scenario: Any, env: Any, *, seed: int) -> ArmResult:  # noqa: D102
        phase = flat_phase(env.sim)
        return ArmResult(phase=phase, frame=env.frames(phase)[0, 0].numpy())


@dataclass(frozen=True)
class GsConfig:
    iterations: int = 60


@dataclass
class GerchbergSaxtonArm:
    """Alternating projection between the pupil plane and the requested shape.

    One iteration is charged two forward propagations, which is what the twin's
    diffusion/intensity pair would cost; the analytic FFT is used so GS itself is
    exact and fast, and the returned phase is then scored by the *twin* like
    every other arm's.

    Outside the camera window the focal amplitude is left at its previous value
    (textbook GS), i.e. light is not forced to vanish outside the requested
    shape -- the objective the teacher uses does not punish it either.
    """

    cfg: GsConfig = field(default_factory=GsConfig)
    name: str = "A1_gs"
    def prepare(self, env: Any, *, seed: int) -> None:  # noqa: D102
        return None

    def solve(self, scenario: Any, env: Any, *, seed: int) -> ArmResult:  # noqa: D102
        sim = env.sim
        amp = bench_amplitude(sim)
        phase = np.zeros((sim.grid, sim.grid), np.float32)
        wanted = np.sqrt(np.asarray(scenario.target, np.float64))
        ys, xs = camera_window(sim)
        for _ in range(int(self.cfg.iterations)):
            focal = pupil_to_focal(sim, amp * np.exp(1j * phase))
            focal_amp = np.abs(focal)
            # Energy-conserving amplitude replacement: scale the requested
            # amplitude to the current focal energy so Parseval stays intact
            # (textbook GS); outside the camera window the target is zero.
            target_amp = np.zeros_like(focal_amp)
            target_amp[ys, xs] = wanted
            scale = focal_amp.sum() / max(target_amp.sum(), 1e-12)
            focal_amp = scale * target_amp
            back = focal_to_pupil(sim, focal_amp * np.exp(1j * np.angle(focal)))
            phase = np.angle(back).astype(np.float32)
        phase = phase * (amp > 0)
        frame = env.frames(phase)[0, 0].numpy()
        return ArmResult(phase=phase, frame=frame, info={"iterations": int(self.cfg.iterations)})


@dataclass(frozen=True)
class SpgdConfig:
    steps: int = 40
    amplitude_rad: float = 0.6
    gain: float = 0.35
    zernike_modes: int = 12


@dataclass
class SpgdArm:
    """Model-free SPGD in a Noll 2..N+1 Zernike subspace.

    One iteration costs two forward evaluations (the +/- pair) plus one initial
    evaluation, so ``2 * steps + 1`` in total.  The Zernike subspace is declared
    because per-pixel SPGD with the same evaluation count is a different
    experiment: it needs orders of magnitude more steps to move a comparable
    number of degrees of freedom.
    """

    cfg: SpgdConfig = field(default_factory=SpgdConfig)
    name: str = "A2_spgd"

    def prepare(self, env: Any, *, seed: int) -> None:  # noqa: D102
        self.basis = (
            env.sim.zernike_basis(self.cfg.zernike_modes).detach().cpu().numpy().astype(np.float32)
        )
        self.mask = env.sim.pupil_mask.detach().cpu().numpy()[0, 0] > 0

    def solve(self, scenario: Any, env: Any, *, seed: int) -> ArmResult:  # noqa: D102
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        import torch

        target = torch.as_tensor(scenario.target, dtype=torch.float32).view(
            1, 1, *np.shape(scenario.target)
        )
        support = torch.as_tensor(scenario.support, dtype=torch.float32).view(
            1, 1, *np.shape(scenario.support)
        )
        objective = frame_objective(target, support)
        evaluator = BudgetedEvaluator(env.frames, cap=2 * int(cfg.steps) + 1)

        def phase_of(c: np.ndarray) -> np.ndarray:
            p = np.tensordot(c, self.basis, axes=(0, 0)).astype(np.float32)
            return p * self.mask

        coeff = np.zeros(cfg.zernike_modes, np.float32)
        best_value = float(evaluator.score(phase_of(coeff), objective, kind="spgd_init")[0])
        best_coeff = coeff.copy()
        history = [best_value]
        for _ in range(int(cfg.steps)):
            delta = rng.choice([-1.0, 1.0], size=cfg.zernike_modes).astype(np.float32)
            pair = np.stack(
                [
                    phase_of(coeff + cfg.amplitude_rad * delta),
                    phase_of(coeff - cfg.amplitude_rad * delta),
                ]
            )
            scores = evaluator.score(pair, objective, kind="spgd_pair")
            d_pos, d_neg = float(scores[0]), float(scores[1])
            coeff = coeff + cfg.gain * (d_pos - d_neg) / max(cfg.amplitude_rad, 1e-6) * delta
            value = 0.5 * (d_pos + d_neg)
            history.append(value)
            if value > best_value:
                best_value, best_coeff = value, coeff.copy()
        phase = phase_of(best_coeff)
        frame = env.frames(phase)[0, 0].numpy()
        return ArmResult(
            phase=phase,
            frame=frame,
            info={
                "evals": int(evaluator.calls),
                "objective_start": float(history[0]),
                "objective_best": float(best_value),
                "objective_end": float(history[-1]),
            },
        )
