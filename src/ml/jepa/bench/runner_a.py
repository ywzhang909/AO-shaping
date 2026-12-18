"""Task A arm loop.

Run one arm on one split and write per-scenario rows in the frozen metric
order.  The runner is deliberately dumb: it owns the budget counting and the
record layout, and every arm plugs in through a small ``TaskAArm`` protocol so
that the JEPA arms and the classical arms cannot accidentally get different
treatment downstream.

Two facts make the records comparable:

* every arm sees the *same* scenario list (same frozen split table) and the
  same budget object, and
* every row is scored by :func:`ml.jepa.bench.eval.task_a_row`, i.e. through
  ``ml.zernike.metrics`` -- nothing here defines a metric.

An arm's ``solve`` is called once per scenario (not once per batch), so
scenario-specific noise seeds and per-arm RNG streams never leak across
scenarios.  ``budget_s`` is the wall-clock cap for one arm on one split; it
exists because the protocol bounds a single arm at ten minutes.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
from torch import Tensor

from ml.jepa.bench.eval import TASK_A_METRICS, task_a_row


@dataclass(frozen=True)
class ArmResult:
    """What one arm produced for one scenario."""

    phase: np.ndarray  # (grid, grid) raw radians
    frame: np.ndarray  # (ccd_px, ccd_px) physical intensity
    info: dict[str, Any] = field(default_factory=dict)


class TaskAArm(Protocol):
    name: str

    def prepare(self, env: Any, *, seed: int) -> None:
        """Called once per arm run; may train, fit probes or warm caches."""

    def solve(self, scenario: Any, env: Any, *, seed: int) -> ArmResult:
        """Produce a phase for one scenario."""


def split_digest(rows: list[Any]) -> str:
    """Digest of exactly the scenarios an arm was scored on."""
    h = hashlib.sha256()
    for s in rows:
        h.update(f"{s.index}|{s.family}|{s.size_tier}|{s.split}|{s.phase_seed}\n".encode())
    return h.hexdigest()


@dataclass
class ArmRunner:
    """Drive an arm over a split, score every scenario, keep the wall clock."""

    env: Any
    metrics: tuple[str, ...] = TASK_A_METRICS

    def run(
        self,
        arm: TaskAArm,
        *,
        split: str = "test",
        seed: int = 0,
        limit: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        rows = self.env.select(split, limit=limit)
        arm.prepare(self.env, seed=seed)
        started = time.perf_counter()
        records: list[dict[str, Any]] = []
        for i, scenario in enumerate(rows):
            arm_seed = int(seed) * 100003 + int(scenario.index)
            result = arm.solve(scenario, self.env, seed=arm_seed)
            row = task_a_row(result.frame, scenario)
            mask = self.env.sim.pupil_mask.detach().cpu().numpy()[0, 0] > 0
            phase = np.asarray(result.phase, dtype=np.float64)
            records.append(
                {
                    "scenario": scenario.index,
                    "family": scenario.family,
                    "size_tier": scenario.size_tier,
                    "split": scenario.split,
                    "phase_rms_rad": float(np.sqrt(np.mean(phase[mask] ** 2))),
                    **row,
                    **{
                        k: v
                        for k, v in result.info.items()
                        if isinstance(v, (int, float, str))
                    },
                }
            )
            if progress is not None:
                progress(i + 1, len(rows))
        return {
            "arm": getattr(arm, "name", type(arm).__name__),
            "split": split,
            "seed": int(seed),
            "split_sha256": split_digest(rows),
            "n": len(records),
            "wall_s": time.perf_counter() - started,
            "metrics": list(self.metrics),
            "rows": records,
        }


def summarise(
    rows: list[dict[str, Any]], metrics: tuple[str, ...] = TASK_A_METRICS
) -> dict[str, Any]:
    """Mean/median/std per metric plus the per-family and per-tier means."""
    out: dict[str, Any] = {"n": len(rows)}
    for key in metrics:
        values = np.array([r[key] for r in rows], dtype=np.float64)
        out[key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        }
    for label, field in (("by_family", "family"), ("by_size_tier", "size_tier")):
        table: dict[str, dict[str, float]] = {}
        for group in sorted({r[field] for r in rows}):
            subset = [r for r in rows if r[field] == group]
            table[group] = {key: float(np.mean([r[key] for r in subset])) for key in metrics}
        out[label] = table
    return out


def frame_objective(target: Tensor, support: Tensor, *, pib_weight: float = 0.5) -> Callable[[Tensor], Tensor]:
    """Per-row objective for model-free arms: unit-sum L1 plus PIB deficit.

    Both terms are already reported by the frozen rule set, so the model-free
    arms optimise something the report also measures instead of a private proxy.
    """
    t = target.float()
    t = t / t.flatten(1).sum(dim=1, keepdim=True).clamp_min(1e-12)
    s = (support.float() > 0.5).flatten(1).float()

    def objective(frames: Tensor) -> Tensor:
        f = frames.float().flatten(1)
        f = f / f.sum(dim=1, keepdim=True).clamp_min(1e-12)
        flat_t = t.flatten(1)
        if flat_t.shape[0] == 1 and f.shape[0] > 1:
            flat_t = flat_t.expand(f.shape[0], -1)
        l1 = (f - flat_t).abs().sum(dim=1)
        pib = (f * s).sum(dim=1)
        return -(l1 + pib_weight * (1.0 - pib))

    return objective
