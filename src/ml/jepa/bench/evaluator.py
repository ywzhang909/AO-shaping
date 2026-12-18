"""The one place a frame is paid for.

Every arm observes the bench only through :class:`Evaluator`.  That single
choke point is what makes "same budget" mean the same thing across arms: a
budget is counted in *forward calls*, not in wall clock, and the evaluator
records each call together with the frame it produced so the trace can be
replayed later without touching the physics again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class Budget:
    """Frozen call budgets per phase.

    ``open_loop`` is the teacher label cost; every arm's total is
    ``open_loop + closed_loop`` and the ``matched`` pair is what the report
    compares.  ``optimiser`` is extra only for arms whose controller itself
    needs forward passes (GS, teacher refinement).
    """

    open_loop: int
    closed_loop: int
    optimiser: int = 0
    ref_steps: int = 200

    @property
    def total(self) -> int:
        return self.open_loop + self.closed_loop + self.optimiser

    def matched_with(self, other: "Budget") -> "Budget":
        """Widen both sides to the same total (documented in the report)."""
        common = max(self.total, other.total)
        extra = common - self.total
        return Budget(
            open_loop=self.open_loop + extra,
            closed_loop=self.closed_loop,
            optimiser=self.optimiser,
            ref_steps=max(self.ref_steps, other.ref_steps),
        )


@dataclass
class CallRecord:
    kind: str
    n: int
    detail: dict[str, Any] = field(default_factory=dict)


class Evaluator:
    """Counted, optional-traced access to the bench forward model."""

    def __init__(
        self,
        forward: Callable[[np.ndarray], Tensor],
        *,
        trace: bool = False,
        store_frames: bool = False,
    ) -> None:
        self._forward = forward
        self.trace = trace
        self.store_frames = store_frames
        self.calls = 0
        self.records: list[CallRecord] = []
        self.frames: list[np.ndarray] = []

    # ---------------------------------------------------------------- helpers
    def _run(self, phases: np.ndarray | Tensor, kind: str, detail: dict[str, Any]) -> tuple[Tensor, Tensor]:
        p = torch.as_tensor(phases, dtype=torch.float32)
        if p.ndim == 2:
            p = p.unsqueeze(0)
        n = int(p.shape[0])
        frames = self._forward(p)
        from ml.jepa.bench.eval import reliability_sigma

        sigma = reliability_sigma(frames)
        self.calls += n
        if self.trace:
            self.records.append(CallRecord(kind=kind, n=n, detail=dict(detail)))
        if self.store_frames:
            self.frames.append(frames.detach().cpu().numpy())
        return frames, sigma

    # ------------------------------------------------------------------- API
    def probe(self, phases: np.ndarray | Tensor, *, kind: str = "probe", **detail: Any) -> tuple[Tensor, Tensor]:
        """One forward pass; returns ``(frames, reliability_sigma)``."""
        return self._run(phases, kind, detail)

    def score(self, phases: np.ndarray | Tensor, objective: Callable[[Tensor], Tensor], *, kind: str = "score", **detail: Any) -> Tensor:
        """One forward pass mapped to a scalar objective per row (bigger is better)."""
        frames, _ = self._run(phases, kind, detail)
        return objective(frames)

    def reset(self) -> None:
        self.calls = 0
        self.records.clear()
        self.frames.clear()


class BudgetExceeded(RuntimeError):
    """Raised when a controller asks for more evaluations than its budget."""


class BudgetedEvaluator(Evaluator):
    """Evaluator that refuses to spend past a hard cap (protocol guard)."""

    def __init__(self, forward, *, cap: int, **kwargs: Any) -> None:
        super().__init__(forward, **kwargs)
        self.cap = int(cap)

    def _run(self, phases, kind, detail):  # type: ignore[override]
        p = torch.as_tensor(phases, dtype=torch.float32)
        n = 1 if p.ndim <= 3 and p.ndim >= 2 else int(p.shape[0])
        if self.calls + n > self.cap:
            raise BudgetExceeded(
                f"budget cap {self.cap} exceeded while asking for {n} ({kind})"
            )
        return super()._run(phases, kind, detail)
