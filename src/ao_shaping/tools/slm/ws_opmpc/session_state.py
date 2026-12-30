"""离轴动态闭环的事件、形状缓存和有效目标平移。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.offaxis_cuda_solver import TargetContext

from ao_shaping.utils.image.offaxis_roi import (
    TargetChangeKind,
    DynamicShapingMetrics,
    TargetSpec,
)


@dataclass(frozen=True)
class DynamicShapingEvent:
    """会话 → 观察者（GUI/CLI/日志）推送的单步实测事件（纯数据，无 Qt 对象）。"""

    kind: str  # "status" | "round" | "hold" | "target_switched" | "stopped" | "fault"
    state: str
    round_index: int
    target: TargetSpec
    metrics: DynamicShapingMetrics | None = None
    wall_ms: float = 0.0
    solve_ms: float = 0.0
    compose_ms: float = 0.0
    exposure_ms: float = 0.0
    message: str = ""
    target_change: TargetChangeKind | None = None
    target_preview: np.ndarray | None = None
    measured_preview: np.ndarray | None = None
    phase_preview: np.ndarray | None = None


@dataclass
class CachedShapeSolution:
    """跨形状切换复用的已收敛最优相位与有效目标。"""

    spec: TargetSpec
    phase_t: torch.Tensor
    eff_target_t: torch.Tensor
    metrics: DynamicShapingMetrics
    core_ctx: TargetContext | None = None


def shift_eff_target_2d(eff_t: torch.Tensor, dx_px: float, dy_px: float) -> torch.Tensor:
    ix = int(round(dx_px))
    iy = int(round(dy_px))
    if ix == 0 and iy == 0:
        return eff_t.clone()
    rolled = torch.roll(eff_t, shifts=(iy, ix), dims=(0, 1))
    if iy > 0:
        rolled[:iy, :] = 0.0
    elif iy < 0:
        rolled[iy:, :] = 0.0
    if ix > 0:
        rolled[:, :ix] = 0.0
    elif ix < 0:
        rolled[:, ix:] = 0.0
    s = float(rolled.sum().item())
    return rolled / s if s > 1e-9 else eff_t.clone()
