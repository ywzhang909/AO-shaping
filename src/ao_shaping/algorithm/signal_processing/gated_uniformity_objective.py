"""带门控的均匀度目标（报告 20261127 §五 A：修指标与目标函数）。

背景：父类 :class:`~ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity.UniformityObjective`
只用固定掩膜内的 CV。CV 是**尺度无关**的，因此把光摊到背景、让核心区只剩极低
功率时，核心区仍然「均匀」，损失反而更小（模型最优相位 coreCV=0.056、核心峰
6 counts、框内能量 1.9%，而实测同相位峰仍约 890 counts）。本模块在父类之上加两道
物理门控：

1. **能量占比**：框内去背景能量 ``E_box / E_all`` 低于 0.5 时平方 hinge 惩罚，
   摊到框外会抬高背景估计，从而被同时惩罚。
2. **核心峰**：去背景核心峰低于 ``0.6 * base_peak`` 时相对平方 hinge 惩罚
   （``base_peak <= 0`` 时禁用，避免除零）。

另提供纯 numpy 判定函数 :func:`gated_accept`，按报告口径对单帧计算
``bg_median`` / ``core_bgsub_mean`` / ``bg_std`` / ``snr`` / ``bgsub_core_peak`` /
``energy_fraction`` / ``cv_core``，并给出三道门的判定结果。

坐标/窗口语义与既有历史统计脚本一致：``spot_xy`` 为 ``(x, y) = (列, 行)``，
``side`` 为窗口边长（如 61.032 px ⇒ ``half = int(round(side)) // 2``），
以 spot 为中心截取，越界按帧边界裁剪。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt

from ao_shaping.algorithm._torch_support import require_torch
from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    UniformityObjective,
)

#: 能量占比门限：框内去背景能量占全帧去背景能量的一半以上。
ENERGY_FRACTION_FLOOR = 0.5
#: 核心峰门限：去背景核心峰不低于基准峰的该比例。
PEAK_FRACTION_FLOOR = 0.6
#: 核心均值的背景倍数门限（纯 numpy 判定用）。
BG_FACTOR_FLOOR = 20.0
#: 数值防护（避免除零）。
EPS = 1e-9


def _window_box(side: float, spot_xy: tuple[int, int], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """以 spot 为中心按 ``side`` 截取窗口，越界按帧边界裁剪（half-open 返回）。"""
    height, width = int(shape[0]), int(shape[1])
    half = int(round(float(side))) // 2
    cx, cy = int(spot_xy[0]), int(spot_xy[1])
    x0 = max(cx - half, 0)
    x1 = min(cx + half + 1, width)
    y0 = max(cy - half, 0)
    y1 = min(cy + half + 1, height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"window box is empty for spot {spot_xy} and side {side}")
    return x0, y0, x1, y1


def _core_box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """核心区 = 窗口框按边长 1/4 内缩的中心区域（至少留 1 px）。"""
    x0, y0, x1, y1 = box
    inset_x = max((x1 - x0) // 4, 1)
    inset_y = max((y1 - y0) // 4, 1)
    cx0, cy0 = x0 + inset_x, y0 + inset_y
    cx1, cy1 = x1 - inset_x, y1 - inset_y
    if cx1 <= cx0 or cy1 <= cy0:
        return box
    return cx0, cy0, cx1, cy1


def _clip_box(box: Sequence[int], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    height, width = int(shape[0]), int(shape[1])
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, x1 = max(0, min(x0, width)), max(0, min(x1, width))
    y0, y1 = max(0, min(y0, height)), max(0, min(y1, height))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"box {tuple(box)} is empty inside frame {shape}")
    return x0, y0, x1, y1


def gated_accept(
    frame: npt.NDArray[np.floating],
    *,
    side: float,
    spot_xy: tuple[int, int],
    base_peak: float,
    box: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """按报告口径判定单帧是否落在「亮且集中在框内」的可用域。

    Args:
        frame: 二维相机帧（counts 或模型强度）。
        side: 窗口边长（px），``half = int(round(side)) // 2``。
        spot_xy: 窗口中心 ``(x, y) = (列, 行)``。
        base_peak: 基准去背景核心峰；``<= 0`` 时峰值门自动通过。
        box: 可选显式窗口框 ``(x0, y0, x1, y1)``（half-open）；缺省按
            ``side``/``spot_xy`` 截取。

    Returns:
        字典，所有值为 Python ``float`` / ``bool`` / ``int``：
        ``bg_median``、``core_bgsub_mean``、``bg_std``、``snr``、
        ``bgsub_core_peak``、``energy_fraction``、``cv_core``、``gates``、
        ``accepted``，以及实际使用的 ``box`` / ``core_box``。
    """
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"frame must be 2-D, got shape {arr.shape}")
    shape = (int(arr.shape[0]), int(arr.shape[1]))
    win = _clip_box(box, shape) if box is not None else _window_box(side, spot_xy, shape)
    core = _core_box(win)

    bg_mask = np.ones(shape, dtype=bool)
    bg_mask[win[1]:win[3], win[0]:win[2]] = False
    bg_values = arr[bg_mask]
    bg_median = float(np.median(bg_values)) if bg_values.size else 0.0
    bg_std = float(np.std(bg_values)) if bg_values.size else 0.0

    bgsub = np.clip(arr - bg_median, 0.0, None)
    core_values = bgsub[core[1]:core[3], core[0]:core[2]]
    core_bgsub_mean = float(core_values.mean()) if core_values.size else 0.0
    bgsub_core_peak = float(core_values.max()) if core_values.size else 0.0
    snr = core_bgsub_mean / max(bg_std, EPS)

    e_box = float(bgsub[win[1]:win[3], win[0]:win[2]].sum())
    e_all = float(bgsub.sum())
    energy_fraction = e_box / (e_all + EPS)

    mu = max(core_bgsub_mean, EPS)
    cv_core = float(np.sqrt(np.mean(((core_values - core_bgsub_mean) / mu) ** 2))) if core_values.size else 0.0
    if not math.isfinite(cv_core):
        cv_core = 0.0

    gates = {
        "mean": bool(core_bgsub_mean >= BG_FACTOR_FLOOR * bg_median),
        "energy": bool(energy_fraction >= ENERGY_FRACTION_FLOOR),
        "peak": bool(base_peak <= 0 or bgsub_core_peak >= PEAK_FRACTION_FLOOR * base_peak),
    }
    return {
        "bg_median": bg_median,
        "core_bgsub_mean": core_bgsub_mean,
        "bg_std": bg_std,
        "snr": snr,
        "bgsub_core_peak": bgsub_core_peak,
        "energy_fraction": energy_fraction,
        "cv_core": cv_core,
        "gates": gates,
        "accepted": bool(all(gates.values())),
        "box": win,
        "core_box": core,
    }


@dataclass
class GatedUniformityObjective(UniformityObjective):
    """父类 CV 目标 + 能量占比/核心峰门控惩罚（可微）。

    新增字段（均带默认值，父类构造签名保持兼容）：
    ``base_peak`` 基准去背景核心峰（``<= 0`` 时禁用峰值惩罚）、
    ``w_energy`` / ``w_peak`` 两个 hinge 的权重。
    """

    base_peak: float = 0.0
    w_energy: float = 1.0
    w_peak: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.w_energy < 0 or self.w_peak < 0:
            raise ValueError("gate weights must be non-negative")
        self.base_peak = float(self.base_peak)

    def _background(self, image: Any) -> Any:
        """框外（``mask_box`` 之外）像素均值，作为背景估计。"""
        torch = require_torch("gated_uniformity_objective 需要 PyTorch: uv sync --extra ml")
        mask_bg = torch.as_tensor(~self.mask_box, device=image.device)
        if not bool(mask_bg.any()):
            return torch.zeros((), dtype=image.dtype, device=image.device)
        return image[mask_bg].mean()

    def cv(self, image: Any, mask: Any = None) -> Any:
        """去背景后的掩膜内 CV**平方**（对 ``image`` 可微）。

        背景取 ``mask_box`` 之外的均值；框内先 ``clamp_min(0)`` 去背景再算 CV，
        因此把光摊到框外会抬高背景、压低去背景后的核心功率。
        """
        torch = require_torch("gated_uniformity_objective 需要 PyTorch: uv sync --extra ml")
        mask_t = torch.as_tensor(mask if mask is not None else self.mask_core, device=image.device)
        bg = self._background(image)
        values = (image - bg).clamp_min(0.0)[mask_t]
        mu = values.mean().clamp_min(self.eps)
        return ((values / mu - 1.0) ** 2).mean()

    def evaluate(  # type: ignore[override]
        self, image: Any, delta_phase: Any, *, shape_term: Any = None
    ) -> tuple[Any, dict[str, float]]:
        """返回 ``(总损失, 分量字典)``；在父类损失上追加 ``w_energy``/``w_peak`` 两项。"""
        torch = require_torch("gated_uniformity_objective 需要 PyTorch: uv sync --extra ml")
        total, parts = super().evaluate(image, delta_phase, shape_term=shape_term)
        bg = self._background(image)
        bgsub = (image - bg).clamp_min(0.0)

        core = bgsub[torch.as_tensor(self.mask_core, device=image.device)]
        peak = core.amax()
        box = bgsub[torch.as_tensor(self.mask_box, device=image.device)]
        e_box = box.sum()
        energy_fraction = e_box / (bgsub.sum() + self.eps)

        l_energy = self.w_energy * (ENERGY_FRACTION_FLOOR - energy_fraction).clamp_min(0.0) ** 2
        if self.base_peak > 0:
            peak_floor = PEAK_FRACTION_FLOOR * self.base_peak
            l_peak = self.w_peak * ((peak_floor - peak) / peak_floor).clamp_min(0.0) ** 2
        else:
            l_peak = torch.zeros((), dtype=image.dtype, device=image.device)

        total = total + l_energy + l_peak
        parts.update(
            l_energy=float(l_energy.detach()),
            l_peak=float(l_peak.detach()),
            energy_fraction=float(energy_fraction.detach()),
            peak=float(peak.detach()),
            bg=float(bg.detach()) if hasattr(bg, "detach") else float(bg),
        )
        return total, parts
