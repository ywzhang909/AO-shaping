"""Reconstruction metrics for phase-retrieval reproduction (MAE / SSIM / FRCM).

These are **reconstruction diagnostics only**. They must never be reported as
beam-shaping quality (see :mod:`ml.phase_retrieval.base`).
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import torch

from ao_shaping.utils.image.beam_similarity import (
    intensity_frcm,
    intensity_mae,
    intensity_ssim,
)
from ml.phase_retrieval.base import validate_phase


def mae_phase(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean absolute error in radians (upstream ``evaluation.txt`` convention)."""
    p = validate_phase(pred, "pred")
    t = validate_phase(target, "target")
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {t.shape}")
    return float(np.mean(np.abs(t - p)))


def ssim_phase(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 2.0 * np.pi,
) -> float:
    """Structural similarity of phase maps (default ``data_range=2*pi``)."""
    p = validate_phase(pred, "pred")
    t = validate_phase(target, "target")
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {t.shape}")
    from skimage.metrics import structural_similarity

    return float(
        structural_similarity(
            t.astype(np.float64),
            p.astype(np.float64),
            data_range=float(data_range),
        )
    )


@torch.no_grad()
def frcm_phase(pred: np.ndarray, target: np.ndarray) -> float:
    """Fourier Ring Correlation metric, a port of upstream ``FRCM.py``.

    Upstream used the removed ``torch.rfft``; this is the equivalent full 2-D
    complex FFT implementation (``onesided=False``), binning by integer radius
    ``round(|k|)`` for ``k in [0, N/2]``. Bins where the FRC is NaN (zero
    denominator) are treated as 1, matching upstream's ``1 - where(FRC != FRC, 1, FRC)``.
    """
    p = validate_phase(pred, "pred")
    t = validate_phase(target, "target")
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {t.shape}")
    if p.shape[0] != p.shape[1]:
        raise ValueError(f"FRCM requires square maps, got {p.shape}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n = p.shape[0]
    rnyquist = n // 2

    f_pred = torch.fft.fft2(torch.as_tensor(p, dtype=torch.float32, device=device))
    f_target = torch.fft.fft2(torch.as_tensor(t, dtype=torch.float32, device=device))

    coords = torch.fft.fftshift(torch.arange(n, device=device)) - n // 2
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
    radius = torch.round(torch.sqrt(grid_y.float() ** 2 + grid_x.float() ** 2)).to(
        torch.long
    )
    valid = radius <= rnyquist

    c_r = torch.zeros(rnyquist + 1, dtype=torch.float64, device=device)
    c_i = torch.zeros(rnyquist + 1, dtype=torch.float64, device=device)
    c_1 = torch.zeros(rnyquist + 1, dtype=torch.float64, device=device)
    c_2 = torch.zeros(rnyquist + 1, dtype=torch.float64, device=device)

    idx = radius[valid]
    p1 = f_pred.real[valid].double()
    q1 = f_pred.imag[valid].double()
    p2 = f_target.real[valid].double()
    q2 = f_target.imag[valid].double()

    c_r.index_add_(0, idx, p1 * p2 + q1 * q2)
    c_i.index_add_(0, idx, q1 * p2 - p1 * q2)
    c_1.index_add_(0, idx, p1 * p1 + q1 * q1)
    c_2.index_add_(0, idx, p2 * p2 + q2 * q2)

    denom = torch.sqrt(c_1 * c_2)
    frc = torch.sqrt(c_r**2 + c_i**2) / denom
    frc = torch.where(denom > 0, frc, torch.ones_like(frc))
    frcm = 1.0 - frc
    return float(torch.mean(frcm**2).item())


def evaluate_phase_pair(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 2.0 * np.pi,
) -> dict[str, float]:
    """Return ``mae``, ``ssim`` and ``frcm`` for one predicted phase map."""
    return {
        "mae": mae_phase(pred, target),
        "ssim": ssim_phase(pred, target, data_range=data_range),
        "frcm": frcm_phase(pred, target),
    }


#: 相位族键的固定前缀, 杜绝把重建误差读成光束整形质量。
PHASE_METRIC_PREFIX: Final[str] = "phase_"

#: 并集入口 ``diagnostics`` 组固定携带的免责说明。
DIAGNOSTIC_NOTE: Final[str] = "reconstruction diagnostics, not beam-shaping quality"


def intensity_similarity(measured: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """强度族: ``mae`` / ``ssim`` / ``frcm``, 单一事实来源在 ``beam_metrics``。

    Args:
        measured: 二维实测强度图 (**方阵**, FRC 只对方阵有定义)。
        target: 二维目标强度图 (同形状)。

    Returns:
        三个强度相似度键, 与相位族同名但语义不同 (输入为强度)。

    Raises:
        ValueError: 非二维、形状不匹配或非方阵时。
    """
    return {
        "mae": intensity_mae(measured, target),
        "ssim": intensity_ssim(measured, target),
        "frcm": intensity_frcm(measured, target),
    }


def evaluate_phase_diagnostics(
    pred: np.ndarray, target: np.ndarray
) -> dict[str, float | str]:
    """相位族诊断: 键带 ``phase_`` 前缀, 并附 :data:`DIAGNOSTIC_NOTE`。

    数值与 :func:`evaluate_phase_pair` 逐项一致, 前缀与 note 用于在并集返回
    中把重建诊断与整形质量区分开。

    Args:
        pred: 预测相位图 (弧度)。
        target: 真值相位图 (同形状)。

    Returns:
        ``{"phase_mae", "phase_ssim", "phase_frcm", "note"}``; ``note`` 为字符串。
    """
    pair = evaluate_phase_pair(pred, target)
    out: dict[str, float | str] = {
        f"{PHASE_METRIC_PREFIX}{k}": v for k, v in pair.items()
    }
    out["note"] = DIAGNOSTIC_NOTE
    return out


def evaluate_shaping_diagnostics(
    measured: np.ndarray,
    target: np.ndarray,
    *,
    phase_pred: np.ndarray | None = None,
    phase_target: np.ndarray | None = None,
) -> dict[str, dict[str, float | str]]:
    """两组键的并集入口: ``intensity`` 恒有, ``diagnostics`` 视相位对而定。

    Args:
        measured: 二维实测强度图。
        target: 二维目标强度图 (同形状)。
        phase_pred: 可选的预测相位图; 与 ``phase_target`` 必须同时给出。
        phase_target: 可选的真值相位图; 与 ``phase_pred`` 必须同时给出。

    Returns:
        ``{"intensity": {...}}``, 给出相位对时追加 ``{"diagnostics": {...}}``。

    Raises:
        ValueError: 形状不匹配, 或只给出相位对中的一个时。
    """
    if (phase_pred is None) != (phase_target is None):
        raise ValueError(
            "phase_pred and phase_target must be given together or both omitted"
        )
    result: dict[str, dict[str, float | str]] = {
        "intensity": intensity_similarity(measured, target)
    }
    if phase_pred is not None and phase_target is not None:
        result["diagnostics"] = evaluate_phase_diagnostics(phase_pred, phase_target)
    return result


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Average metric rows and also return per-metric sample standard deviation."""
    if not rows:
        raise ValueError("cannot summarize empty metric rows")
    summary: dict[str, float] = {}
    for key in ("mae", "ssim", "frcm"):
        if key not in rows[0]:
            continue
        values = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return summary
