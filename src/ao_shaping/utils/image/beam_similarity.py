"""强度图相似度族: MAE / SSIM / FRC（FRCM）.

与论文（Yan 等 2026）的相位族同算法, 但输入为**强度图**。这三项只度量两幅
强度图的相似程度, 不是整形质量的唯一依据; 相位族的 ``phase_*`` 键见
:mod:`ml.phase_retrieval.metrics`, 那才是重建诊断, 两者严禁互相替代。

纯 NumPy 叶子层 (无 torch / 无硬件)。从 :mod:`ao_shaping.utils.image.beam_metrics`
拆出, 以守住该模块的模块规模棘轮 (baseline 1221 行, 只降不升)。
"""

from __future__ import annotations

import numpy as np

from ao_shaping.utils.image.ranks import NDIM_SINGLE_CHANNEL

__all__ = [
    "intensity_mae",
    "intensity_ssim",
    "frc_ring_curve",
    "intensity_frcm",
]


# ---------------------------------------------------------------------------
# 强度相似度族: MAE / SSIM / FRC
#
# 与论文（Yan 等 2026）的相位族同算法, 但输入为**强度图**。这三项只度量
# 两幅强度图的相似程度, 不是整形质量的唯一依据; 相位族的 ``phase_*`` 键见
# :mod:`ml.phase_retrieval.metrics`, 那才是重建诊断, 两者严禁互相替代。
# ---------------------------------------------------------------------------
def _as_unit_sum_pair(
    measured: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """校验二维同形并归一到单位和, 与 :func:`compute_beam_metrics` 同口径。"""
    m = np.asarray(measured, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if m.ndim != NDIM_SINGLE_CHANNEL or t.ndim != NDIM_SINGLE_CHANNEL:
        raise ValueError("measured and target must both be 2D arrays")
    if m.shape != t.shape:
        raise ValueError(f"Shape mismatch: measured {m.shape} vs target {t.shape}")
    m_sum = float(m.sum())
    t_sum = float(t.sum())
    if m_sum > 0:
        m = m / m_sum
    if t_sum > 0:
        t = t / t_sum
    return m, t


def intensity_mae(measured: np.ndarray, target: np.ndarray) -> float:
    """单位能量归一化后两幅强度图的逐像素平均绝对误差。

    Args:
        measured: 二维实测强度图。
        target: 二维目标强度图 (同形状)。

    Returns:
        平均绝对误差, 两图完全一致时为 ``0.0``。

    Raises:
        ValueError: 非二维或形状不匹配时。
    """
    m, t = _as_unit_sum_pair(measured, target)
    return float(np.mean(np.abs(m - t)))


def intensity_ssim(
    measured: np.ndarray,
    target: np.ndarray,
    *,
    data_range: float = 1.0,
    win_size: int | None = None,
) -> float:
    """单位能量归一化后两幅强度图的结构相似度 (SSIM)。

    输入已归一到 ``[0, 1]`` 尺度, 故 ``data_range`` 默认 ``1.0``。

    Args:
        measured: 二维实测强度图。
        target: 二维目标强度图 (同形状)。
        data_range: SSIM 的数据动态范围, 默认 ``1.0``。
        win_size: 滑动窗口边长; ``None`` 时取 ``min(7, 短边)`` 并强制为奇数。

    Returns:
        SSIM, 两图完全一致时为 ``1.0``。

    Raises:
        ValueError: 非二维、形状不匹配或边长不足 ``3`` 时。
    """
    from skimage.metrics import structural_similarity

    m, t = _as_unit_sum_pair(measured, target)
    short = int(min(m.shape))
    if win_size is None:
        win_size = min(7, short)
    win_size = int(win_size)
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 3:
        raise ValueError(
            f"SSIM needs a window >= 3, got {win_size} for shape {m.shape}"
        )
    return float(
        structural_similarity(
            t.astype(np.float64),
            m.astype(np.float64),
            data_range=float(data_range),
            win_size=win_size,
        )
    )


def frc_ring_curve(measured: np.ndarray, target: np.ndarray) -> np.ndarray:
    """两幅强度图的傅里叶环相关 (FRC) 曲线, 分环口径同上游 ``FRCM.py``。

    按整数半径 ``round(|k|)`` 分环, ``k ∈ [0, N/2]``; 分母为零的环置 ``1``
    (对应上游 ``1 - where(FRC != FRC, 1, FRC)`` 的 NaN 处理)。

    Args:
        measured: 二维实测强度图 (**必须方阵**)。: 二维目标强度图 (同形状方阵)。

    Returns:
        长度 ``N // 2 + 1`` 的 FRC 曲线, 取值 ``[0, 1]``。

    Raises:
        ValueError: 非二维、形状不匹配, 或任一为**非方阵**时。
    """
    m, t = _as_unit_sum_pair(measured, target)
    if m.shape[0] != m.shape[1]:
        raise ValueError(f"frc_ring_curve requires square maps, got {m.shape}")

    n = int(m.shape[0])
    r_nyquist = n // 2
    f_m = np.fft.fft2(m)
    f_t = np.fft.fft2(t)

    coords = np.fft.fftshift(np.arange(n)) - n // 2
    grid_y, grid_x = np.meshgrid(coords, coords, indexing="ij")
    radius = np.rint(
        np.sqrt(grid_y.astype(np.float64) ** 2 + grid_x.astype(np.float64) ** 2)
    )
    radius = radius.astype(np.int64)
    valid = radius <= r_nyquist

    idx = radius[valid]
    p1 = f_m.real[valid]
    q1 = f_m.imag[valid]
    p2 = f_t.real[valid]
    q2 = f_t.imag[valid]

    c_r = np.bincount(idx, weights=p1 * p2 + q1 * q2, minlength=r_nyquist + 1)
    c_i = np.bincount(idx, weights=q1 * p2 - p1 * q2, minlength=r_nyquist + 1)
    c_1 = np.bincount(idx, weights=p1 * p1 + q1 * q1, minlength=r_nyquist + 1)
    c_2 = np.bincount(idx, weights=p2 * p2 + q2 * q2, minlength=r_nyquist + 1)

    denom = np.sqrt(c_1 * c_2)
    with np.errstate(divide="ignore", invalid="ignore"):
        frc = np.sqrt(c_r**2 + c_i**2) / denom
    frc = np.where(denom > 0, frc, 1.0)
    return np.asarray(np.clip(frc, 0.0, 1.0), dtype=np.float64)


def intensity_frcm(measured: np.ndarray, target: np.ndarray) -> float:
    """傅里叶环相关指标 ``mean((1 - FRC)^2)``, 输入为两幅强度图。

    该指标与论文的 FRCM 同算法, 只是作用于强度而非相位; 越低表示两图在
    各空间频环上越一致。

    Args:
        measured: 二维实测强度图 (**方阵**)。
        target: 二维目标强度图 (同形状方阵)。

    Returns:
        非负的 FRCM, 两图完全一致时为 ``0.0``。

    Raises:
        ValueError: 条件同 :func:`frc_ring_curve`。
    """
    frc = frc_ring_curve(measured, target)
    return float(np.mean((1.0 - frc) ** 2))
