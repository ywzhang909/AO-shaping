"""载波（倾斜相位）方向的几何推导：``ramp_matrix`` → CCD 位移向量。

各处原本以 ``ramp_matrix[:, 0] / period`` 硬编码 **x 轴** 载波位移：那只在
SLM↔CCD 无旋转时把目标沿 CCD 横轴推开。:func:`carrier_shift_vec` 把
位移**幅度**沿用 x 轴标定值（``|ramp_matrix[:, 0]| / period``，于是
``period`` 旋钮的「位移 ∝ 1/period」刻度不变），方向才由参数决定：

* ``angle_deg=None``（自动）：把 SLM↔CCD 的旋转差距抵消，位移严格平行
  CCD 长边；
* ``angle_deg`` 给定：CCD 像素坐标系下自 ``+x`` 逆时针的角度（度）。

纯 numpy 叶模块：被 ``preflight`` / ``early_geometry`` / ``validate`` /
``workflow`` 共用，不引入 torch 或设备 SDK 的 import 链。
"""
from __future__ import annotations

import math

import numpy as np


def carrier_shift_vec(
    ramp_matrix: object,
    period: float,
    *,
    angle_deg: float | None = None,
    long_edge: str = "x",
) -> np.ndarray:
    """倾斜相位（载波）在 CCD 上的位移向量 (px)。

    Args:
        ramp_matrix: 2×N 倾斜相位矩阵（``fit.geometry`` 产物）。第一列是
            x 轴标定斜坡的位移向量。
        period: 载波周期 (panel px)。
        angle_deg: ``None`` = 自动（位移严格平行 CCD 长边，即把 SLM↔CCD
            旋转差距抵消）；否则 CCD 像素坐标系下自 ``+x`` 逆时针的角度
            （度）。
        long_edge: CCD 长边所在轴（``"x"`` / ``"y"``）。只影响自动模式。

    Returns:
        长度 ``|ramp_matrix[:, 0]| / period`` 的位移向量 (2,)。
    """
    matrix = np.asarray(ramp_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != 2 or matrix.shape[1] < 1:
        raise ValueError(
            f"ramp_matrix 形状 {matrix.shape} 不合法（应为 2×N）"
        )
    magnitude = float(np.hypot(matrix[0, 0], matrix[1, 0])) / float(period)
    if long_edge not in ("x", "y"):
        raise ValueError(f"long_edge must be 'x' or 'y', got {long_edge!r}")
    if angle_deg is None:
        unit = (
            np.array([1.0, 0.0])
            if long_edge == "x"
            else np.array([0.0, 1.0])
        )
    else:
        angle = math.radians(float(angle_deg))
        unit = np.array([math.cos(angle), math.sin(angle)])
    return magnitude * unit


def auto_tilt_angle_deg(ramp_matrix: object, *, long_edge: str = "x") -> float:
    """自动模式抵消的 SLM↔CCD 旋转差距（度，自 CCD ``+x`` 逆时针）。

    即 x 轴标定斜坡在 CCD 上的位移方向角。GUI 用它给出「自动模式会把
    位移方向拉回 CCD 长边」的参考读数；自动载波本身沿 ``long_edge``。
    """
    matrix = np.asarray(ramp_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != 2 or matrix.shape[1] < 1:
        raise ValueError(
            f"ramp_matrix 形状 {matrix.shape} 不合法（应为 2×N）"
        )
    return float(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
