"""径向环剖线与圆环方位角剖线 (纯 numpy, 独立于 FrameMetrics 与 X/Y 剖面)。

* :func:`radial_profile`: 以定心为圆心按等宽同心环统计每环总能量与均值,
  给出径向峰值半径与半高半径 (相对帧内中值基线);
* :func:`azimuthal_profile`: 在指定半径的圆环上按等角采样给出方位角分布。

空白、非有限或参数非法的帧一律返回 ``None`` (失败而不抛异常), 由调用方
决定如何提示; 所有长度单位均为 CCD 像素 (px), 不做物理标尺换算。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class RadialProfile:
    """径向环剖线结果 (半径均为 px)。"""

    radii_px: np.ndarray
    mean_intensity: np.ndarray
    energy: np.ndarray
    peak_radius_px: float
    half_max_radius_px: float
    peak_intensity: float
    baseline: float


@dataclass(frozen=True, slots=True)
class AzimuthalProfile:
    """圆环方位角剖线结果 (角度为 °, 强度为灰度)。"""

    angles_deg: np.ndarray
    mean_intensity: np.ndarray
    radius_px: float


def _valid_gray_frame(img: object) -> np.ndarray | None:
    """转 2D float64 灰度帧; 空帧/非有限/非二维返回 ``None``。"""
    try:
        arr = np.asarray(img, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr


def _resolve_center(
    arr: np.ndarray, center: tuple[float, float] | None
) -> tuple[float, float] | None:
    """显式中心或扣除中值基线后的强度加权质心。"""
    if center is not None:
        if len(center) != 2 or not all(math.isfinite(float(v)) for v in center):
            return None
        return float(center[0]), float(center[1])
    baseline = float(np.median(arr))
    weights = np.clip(arr - baseline, 0.0, None)
    total = float(weights.sum())
    if total <= 0.0:
        return (arr.shape[1] - 1) / 2.0, (arr.shape[0] - 1) / 2.0
    yy, xx = np.mgrid[0 : arr.shape[0], 0 : arr.shape[1]]
    return (
        float(np.sum(xx * weights) / total),
        float(np.sum(yy * weights) / total),
    )


def _parabolic_peak_radius(radii: np.ndarray, mean: np.ndarray, index: int) -> float:
    """在峰值附近取三点抛物线顶点, 亚像素细化峰值半径。"""
    if len(radii) < 3 or index <= 0 or index >= len(radii) - 1:
        return float(radii[index])
    y0, y1, y2 = mean[index - 1], mean[index], mean[index + 1]
    denom = y0 - 2.0 * y1 + y2
    if denom >= 0.0:
        return float(radii[index])
    delta = 0.5 * (y0 - y2) / denom
    step = (radii[index + 1] - radii[index - 1]) / 2.0
    return float(np.clip(radii[index] + delta * step, 0.0, radii[-1]))


def radial_profile(
    img: object,
    center: tuple[float, float] | None = None,
    *,
    step_px: float = 1.0,
    max_radius_px: float | None = None,
) -> RadialProfile | None:
    """同心环能量分布与半高半径; 失败返回 ``None``。

    ``half_max_radius_px`` 用 ``baseline + 0.5 * (peak - baseline)`` 作半高阈值,
    ``baseline`` 取帧内中值; 相邻环之间线性插值求交点。若窗口内没降到半高,
    返回 ``nan`` 而不是外推。
    """
    arr = _valid_gray_frame(img)
    if arr is None:
        return None
    if not (math.isfinite(step_px) and step_px > 0.0):
        return None
    resolved = _resolve_center(arr, center)
    if resolved is None:
        return None
    cx, cy = resolved

    height, width = arr.shape
    max_dist = max(
        math.hypot(cx, cy),
        math.hypot(width - 1 - cx, cy),
        math.hypot(cx, height - 1 - cy),
        math.hypot(width - 1 - cx, height - 1 - cy),
    )
    limit = max_dist if max_radius_px is None else float(max_radius_px)
    if not (math.isfinite(limit) and limit > 0.0):
        return None
    limit = min(limit, max_dist)
    n_bins = max(1, int(math.ceil(limit / step_px)))

    yy, xx = np.mgrid[0:height, 0:width]
    dist = np.hypot(xx - cx, yy - cy)
    bins = np.floor(dist / step_px).astype(np.int64)
    valid = bins < n_bins
    if not np.any(valid):
        return None
    count = np.bincount(bins[valid], minlength=n_bins).astype(np.float64)
    energy = np.bincount(bins[valid], weights=arr[valid], minlength=n_bins)
    filled = count > 0.0
    radii = (np.arange(n_bins, dtype=np.float64) + 0.5) * step_px
    radii, mean, energy = radii[filled], energy[filled] / count[filled], energy[filled]
    if radii.size == 0:
        return None

    baseline = float(np.median(arr))
    peak_idx = int(np.argmax(mean))
    peak_intensity = float(mean[peak_idx])
    if peak_intensity - baseline <= 1e-9:
        return None
    peak_radius = _parabolic_peak_radius(radii, mean, peak_idx)

    half_level = baseline + 0.5 * (peak_intensity - baseline)
    half_radius = float("nan")
    for idx in range(peak_idx + 1, len(mean)):
        if mean[idx] <= half_level:
            y_prev, y_curr = mean[idx - 1], mean[idx]
            frac = (y_prev - half_level) / (y_prev - y_curr) if y_prev > y_curr else 0.0
            half_radius = float(radii[idx - 1] + frac * (radii[idx] - radii[idx - 1]))
            break

    return RadialProfile(
        radii_px=radii,
        mean_intensity=mean,
        energy=energy,
        peak_radius_px=peak_radius,
        half_max_radius_px=half_radius,
        peak_intensity=peak_intensity,
        baseline=baseline,
    )


def _bilinear_sample(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """双线性采样 (越界坐标钳到画面边缘)。"""
    height, width = arr.shape
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    x0 = np.clip(x0, 0, width - 1)
    y0 = np.clip(y0, 0, height - 1)
    dx = xs - x0
    dy = ys - y0
    return (
        arr[y0, x0] * (1.0 - dx) * (1.0 - dy)
        + arr[y0, x1] * dx * (1.0 - dy)
        + arr[y1, x0] * (1.0 - dx) * dy
        + arr[y1, x1] * dx * dy
    )


def azimuthal_profile(
    img: object,
    center: tuple[float, float] | None = None,
    *,
    radius_px: float = 10.0,
    bins: int = 180,
) -> AzimuthalProfile | None:
    """指定半径圆环上的方位角强度分布; 失败返回 ``None``。"""
    arr = _valid_gray_frame(img)
    if arr is None:
        return None
    if not (math.isfinite(radius_px) and radius_px > 0.0) or bins < 4:
        return None
    resolved = _resolve_center(arr, center)
    if resolved is None:
        return None
    cx, cy = resolved
    angles = np.linspace(0.0, 2.0 * math.pi, int(bins), endpoint=False)
    xs = cx + radius_px * np.cos(angles)
    ys = cy + radius_px * np.sin(angles)
    values = _bilinear_sample(arr, xs, ys)
    baseline = float(np.median(arr))
    if float(values.max()) - baseline <= 1e-9:
        return None
    return AzimuthalProfile(
        angles_deg=np.rad2deg(angles),
        mean_intensity=values,
        radius_px=float(radius_px),
    )
