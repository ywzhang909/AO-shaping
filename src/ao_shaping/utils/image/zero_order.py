"""零级中心"算法选择"层 —— 四种口径 (argmax / 质心 / 框内质心 / 椭圆中心)。

默认椭圆中心 (半高连通域的二阶矩中心)。基础原语 (``despike_frame`` /
``locate_peak``) 仍在 :mod:`ao_shaping.utils.image.beam_metrics`; 本模块只做
选择与组合, 不重复实现。依赖是单向的 ``zero_order`` → ``beam_metrics``。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ao_shaping.utils.image.beam_metrics import (
    _DESPIKE_MIN_K,
    despike_frame,
    locate_peak,
)
from ao_shaping.utils.image.ranks import NDIM_SINGLE_CHANNEL

__all__ = [
    "DEFAULT_ZERO_ORDER_METHOD",
    "ZERO_ORDER_METHODS",
    "zero_order_center_by_method",
]

_LOG = logging.getLogger(__name__)


#: 零级中心算法: (键, 界面显示名)。默认椭圆中心 (半高连通域的二阶矩中心)。
ZERO_ORDER_METHODS: tuple[tuple[str, str], ...] = (
    ("argmax", "最大值"),
    ("centroid", "质心"),
    ("box_centroid", "框内质心"),
    ("ellipse", "椭圆中心"),
)
DEFAULT_ZERO_ORDER_METHOD = "ellipse"


def _corner_background(img: np.ndarray) -> float:
    """四角小块 (边长 ``max(dim // 50, 2)``) 的最大值, 沿用角点背景口径。"""
    height, width = img.shape
    ch = max(int(height // 50), 2)
    cw = max(int(width // 50), 2)
    corners = (img[:ch, :cw], img[:ch, -cw:], img[-ch:, :cw], img[-ch:, -cw:])
    return float(max(float(patch.max()) for patch in corners))


def _select_half_max_component(
    clean: np.ndarray,
    level: float,
    *,
    expected_xy: tuple[float, float] | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """半高阈值掩码的 4 连通域中选出**目标阶所在**连通域。

    闪耀光栅把能量分成 0 级与 ±1 级等多个峰, 全画幅最大连通域常落在 0 级
    (它不随相位移动), 直接取它会把目标阶的位移测成 0。``expected_xy`` 给定
    目标阶的期望位置时, 取连通域质心**最近**的那一个; 未给定时回退为最大
    连通域, 并在 ``info["selected_by"]`` 标注 ``"largest"`` (调用方据此判断
    是否为兜底选择, 而不是真的锁定了目标阶)。

    Returns:
        ``(component_mask, info)``; 无前景返回 ``(None, info)``。``info`` 记录
        连通域总数、选中标签、选中尺寸、选中质心、选择依据与到期望位置的距离。
    """
    from scipy.ndimage import label

    labeled, num = label(clean >= level)
    info: dict[str, Any] = {
        "num_components": int(num),
        "selected_by": "largest",
        "selected_label": None,
        "selected_size": 0,
        "selected_centroid_xy": None,
        "expected_xy": list(expected_xy) if expected_xy is not None else None,
        "min_centroid_distance_px": None,
    }
    if num == 0:
        return None, info

    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # 0 号是背景
    candidates: list[tuple[int, float, float, int]] = []
    for idx in range(1, num + 1):
        if counts[idx] == 0:
            continue
        comp = labeled == idx
        ys, xs = np.nonzero(comp)
        candidates.append((int(idx), float(xs.mean()), float(ys.mean()), int(counts[idx])))
    if not candidates:
        return None, info

    if expected_xy is not None:
        ex, ey = float(expected_xy[0]), float(expected_xy[1])
        best = min(candidates, key=lambda c: (c[1] - ex) ** 2 + (c[2] - ey) ** 2)
        info["selected_by"] = "nearest_to_expected"
        info["min_centroid_distance_px"] = float(
            ((best[1] - ex) ** 2 + (best[2] - ey) ** 2) ** 0.5
        )
    else:
        best = max(candidates, key=lambda c: c[3])

    info["selected_label"] = best[0]
    info["selected_size"] = best[3]
    info["selected_centroid_xy"] = [best[1], best[2]]
    return (labeled == best[0]), info


def _intensity_centroid(weights: np.ndarray) -> tuple[float, float] | None:
    """非负权重图的一阶矩 ``(x, y)``; 总权重为零返回 ``None``。"""
    total = float(weights.sum())
    if total <= 0.0:
        return None
    cols = np.arange(weights.shape[1], dtype=np.float64)
    rows = np.arange(weights.shape[0], dtype=np.float64)
    cx = float(np.dot(weights.sum(axis=0, dtype=np.float64), cols))
    cy = float(np.dot(weights.sum(axis=1, dtype=np.float64), rows))
    return (cx / total, cy / total)


def _round_center(
    center: tuple[float, float] | None, fallback: tuple[int, int]
) -> tuple[float, float]:
    """浮点中心四舍五入为整数像素（仍作 float 返回，避免 dtype 混用）; ``None`` 时返回 ``fallback``。"""
    if center is None:
        return (float(fallback[0]), float(fallback[1]))
    return (float(round(center[0])), float(round(center[1])))


def zero_order_center_by_method(
    frame: np.ndarray,
    method: str = DEFAULT_ZERO_ORDER_METHOD,
    *,
    threshold_fraction: float = 0.5,
    despike_k: int = 1,
    expected_xy: tuple[float, float] | None = None,
    target_order: int | None = None,
) -> tuple[float, float]:
    """按 ``method`` 取 0 级光斑中心, 默认椭圆中心。

    ``beam_metrics.zero_order_center`` 的 argmax 锚定在杂散光下最稳, 但它把
    整个 0 级压成一个像素; 真实光束不是点, 且帧里常有散斑与热点。本函数
    提供可选的口径面 (不改动 ``zero_order_center`` 的历史行为):

    * ``argmax`` — 全局峰值像素, 等价 ``zero_order_center(frame, refine=False)``;
    * ``centroid`` — 扣角点背景后全画幅一阶矩;
    * ``box_centroid`` — 半高最大连通域外接框内的强度加权质心;
    * ``ellipse`` — 半高连通域的二阶矩中心 (默认)。

    多阶帧 (如闪耀光栅的 0/±1 级) 下, 半高阈值掩码会分成多个连通域, 其中
    **0 级不随相位移动**。要测目标阶 (如 +1 级) 的位移, 必须传 ``expected_xy``
    (目标阶的期望位置), 让椭圆口径锁定**含目标阶的连通域**, 而不是默认取
    全画幅最大连通域 (很可能就是 0 级)。选择结果记入日志, 供判读确认。

    Args:
        frame: 二维强度帧。
        method: 算法键, 见 :data:`ZERO_ORDER_METHODS`。
        threshold_fraction: 半高阈值 ``背景 + f * (峰值 - 背景)`` 的比例。
        despike_k: ``k >= 3`` 时先做 ``k x k`` 中值去热点, 同
            :func:`~ao_shaping.utils.image.beam_metrics.zero_order_center`。
        expected_xy: 目标阶的期望位置 ``(x, y)``; 给定时椭圆/框内质心口径
            选择质心离它最近的半高连通域 (目标阶), 否则回退为最大连通域。
        target_order: 目标阶次 (仅用于日志, 如 ``1`` 表示 +1 级)。

    Returns:
        ``(x, y)`` 整数像素坐标 (项目约定); 全暗帧返回帧中心。

    Raises:
        ValueError: 帧不是非空二维图, 或 ``method`` 未知。
    """
    valid = [key for key, _ in ZERO_ORDER_METHODS]
    if method not in valid:
        raise ValueError(f"未知零级中心算法: {method!r} (可选 {valid})")
    img = np.asarray(frame)
    if img.ndim != NDIM_SINGLE_CHANNEL or img.size == 0:
        raise ValueError(f"frame must be a non-empty 2D array, got shape {img.shape}")
    height, width = (int(img.shape[0]), int(img.shape[1]))
    if float(img.max()) <= float(img.min()):
        return (width // 2, height // 2)

    clean = img.astype(np.float64)
    if despike_k >= _DESPIKE_MIN_K:
        clean = np.asarray(despike_frame(img, despike_k), dtype=np.float64)
    peak_y, peak_x = locate_peak(clean)
    argmax_center = (int(peak_x), int(peak_y))
    if method == "argmax":
        return argmax_center

    background = _corner_background(clean)
    weights = np.clip(clean - background, 0.0, None)
    plain = _intensity_centroid(weights)
    if method == "centroid":
        return _round_center(plain, argmax_center)

    level = background + float(threshold_fraction) * (float(clean.max()) - background)
    component, comp_info = _select_half_max_component(
        clean, level, expected_xy=expected_xy
    )
    _LOG.info(
        "半高连通域选择: 候选 %d 个, 选中 label=%s size=%d centroid=%s "
        "依据=%s target_order=%s expected_xy=%s",
        comp_info["num_components"],
        comp_info["selected_label"],
        comp_info["selected_size"],
        comp_info["selected_centroid_xy"],
        comp_info["selected_by"],
        target_order,
        expected_xy,
    )
    if component is None:
        return _round_center(plain, argmax_center)
    ys, xs = np.nonzero(component)
    if method == "ellipse":
        if xs.size < 9:
            return _round_center(plain, argmax_center)
        # 二阶矩中心: 目标阶连通域内的强度加权质心 (即该连通的椭圆中心)。
        ell = _intensity_centroid(weights * component)
        if ell is None:
            return _round_center(plain, argmax_center)
        return (int(round(ell[0])), int(round(ell[1])))

    # box_centroid: 外接框内的强度加权质心 (行/列切片即外接框)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    boxed = _intensity_centroid(weights[y0:y1, x0:x1])
    if boxed is None:
        return _round_center(plain, argmax_center)
    return (int(round(boxed[0] + x0)), int(round(boxed[1] + y0)))
