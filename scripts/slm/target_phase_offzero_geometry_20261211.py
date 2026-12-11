"""离轴目标的 CCD 软件采样窗与零级盘避让校验。

坐标全部使用 CCD ``(x, y)``，不解释成 SLM 坐标；本模块不访问设备。
"""
from __future__ import annotations

from typing import Any

import numpy as np

CCD_SHAPE = (1944, 2592)
TARGET_CENTRE_XY = (1654.8, 1107.1)
TARGET_SIDE_PX = 600.0
WINDOW_SPAN_PX = 800.0
WINDOW_STRIDE_PX = 2.0
ZERO_ORDER_RADIUS_PX = 40.0
# run_20261210T020143Z 的实测平场质心，仅用于采集前离线预检；正式采集以当次平场复核。
ZERO_ORDER_REFERENCE_XY = (1234.12, 1106.51)


def camera_window(
    centre_xy: tuple[float, float] = TARGET_CENTRE_XY,
    *,
    span_px: float = WINDOW_SPAN_PX,
    stride_px: float = WINDOW_STRIDE_PX,
) -> np.ndarray:
    """返回以目标中心为中心的方形 CCD 软件窗，形状为 ``(N, N, 2)``。"""
    centre = np.asarray(centre_xy, dtype=np.float64)
    if centre.shape != (2,) or not np.all(np.isfinite(centre)):
        raise ValueError(f"非法 CCD 中心: {centre_xy!r}")
    if span_px <= 0 or stride_px <= 0:
        raise ValueError("软件窗跨度和步长必须为正")
    count = int(round(float(span_px) / float(stride_px))) + 1
    if count < 2 or not np.isclose((count - 1) * stride_px, span_px):
        raise ValueError("软件窗跨度必须位于步长网格上")
    axis = (np.arange(count, dtype=np.float64) - count // 2) * float(stride_px)
    x = centre[0] + axis
    y = centre[1] + axis
    xx, yy = np.meshgrid(x, y, indexing="xy")
    return np.stack((xx, yy), axis=-1)


def _bounds(centre_xy: tuple[float, float], side_px: float) -> dict[str, float]:
    x, y = (float(v) for v in centre_xy)
    half = float(side_px) / 2.0
    return {"x_min": x - half, "x_max": x + half, "y_min": y - half, "y_max": y + half}


def geometry_report(
    camera_xy: np.ndarray,
    *,
    centre_xy: tuple[float, float] = TARGET_CENTRE_XY,
    side_px: float = TARGET_SIDE_PX,
    zero_xy: tuple[float, float] = ZERO_ORDER_REFERENCE_XY,
    zero_radius_px: float = ZERO_ORDER_RADIUS_PX,
    ccd_shape: tuple[int, int] = CCD_SHAPE,
) -> dict[str, Any]:
    """给出全 CCD 内含性与目标包围盒—零级盘零交叠的数值证明。"""
    xy = np.asarray(camera_xy, dtype=np.float64)
    if xy.ndim != 3 or xy.shape[-1] != 2 or not np.all(np.isfinite(xy)):
        raise ValueError(f"非法 camera_xy: {xy.shape}")
    if side_px <= 0 or zero_radius_px < 0:
        raise ValueError("目标边长必须为正，零级半径不得为负")
    height, width = (int(v) for v in ccd_shape)
    box = _bounds(centre_xy, side_px)
    window = {
        "x_min": float(xy[..., 0].min()), "x_max": float(xy[..., 0].max()),
        "y_min": float(xy[..., 1].min()), "y_max": float(xy[..., 1].max()),
    }
    zx, zy = (float(v) for v in zero_xy)
    dx = max(box["x_min"] - zx, 0.0, zx - box["x_max"])
    dy = max(box["y_min"] - zy, 0.0, zy - box["y_max"])
    distance = float(np.hypot(dx, dy))
    clearance = distance - float(zero_radius_px)
    target_inside = (
        box["x_min"] >= 0 and box["y_min"] >= 0
        and box["x_max"] <= width - 1 and box["y_max"] <= height - 1
    )
    window_inside = (
        window["x_min"] >= 0 and window["y_min"] >= 0
        and window["x_max"] <= width - 1 and window["y_max"] <= height - 1
    )
    window_covers_target = all([
        window["x_min"] <= box["x_min"], window["x_max"] >= box["x_max"],
        window["y_min"] <= box["y_min"], window["y_max"] >= box["y_max"],
    ])
    report = {
        "coordinate_system": "CCD_xy_not_SLM_xy",
        "ccd_shape_hw": [height, width],
        "target_centre_xy": [float(centre_xy[0]), float(centre_xy[1])],
        "target_side_px": float(side_px),
        "target_bounds": box,
        "software_window_shape_hw": [int(xy.shape[0]), int(xy.shape[1])],
        "software_window_bounds": window,
        "zero_order_centre_xy": [zx, zy],
        "zero_order_radius_px": float(zero_radius_px),
        "zero_centre_to_target_box_distance_px": distance,
        "target_box_to_zero_disc_clearance_px": float(clearance),
        "zero_disc_target_box_overlap": bool(distance <= zero_radius_px),
        "target_inside_full_ccd": bool(target_inside),
        "software_window_inside_full_ccd": bool(window_inside),
        "software_window_covers_target": bool(window_covers_target),
    }
    failures = [
        name for name in (
            "target_inside_full_ccd", "software_window_inside_full_ccd",
            "software_window_covers_target",
        ) if not report[name]
    ]
    if report["zero_disc_target_box_overlap"]:
        failures.append("zero_disc_target_box_overlap")
    if failures:
        raise ValueError(f"CCD 目标几何校验失败 {failures}: {report}")
    return report
