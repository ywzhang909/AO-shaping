"""冻结三指标的只读适配层（JEPA 离线审计专用）。

JEPA 离线协议的主判据（``shape_sum_delta``、``correlation``、``efficiency``、
``ΔStrehl``）是尺度不变、ROI 可变的仿真口径；正式门禁只认冻结三指标
EE_ROI、核心区 CV、target_pearson。本模块把两者放在同一批存档实测帧上对照，
但**复算只用现行权威原语**：

* :func:`ao_shaping.algorithm.signal_processing.multishape_objective.image_metrics`
  提供 ``target_pearson``；
* EE_ROI 的分母是采集前冻结的 ``frozen_denominators.total_energy``（全帧总能量）；
* CV 的分母是冻结登记里该形状的 ``flat_core_mean_by_shape``。

像素坐标按 CCD 语义处理：``camera_xy`` 是 (H, W, 2) 的浮点 CCD xy，行坐标取
第二列、列坐标取第一列，用双线性采样，不把 CCD +x 当 SLM +x，也不截断取整。

本模块只读取存档数据，不导入任何设备 SDK、不打开 SLM / 相机 / 激光、不申请
采集锁。扣台基与扣零级一律放在 ``diagnostic_*`` 函数里，标为诊断并列，
**不参与门禁判定**。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    image_metrics,
)

#: 冻结门禁常量，逐字来自 target_phase_bench_capture 的运行登记。
#: 这里只复述登记值，审计不放宽、不改判据。
EE_ROI_MIN: float = 0.5
CORE_CV_MAX: float = 1.5
PEARSON_MIN: float = 0.5
FROZEN_THRESHOLDS: dict[str, float] = {
    "ee_roi_min": EE_ROI_MIN,
    "core_cv_max": CORE_CV_MAX,
    "pearson_min": PEARSON_MIN,
}
CCD_COORDINATE_SYSTEM: str = "CCD_xy_not_SLM_xy"


def sample_window_ccd(frame: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    """按冻结 ``camera_xy`` 双线性采样目标窗口，返回 (H, W) 浮点数组。

    ``camera_xy[..., 0]`` 是 CCD x（列），``camera_xy[..., 1]`` 是 CCD y（行）。
    越界坐标直接拒绝，不静默裁剪；这与存档采集脚本的窗口采样口径一致。
    """
    image = np.asarray(frame, dtype=np.float64)
    xy = np.asarray(camera_xy, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"frame 必须是二维灰度帧，得到 shape={image.shape}")
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError(f"camera_xy 必须是 (H, W, 2)，得到 shape={xy.shape}")
    xs, ys = xy[..., 0], xy[..., 1]
    if not np.isfinite(xy).all():
        raise ValueError("camera_xy 含非有限值")
    if xs.min() < 0 or ys.min() < 0 or xs.max() > image.shape[1] - 1 or ys.max() > image.shape[0] - 1:
        raise ValueError(
            f"camera_xy 越出帧范围 image={image.shape}, "
            f"x=[{xs.min()}, {xs.max()}], y=[{ys.min()}, {ys.max()}]"
        )
    return np.asarray(
        map_coordinates(image, [ys, xs], order=1, mode="nearest"), dtype=np.float64
    )


def compute_frozen_three(
    sampled: np.ndarray,
    objective: ShapeObjective,
    frozen: dict[str, Any],
    shape: str,
) -> dict[str, float]:
    """用冻结分母复算三指标；不扣台基、不扣零级、不改分母。"""
    window = np.asarray(sampled, dtype=np.float64)
    if objective.target.shape != window.shape:
        raise ValueError(
            f"目标与采样窗尺寸不一致: target={objective.target.shape}, window={window.shape}"
        )
    total = float(frozen["total_energy"])
    flat_mean = float(frozen["flat_core_mean_by_shape"][shape])
    if total <= 0 or flat_mean <= 0:
        raise ValueError(f"冻结分母非正: total_energy={total}, flat_core_mean={flat_mean}")
    pearson = image_metrics(window, objective)["target_pearson"]
    if pearson is None:
        raise ValueError("target_pearson 未定义（目标窗退化为常数）")
    return {
        "ee_roi": float(window[objective.box].sum() / total),
        "core_cv": float(window[objective.core].std() / flat_mean),
        "target_pearson": float(pearson),
        "frozen_ee_denominator": total,
        "frozen_cv_denominator": flat_mean,
        "window_ee_denominator": float(window.sum()),
    }


def frozen_verdict(metrics: dict[str, float]) -> dict[str, Any]:
    """冻结三项联合判定；单项只作原因说明，不可拆分声明通过。"""
    ee_ok = bool(metrics["ee_roi"] >= EE_ROI_MIN)
    cv_ok = bool(metrics["core_cv"] <= CORE_CV_MAX)
    pearson_ok = bool(metrics["target_pearson"] >= PEARSON_MIN)
    return {
        "ee_roi_pass": ee_ok,
        "core_cv_pass": cv_ok,
        "target_pearson_pass": pearson_ok,
        "joint_pass": bool(ee_ok and cv_ok and pearson_ok),
        "thresholds": dict(FROZEN_THRESHOLDS),
        "scope": "frozen_only; diagnostics excluded",
    }


def diagnostic_pedestal(frame: np.ndarray, border_px: int = 128) -> float:
    """同帧四边条带中位数，仅用于诊断并列，不改写冻结指标。"""
    image = np.asarray(frame, dtype=np.float64)
    n = min(int(border_px), image.shape[0] // 2, image.shape[1] // 2)
    if n < 1:
        raise ValueError(f"border_px={border_px} 对帧尺寸 {image.shape} 过大")
    border = np.concatenate(
        [image[:n, :].ravel(), image[-n:, :].ravel(), image[:, :n].ravel(), image[:, -n:].ravel()]
    )
    return float(np.median(border))


def diagnostic_zero_order(frame: np.ndarray, centroid_xy: tuple[float, float], radius_px: float) -> float:
    """冻结登记零级圆盘内的能量占比，仅作诊断。"""
    image = np.asarray(frame, dtype=np.float64)
    xx = np.arange(image.shape[1], dtype=np.float64)[None, :]
    yy = np.arange(image.shape[0], dtype=np.float64)[:, None]
    mask = (xx - centroid_xy[0]) ** 2 + (yy - centroid_xy[1]) ** 2 <= float(radius_px) ** 2
    total = float(image.sum())
    if total <= 0:
        raise ValueError("帧总能量非正，无法计算零级占比")
    return float(image[mask].sum() / total)


def diagnostic_subtracted_three(
    sampled: np.ndarray,
    objective: ShapeObjective,
    frozen: dict[str, Any],
    shape: str,
    pedestal: float,
) -> dict[str, float]:
    """扣台基后的三项数值，**仅供诊断并列**，不得用于门禁或翻案。"""
    clean = np.clip(np.asarray(sampled, dtype=np.float64) - float(pedestal), 0.0, None)
    total = float(frozen["total_energy"]) - float(pedestal) * int(np.asarray(sampled).size)
    if total <= 0:
        raise ValueError("扣台基后冻结分母非正")
    return {
        "ee_roi_pedestal_subtracted": float(clean[objective.box].sum() / total),
        "core_cv_pedestal_subtracted": float(
            clean[objective.core].std() / float(frozen["flat_core_mean_by_shape"][shape])
        ),
        "target_pearson_pedestal_subtracted": float(image_metrics(clean, objective)["target_pearson"]),
        "scope": "diagnostic_only; never used for frozen verdict",
    }


def native_beam_terms(sampled: np.ndarray, objective: ShapeObjective) -> dict[str, float]:
    """JEPA 现行尺度不变口径在同一窗口上的数值，仅作口径差异对照。"""
    from ml.zernike.metrics import per_sample_beam_metrics

    terms = per_sample_beam_metrics(np.asarray(sampled), objective.target)
    return {
        "native_correlation": float(terms["correlation"]),
        "native_efficiency": float(terms["efficiency"]),
        "native_peak_ratio": float(terms["peak_ratio"]),
        "scope": "scale_invariant; not a substitute for frozen three metrics",
    }
