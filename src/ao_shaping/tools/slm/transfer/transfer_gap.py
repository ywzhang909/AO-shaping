"""离线迁移误差适配原语：台基、曝光、光瞳、PSF 尺度与冻结三项复算。

本模块只处理**已落盘**的存档帧与相位盘，不导入任何设备驱动、不打开相机或
SLM、不申请采集锁。它服务于仿真预训练迁移的离线审计：把真实 transfer shaping
final 相位盘对应的实测帧按冻结口径复算三项指标，并量化仿真配置与实测之间的
四类迁移误差。

所有函数都是纯函数；输入数组只读，输出为普通 Python 标量或字典。冻结三项的
计算委托给 :mod:`ao_shaping.algorithm.signal_processing.multishape_objective`
中的现行原语，避免在此另立口径。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    image_metrics,
)

#: 冻结门禁的默认阈值（来自 target_phase_bench_capture 的运行登记，审计不修改）
DEFAULT_EE_ROI_MIN = 0.5
DEFAULT_CORE_CV_MAX = 1.5
DEFAULT_PEARSON_MIN = 0.5


def pedestal_estimate(frame: np.ndarray, *, border_px: int = 8) -> float:
    """用帧四边条带的中位数估计相机台基（dark + bias + 光源本底）。

    台基不是衍射光斑的一部分；未扣台基时 ``r<=20`` 一类窗内占比口径几乎没有
    诊断意义（见 forward_model_gap_attribution 的交叉核对）。本函数只给估计值，
    不改写任何冻结指标。
    """
    img = np.asarray(frame, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"frame 必须是二维灰度帧, 得到 shape={img.shape}")
    height, width = img.shape
    strip = max(1, int(border_px))
    if 2 * strip >= min(height, width):
        raise ValueError(f"border_px={border_px} 相对帧尺寸 {img.shape} 过大")
    border = np.concatenate(
        [
            img[:strip, :].ravel(),
            img[-strip:, :].ravel(),
            img[:, :strip].ravel(),
            img[:, -strip:].ravel(),
        ]
    )
    return float(np.median(border))


def sample_window(frame: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    """按冻结 ``camera_xy`` (H, W, 2) 把全帧采样成目标窗口 (H, W)。

    与 ``target_phase_bench_capture._sample_window`` 同口径：整数最近邻、越界即
    拒绝而不静默截断。
    """
    img = np.asarray(frame, dtype=np.float64)
    xy = np.asarray(camera_xy, dtype=np.float64)
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError(f"camera_xy 必须是 (H, W, 2), 得到 {xy.shape}")
    xi = xy[..., 0].astype(int)
    yi = xy[..., 1].astype(int)
    if xi.min() < 0 or yi.min() < 0 or xi.max() >= img.shape[1] or yi.max() >= img.shape[0]:
        raise ValueError(
            f"camera_xy 越界: x[{xi.min()}, {xi.max()}] y[{yi.min()}, {yi.max()}] frame={img.shape}"
        )
    return img[yi, xi]


def frozen_metrics_from_frame(
    frame: np.ndarray,
    camera_xy: np.ndarray,
    objective: ShapeObjective,
    frozen_total_energy: float,
) -> dict[str, float]:
    """从实测帧独立复算冻结三项：``ee_roi`` / ``core_cv`` / ``target_pearson``。

    ``frozen_total_energy`` 必须来自同一次运行的冻结登记（平场全帧总能量），
    禁止用本帧窗内总和替换——那样会把出窗能量藏进分母，得到尺度不变的假读数。
    """
    if not np.isfinite(frozen_total_energy) or frozen_total_energy <= 0:
        raise ValueError("frozen_total_energy 必须是有限正数")
    sampled = sample_window(frame, camera_xy)
    metrics = image_metrics(sampled, objective)
    ee_roi = float(np.asarray(sampled, dtype=np.float64)[objective.box].sum() / frozen_total_energy)
    return {
        "ee_roi": ee_roi,
        "core_cv": float(metrics["cv"]),
        "target_pearson": float(metrics["target_pearson"]),
        "window_denominator_ee_roi": float(metrics["ee_roi"]),
    }


def evaluate_frozen_gate(
    metrics: dict[str, float],
    *,
    ee_min: float = DEFAULT_EE_ROI_MIN,
    cv_max: float = DEFAULT_CORE_CV_MAX,
    pearson_min: float = DEFAULT_PEARSON_MIN,
) -> dict[str, Any]:
    """按冻结三项分别判定并给出联合结果；不引入任何替代口径。"""
    ee = float(metrics["ee_roi"])
    cv = float(metrics["core_cv"])
    pearson = float(metrics["target_pearson"])
    per_metric = {
        "ee_roi_pass": bool(ee >= ee_min),
        "core_cv_pass": bool(cv <= cv_max),
        "target_pearson_pass": bool(pearson >= pearson_min),
    }
    return {
        "thresholds": {"ee_roi_min": ee_min, "core_cv_max": cv_max,
                       "target_pearson_min": pearson_min},
        "per_metric": per_metric,
        "joint_pass": bool(all(per_metric.values())),
    }


def exposure_summary(frame: np.ndarray, *, full_scale: float = 4095.0) -> dict[str, float]:
    """曝光诊断：峰值、饱和像素数、均值与台基。

    这里只是读数；是否超曝由冻结门禁的饱和规则判定，本函数不放宽也不替代。
    """
    img = np.asarray(frame, dtype=np.float64)
    peak = float(img.max())
    return {
        "peak": peak,
        "saturation_px": int((img >= float(full_scale)).sum()),
        "mean": float(img.mean()),
        "pedestal": pedestal_estimate(img),
    }


def fwhm_from_frame(frame: np.ndarray, *, centre: tuple[float, float] | None = None) -> dict[str, float]:
    """沿质心所在行/列测半高全宽（CCD 像元），用于 PSF 尺度核对。

    半高取 ``pedestal + (peak - pedestal) / 2``；返回 ``None`` 的半宽表示无
    可用截面（例如全帧为常数）。
    """
    img = np.asarray(frame, dtype=np.float64)
    if centre is None:
        # FWHM 要过峰截面；用峰值像素定位，避免大范围台基把质心拉离光斑。
        row, col = np.unravel_index(int(np.argmax(img)), img.shape)
        cx, cy = float(col), float(row)
    else:
        cx, cy = float(centre[0]), float(centre[1])
    pedestal = pedestal_estimate(img)
    half = pedestal + 0.5 * (float(img.max()) - pedestal)

    def _width(profile: np.ndarray) -> float | None:
        above = np.where(profile >= half)[0]
        if above.size < 2:
            return None
        return float(above[-1] - above[0] + 1)

    col = int(round(cx))
    row = int(round(cy))
    if not (0 <= col < img.shape[1] and 0 <= row < img.shape[0]):
        raise ValueError(f"质心 ({cx}, {cy}) 落在帧 {img.shape} 之外")
    return {
        "fwhm_x_px": _width(img[row, :]),
        "fwhm_y_px": _width(img[:, col]),
        "pedestal": pedestal,
    }


def pupil_phase_fraction(
    phase_panel: np.ndarray,
    *,
    centre_xy: tuple[float, float],
    radius_px: float,
) -> float:
    """相位盘 hashed 幅度落在受照光瞳圆盘内的比例（光瞳门控诊断）。

    以相位相对灰中值的方差作为「被调制能量」的代理；圆盘外方差不计入。该值
    用于说明「相位作用于整块面板、光瞳仅占小部分」这一迁移误差，不参与冻结
    三项判定。
    """
    phase = np.asarray(phase_panel, dtype=np.float64)
    if phase.ndim != 2:
        raise ValueError(f"phase_panel 必须是二维, 得到 {phase.shape}")
    height, width = phase.shape
    yy, xx = np.mgrid[0:height, 0:width]
    disc = (xx - float(centre_xy[0])) ** 2 + (yy - float(centre_xy[1])) ** 2 <= float(radius_px) ** 2
    deviation = (phase - float(np.median(phase))) ** 2
    total = float(deviation.sum())
    if total <= 0:
        return 0.0
    return float(deviation[disc].sum() / total)
