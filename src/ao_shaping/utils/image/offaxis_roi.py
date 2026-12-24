"""离轴 +1 级硬件 ROI 目标掩膜、边框台基统计与整形质量判据算子（纯 NumPy/SciPy 叶子）。

本模块归属 ``utils/image/`` 叶子层：零 ``torch``、零硬件驱动、零高层依赖，
可供 ``algorithm/``、``optimizer/``、``tools/``、``gui/``、``ml/`` 与分析脚本直接复用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d

__all__ = [
    "FULL_SCALE",
    "ROI_BLUR_MARGIN_PX",
    "ROI_BORDER_MARGIN_PX",
    "SAT_LEVEL",
    "SHAPES",
    "SHAPE_LABELS",
    "DynamicShapingMetrics",
    "TargetSpec",
    "build_target_mask",
    "evaluate_roi_metrics",
    "max_target_half_h",
    "max_target_half_px",
    "max_target_half_w",
    "max_target_offset_px",
    "max_target_offset_x",
    "max_target_offset_y",
    "roi_border_bg_stats",
    "separable_gaussian_blur_np",
    "validate_target_geometry",
]

FULL_SCALE = 4095
SAT_LEVEL = int(0.95 * FULL_SCALE)
ROI_BORDER_MARGIN_PX = 32.0
ROI_BLUR_MARGIN_PX = 10.0

SHAPES: tuple[str, ...] = (
    "square",
    "circle",
    "cross",
    "star",
    "ring",
    "dual_spot",
    "triangle",
)

SHAPE_LABELS: dict[str, str] = {
    "square": "方形",
    "circle": "圆形",
    "cross": "十字",
    "star": "星形",
    "ring": "圆环",
    "dual_spot": "双光斑",
    "triangle": "三角形",
}


@dataclass(frozen=True)
class TargetSpec:
    """动态闭环目标规格（ROI 坐标系，允许在闭环运行期间随时热切换）。"""

    shape: str = "square"
    offset_x_px: float = 0.0
    offset_y_px: float = 0.0
    half_w_px: float = 75.0
    half_h_px: float = 75.0
    edge_blur_px: float = 4.0

    def __post_init__(self) -> None:
        if self.shape not in SHAPES and self.shape != "rect":
            raise ValueError(f"不支持的目标形状: {self.shape!r}")
        if self.half_w_px <= 5.0 or self.half_h_px <= 5.0:
            raise ValueError("目标半宽/半高必须大于 5 px")


def _roi_wh(roi_size: tuple[int, int]) -> tuple[int, int]:
    if len(roi_size) != 2:
        raise ValueError(f"roi_size 必须为 (width, height): {roi_size!r}")
    w, h = int(roi_size[0]), int(roi_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"roi_size 必须为正整数: {roi_size!r}")
    return w, h


def max_target_half_w(
    roi_size: tuple[int, int],
    *,
    offset_x_px: float = 0.0,
    border_px: float = ROI_BORDER_MARGIN_PX,
    blur_margin_px: float = ROI_BLUR_MARGIN_PX,
) -> float:
    """给定水平偏移时目标半宽在 ROI 安全窗内的几何上限（px）。"""
    w, _ = _roi_wh(roi_size)
    return max(0.0, w / 2.0 - abs(float(offset_x_px)) - float(border_px) - float(blur_margin_px))


def max_target_half_h(
    roi_size: tuple[int, int],
    *,
    offset_y_px: float = 0.0,
    border_px: float = ROI_BORDER_MARGIN_PX,
    blur_margin_px: float = ROI_BLUR_MARGIN_PX,
) -> float:
    """给定垂直偏移时目标半高在 ROI 安全窗内的几何上限（px）。"""
    _, h = _roi_wh(roi_size)
    return max(0.0, h / 2.0 - abs(float(offset_y_px)) - float(border_px) - float(blur_margin_px))


def max_target_half_px(
    roi_size: tuple[int, int],
    *,
    offset_x_px: float = 0.0,
    offset_y_px: float = 0.0,
    border_px: float = ROI_BORDER_MARGIN_PX,
    blur_margin_px: float = ROI_BLUR_MARGIN_PX,
) -> float:
    """目标在给定偏移下可用的最大正方形半边长（半宽/半高共用上限，px）。"""
    return min(
        max_target_half_w(
            roi_size, offset_x_px=offset_x_px, border_px=border_px, blur_margin_px=blur_margin_px
        ),
        max_target_half_h(
            roi_size, offset_y_px=offset_y_px, border_px=border_px, blur_margin_px=blur_margin_px
        ),
    )


def max_target_offset_x(
    roi_size: tuple[int, int],
    *,
    half_w_px: float,
    border_px: float = ROI_BORDER_MARGIN_PX,
    blur_margin_px: float = ROI_BLUR_MARGIN_PX,
) -> float:
    """给定目标半宽时，水平偏移允许的最大绝对值（px）。"""
    w, _ = _roi_wh(roi_size)
    return max(0.0, w / 2.0 - float(half_w_px) - float(border_px) - float(blur_margin_px))


def max_target_offset_y(
    roi_size: tuple[int, int],
    *,
    half_h_px: float,
    border_px: float = ROI_BORDER_MARGIN_PX,
    blur_margin_px: float = ROI_BLUR_MARGIN_PX,
) -> float:
    """给定目标半高时，垂直偏移允许的最大绝对值（px）。"""
    _, h = _roi_wh(roi_size)
    return max(0.0, h / 2.0 - float(half_h_px) - float(border_px) - float(blur_margin_px))


def max_target_offset_px(
    roi_size: tuple[int, int],
    *,
    half_w_px: float,
    half_h_px: float,
    border_px: float = ROI_BORDER_MARGIN_PX,
    blur_margin_px: float = ROI_BLUR_MARGIN_PX,
) -> tuple[float, float]:
    """给定目标半宽/半高时，水平与垂直偏移允许的最大绝对值 ``(max_ox, max_oy)``（px）。"""
    return (
        max_target_offset_x(
            roi_size, half_w_px=half_w_px, border_px=border_px, blur_margin_px=blur_margin_px
        ),
        max_target_offset_y(
            roi_size, half_h_px=half_h_px, border_px=border_px, blur_margin_px=blur_margin_px
        ),
    )


def _rect_point_clearance(
    cx: float, cy: float, half_w: float, half_h: float, px: float, py: float
) -> float:
    dx = max(abs(px - cx) - half_w, 0.0)
    dy = max(abs(py - cy) - half_h, 0.0)
    return math.hypot(dx, dy)


def validate_target_geometry(
    spec: TargetSpec,
    roi_size: tuple[int, int],
    *,
    border_px: float = ROI_BORDER_MARGIN_PX,
    blur_margin_px: float = ROI_BLUR_MARGIN_PX,
    zero_xy_ccd: tuple[float, float] | None = None,
    roi_center_xy: tuple[float, float] | None = None,
    zero_order_margin_px: float = 24.0,
) -> None:
    """校验目标完全落在 ROI 安全窗内且不与零级光斑重叠，违规时抛出 ``ValueError``。"""
    w, h = _roi_wh(roi_size)
    hw_limit = max_target_half_w(
        roi_size,
        offset_x_px=spec.offset_x_px,
        border_px=border_px,
        blur_margin_px=blur_margin_px,
    )
    hh_limit = max_target_half_h(
        roi_size,
        offset_y_px=spec.offset_y_px,
        border_px=border_px,
        blur_margin_px=blur_margin_px,
    )
    if spec.half_w_px > hw_limit + 1e-9:
        raise ValueError(
            f"目标半宽 {spec.half_w_px:.1f}px 超出 ROI {w}x{h} 水平安全上限 {hw_limit:.1f}px"
            f"（偏移 {spec.offset_x_px:.1f}px，边距 {float(border_px) + float(blur_margin_px):.0f}px）"
        )
    if spec.half_h_px > hh_limit + 1e-9:
        raise ValueError(
            f"目标半高 {spec.half_h_px:.1f}px 超出 ROI {w}x{h} 垂直安全上限 {hh_limit:.1f}px"
            f"（偏移 {spec.offset_y_px:.1f}px，边距 {float(border_px) + float(blur_margin_px):.0f}px）"
        )
    if zero_xy_ccd is not None and roi_center_xy is not None:
        zx = float(zero_xy_ccd[0]) - float(roi_center_xy[0])
        zy = float(zero_xy_ccd[1]) - float(roi_center_xy[1])
        clearance = _rect_point_clearance(
            spec.offset_x_px,
            spec.offset_y_px,
            spec.half_w_px + float(blur_margin_px),
            spec.half_h_px + float(blur_margin_px),
            zx,
            zy,
        )
        if clearance <= float(zero_order_margin_px):
            raise ValueError(
                f"目标与零级光斑重叠或过近（间隙 {clearance:.1f}px <= {float(zero_order_margin_px):.1f}px）"
            )


@dataclass(frozen=True)
class DynamicShapingMetrics:
    """单帧 ROI 实测指标（扣四边中位数台基主口径）。"""

    bg_median: float
    bg_sigma: float
    peak: float
    saturated_px: int
    total_excess: float
    ee_window: float
    target_pearson_roi: float
    core_mean_bgsub: float
    core_cv_bgsub: float
    roi_snr: float
    rel_l2: float

    def passes_gate(self, pearson_min: float = 0.75, cv_max: float = 0.35) -> bool:
        return (
            self.saturated_px == 0
            and self.target_pearson_roi >= pearson_min
            and self.core_cv_bgsub <= cv_max
            and self.ee_window >= 0.35
            and self.roi_snr >= 10.0
        )

    def composite_score(self) -> float:
        return 2.0 * self.target_pearson_roi - 1.2 * self.core_cv_bgsub + 0.8 * self.ee_window


def roi_border_bg_stats(frame: np.ndarray, border_px: int = 32) -> tuple[float, float]:
    """用 ROI 四边环带像素估计稳健台基中位数与 MAD 噪声标准差。"""
    b = min(border_px, frame.shape[0] // 6, frame.shape[1] // 6)
    ring = np.concatenate(
        [
            frame[:b, :].ravel(),
            frame[-b:, :].ravel(),
            frame[:, :b].ravel(),
            frame[:, -b:].ravel(),
        ]
    ).astype(np.float32, copy=False)
    med = float(np.median(ring))
    mad = float(np.median(np.abs(ring - med)))
    return med, float(max(1.4826 * mad, 0.5))


def separable_gaussian_blur_np(img: np.ndarray, sigma: float) -> np.ndarray:
    """纯 NumPy/SciPy 可分离 1D 高斯模糊（零填充边界，与 PyTorch 2D padding 卷积口径一致）。"""
    arr = np.asarray(img, dtype=np.float32)
    if sigma <= 0.5:
        return arr
    k = max(3, 2 * int(round(2.5 * sigma)) + 1)
    ax = np.arange(k, dtype=np.float32) - (k - 1) / 2.0
    g1 = np.exp(-0.5 * (ax / float(sigma)) ** 2)
    g1 /= float(g1.sum())
    tmp = convolve1d(arr, g1, axis=1, mode="constant", cval=0.0)
    return np.asarray(convolve1d(tmp, g1, axis=0, mode="constant", cval=0.0), dtype=np.float32)


def build_target_mask(
    spec: TargetSpec,
    roi_h: int,
    roi_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """根据 ``TargetSpec`` 在 ROI 坐标系生成归一化平滑目标强度与内部核心掩膜。"""
    cx = float(roi_w / 2.0 + spec.offset_x_px)
    cy = float(roi_h / 2.0 + spec.offset_y_px)
    hw = float(spec.half_w_px)
    hh = float(spec.half_h_px)
    yy = np.arange(roi_h, dtype=np.float32)[:, None]
    xx = np.arange(roi_w, dtype=np.float32)[None, :]
    dx = (xx - cx) / max(hw, 1.0)
    dy = (yy - cy) / max(hh, 1.0)
    r = np.hypot(dx, dy)

    if spec.shape in ("square", "rect"):
        hard = (np.abs(dx) <= 1.0) & (np.abs(dy) <= 1.0)
        core = (np.abs(dx) <= 0.78) & (np.abs(dy) <= 0.78)
    elif spec.shape == "circle":
        hard = r <= 1.0
        core = r <= 0.78
    elif spec.shape == "cross":
        arm = 0.38
        hard = ((np.abs(dx) <= 1.0) & (np.abs(dy) <= arm)) | ((np.abs(dx) <= arm) & (np.abs(dy) <= 1.0))
        core = ((np.abs(dx) <= 0.82) & (np.abs(dy) <= 0.24)) | ((np.abs(dx) <= 0.24) & (np.abs(dy) <= 0.82))
    elif spec.shape == "star":
        theta = np.arctan2(dy, dx)
        rad_lim = 0.72 + 0.30 * np.cos(5.0 * (theta + np.pi / 2.0))
        hard = r <= rad_lim
        core = r <= 0.75 * rad_lim
    elif spec.shape == "ring":
        hard = (r >= 0.45) & (r <= 1.0)
        core = (r >= 0.58) & (r <= 0.88)
    elif spec.shape == "dual_spot":
        r1 = np.hypot((xx - (cx - 0.65 * hw)) / (0.42 * hw), (yy - cy) / (0.42 * hh))
        r2 = np.hypot((xx - (cx + 0.65 * hw)) / (0.42 * hw), (yy - cy) / (0.42 * hh))
        hard = (r1 <= 1.0) | (r2 <= 1.0)
        core = (r1 <= 0.72) | (r2 <= 0.72)
    elif spec.shape == "triangle":
        y_n = (yy - cy) / max(hh, 1.0)
        x_n = (xx - cx) / max(hw, 1.0)
        hard = (y_n <= 0.85) & (y_n >= -1.0) & (np.abs(x_n) <= (y_n + 1.0) * 0.62)
        core = (y_n <= 0.65) & (y_n >= -0.60) & (np.abs(x_n) <= (y_n + 0.78) * 0.46)
    else:
        raise ValueError(f"未知目标形状: {spec.shape!r}")

    img = hard.astype(np.float32)
    if spec.edge_blur_px > 0.5:
        img = separable_gaussian_blur_np(img, spec.edge_blur_px)

    total = float(img.sum(dtype=np.float64))
    if total <= 0.0:
        raise ValueError(f"目标掩膜为空: {spec}")
    img = (img / total).astype(np.float32)
    if not np.any(core):
        core = hard
    return img, core


def evaluate_roi_metrics(
    frame: np.ndarray,
    target_norm: np.ndarray,
    core_mask: np.ndarray,
) -> DynamicShapingMetrics:
    """计算离轴 +1 级硬件 ROI 实测主判据与并列诊断量（纯 NumPy 离线/CPU 通用入口）。"""
    bg, sigma = roi_border_bg_stats(frame)
    excess = np.maximum(frame.astype(np.float32) - np.float32(bg), np.float32(0.0))
    total_ex = float(excess.sum(dtype=np.float64))
    t = np.asarray(target_norm, dtype=np.float32)
    support = t >= (0.15 * float(t.max()))
    box_ex = float(excess[support].sum(dtype=np.float64))
    ee_window = box_ex / max(total_ex, 1e-9)

    x_v = excess.ravel()
    y_v = t.ravel()
    xm = x_v - float(x_v.mean(dtype=np.float64))
    ym = y_v - float(y_v.mean(dtype=np.float64))
    denom = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    pearson = float(np.dot(xm, ym) / denom) if denom > 1e-12 else 0.0

    core_vals = excess[core_mask]
    core_mean = float(core_vals.mean(dtype=np.float64)) if core_vals.size else 0.0
    core_std = float(core_vals.std(dtype=np.float64)) if core_vals.size else 0.0
    core_cv = core_std / core_mean if core_mean > 1e-6 else 99.0
    roi_snr = core_mean / max(sigma, 0.5)

    e_norm = excess / np.float32(max(total_ex, 1e-9))
    rel_l2 = float(np.linalg.norm(e_norm - t) / max(float(np.linalg.norm(t)), 1e-12))

    return DynamicShapingMetrics(
        bg_median=bg,
        bg_sigma=sigma,
        peak=float(frame.max()),
        saturated_px=int(np.count_nonzero(frame >= FULL_SCALE)),
        total_excess=total_ex,
        ee_window=ee_window,
        target_pearson_roi=pearson,
        core_mean_bgsub=core_mean,
        core_cv_bgsub=core_cv,
        roi_snr=roi_snr,
        rel_l2=rel_l2,
    )
