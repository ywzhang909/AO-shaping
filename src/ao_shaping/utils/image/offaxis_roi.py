"""离轴 +1 级硬件 ROI 目标掩膜、边框台基统计与整形质量判据算子（纯 NumPy/SciPy 叶子）。

本模块归属 ``utils/image/`` 叶子层：零 ``torch``、零硬件驱动、零高层依赖，
可供 ``algorithm/``、``optimizer/``、``tools/``、``gui/``、``ml/`` 与分析脚本直接复用。
"""

from __future__ import annotations

import math
import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import convolve1d, distance_transform_edt, generate_binary_structure, label

__all__ = [
    "FULL_SCALE",
    "ROI_BLUR_MARGIN_PX",
    "ROI_BORDER_MARGIN_PX",
    "SAT_LEVEL",
    "SHAPES",
    "SHAPE_LABELS",
    "TARGET_CHANGE_GEOMETRY",
    "TARGET_CHANGE_IDENTICAL",
    "TARGET_CHANGE_SIZE",
    "TARGET_CHANGE_TRANSLATION",
    "TargetChangeKind",
    "DynamicShapingMetrics",
    "TargetSpec",
    "MaskGeometry",
    "build_mask_target_masks",
    "build_mask_target_masks_with_evidence",
    "analyze_mask_support",
    "evaluate_mask_support",
    "mask_bbox_spec",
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

# 任意掩膜可分辨支持域的保守下限：以距离变换有效半径衡量，
# 小于该值的连通分量或孔洞在输入阶段直接拒绝，避免被模糊/降采样抹平。
MIN_MASK_COMPONENT_RADIUS_PX = 8.0
MIN_MASK_HOLE_RADIUS_PX = 8.0
MAX_MASK_HOLE_LEAKAGE = 0.50

# 实测覆盖下限（独立新增门，不参与 ``_mask_support_evidence`` 的原几何门）。
# 依据：实测支持域取 15% 峰值为门限，故低于门限的像素至多携带 15% 峰值强度。
# 要求一个连通分量自身核心像素与支持域像素各至少一半被实测支持域覆盖，
# 等价于把分量的明暗落差约束在 2 倍以内（一半在门限之上、一半在门限之下），
# 这既能排除"整块目标只有个别热点被照亮"这类伪整形，也允许边缘自然衰减的
# 形状；可分辨下限 8px 半径对应约 201px 的最小分量，单像素泄漏只有 0.5%，
# 远低于该门限。门限值在此声明为策略常数，改动需同步更新证据与测试。
MIN_MEASURED_CORE_COVERAGE = 0.5
MIN_MEASURED_SUPPORT_COVERAGE = 0.5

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

TARGET_CHANGE_IDENTICAL = "identical"
TARGET_CHANGE_TRANSLATION = "translation"
TARGET_CHANGE_SIZE = "size"
TARGET_CHANGE_GEOMETRY = "geometry"
TargetChangeKind = str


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
        for name, value in (
            ("offset_x_px", self.offset_x_px),
            ("offset_y_px", self.offset_y_px),
            ("half_w_px", self.half_w_px),
            ("half_h_px", self.half_h_px),
            ("edge_blur_px", self.edge_blur_px),
        ):
            try:
                finite = math.isfinite(float(value))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} 必须为有限数值: {value!r}") from exc
            if not finite:
                raise ValueError(f"{name} 必须为有限数值: {value!r}")
        if float(self.edge_blur_px) < 0.0:
            raise ValueError("edge_blur_px 不得为负")
        if float(self.half_w_px) <= 5.0 or float(self.half_h_px) <= 5.0:
            raise ValueError("目标半宽/半高必须大于 5 px")

    @property
    def geometry_fingerprint(self) -> str:
        """形状与尺寸指纹；位移不参与，便于纯平移零优化迁移。"""
        payload = {
            "shape": self.shape,
            "half_w_px": float(self.half_w_px),
            "half_h_px": float(self.half_h_px),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha1(encoded, usedforsecurity=False).hexdigest()

    def changes_from(self, previous: TargetSpec, *, translation_tol_px: float = 0.25) -> TargetChangeKind:
        """按闭环求解代价分类目标变化，供复用或重解选择。"""
        if self.shape != previous.shape:
            return TARGET_CHANGE_GEOMETRY
        size_changed = not math.isclose(
            float(self.half_w_px), float(previous.half_w_px), rel_tol=0.0, abs_tol=0.0
        ) or not math.isclose(
            float(self.half_h_px), float(previous.half_h_px), rel_tol=0.0, abs_tol=0.0
        )
        dx = float(self.offset_x_px) - float(previous.offset_x_px)
        dy = float(self.offset_y_px) - float(previous.offset_y_px)
        translated = math.isclose(dx, 0.0, abs_tol=translation_tol_px) and math.isclose(
            dy, 0.0, abs_tol=translation_tol_px
        )
        if not size_changed:
            return TARGET_CHANGE_IDENTICAL if translated else TARGET_CHANGE_TRANSLATION
        if self.shape == "rect" and previous.shape == "rect":
            return TARGET_CHANGE_SIZE
        return TARGET_CHANGE_GEOMETRY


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


def _foreground(mask: np.ndarray) -> np.ndarray:
    """把输入掩膜规约为严格二值前景。

    仅接受二维 bool、整数 0/1、浮点精确 0/1；拒绝非有限值、非二值整数/浮点、
    非二维输入与空前景。空前景在此处直接拒绝，后续不会再生成目标。
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError("掩膜必须为二维数组")
    if arr.dtype.kind not in "buif":
        raise ValueError("掩膜必须为布尔、整数或浮点数组")
    if not np.isfinite(arr).all():
        raise ValueError("掩膜不得包含非有限值")
    if arr.dtype.kind != "b" and not np.isin(arr, [0, 1]).all():
        raise ValueError("掩膜仅允许 0/1 二值输入")
    hard = arr != 0
    if not hard.any():
        raise ValueError("掩膜前景为空")
    return hard


def _mask_support_params(
    *, edge_blur_px: float, core_ratio: float, min_component_radius_px: float,
    min_hole_radius_px: float, max_hole_leakage: float,
) -> tuple[float, float, float, float, float]:
    """校验并归一化掩膜支持域参数，拒绝非有限值与越界阈值。"""

    def _finite(name: str, value: Any) -> float:
        try:
            out = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 必须为有限数值: {value!r}") from exc
        if not math.isfinite(out):
            raise ValueError(f"{name} 必须为有限数值: {value!r}")
        return out

    blur = _finite("edge_blur_px", edge_blur_px)
    ratio = _finite("core_ratio", core_ratio)
    min_comp = _finite("min_component_radius_px", min_component_radius_px)
    min_hole = _finite("min_hole_radius_px", min_hole_radius_px)
    max_leak = _finite("max_hole_leakage", max_hole_leakage)
    if blur < 0.0 or min_comp < 0.0 or min_hole < 0.0:
        raise ValueError("edge_blur_px 与可分辨半径下限不得为负")
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"core_ratio 必须在 (0, 1] 内: {ratio!r}")
    if not 0.0 <= max_leak <= 1.0:
        raise ValueError(f"max_hole_leakage 必须在 [0, 1] 内: {max_leak!r}")
    return blur, ratio, min_comp, min_hole, max_leak


@dataclass(frozen=True)
class MaskGeometry:
    """单轮掩膜几何上下文：连通分量、孔洞、距离/核心域与支持域统计。"""

    hard: np.ndarray
    labels: np.ndarray
    background_labels: np.ndarray
    core: np.ndarray
    target_norm: np.ndarray
    component_counts: np.ndarray
    component_core_counts: np.ndarray
    background_counts: np.ndarray
    components: tuple[dict[str, Any], ...]
    holes: tuple[dict[str, Any], ...]


def _compute_mask_geometry(
    hard: np.ndarray, *, edge_blur_px: float, core_ratio: float
) -> MaskGeometry:
    """一次性计算分量/孔洞/距离变换与支持域统计，避免逐分量整图 EDT。"""
    structure = generate_binary_structure(2, 1)
    rows = np.flatnonzero(hard.any(axis=1))
    cols = np.flatnonzero(hard.any(axis=0))
    background_labels, n_background = label(~hard, structure=structure)
    # 前景包围盒外全为背景；前景连通分量与距离变换都限制在该包围盒内计算。
    box = np.s_[:]
    distance = np.zeros(hard.shape, dtype=np.float64)
    if rows.size:
        box = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        labels_crop, n_components = label(hard[box], structure=structure)
        labels = np.zeros(hard.shape, dtype=labels_crop.dtype)
        labels[box] = labels_crop
        distance[box] = distance_transform_edt(np.pad(hard[box], 1))[1:-1, 1:-1]
    else:
        labels, n_components = label(hard, structure=structure)
    core = distance >= (core_ratio * float(distance.max()))
    image = np.zeros(hard.shape, dtype=np.float32)
    if rows.size:
        if edge_blur_px <= 0.5:
            image[box] = np.asarray(hard[box], dtype=np.float32)
        else:
            # 高斯核半径外恒为零，只在前景包围盒外扩核半径的区域内卷积并回填，
            # 其余位置保持零填充，与整图零边界卷积逐位一致。
            pad = int(round(2.5 * float(edge_blur_px)))
            top = max(0, int(rows[0]) - pad)
            bottom = min(hard.shape[0], int(rows[-1]) + 1 + pad)
            left = max(0, int(cols[0]) - pad)
            right = min(hard.shape[1], int(cols[-1]) + 1 + pad)
            blur_box = np.s_[top:bottom, left:right]
            image[blur_box] = separable_gaussian_blur_np(hard[blur_box], edge_blur_px)
    else:
        image = separable_gaussian_blur_np(hard, edge_blur_px)
    total = float(image.sum(dtype=np.float64))
    if total <= 0.0:
        raise ValueError("掩膜模糊后总强度必须为正")
    target_norm = np.asarray(image / total, dtype=np.float32)
    support = target_norm >= (0.15 * float(target_norm.max()))

    flat_labels = labels.ravel()
    comp_len = n_components + 1
    if rows.size:
        box_flat = labels[box].ravel()
        counts = np.bincount(box_flat, minlength=comp_len)
        counts[0] += hard.size - box_flat.size
        radii = np.zeros(comp_len, dtype=np.float64)
        np.maximum.at(radii, box_flat, distance[box].ravel())
    else:
        counts = np.bincount(flat_labels, minlength=comp_len)
        radii = np.zeros(comp_len, dtype=np.float64)
        np.maximum.at(radii, flat_labels, distance.ravel())
    core_counts = np.bincount(flat_labels[core.ravel()], minlength=comp_len)
    support_counts = np.bincount(flat_labels[support.ravel()], minlength=comp_len)
    components = tuple(
        {"index": k, "pixels": int(counts[k]), "radius_px": float(radii[k]),
         "core_coverage": float(core_counts[k] / counts[k]),
         "support_coverage": float(support_counts[k] / counts[k])}
        for k in range(1, comp_len)
    )

    flat_bg = background_labels.ravel()
    bg_len = n_background + 1
    bg_counts = np.bincount(flat_bg, minlength=bg_len)
    edge_labels = set(np.unique(np.concatenate((
        background_labels[0, :], background_labels[-1, :],
        background_labels[:, 0], background_labels[:, -1],
    ))).tolist())
    hole_labels = tuple(k for k in range(1, bg_len) if k not in edge_labels)
    bg_radii = np.zeros(bg_len, dtype=np.float64)
    if hole_labels:
        # 只有存在封闭孔洞时才需要背景距离变换；无孔掩膜可省去整幅 EDT。
        # 封闭孔洞不接触图像边界，必落在前景包围盒内，且盒内像素到最近前景零的
        # 距离与全图一致；只在包围盒内计算背景 EDT 并回填全图标签布局。
        background_distance = np.zeros(hard.shape, dtype=np.float64)
        background_distance[box] = distance_transform_edt(np.pad(~hard[box], 1))[1:-1, 1:-1]
        np.maximum.at(bg_radii, flat_bg, background_distance.ravel())
    bg_support = np.bincount(flat_bg[support.ravel()], minlength=bg_len)
    holes = tuple(
        {"index": k, "pixels": int(bg_counts[k]), "radius_px": float(bg_radii[k]),
         "support_leakage": float(bg_support[k] / bg_counts[k])}
        for k in hole_labels
    )
    return MaskGeometry(
        hard=hard, labels=labels, background_labels=background_labels, core=core,
        target_norm=target_norm, component_counts=counts,
        component_core_counts=core_counts, background_counts=bg_counts,
        components=components, holes=holes,
    )


def _mask_support_evidence(
    geometry: MaskGeometry, *, core_ratio: float, min_component_radius_px: float,
    min_hole_radius_px: float, max_hole_leakage: float,
) -> dict[str, Any]:
    """核对连通分量覆盖与孔洞泄漏，输出可复核证据；不合格时给出原因。"""
    reasons: list[str] = []
    components = [dict(stats) for stats in geometry.components]
    for stats in components:
        k, radius = stats["index"], stats["radius_px"]
        if radius < min_component_radius_px:
            reasons.append(
                f"连通分量 {k} 有效半径 {radius:.1f}px 小于可分辨下限 "
                f"{min_component_radius_px:.1f}px")
        core_cov, support_cov = stats["core_coverage"], stats["support_coverage"]
        if core_cov <= 0.0 or support_cov <= 0.0:
            reasons.append(
                f"连通分量 {k} 在支持域/核心域无覆盖"
                f"（core={core_cov:.3f}, support={support_cov:.3f})")
    holes = [dict(stats) for stats in geometry.holes]
    for stats in holes:
        k, radius, leakage = stats["index"], stats["radius_px"], stats["support_leakage"]
        if radius < min_hole_radius_px:
            reasons.append(
                f"孔洞 {k} 有效半径 {radius:.1f}px 小于可分辨下限 {min_hole_radius_px:.1f}px")
        if leakage > max_hole_leakage:
            reasons.append(f"孔洞 {k} 支持域泄漏 {leakage:.2f} 超过上限 {max_hole_leakage:.2f}")
    return {"ok": not reasons, "reasons": reasons, "components": components, "holes": holes,
            "core_ratio": float(core_ratio), "blur_margin_px": ROI_BLUR_MARGIN_PX}


def _field_gate(
    components: list[dict[str, Any]],
    min_core_coverage: float,
    min_support_coverage: float,
) -> dict[str, Any]:
    """独立的实测覆盖下限门：逐分量核对核心/支持覆盖，不修改原几何门。"""
    reasons: list[str] = []
    for stats in components:
        k = stats["index"]
        core_cov = float(stats.get("measured_core_coverage", 0.0))
        supp_cov = float(stats.get("measured_support_coverage", 0.0))
        if core_cov < min_core_coverage:
            reasons.append(
                f"连通分量 {k} 实测核心覆盖 {core_cov:.3f} 低于下限 {min_core_coverage:.2f}")
        if supp_cov < min_support_coverage:
            reasons.append(
                f"连通分量 {k} 实测支持域覆盖 {supp_cov:.3f} 低于下限 {min_support_coverage:.2f}")
    return {
        "field_ok": not reasons,
        "field_reasons": reasons,
        "min_measured_core_coverage": min_core_coverage,
        "min_measured_support_coverage": min_support_coverage,
    }


def analyze_mask_support(
    mask: np.ndarray, *, edge_blur_px: float = 4.0, core_ratio: float = 0.25,
    min_component_radius_px: float = MIN_MASK_COMPONENT_RADIUS_PX,
    min_hole_radius_px: float = MIN_MASK_HOLE_RADIUS_PX,
    max_hole_leakage: float = MAX_MASK_HOLE_LEAKAGE,
) -> dict[str, Any]:
    """评估任意掩膜的可分辨支持域，返回证据；仅做校验，不生成目标。"""
    hard = _foreground(mask)
    blur, ratio, min_comp, min_hole, max_leak = _mask_support_params(
        edge_blur_px=edge_blur_px, core_ratio=core_ratio,
        min_component_radius_px=min_component_radius_px,
        min_hole_radius_px=min_hole_radius_px, max_hole_leakage=max_hole_leakage)
    geometry = _compute_mask_geometry(hard, edge_blur_px=blur, core_ratio=ratio)
    evidence = _mask_support_evidence(
        geometry, core_ratio=ratio, min_component_radius_px=min_comp,
        min_hole_radius_px=min_hole, max_hole_leakage=max_leak)
    # 干跑无实测帧，仍完整执行同一套 EDT 几何，并声明执行期将套用的实测覆盖下限。
    # ``field_ok`` 在干跑阶段恒为 None（未测），执行期由 ``evaluate_mask_support`` 判定。
    evidence.update(
        field_ok=None,
        field_reasons=["干跑未采集实测帧，实测覆盖下限在采集后判定"],
        min_measured_core_coverage=MIN_MEASURED_CORE_COVERAGE,
        min_measured_support_coverage=MIN_MEASURED_SUPPORT_COVERAGE,
        geometry_checked=True,
    )
    return evidence


def _checked_geometry(
    hard: np.ndarray, geometry: MaskGeometry | None,
    *, edge_blur_px: float, core_ratio: float,
) -> MaskGeometry:
    if geometry is None:
        return _compute_mask_geometry(hard, edge_blur_px=edge_blur_px, core_ratio=core_ratio)
    if not isinstance(geometry, MaskGeometry):
        raise ValueError("geometry 必须为 MaskGeometry 或 None")
    if geometry.hard.shape != hard.shape or not np.array_equal(geometry.hard, hard):
        raise ValueError("geometry 与掩膜尺寸或内容不一致")
    return geometry


def evaluate_mask_support(
    mask: np.ndarray, frame: np.ndarray, geometry: MaskGeometry | None = None, *,
    edge_blur_px: float = 4.0, core_ratio: float = 0.25,
    min_component_radius_px: float = MIN_MASK_COMPONENT_RADIUS_PX,
    min_hole_radius_px: float = MIN_MASK_HOLE_RADIUS_PX,
    max_hole_leakage: float = MAX_MASK_HOLE_LEAKAGE,
    min_core_coverage: float = MIN_MEASURED_CORE_COVERAGE,
    min_support_coverage: float = MIN_MEASURED_SUPPORT_COVERAGE,
) -> dict[str, Any]:
    """结合实测 ROI 帧核对每分量覆盖与孔洞泄漏；不传 geometry 时重算，传入单轮几何复用。

    ``ok``/``reasons`` 保持原几何 + 实测覆盖大于零的判据不变；``field_ok``/
    ``field_reasons`` 是独立新增的实测覆盖下限门，退回原门不依赖它。
    """
    hard = _foreground(mask)
    blur, ratio, min_comp, min_hole, max_leak = _mask_support_params(
        edge_blur_px=edge_blur_px, core_ratio=core_ratio,
        min_component_radius_px=min_component_radius_px,
        min_hole_radius_px=min_hole_radius_px, max_hole_leakage=max_hole_leakage)
    min_core_cov = float(min_core_coverage)
    min_supp_cov = float(min_support_coverage)
    if not (math.isfinite(min_core_cov) and math.isfinite(min_supp_cov)):
        raise ValueError("实测覆盖下限必须为有限数值")
    if not 0.0 < min_core_cov <= 1.0 or not 0.0 < min_supp_cov <= 1.0:
        raise ValueError("实测覆盖下限必须在 (0, 1] 内")
    frame_arr = np.asarray(frame)
    if frame_arr.ndim != 2:
        raise ValueError("实测帧必须为二维数组")
    if frame_arr.shape != hard.shape:
        raise ValueError(f"实测帧尺寸 {frame_arr.shape} 与掩膜尺寸 {hard.shape} 不一致")
    if frame_arr.dtype.kind not in "buif":
        raise ValueError("实测帧必须为布尔、整数或浮点数组")
    if not np.isfinite(frame_arr).all():
        raise ValueError("实测帧不得包含非有限值")

    frame_f = frame_arr.astype(np.float32, copy=False)
    bg, sigma = roi_border_bg_stats(frame_f)
    excess = np.maximum(frame_f - np.float32(bg), np.float32(0.0))
    peak_excess = float(excess.max())
    measured_reasons: list[str] = []
    if peak_excess <= 0.0:
        measured_support = np.zeros(hard.shape, dtype=bool)
        measured_reasons.append("实测帧无有效离轴信号")
    else:
        measured_support = excess >= np.float32(0.15 * peak_excess)

    geometry = _checked_geometry(hard, geometry, edge_blur_px=blur, core_ratio=ratio)
    base = _mask_support_evidence(
        geometry, core_ratio=ratio, min_component_radius_px=min_comp,
        min_hole_radius_px=min_hole, max_hole_leakage=max_leak)
    reasons = list(base["reasons"]) + measured_reasons

    flat_labels = geometry.labels.ravel()
    # 无权 bincount 只统计被测支撑像素所属的标签，避免对整图做 float64 加权，
    # 结果仍为整数计数，与原加权口径完全等价。
    measured_counts = np.bincount(
        flat_labels[measured_support.ravel()], minlength=geometry.component_counts.size)
    covered_core = np.bincount(
        flat_labels[(geometry.core & measured_support).ravel()],
        minlength=geometry.component_core_counts.size)
    components: list[dict[str, Any]] = []
    for raw in base["components"]:
        k = raw["index"]
        core_pixels = int(geometry.component_core_counts[k])
        core_cov = float(covered_core[k] / core_pixels) if core_pixels > 0 else 0.0
        pixels = int(geometry.component_counts[k])
        support_cov = float(measured_counts[k] / pixels) if pixels > 0 else 0.0
        components.append(
            dict(raw, measured_core_coverage=core_cov, measured_support_coverage=support_cov))
        if core_cov <= 0.0 or support_cov <= 0.0:
            reasons.append(
                f"连通分量 {k} 实测覆盖不足"
                f"（core={core_cov:.3f}, support={support_cov:.3f})")

    flat_bg = geometry.background_labels.ravel()
    bg_measured = np.bincount(
        flat_bg[measured_support.ravel()], minlength=geometry.background_counts.size)
    holes: list[dict[str, Any]] = []
    for raw in base["holes"]:
        k = raw["index"]
        hole_pixels = int(geometry.background_counts[k])
        leakage = float(bg_measured[k] / hole_pixels) if hole_pixels > 0 else 0.0
        holes.append(dict(raw, measured_support_leakage=leakage))
        if leakage > max_leak:
            reasons.append(f"孔洞 {k} 实测支持域泄漏 {leakage:.2f} 超过上限 {max_leak:.2f}")

    return {"ok": not reasons, "reasons": reasons, "components": components, "holes": holes,
            "core_ratio": ratio, "blur_margin_px": ROI_BLUR_MARGIN_PX,
            "bg_median": float(bg), "bg_sigma": float(sigma), "peak_excess": peak_excess,
            "geometry_checked": True,
            **_field_gate(components, min_core_cov, min_supp_cov)}


def mask_bbox_spec(mask: np.ndarray) -> TargetSpec:
    """由掩膜前景最小外接矩形构造 ``rect`` 目标规格。"""
    hard = _foreground(mask)
    y, x = np.nonzero(hard)
    h, w = hard.shape
    return TargetSpec(
        shape="rect",
        offset_x_px=float(x.min() + x.max() - w) / 2,
        offset_y_px=float(y.min() + y.max() - h) / 2,
        half_w_px=max(6.0, float(np.ptp(x) + 1) / 2),
        half_h_px=max(6.0, float(np.ptp(y) + 1) / 2),
    )


def build_mask_target_masks_with_evidence(
    mask: np.ndarray,
    *,
    edge_blur_px: float = 4.0,
    core_ratio: float = 0.25,
    min_component_radius_px: float = MIN_MASK_COMPONENT_RADIUS_PX,
    min_hole_radius_px: float = MIN_MASK_HOLE_RADIUS_PX,
    max_hole_leakage: float = MAX_MASK_HOLE_LEAKAGE,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], MaskGeometry]:
    """由任意掩膜生成归一化目标、核心掩膜、支持域证据与单轮几何上下文。"""
    hard = _foreground(mask)
    blur, ratio, min_comp, min_hole, max_leak = _mask_support_params(
        edge_blur_px=edge_blur_px, core_ratio=core_ratio,
        min_component_radius_px=min_component_radius_px,
        min_hole_radius_px=min_hole_radius_px, max_hole_leakage=max_hole_leakage)
    geometry = _compute_mask_geometry(hard, edge_blur_px=blur, core_ratio=ratio)
    evidence = _mask_support_evidence(
        geometry, core_ratio=ratio, min_component_radius_px=min_comp,
        min_hole_radius_px=min_hole, max_hole_leakage=max_leak)
    if not evidence["ok"]:
        raise ValueError("掩膜支持域不可分辨: " + "; ".join(evidence["reasons"]))
    return geometry.target_norm.copy(), geometry.core.copy(), evidence, geometry


def build_mask_target_masks(
    mask: np.ndarray,
    *,
    edge_blur_px: float = 4.0,
    core_ratio: float = 0.25,
    min_component_radius_px: float = MIN_MASK_COMPONENT_RADIUS_PX,
    min_hole_radius_px: float = MIN_MASK_HOLE_RADIUS_PX,
    max_hole_leakage: float = MAX_MASK_HOLE_LEAKAGE,
) -> tuple[np.ndarray, np.ndarray]:
    """由任意掩膜生成归一化平滑目标与核心掩膜，并在输入阶段拒绝不可分辨支持域。"""
    target_norm, core, _evidence, _geometry = build_mask_target_masks_with_evidence(
        mask,
        edge_blur_px=edge_blur_px,
        core_ratio=core_ratio,
        min_component_radius_px=min_component_radius_px,
        min_hole_radius_px=min_hole_radius_px,
        max_hole_leakage=max_hole_leakage,
    )
    return target_norm, core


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
    blur = float(spec.edge_blur_px)
    # 各形状前景外延不超过 1.15 半宽/半高；只在覆盖前景与高斯核半径的窗口内
    # 生成掩膜并模糊，窗口外恒为零，与整图零填充口径逐位一致。
    pad = int(round(2.5 * blur)) if blur > 0.5 else 0
    margin_x = 1.3 * hw + pad + 2.0
    margin_y = 1.3 * hh + pad + 2.0
    x0 = min(max(int(np.floor(cx - margin_x)), 0), roi_w)
    x1 = min(max(int(np.ceil(cx + margin_x)) + 1, x0), roi_w)
    y0 = min(max(int(np.floor(cy - margin_y)), 0), roi_h)
    y1 = min(max(int(np.ceil(cy + margin_y)) + 1, y0), roi_h)
    yy = np.arange(y0, y1, dtype=np.float32)[:, None]
    xx = np.arange(x0, x1, dtype=np.float32)[None, :]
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

    patch = hard.astype(np.float32)
    if blur > 0.5:
        patch = separable_gaussian_blur_np(patch, blur)
    img = np.zeros((roi_h, roi_w), dtype=np.float32)
    img[y0:y1, x0:x1] = patch

    total = float(img.sum(dtype=np.float64))
    if total <= 0.0:
        raise ValueError(f"目标掩膜为空: {spec}")
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] / total).astype(np.float32)
    core_full = np.zeros((roi_h, roi_w), dtype=bool)
    core_full[y0:y1, x0:x1] = core
    if not np.any(core_full):
        core_full[y0:y1, x0:x1] = hard
    return img, core_full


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
