"""点光斑检测：阈值分割、形态学闭运算、连通域筛选与加权亚像素质心。

算法来源为参考工程的多点光斑跟踪检测层，按本项目编码规范合并为独立可测模块。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np


def to_gray_uint8(frame: np.ndarray) -> np.ndarray:
    """把常见输入帧规范为 ``uint8`` 单通道灰度图。"""
    arr = np.asarray(frame)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def to_gray_float(frame: np.ndarray) -> np.ndarray:
    """把输入帧规范为 ``float32`` 单通道灰度图。"""
    return to_gray_uint8(frame).astype(np.float32)


@dataclass
class Spot:
    """单个光斑检测结果（全图像素坐标，x 向右、y 向下）。"""

    x: float
    y: float
    area: float
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h)
    peak: float = 0.0
    mean: float = 0.0
    circularity: float = 1.0
    saturated_frac: float = 0.0
    score: float = 0.0


@dataclass
class SpotDetectorConfig:
    """光斑检测参数。

    threshold: ``None`` 用 Otsu 自动阈值；给定数值则仅保留灰度严格大于该值的像素。
    local_threshold_frac: 连通域内二次定阈比例，与全局阈值取大者；``None`` 关闭。
    spatial_weight_scale: 质心空间权重高斯 σ（以等效半径为单位）；``None`` 关闭。
    min_area_frac / max_area_frac: 相对整帧像素数的面积上下限，换分辨率免调参。
    saturation_level / saturated_relax_frac / saturated_circularity_factor:
        过曝像素占比达到门限时，按系数放宽圆形度下限。
    """

    threshold: float | None = None
    blur_sigma: float = 1.0
    close_kernel: int = 3
    min_area: float = 4.0
    max_area: float | None = None
    min_area_frac: float | None = 3e-6
    max_area_frac: float | None = 0.01
    min_circularity: float = 0.2
    local_threshold_frac: float | None = 0.5
    spatial_weight_scale: float | None = 1.5
    saturation_level: float = 250.0
    saturated_relax_frac: float = 0.5
    saturated_circularity_factor: float = 0.7


def component_circularity(component: np.ndarray) -> float:
    """计算二值连通域的圆形度 ``4πA/P²``，取值 ``[0, 1]``。"""
    patch = np.asarray(component).astype(np.uint8)
    if patch.size == 0 or not patch.any():
        return 0.0
    contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 0:
        return 0.0
    area = float(cv2.contourArea(contour))
    return float(min(1.0, max(0.0, 4.0 * math.pi * area / (perimeter * perimeter))))


def weighted_center(xx: np.ndarray, yy: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """按权重计算亚像素质心。"""
    total = float(weights.sum())
    if total <= 0:
        return float(xx.mean()), float(yy.mean())
    cx = float((xx * weights).sum() / total)
    cy = float((yy * weights).sum() / total)
    return cx, cy


class SpotDetector:
    """阈值分割 + 闭运算 + 连通域面积/圆形度筛选 + 加权灰度质心。

    ``detect(frame, foreground_mask=None)``:
        不给掩膜时直接对整帧做模糊与 Otsu/固定阈值检测（无背景掩膜的相机径）；
        给定外部掩膜时直接以掩膜非零区域为候选，并在模糊/阈值前对空掩膜提前返回。
    """

    def __init__(self, config: SpotDetectorConfig | None = None, **kwargs: float | None):
        cfg = config or SpotDetectorConfig()
        if kwargs:
            cfg = replace(cfg, **kwargs)
        self.cfg = cfg

    @staticmethod
    def _circularity(component: np.ndarray) -> float:
        return component_circularity(component)

    def detect(self, frame: np.ndarray, foreground_mask: np.ndarray | None = None) -> list[Spot]:
        """检测一帧中的光斑候选。"""
        cfg = self.cfg
        external_mask = foreground_mask is not None
        if external_mask:
            mask_arr = np.asarray(foreground_mask)
            frame_arr = np.asarray(frame)
            if mask_arr.shape[:2] != frame_arr.shape[:2]:
                raise ValueError("前景掩膜尺寸必须与输入帧一致")
            if mask_arr.size == 0 or not np.any(mask_arr > 0):
                return []
            mask_binary = np.where(mask_arr > 0, 255, 0).astype(np.uint8)

        gray = to_gray_uint8(frame)
        if cfg.blur_sigma and cfg.blur_sigma > 0:
            blurred = cv2.GaussianBlur(gray, (0, 0), float(cfg.blur_sigma))
        else:
            blurred = gray

        if cfg.threshold is None:
            otsu_value, _ = cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
            )
            thr = float(otsu_value)
        else:
            thr = float(cfg.threshold)

        if external_mask:
            mask = mask_binary
        else:
            mask = cv2.compare(blurred, thr, cv2.CMP_GT)
        if cfg.close_kernel and cfg.close_kernel > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (int(cfg.close_kernel), int(cfg.close_kernel))
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        frame_level = (
            float(np.median(blurred[::4, ::4])) if external_mask else thr
        )
        img_h, img_w = gray.shape[:2]
        frame_area = float(img_h * img_w)
        min_area = float(cfg.min_area)
        if cfg.min_area_frac and cfg.min_area_frac > 0:
            min_area = max(min_area, float(cfg.min_area_frac) * frame_area)
        max_area: float | None = cfg.max_area
        if cfg.max_area_frac and cfg.max_area_frac > 0:
            frac_max = float(cfg.max_area_frac) * frame_area
            max_area = frac_max if max_area is None else min(float(max_area), frac_max)

        spots: list[Spot] = []
        for label in range(1, n_labels):
            area = float(stats[label, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            if max_area is not None and area > max_area:
                continue

            x0 = int(stats[label, cv2.CC_STAT_LEFT])
            y0 = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            comp = labels[y0 : y0 + h, x0 : x0 + w] == label

            raw_patch = gray[y0 : y0 + h, x0 : x0 + w]
            sat_count = int(np.count_nonzero(raw_patch[comp] >= float(cfg.saturation_level)))
            sat_frac = sat_count / max(1.0, area)
            min_circ = float(cfg.min_circularity)
            if sat_frac >= float(cfg.saturated_relax_frac):
                min_circ *= float(cfg.saturated_circularity_factor)
            circularity = self._circularity(comp)
            if circularity < min_circ:
                continue

            patch = blurred[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
            peak = float(patch[comp].max())
            # 外部掩膜只给出几何候选，仍需亮度门控，避免噪点或背景缓变被当成光点
            if external_mask and peak < thr:
                continue
            mean = float(patch[comp].mean())

            level = frame_level
            if cfg.local_threshold_frac is not None:
                outside = patch[~comp]
                bg = float(np.median(outside)) if outside.size else float(np.median(patch))
                level = max(thr, bg + float(cfg.local_threshold_frac) * (peak - bg))

            weights = np.where(comp, np.clip(patch - level, 0.0, None), 0.0).astype(np.float32)
            if float(weights.sum()) <= 0:
                weights = comp.astype(np.float32)

            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx, cy = weighted_center(xx, yy, weights)
            if cfg.spatial_weight_scale is not None and cfg.spatial_weight_scale > 0:
                sigma = float(cfg.spatial_weight_scale) * math.sqrt(area / math.pi)
                denom = 2.0 * sigma * sigma
                for _ in range(2):
                    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
                    wd = weights * np.exp(-r2 / denom)
                    if float(wd.sum()) <= 0:
                        break
                    cx, cy = weighted_center(xx, yy, wd)

            spots.append(
                Spot(
                    x=float(x0 + cx),
                    y=float(y0 + cy),
                    area=area,
                    bbox=(x0, y0, w, h),
                    peak=peak,
                    mean=mean,
                    circularity=circularity,
                    saturated_frac=sat_frac,
                    score=float(circularity * peak),
                )
            )
        return spots
