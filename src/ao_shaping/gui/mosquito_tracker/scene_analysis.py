"""场景前景分析：连通域标签复用、点光源/异物分流与局部白顶帽补检。

与前级背景掩膜共享同一次连通域标注结果：
- 前景掩膜只标注一次；剔除小连通域时同步清零掩膜像素与统计表面积，
  使点光源通道与异物通道看到一致的标签集合；
- 小面积点目标走径向衰减/亮度类判据，大面积异物提供仅用几何中心与
  低成本特征的快速路径；
- 前景占比异常（背景被全局亮度扰动打乱）时启用白顶帽局部对比度通道，
  找回被整幅前景吞没的点光斑，并与原候选按像素距离去重。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.spot_detector import (
    Spot,
    SpotDetector,
    component_circularity,
    to_gray_uint8,
)


@dataclass
class SceneAnalysisConfig:
    """前景分流与局部补检参数。"""

    spot_max_area_abs: float = 600.0
    spot_max_area_frac: float = 0.004
    foreign_min_area_abs: float = 1200.0
    foreign_min_area_frac: float = 0.002
    min_component_area: float = 4.0
    bright_peak_ratio: float = 0.35
    bright_min_peak: float = 28.0
    radial_contrast_min: float = 0.25
    foreign_circularity_min: float = 0.35
    saturation_level: float = 250.0
    saturated_frac_min: float = 0.5
    saturation_circularity_factor: float = 0.7
    local_channel: bool = True
    local_fg_frac: float = 0.05
    local_top_hat: int = 11
    local_min_contrast: float = 45.0
    local_dedup_px: float = 6.0
    detailed_foreign: bool = True
    blur_sigma: float = 1.0


@dataclass
class ForegroundObject:
    """统一前景连通域分类结果（``kind`` 为 ``spot`` 或 ``foreign``）。"""

    bbox: tuple[int, int, int, int]
    area: float
    cx: float
    cy: float
    peak: float
    mean: float
    circularity: float
    kind: str
    radial_contrast: float | None = None
    saturated_frac: float = 0.0


@dataclass
class LabeledComponents:
    """一次连通域标注结果；失效标签在掩膜与统计表中同步剔除。"""

    mask: np.ndarray
    labels: np.ndarray
    stats: np.ndarray
    count: int

    def invalidate(self, label: int) -> None:
        """同步剔除某个标签：掩膜对应像素清零、统计表面积归零。"""
        if label <= 0 or label >= self.count:
            return
        if int(self.stats[label, cv2.CC_STAT_AREA]) <= 0:
            return
        x0 = int(self.stats[label, cv2.CC_STAT_LEFT])
        y0 = int(self.stats[label, cv2.CC_STAT_TOP])
        w = int(self.stats[label, cv2.CC_STAT_WIDTH])
        h = int(self.stats[label, cv2.CC_STAT_HEIGHT])
        roi_labels = self.labels[y0 : y0 + h, x0 : x0 + w]
        roi_mask = self.mask[y0 : y0 + h, x0 : x0 + w]
        roi_mask[roi_labels == label] = 0
        self.stats[label, cv2.CC_STAT_AREA] = 0

    def valid_labels(self) -> list[int]:
        """返回统计面积仍为正的标签编号（升序）。"""
        return [
            label
            for label in range(1, self.count)
            if int(self.stats[label, cv2.CC_STAT_AREA]) > 0
        ]


def label_components(mask: np.ndarray, min_area: float = 0.0) -> LabeledComponents:
    """对前景掩膜做一次 8 连通域标注，并同步剔除小于 ``min_area`` 的标签。"""
    src = np.asarray(mask)
    if src.ndim != 2:
        raise ValueError("前景掩膜必须为单通道二维数组")
    binary = np.where(src > 0, 255, 0).astype(np.uint8)
    binary = np.ascontiguousarray(binary)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    labeled = LabeledComponents(
        mask=binary, labels=labels, stats=stats, count=int(n_labels)
    )
    if min_area and min_area > 0:
        areas = stats[1:, cv2.CC_STAT_AREA]
        for offset in np.flatnonzero(areas < float(min_area)):
            labeled.invalidate(int(offset) + 1)
    return labeled


@dataclass
class SceneAnalysisResult:
    """单帧前景分析结果（点光斑候选与异物对象分别返回）。"""

    spots: list[Spot]
    foreign: list[ForegroundObject]
    objects: list[ForegroundObject]
    mask: np.ndarray
    spot_mask: np.ndarray | None = None
    local_added: int = 0
    labeled: LabeledComponents | None = None


class SceneAnalyzer:
    """前景标签复用与点目标/异物分流分析器。

    ``detect(frame, foreground_mask=None)``:
        ``foreground_mask=None`` 表示无背景掩膜（如背景模式 ``none``），
        此时显式走整帧光斑检测，而不是把空掩膜当成无目标提前返回。
    """

    def __init__(
        self,
        config: SceneAnalysisConfig | None = None,
        detector: SpotDetector | None = None,
    ):
        self.cfg = config or SceneAnalysisConfig()
        self.detector = detector or SpotDetector()

    def detect(
        self, frame: np.ndarray, foreground_mask: np.ndarray | None = None
    ) -> SceneAnalysisResult:
        """分析一帧前景；无掩膜时直接做全图光斑检测。"""
        gray = to_gray_uint8(frame)
        if foreground_mask is None:
            spots = self.detector.detect(gray)
            empty = np.zeros_like(gray)
            return SceneAnalysisResult(
                spots=spots,
                foreign=[],
                objects=[],
                mask=empty,
                spot_mask=empty,
                local_added=0,
                labeled=None,
            )

        mask_arr = np.asarray(foreground_mask)
        if mask_arr.shape != gray.shape:
            raise ValueError("前景掩膜尺寸必须与输入帧一致")
        labeled = label_components(mask_arr, float(self.cfg.min_component_area))
        objects, spot_mask = self._explore(labeled, gray)
        spots = self.detector.detect(gray, foreground_mask=spot_mask)
        local_added = 0
        fg_fraction = (
            float(cv2.countNonZero(labeled.mask)) / float(labeled.mask.size)
            if labeled.mask.size
            else 0.0
        )
        if self.cfg.local_channel and fg_fraction > float(self.cfg.local_fg_frac):
            spots, local_added = self._local_spots(spots, gray)
        foreign = [obj for obj in objects if obj.kind == "foreign"]
        return SceneAnalysisResult(
            spots=spots,
            foreign=foreign,
            objects=objects,
            mask=labeled.mask,
            spot_mask=spot_mask,
            local_added=local_added,
            labeled=labeled,
        )

    def _explore(
        self, labeled: LabeledComponents, gray: np.ndarray
    ) -> tuple[list[ForegroundObject], np.ndarray]:
        cfg = self.cfg
        h, w = gray.shape[:2]
        frame_area = float(h * w)
        spot_max = float(cfg.spot_max_area_abs)
        if cfg.spot_max_area_frac and cfg.spot_max_area_frac > 0:
            spot_max = min(spot_max, float(cfg.spot_max_area_frac) * frame_area)
        foreign_min = float(cfg.foreign_min_area_abs)
        if cfg.foreign_min_area_frac and cfg.foreign_min_area_frac > 0:
            foreign_min = max(foreign_min, float(cfg.foreign_min_area_frac) * frame_area)
        blurred = (
            cv2.GaussianBlur(gray, (0, 0), float(cfg.blur_sigma))
            if cfg.blur_sigma and cfg.blur_sigma > 0
            else gray
        )
        median = float(np.median(gray[::4, ::4]))
        objects: list[ForegroundObject] = []
        spot_mask = np.zeros_like(gray)
        stats = labeled.stats
        labels = labeled.labels

        for label in labeled.valid_labels():
            area = float(stats[label, cv2.CC_STAT_AREA])
            if area > spot_max and area < foreign_min:
                # 介于点光源上限与异物下限之间，无法归入任一路，跳过昂贵特征
                continue
            x0 = int(stats[label, cv2.CC_STAT_LEFT])
            y0 = int(stats[label, cv2.CC_STAT_TOP])
            bw = int(stats[label, cv2.CC_STAT_WIDTH])
            bh = int(stats[label, cv2.CC_STAT_HEIGHT])
            roi = np.s_[y0 : y0 + bh, x0 : x0 + bw]
            comp = labels[roi] == label

            if area > spot_max and not cfg.detailed_foreign:
                binary = comp.astype(np.uint8)
                patch_u8 = blurred[roi]
                peak = float(cv2.minMaxLoc(patch_u8, mask=binary)[1])
                circ = component_circularity(comp)
                ratio = (peak - median) / max(1.0, 255.0 - median)
                raw_roi = gray[roi]
                sat = cv2.compare(raw_roi, float(cfg.saturation_level), cv2.CMP_GE)
                sat_frac = float(cv2.countNonZero(cv2.bitwise_and(binary, sat))) / max(1.0, area)
                mean_val = float(cv2.mean(patch_u8, mask=binary)[0])
                moments = cv2.moments(binary)
                if moments["m00"] > 0:
                    cx = x0 + float(moments["m10"] / moments["m00"])
                    cy = y0 + float(moments["m01"] / moments["m00"])
                else:
                    cx = x0 + bw / 2.0
                    cy = y0 + bh / 2.0
                if ratio < float(cfg.bright_peak_ratio) or circ < float(
                    cfg.foreign_circularity_min
                ):
                    objects.append(
                        ForegroundObject(
                            bbox=(x0, y0, bw, bh),
                            area=area,
                            cx=cx,
                            cy=cy,
                            peak=peak,
                            mean=mean_val,
                            circularity=circ,
                            radial_contrast=None,
                            kind="foreign",
                            saturated_frac=sat_frac,
                        )
                    )
                continue

            ys, xs = np.nonzero(comp)
            vals = blurred[y0 + ys, x0 + xs].astype(np.float32)
            raw_vals = gray[y0 + ys, x0 + xs]
            sat_frac = float(
                np.count_nonzero(raw_vals >= float(cfg.saturation_level))
            ) / max(1.0, area)
            peak = float(vals.max())
            mean = float(vals.mean())
            ratio = (peak - median) / max(1.0, 255.0 - median)
            circ = component_circularity(comp)
            min_circ = float(cfg.foreign_circularity_min) * (
                float(cfg.saturation_circularity_factor)
                if sat_frac >= float(cfg.saturated_frac_min)
                else 1.0
            )
            if circ < min_circ:
                continue

            weights = np.clip(vals - median, 0.0, None)
            wsum = float(weights.sum())
            if wsum <= 1e-9:
                cx_rel = float(xs.mean())
                cy_rel = float(ys.mean())
            else:
                cx_rel = float((xs * weights).sum() / wsum)
                cy_rel = float((ys * weights).sum() / wsum)
            req = math.sqrt(area / math.pi)
            radius = np.hypot(xs - cx_rel, ys - cy_rel)
            inner = radius <= 0.5 * req
            outer = radius >= req
            center = float(vals[inner].mean()) if inner.any() else peak
            edge = float(vals[outer].mean()) if outer.any() else float(np.median(vals))
            radial = (center - edge) / max(1.0, center)

            if (
                area <= spot_max
                and ratio >= float(cfg.bright_peak_ratio)
                and peak >= float(cfg.bright_min_peak)
                and radial >= float(cfg.radial_contrast_min)
            ):
                kind = "spot"
                spot_mask[roi][comp] = 255
            elif area >= foreign_min and (
                ratio < float(cfg.bright_peak_ratio)
                or circ < float(cfg.foreign_circularity_min)
            ):
                kind = "foreign"
            else:
                continue
            objects.append(
                ForegroundObject(
                    bbox=(x0, y0, bw, bh),
                    area=area,
                    cx=cx_rel + x0,
                    cy=cy_rel + y0,
                    peak=peak,
                    mean=mean,
                    circularity=circ,
                    radial_contrast=radial,
                    kind=kind,
                    saturated_frac=sat_frac,
                )
            )
        return objects, spot_mask

    def _local_spots(
        self, spots: list[Spot], gray: np.ndarray
    ) -> tuple[list[Spot], int]:
        cfg = self.cfg
        r = max(2, int(cfg.local_top_hat) // 2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        local_mask = self._local_spot_mask(tophat, gray)
        det_cfg = replace(self.detector.cfg, local_threshold_frac=None)
        local_det = SpotDetector(det_cfg)
        extra = local_det.detect(gray, foreground_mask=local_mask)
        dedup = float(cfg.local_dedup_px)
        kept: list[Spot] = []
        for spot in extra:
            if any(
                (spot.x - old.x) ** 2 + (spot.y - old.y) ** 2 <= dedup * dedup
                for old in spots
            ):
                continue
            kept.append(spot)
        return spots + kept, len(kept)

    def _local_spot_mask(self, tophat: np.ndarray, gray: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        h, w = gray.shape[:2]
        spot_max = float(cfg.spot_max_area_abs)
        if cfg.spot_max_area_frac and cfg.spot_max_area_frac > 0:
            spot_max = min(spot_max, float(cfg.spot_max_area_frac) * h * w)
        result = np.zeros(gray.shape, dtype=np.uint8)
        candidates = cv2.compare(tophat, float(cfg.local_min_contrast), cv2.CMP_GE)
        if not cv2.countNonZero(candidates):
            return result
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            candidates, connectivity=8
        )
        for label in range(1, n_labels):
            area = float(stats[label, cv2.CC_STAT_AREA])
            if area < 3.0 or area > spot_max:
                continue
            x0 = int(stats[label, cv2.CC_STAT_LEFT])
            y0 = int(stats[label, cv2.CC_STAT_TOP])
            bw = int(stats[label, cv2.CC_STAT_WIDTH])
            bh = int(stats[label, cv2.CC_STAT_HEIGHT])
            comp = labels[y0 : y0 + bh, x0 : x0 + bw] == label
            ys, xs = np.nonzero(comp)
            raw_vals = gray[y0 + ys, x0 + xs]
            sat_frac = float(
                np.count_nonzero(raw_vals >= float(cfg.saturation_level))
            ) / max(1.0, area)
            circ = component_circularity(comp)
            min_circ = float(cfg.foreign_circularity_min) * (
                float(cfg.saturation_circularity_factor)
                if sat_frac >= float(cfg.saturated_frac_min)
                else 1.0
            )
            if circ < min_circ:
                continue
            py0 = max(0, y0 - 1)
            py1 = min(h, y0 + bh + 1)
            px0 = max(0, x0 - 1)
            px1 = min(w, x0 + bw + 1)
            comp_pad = labels[py0:py1, px0:px1] == label
            comp_u8 = comp_pad.astype(np.uint8)
            inner = cv2.erode(
                comp_u8, np.ones((3, 3), np.uint8), iterations=1
            ).astype(bool)
            if not inner.any():
                inner = comp_pad
            ring = (
                cv2.dilate(comp_u8, np.ones((3, 3), np.uint8), iterations=1).astype(bool)
                & ~comp_pad
            )
            patch = tophat[py0:py1, px0:px1].astype(np.float32, copy=False)
            center = float(patch[inner].mean())
            edge = (
                float(patch[ring].mean())
                if ring.any()
                else float(patch[comp_pad].min())
            )
            radial = (center - edge) / max(1.0, center)
            if radial < float(cfg.radial_contrast_min):
                continue
            result[y0 : y0 + bh, x0 : x0 + bw][comp] = 255
        return result
