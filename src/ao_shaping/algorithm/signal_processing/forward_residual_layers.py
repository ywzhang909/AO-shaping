"""冻结前向输出上的非相干零级近似，坐标与宽度均按CCD像素计。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from loguru import logger


@dataclass(frozen=True)
class ZeroOrderLayer:
    """振幅与仿射校准前的预测同单位，仅适用于标定曝光。"""

    amplitude_counts: float
    center_xy_ccd: tuple[float, float]
    sigma_ccd_px: tuple[float, float]
    exposure_ms: float = 1.2
    # 以零级中心为原点，常数项交由仿射校准吸收。
    gradient_counts_per_px: tuple[float, float] = (0.0, 0.0)

    def pattern(self, xy: np.ndarray, exposure_ms: float) -> np.ndarray:
        if exposure_ms != self.exposure_ms or exposure_ms <= 0:
            raise ValueError("零级项仅适用于标定曝光")
        sx, sy = self.sigma_ccd_px
        cx, cy = self.center_xy_ccd
        gx, gy = self.gradient_counts_per_px
        values = (self.amplitude_counts, sx, sy, cx, cy, exposure_ms, gx, gy)
        if not np.isfinite(values).all() or min(sx, sy) <= 0 or self.amplitude_counts < 0:
            raise ValueError("零级参数无效")
        dx = xy[..., 0].astype(np.float64) - cx
        dy = xy[..., 1].astype(np.float64) - cy
        spot = self.amplitude_counts * np.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2))
        if gx or gy:
            logger.debug("附加校准前背景梯度({}, {}) counts/px", gx, gy)
            spot += gx * dx + gy * dy
        return spot
