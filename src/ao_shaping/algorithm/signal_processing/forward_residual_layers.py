"""冻结前向输出上的非相干零级近似，坐标与宽度均按CCD像素计。"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ZeroOrderLayer:
    """振幅与仿射校准前的预测同单位，仅适用于标定曝光。"""

    amplitude_counts: float
    center_xy_ccd: tuple[float, float]
    sigma_ccd_px: tuple[float, float]
    exposure_ms: float = 1.2

    def pattern(self, xy: np.ndarray, exposure_ms: float) -> np.ndarray:
        if exposure_ms != self.exposure_ms or exposure_ms <= 0:
            raise ValueError("零级项仅适用于标定曝光")
        sx, sy = self.sigma_ccd_px
        cx, cy = self.center_xy_ccd
        values = (self.amplitude_counts, sx, sy, cx, cy, exposure_ms)
        if not np.isfinite(values).all() or min(sx, sy) <= 0 or self.amplitude_counts < 0:
            raise ValueError("零级参数无效")
        x = (xy[..., 0].astype(np.float64) - cx) / sx
        y = (xy[..., 1].astype(np.float64) - cy) / sy
        return self.amplitude_counts * np.exp(-0.5 * (x*x + y*y))
