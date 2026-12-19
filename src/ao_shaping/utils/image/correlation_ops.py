"""归一化互相关平移估计的 CPU/GPU 实现。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate

from ao_shaping.utils.image.backend import Backend, run_with_fallback


@dataclass(frozen=True)
class NccResult:
    """互相关峰值位置（模板左上角在参考图中的坐标）、响应与完整相关图。"""

    dx: int
    dy: int
    response: float
    ncc: np.ndarray


def _gray_2d(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("输入必须是二维灰度图")
    return array.astype(np.float64, copy=False)


def _window_sums(values: np.ndarray, window: tuple[int, int], xp: object) -> np.ndarray:
    """用积分图计算所有合法窗口的和与平方和，形状与互相关图一致。"""
    height, width = values.shape
    window_h, window_w = window
    if window_h < 1 or window_w < 1 or window_h > height or window_w > width:
        raise ValueError("模板尺寸必须非空且不超过参考图")
    integral = xp.zeros((height + 1, width + 1), dtype=xp.float64)
    integral[1:, 1:] = xp.cumsum(xp.cumsum(values, axis=0), axis=1)
    return (
        integral[window_h:, window_w:]
        - integral[:-window_h, window_w:]
        - integral[window_h:, :-window_w]
        + integral[:-window_h, :-window_w]
    )


def _ncc_map_cpu(reference: np.ndarray, template: np.ndarray) -> np.ndarray:
    window = template.shape
    numerator = correlate(reference, template, mode="valid", method="fft")
    sums = _window_sums(reference, window, np)
    sum_squares = _window_sums(np.square(reference), window, np)
    area = float(window[0] * window[1])
    template_sum = float(template.sum())
    template_square_sum = float(np.square(template).sum())
    template_variance = template_square_sum - template_sum * template_sum / area
    reference_variance = sum_squares - sums * sums / area
    denominator = np.sqrt(
        np.maximum(reference_variance, 0.0) * max(template_variance, 0.0)
    )
    result = (numerator - sums * template_sum / area) / np.where(
        denominator > 0.0, denominator, 1.0
    )
    return np.where(denominator > 0.0, result, 0.0)


def _ncc_map_gpu(reference: np.ndarray, template: np.ndarray) -> np.ndarray:
    from cupyx.scipy.signal import correlate

    from ao_shaping.utils.image.backend import _cupy

    cp = _cupy()
    reference_gpu = cp.asarray(reference)
    template_gpu = cp.asarray(template)
    numerator = correlate(reference_gpu, template_gpu, mode="valid", method="fft")
    sums = _window_sums(reference_gpu, template.shape, cp)
    sum_squares = _window_sums(cp.square(reference_gpu), template.shape, cp)
    area = float(template.shape[0] * template.shape[1])
    template_sum = float(template.sum())
    template_square_sum = float(np.square(template).sum())
    template_variance = template_square_sum - template_sum * template_sum / area
    reference_variance = sum_squares - sums * sums / area
    denominator = cp.sqrt(
        cp.maximum(reference_variance, 0.0) * max(template_variance, 0.0)
    )
    result = (numerator - sums * template_sum / area) / cp.where(
        denominator > 0.0, denominator, 1.0
    )
    return cp.asnumpy(cp.where(denominator > 0.0, result, 0.0))


def ncc_translation(
    reference: np.ndarray, template: np.ndarray, *, backend: Backend = "auto"
) -> NccResult:
    """在参考图中搜索模板，返回归一化互相关峰值；非有限输入返回 NaN。"""
    reference_values = _gray_2d(reference)
    template_values = _gray_2d(template)
    if not np.isfinite(reference_values).all() or not np.isfinite(template_values).all():
        out_h = reference_values.shape[0] - template_values.shape[0] + 1
        out_w = reference_values.shape[1] - template_values.shape[1] + 1
        if out_h < 1 or out_w < 1:
            raise ValueError("模板尺寸不得超过参考图")
        return NccResult(
            dx=0,
            dy=0,
            response=float("nan"),
            ncc=np.full((out_h, out_w), np.nan, dtype=np.float64),
        )

    def cpu() -> NccResult:
        return _peak_result(_ncc_map_cpu(reference_values, template_values))

    def gpu() -> NccResult:
        return _peak_result(_ncc_map_gpu(reference_values, template_values))

    return run_with_fallback("归一化互相关", backend, cpu, gpu)


def _peak_result(ncc: np.ndarray) -> NccResult:
    peak = int(np.argmax(ncc))
    dy, dx = divmod(peak, ncc.shape[1])
    return NccResult(dx=dx, dy=dy, response=float(ncc[dy, dx]), ncc=ncc)


def estimate_translation_ncc(
    reference: np.ndarray,
    moving: np.ndarray,
    max_shift: int,
    *,
    backend: Backend = "auto",
) -> NccResult:
    """估计当前帧画面内容相对参考帧的平移 (dx, dy)，与相位相关口径一致。"""
    reference_values = _gray_2d(reference)
    moving_values = _gray_2d(moving)
    if reference_values.shape != moving_values.shape:
        raise ValueError("两帧尺寸必须一致")
    shift = int(max_shift)
    if shift < 0 or shift * 2 >= min(reference_values.shape):
        raise ValueError("搜索半径超出图像范围")
    template = moving_values[shift:-shift, shift:-shift] if shift else moving_values
    result = ncc_translation(reference_values, template, backend=backend)
    return NccResult(
        dx=shift - result.dx,
        dy=shift - result.dy,
        response=result.response,
        ncc=result.ncc,
    )
