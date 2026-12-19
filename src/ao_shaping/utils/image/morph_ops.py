"""灰度形态学、高斯模糊与双线性缩放的 CPU/GPU 实现。"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from ao_shaping.utils.image.backend import Backend, run_with_fallback

MorphOperation = Literal["erode", "dilate", "open", "close", "white_tophat"]


def _gray_2d(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("输入必须是二维灰度图")
    return array


def _odd_kernel(kernel_size: int) -> int:
    size = int(kernel_size)
    if size < 1 or size % 2 == 0:
        raise ValueError("核尺寸必须是正奇数")
    return size


def morphology(
    image: np.ndarray,
    operation: MorphOperation,
    kernel_size: int = 3,
    *,
    backend: Backend = "auto",
) -> np.ndarray:
    """执行矩形结构元灰度形态学；白顶帽为原图减开运算结果。"""
    values = _gray_2d(image)
    size = _odd_kernel(kernel_size)
    if operation not in {"erode", "dilate", "open", "close", "white_tophat"}:
        raise ValueError(f"未知形态学操作：{operation!r}")
    if values.size == 0:
        return np.empty(values.shape, dtype=values.dtype)
    kernel = np.ones((size, size), np.uint8)
    nan_mask = np.isnan(values) if values.dtype.kind == "f" else np.zeros(values.shape, bool)
    source = np.where(nan_mask, 0.0, values) if nan_mask.any() else values

    def cpu() -> np.ndarray:
        if operation == "erode":
            result = cv2.erode(source, kernel, borderType=cv2.BORDER_REPLICATE)
        elif operation == "dilate":
            result = cv2.dilate(source, kernel, borderType=cv2.BORDER_REPLICATE)
        else:
            cv_operation = {
                "open": cv2.MORPH_OPEN,
                "close": cv2.MORPH_CLOSE,
                "white_tophat": cv2.MORPH_TOPHAT,
            }[operation]
            result = cv2.morphologyEx(
                source, cv_operation, kernel, borderType=cv2.BORDER_REPLICATE
            )
        if nan_mask.any():
            affected = cv2.dilate(
                nan_mask.astype(np.uint8), kernel, borderType=cv2.BORDER_REPLICATE
            )
            result = np.where(affected != 0, np.nan, result)
        return result.astype(values.dtype, copy=False)

    def gpu() -> np.ndarray:
        from cupyx.scipy import ndimage

        from ao_shaping.utils.image.backend import _cupy

        cp = _cupy()
        array = cp.asarray(source)
        footprint = cp.ones((size, size), dtype=bool)
        if operation == "erode":
            result = ndimage.grey_erosion(array, footprint=footprint, mode="nearest")
        elif operation == "dilate":
            result = ndimage.grey_dilation(array, footprint=footprint, mode="nearest")
        elif operation == "open":
            result = ndimage.grey_opening(array, footprint=footprint, mode="nearest")
        elif operation == "close":
            result = ndimage.grey_closing(array, footprint=footprint, mode="nearest")
        else:
            opened = ndimage.grey_opening(array, footprint=footprint, mode="nearest")
            result = array - opened
        if nan_mask.any():
            affected = ndimage.maximum_filter(
                cp.asarray(nan_mask), footprint=footprint, mode="nearest"
            )
            result = cp.where(affected, cp.nan, result)
        return cp.asnumpy(result.astype(values.dtype, copy=False))

    return run_with_fallback(f"形态学 {operation}", backend, cpu, gpu)


def _restore_integer(result: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype.kind in "ui":
        limits = np.iinfo(dtype)
        return np.rint(np.clip(result, limits.min, limits.max)).astype(dtype)
    return result.astype(dtype, copy=False)


def gaussian_blur(
    image: np.ndarray,
    sigma: float,
    kernel_size: int = 5,
    *,
    backend: Backend = "auto",
) -> np.ndarray:
    """按显式核尺寸执行高斯模糊，整数输出四舍五入并饱和到原 dtype。"""
    values = _gray_2d(image)
    size = _odd_kernel(kernel_size)
    sigma_value = float(sigma)
    if not np.isfinite(sigma_value) or sigma_value <= 0.0:
        raise ValueError("高斯 sigma 必须是有限正数")
    work_dtype = np.float32 if values.dtype == np.float32 else np.float64
    work = values.astype(work_dtype, copy=False)
    if values.size == 0:
        return np.empty(values.shape, dtype=values.dtype)
    kernel = cv2.getGaussianKernel(size, sigma_value, cv2.CV_64F)

    def cpu() -> np.ndarray:
        result = cv2.GaussianBlur(
            work,
            (size, size),
            sigma_value,
            borderType=cv2.BORDER_REFLECT101,
        )
        return _restore_integer(result, values.dtype)

    def gpu() -> np.ndarray:
        from cupyx.scipy import ndimage

        from ao_shaping.utils.image.backend import _cupy

        cp = _cupy()
        # 使用 OpenCV 的同一离散核，避免 sigma 截断规则产生差异。
        array = cp.asarray(work)
        weights = cp.asarray(kernel[:, 0])
        result = ndimage.correlate1d(array, weights, axis=1, mode="mirror")
        result = ndimage.correlate1d(result, weights, axis=0, mode="mirror")
        return _restore_integer(cp.asnumpy(result), values.dtype)

    return run_with_fallback("高斯模糊", backend, cpu, gpu)


def _resize_work(image: np.ndarray, out_shape: tuple[int, int], xp: object) -> object:
    values = _gray_2d(image)
    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    if out_h < 1 or out_w < 1:
        raise ValueError("缩放目标尺寸必须为正")
    in_h, in_w = values.shape
    work_dtype = np.float32 if values.dtype == np.float32 else np.float64
    array = xp.asarray(values, dtype=work_dtype)
    scale_y = in_h / out_h
    scale_x = in_w / out_w
    source_y = (xp.arange(out_h, dtype=work_dtype) + 0.5) * scale_y - 0.5
    source_x = (xp.arange(out_w, dtype=work_dtype) + 0.5) * scale_x - 0.5
    source_y = xp.maximum(source_y, 0.0)
    source_x = xp.maximum(source_x, 0.0)
    y0 = xp.floor(source_y).astype(xp.int64)
    x0 = xp.floor(source_x).astype(xp.int64)
    y0 = xp.minimum(y0, in_h - 1)
    x0 = xp.minimum(x0, in_w - 1)
    y1 = xp.minimum(y0 + 1, in_h - 1)
    x1 = xp.minimum(x0 + 1, in_w - 1)
    fy = (source_y - y0).astype(work_dtype)
    fx = (source_x - x0).astype(work_dtype)
    top = array[y0[:, None], x0[None, :]] * (1.0 - fx)[None, :]
    top += array[y0[:, None], x1[None, :]] * fx[None, :]
    bottom = array[y1[:, None], x0[None, :]] * (1.0 - fx)[None, :]
    bottom += array[y1[:, None], x1[None, :]] * fx[None, :]
    return top * (1.0 - fy)[:, None] + bottom * fy[:, None]


def resize_bilinear(
    image: np.ndarray,
    out_shape: tuple[int, int],
    *,
    backend: Backend = "auto",
) -> np.ndarray:
    """按半像素中心规则双线性缩放，整数结果四舍五入并饱和。"""
    values = _gray_2d(image)
    shape = (int(out_shape[0]), int(out_shape[1]))
    if shape[0] < 1 or shape[1] < 1:
        raise ValueError("缩放目标尺寸必须为正")
    if values.size == 0:
        return np.zeros(shape, dtype=values.dtype)

    def cpu() -> np.ndarray:
        result = _resize_work(values, shape, np)
        return _restore_integer(np.asarray(result), values.dtype)

    def gpu() -> np.ndarray:
        from ao_shaping.utils.image.backend import _cupy

        cp = _cupy()
        result = _resize_work(values, shape, cp)
        return _restore_integer(cp.asnumpy(result), values.dtype)

    return run_with_fallback("双线性缩放", backend, cpu, gpu)
