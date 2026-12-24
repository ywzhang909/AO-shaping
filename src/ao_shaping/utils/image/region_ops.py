"""连通域、局部盒式统计与梯度分位数等通用区域算子。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ao_shaping.utils.image.backend import Backend, run_with_fallback


@dataclass(frozen=True)
class BoxStats:
    """同尺寸局部盒式统计图，均值和标准差使用 float64。"""

    mean: np.ndarray
    std: np.ndarray
    maximum: np.ndarray


@dataclass(frozen=True)
class ComponentMap:
    """连通域标签与 OpenCV 五列统计，count 不含背景。"""

    labels: np.ndarray
    stats: np.ndarray
    count: int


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


def _box_mean_cpu(image: np.ndarray, size: int) -> np.ndarray:
    values = _gray_2d(image).astype(np.float64, copy=False)
    if values.size == 0:
        return np.empty(values.shape, dtype=np.float64)
    return cv2.boxFilter(
        values,
        ddepth=cv2.CV_64F,
        ksize=(size, size),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )


def _box_mean_gpu(image: np.ndarray, size: int) -> np.ndarray:
    from cupyx.scipy import ndimage

    from ao_shaping.utils.image.backend import _cupy

    cp = _cupy()
    source = _gray_2d(image)
    if source.size == 0:
        return np.empty(source.shape, dtype=np.float64)
    values = cp.asarray(source, dtype=cp.float64)
    result = ndimage.uniform_filter(values, size=size, mode="nearest")
    return cp.asnumpy(result)


def box_mean(
    image: np.ndarray, kernel_size: int = 3, *, backend: Backend = "auto"
) -> np.ndarray:
    """计算逐像素盒式均值，边界复制，NaN 按算术运算传播。"""
    size = _odd_kernel(kernel_size)
    return run_with_fallback(
        "盒式均值",
        backend,
        lambda: _box_mean_cpu(image, size),
        lambda: _box_mean_gpu(image, size),
    )


def box_std(
    image: np.ndarray, kernel_size: int = 3, *, backend: Backend = "auto"
) -> np.ndarray:
    """计算逐像素总体标准差，使用 E[x²]-E[x]² 并截断数值负数。"""
    size = _odd_kernel(kernel_size)
    values = _gray_2d(image).astype(np.float64, copy=False)
    if values.size == 0:
        return np.empty(values.shape, dtype=np.float64)

    def cpu() -> np.ndarray:
        mean = _box_mean_cpu(values, size)
        second = _box_mean_cpu(np.square(values), size)
        variance = np.maximum(second - np.square(mean), 0.0)
        return np.sqrt(np.where(variance < 1e-6, 0.0, variance))

    def gpu() -> np.ndarray:
        from cupyx.scipy import ndimage

        from ao_shaping.utils.image.backend import _cupy

        cp = _cupy()
        array = cp.asarray(values, dtype=cp.float64)
        mean = ndimage.uniform_filter(array, size=size, mode="nearest")
        second = ndimage.uniform_filter(cp.square(array), size=size, mode="nearest")
        variance = cp.maximum(second - cp.square(mean), 0.0)
        return cp.asnumpy(cp.sqrt(cp.where(variance < 1e-6, 0.0, variance)))

    return run_with_fallback("盒式标准差", backend, cpu, gpu)


def local_max(
    image: np.ndarray, kernel_size: int = 3, *, backend: Backend = "auto"
) -> np.ndarray:
    """计算局部最大值；NaN 视为缺失，全 NaN 邻域返回 NaN。"""
    size = _odd_kernel(kernel_size)
    values = _gray_2d(image)
    if values.size == 0:
        return np.empty(values.shape, dtype=values.dtype)
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("局部最大值要求数值图像")
    work = values.astype(np.float64) if np.issubdtype(values.dtype, np.floating) else values
    finite_work = np.where(np.isnan(work), -np.inf, work) if work.dtype.kind == "f" else work

    def restore(result: np.ndarray) -> np.ndarray:
        if work.dtype.kind == "f":
            result = np.where(np.isneginf(result), np.nan, result)
            return result.astype(values.dtype, copy=False)
        return result.astype(values.dtype, copy=False)

    def cpu() -> np.ndarray:
        result = cv2.dilate(
            finite_work,
            np.ones((size, size), np.uint8),
            borderType=cv2.BORDER_REPLICATE,
        )
        return restore(result)

    def gpu() -> np.ndarray:
        from cupyx.scipy import ndimage

        from ao_shaping.utils.image.backend import _cupy

        cp = _cupy()
        result = ndimage.maximum_filter(
            cp.asarray(finite_work), size=size, mode="nearest"
        )
        return restore(cp.asnumpy(result))

    return run_with_fallback("局部最大值", backend, cpu, gpu)


def box_stats(
    image: np.ndarray, kernel_size: int = 3, *, backend: Backend = "auto"
) -> BoxStats:
    """一次调用返回局部均值、标准差和最大值，边界规则与单项函数一致。"""
    size = _odd_kernel(kernel_size)
    return BoxStats(
        mean=box_mean(image, size, backend=backend),
        std=box_std(image, size, backend=backend),
        maximum=local_max(image, size, backend=backend),
    )


def sobel_magnitude(
    image: np.ndarray, *, backend: Backend = "auto"
) -> np.ndarray:
    """计算 3×3 Sobel 梯度幅值，采用镜像边界，输出 float32。"""
    values = _gray_2d(image).astype(np.float32, copy=False)
    if values.size == 0:
        return np.empty(values.shape, dtype=np.float32)
    nan_mask = np.isnan(values)
    source = np.where(nan_mask, 0.0, values).astype(np.float32, copy=False)

    def cpu() -> np.ndarray:
        gx = cv2.Sobel(source, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(source, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.hypot(gx, gy).astype(np.float32, copy=False)
        if nan_mask.any():
            footprint = cv2.dilate(
                nan_mask.astype(np.uint8),
                np.ones((3, 3), np.uint8),
                borderType=cv2.BORDER_REPLICATE,
            )
            magnitude = np.where(footprint != 0, np.nan, magnitude)
        return magnitude.astype(np.float32, copy=False)

    def gpu() -> np.ndarray:
        from cupyx.scipy import ndimage

        from ao_shaping.utils.image.backend import _cupy

        cp = _cupy()
        array = cp.asarray(source)
        gx = ndimage.sobel(array, axis=1, mode="mirror")
        gy = ndimage.sobel(array, axis=0, mode="mirror")
        magnitude = cp.hypot(gx, gy).astype(cp.float32)
        if nan_mask.any():
            footprint = ndimage.maximum_filter(
                cp.asarray(nan_mask), size=3, mode="nearest"
            )
            magnitude = cp.where(footprint, cp.nan, magnitude)
        return cp.asnumpy(magnitude)

    return run_with_fallback("Sobel 梯度幅值", backend, cpu, gpu)


def gradient_quantile(
    image: np.ndarray, quantile: float = 0.9, *, backend: Backend = "auto"
) -> float:
    """计算 Sobel 梯度幅值分位数；任一非有限输入值使结果为 NaN。"""
    q = float(quantile)
    if not 0.0 <= q <= 1.0:
        raise ValueError("分位数必须位于 [0, 1]")
    values = _gray_2d(image)
    if values.size == 0 or not np.isfinite(values).all():
        return float("nan")

    def cpu() -> float:
        return float(np.quantile(sobel_magnitude(values, backend="cpu"), q))

    def gpu() -> float:
        from ao_shaping.utils.image.backend import _cupy

        cp = _cupy()
        magnitude = cp.asarray(sobel_magnitude(values, backend="gpu"))
        return float(cp.quantile(magnitude, q).get())

    return run_with_fallback("梯度分位数", backend, cpu, gpu)


def _component_stats_gpu(labels: object, count: int) -> tuple[object, np.ndarray]:
    from ao_shaping.utils.image.backend import _cupy

    cp = _cupy()
    height, width = labels.shape  # type: ignore[attr-defined]
    if count == 0:
        stats = cp.zeros((1, 5), dtype=cp.int32)
        stats[0, 2] = width
        stats[0, 3] = height
        stats[0, 4] = height * width
        return labels, cp.asnumpy(stats)

    flat = labels.ravel()
    indices = cp.arange(flat.size, dtype=cp.int64)
    first = cp.full(count + 1, flat.size + 1, dtype=cp.int64)
    cp.minimum.at(first, flat, indices)
    order = cp.argsort(first[1:]) + 1
    mapping = cp.zeros(count + 1, dtype=cp.int32)
    mapping[order] = cp.arange(1, count + 1, dtype=cp.int32)
    ordered = mapping[labels]

    ys, xs = cp.nonzero(ordered)
    ids = ordered[ys, xs]
    area = cp.bincount(ids, minlength=count + 1)
    left = cp.full(count + 1, width, dtype=cp.int32)
    right = cp.full(count + 1, -1, dtype=cp.int32)
    top = cp.full(count + 1, height, dtype=cp.int32)
    bottom = cp.full(count + 1, -1, dtype=cp.int32)
    cp.minimum.at(left, ids, xs)
    cp.maximum.at(right, ids, xs)
    cp.minimum.at(top, ids, ys)
    cp.maximum.at(bottom, ids, ys)

    stats = cp.zeros((count + 1, 5), dtype=cp.int32)
    stats[0, 2] = width
    stats[0, 3] = height
    stats[0, 4] = height * width - int(area.sum())
    stats[1:, 0] = left[1:]
    stats[1:, 1] = top[1:]
    stats[1:, 2] = right[1:] - left[1:] + 1
    stats[1:, 3] = bottom[1:] - top[1:] + 1
    stats[1:, 4] = area[1:].astype(cp.int32)
    return ordered, cp.asnumpy(stats)


def connected_components(
    mask: np.ndarray,
    connectivity: int = 8,
    *,
    backend: Backend = "auto",
    preserve_order: bool = False,
) -> ComponentMap:
    """标记二值掩膜并返回包围盒与面积；标签按光栅首像素排序。

    ``preserve_order`` 为 ``True`` 时跳过标签重排，直接返回 OpenCV 原生标签与
    统计（两者逐位一致，仅标签编号按扫描序而非首像素序）；供只消费统计的
    稀疏候选检测路径使用，避免全图重映射开销。
    """
    gray = _gray_2d(mask)
    if gray.dtype == np.bool_ and gray.flags.c_contiguous:
        # C 连续 bool 掩膜按 uint8 视图直传（0/1 与 (mask != 0) 逐位一致），
        # 省掉整幅 binarize 拷贝；非 bool 或非连续仍走原规范化路径。
        binary = gray.view(np.uint8)
    else:
        binary = (gray != 0).astype(np.uint8)
    if connectivity not in {4, 8}:
        raise ValueError("连通性只支持 4 或 8")
    if binary.size == 0:
        return ComponentMap(
            labels=np.empty(binary.shape, dtype=np.int32),
            stats=np.zeros((1, 5), dtype=np.int32),
            count=0,
        )

    def cpu() -> ComponentMap:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=connectivity, ltype=cv2.CV_32S
        )
        if preserve_order:
            return ComponentMap(
                labels=labels, stats=stats, count=count - 1
            )
        # 默认口径：按首像素扫描序重排标签与统计。
        first = np.full(count, labels.size + 1, dtype=np.int64)
        np.minimum.at(first, labels.ravel(), np.arange(labels.size, dtype=np.int64))
        order = np.argsort(first[1:]) + 1
        mapping = np.zeros(count, dtype=np.int32)
        mapping[order] = np.arange(1, count, dtype=np.int32)
        ordered_stats = np.empty_like(stats)
        ordered_stats[mapping] = stats
        return ComponentMap(
            labels=mapping[labels], stats=ordered_stats, count=count - 1
        )

    def gpu() -> ComponentMap:
        from cupyx.scipy import ndimage

        from ao_shaping.utils.image.backend import _cupy

        cp = _cupy()
        structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
        labels, count = ndimage.label(cp.asarray(binary), structure=structure)
        ordered, stats = _component_stats_gpu(labels, int(count))
        return ComponentMap(labels=cp.asnumpy(ordered), stats=stats, count=int(count))

    return run_with_fallback("连通域标记", backend, cpu, gpu)
