"""逐像素中值/众数背景估计，支持 uint8 帧栈与 GPU 回退。"""

from __future__ import annotations

from types import ModuleType

import numpy as np

from ao_shaping.utils.image.backend import Backend, run_with_fallback


def _stack_hwn(stack: np.ndarray) -> tuple[np.ndarray, int]:
    array = np.asarray(stack)
    if array.ndim != 3 or array.dtype != np.uint8:
        raise ValueError("帧栈必须是 uint8 且形状为 (N, H, W)")
    if array.shape[0] == 0:
        raise ValueError("帧栈至少包含一帧")
    return np.moveaxis(array, 0, -1), int(array.shape[0])


def _row_band(row_band: int) -> int:
    band = int(row_band)
    if band < 1:
        raise ValueError("row_band 必须为正数")
    return band


def _median_hwn_cpu(hwn: np.ndarray, row_band: int) -> np.ndarray:
    height, width, n = hwn.shape
    high = n // 2
    low = high if n % 2 else high - 1
    kth = [high] if low == high else [low, high]
    image = np.empty((height, width), dtype=np.uint8)
    for y0 in range(0, height, row_band):
        part = np.partition(hwn[y0 : y0 + row_band], kth, axis=-1)
        if low == high:
            image[y0 : y0 + row_band] = part[..., high]
        else:
            total = part[..., low].astype(np.uint16)
            total += part[..., high]
            total >>= 1
            image[y0 : y0 + row_band] = total
    return image


def _median_hwn_gpu(hwn: np.ndarray, row_band: int) -> np.ndarray:
    from ao_shaping.utils.image.backend import _cupy

    cp = _cupy()
    height, width, n = hwn.shape
    high = n // 2
    low = high if n % 2 else high - 1
    kth = [high] if low == high else [low, high]
    stack = cp.asarray(hwn)
    image = cp.empty((height, width), dtype=cp.uint8)
    for y0 in range(0, height, row_band):
        part = cp.partition(stack[y0 : y0 + row_band], kth, axis=-1)
        if low == high:
            image[y0 : y0 + row_band] = part[..., high]
        else:
            total = part[..., low].astype(cp.uint16)
            total += part[..., high]
            total >>= 1
            image[y0 : y0 + row_band] = total
    return cp.asnumpy(image)


def median_uint8(
    stack: np.ndarray, *, row_band: int = 16, backend: Backend = "auto"
) -> np.ndarray:
    """计算 (N, H, W) uint8 帧栈的逐像素中值，偶数帧取下中值均值截断。"""
    hwn, _ = _stack_hwn(stack)
    band = _row_band(row_band)
    return run_with_fallback(
        "中值背景",
        backend,
        lambda: _median_hwn_cpu(hwn, band),
        lambda: _median_hwn_gpu(hwn, band),
    )


def _mode_tie_positions(
    ordered: np.ndarray, idx: np.ndarray, xp: ModuleType
) -> tuple[np.ndarray, np.ndarray]:
    """给出每个像素最高频并列值的升序排名位置，CPU/GPU 共用同一逻辑。"""
    starts = xp.empty(ordered.shape, dtype=bool)
    n = int(idx.shape[-1])
    starts[..., 0] = True
    starts[..., 1:] = ordered[..., 1:] != ordered[..., :-1]
    if xp is np:
        run_start = np.maximum.accumulate(np.where(starts, idx, np.int32(0)), axis=-1)
        next_start = np.where(starts, idx, np.int32(n))
    else:
        run_start = xp.empty(ordered.shape, dtype=idx.dtype)
        current = xp.zeros(ordered.shape[:-1], dtype=xp.int32)
        for k in range(n):
            current = xp.where(starts[..., k], k, current)
            run_start[..., k] = current
        next_start = xp.empty(ordered.shape, dtype=idx.dtype)
        current = xp.full(ordered.shape[:-1], n, dtype=xp.int32)
        for k in range(n - 1, -1, -1):
            current = xp.where(starts[..., k], k, current)
            next_start[..., k] = current
    after = xp.empty_like(next_start)
    after[..., :-1] = next_start[..., 1:]
    after[..., -1] = n
    if xp is np:
        run_end = np.minimum.accumulate(after[..., ::-1], axis=-1)[..., ::-1]
    else:
        run_end = xp.empty_like(after)
        current = xp.full(after.shape[:-1], n, dtype=xp.int32)
        for k in range(n - 1, -1, -1):
            current = xp.minimum(current, after[..., k])
            run_end[..., k] = current
    run_len = run_end - run_start
    selected = run_len == xp.max(run_len, axis=-1, keepdims=True)
    cum = xp.cumsum(selected, axis=-1, dtype=xp.int32)
    total = cum[..., -1]
    low_rank = (total - 1) // 2
    high_rank = total // 2
    low_pos = xp.argmax(cum > low_rank[..., None], axis=-1)
    high_pos = xp.argmax(cum > high_rank[..., None], axis=-1)
    return low_pos, high_pos


def _mode_hwn_cpu(hwn: np.ndarray, row_band: int, n: int) -> np.ndarray:
    height, width, _ = hwn.shape
    image = np.empty((height, width), dtype=np.uint8)
    indices = np.arange(n, dtype=np.int32)
    for y0 in range(0, height, row_band):
        y1 = min(height, y0 + row_band)
        ordered = np.sort(hwn[y0:y1], axis=-1)
        low_pos, high_pos = _mode_tie_positions(ordered, indices, np)
        low_value = np.take_along_axis(ordered, low_pos[..., None], axis=-1)[..., 0]
        high_value = np.take_along_axis(ordered, high_pos[..., None], axis=-1)[..., 0]
        values = low_value.astype(np.uint16)
        values += high_value
        values >>= 1
        image[y0:y1] = values
    return image


def _mode_hwn_gpu(hwn: np.ndarray, row_band: int, n: int) -> np.ndarray:
    from ao_shaping.utils.image.backend import _cupy

    cp = _cupy()
    height, width, _ = hwn.shape
    stack = cp.asarray(hwn)
    image = cp.empty((height, width), dtype=cp.uint8)
    indices = cp.arange(n, dtype=cp.int32)
    for y0 in range(0, height, row_band):
        y1 = min(height, y0 + row_band)
        ordered = cp.sort(stack[y0:y1], axis=-1)
        low_pos, high_pos = _mode_tie_positions(ordered, indices, cp)
        low_value = cp.take_along_axis(ordered, low_pos[..., None], axis=-1)[..., 0]
        high_value = cp.take_along_axis(ordered, high_pos[..., None], axis=-1)[..., 0]
        values = low_value.astype(cp.uint16)
        values += high_value
        values >>= 1
        image[y0:y1] = values
    return cp.asnumpy(image)


def mode_uint8(
    stack: np.ndarray, *, row_band: int = 16, backend: Backend = "auto"
) -> np.ndarray:
    """计算 (N, H, W) uint8 帧栈的逐像素众数，并列时取并列值的中位数。"""
    hwn, n = _stack_hwn(stack)
    band = _row_band(row_band)
    return run_with_fallback(
        "众数背景",
        backend,
        lambda: _mode_hwn_cpu(hwn, band, n),
        lambda: _mode_hwn_gpu(hwn, band, n),
    )
