"""纯 numpy 图像处理管线: 显示用灰度转换、直方图均衡与 CLAHE。

本模块不导入 Qt, 也不依赖任何设备域, 供任意 GUI 控件复用; 输出统一为
连续 ``uint8`` 二维数组, 可直接被 ``QImage.Format_Grayscale8`` 引用。

* :func:`to_uint8`        任意数组 → 连续 uint8 (保留旧控件行为)
* :func:`grayscale`       2D 直通; 3D 取前三通道按 Rec.601 亮度
* :func:`equalize_global` 256-bin 全局直方图均衡 (常量图原样返回)
* :func:`equalize_clahe`  纯 numpy CLAHE (分块裁剪 + 双线性插值 LUT)

刻意不依赖 OpenCV: 本机虚拟环境没有 ``cv2``, 也不允许为显示效果新增依赖。
"""

from __future__ import annotations

import numpy as np

#: Rec.601 亮度权重 (R, G, B 顺序)
_REC601_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)

#: 直方图 bin 数 (uint8 灰度)
_HIST_BINS = 256


def to_uint8(img: np.ndarray) -> np.ndarray:
    """把任意灰度数组安全地转成连续 uint8 视图 (供 QImage 直接引用)。

    完全保留旧控件行为: 3D 数组取 ``arr[..., 0]``; 非 uint8 先
    ``np.clip(arr, 0, 255)`` 再 ``astype(np.uint8)``; 返回连续数组。
    """
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def grayscale(img: np.ndarray) -> np.ndarray:
    """把 2D/3D 图像转成 2D uint8 灰度图。

    2D 直接走 :func:`to_uint8`; 3D 单通道压缩维度; 3D 多通道取前三个通道按
    Rec.601 (``0.299 / 0.587 / 0.114``) 加权, 以 float64 计算后裁剪到
    ``uint8``。其他维度抛 :class:`ValueError`。
    """
    arr = np.asarray(img)
    if arr.ndim == 2:
        return to_uint8(arr)
    if arr.ndim != 3:
        raise ValueError(f"grayscale 仅支持 2D/3D 数组, 收到 ndim={arr.ndim}")
    channels = int(arr.shape[2])
    if channels == 1:
        return to_uint8(arr[..., 0])
    if channels < 3:
        raise ValueError(f"grayscale 需要至少 3 个颜色通道, 收到 {channels}")
    rgb = arr[..., :3].astype(np.float64)
    lum = rgb @ _REC601_WEIGHTS
    return np.ascontiguousarray(np.clip(lum, 0.0, 255.0).astype(np.uint8))


def equalize_global(img: np.ndarray) -> np.ndarray:
    """256-bin 全局直方图均衡。

    以 CDF 的首个非零值做平移, 再按 ``255 / (总像素 - cdf_min)`` 归一化。
    常量图 (直方图只有一个非零 bin) 原样返回, 避免除零。
    """
    arr = _as_gray_uint8(img)
    if arr.size == 0:
        return arr
    hist = np.bincount(arr.reshape(-1), minlength=_HIST_BINS)
    nonzero = np.flatnonzero(hist)
    if nonzero.size <= 1:
        return arr.copy()
    cdf = np.cumsum(hist)
    cdf_min = int(cdf[nonzero[0]])
    scale = 255.0 / float(int(arr.size) - cdf_min)
    lut = np.clip(np.round((cdf - cdf_min) * scale), 0.0, 255.0)
    return np.ascontiguousarray(lut.astype(np.uint8)[arr])


def equalize_clahe(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """纯 numpy 对比度受限自适应直方图均衡 (CLAHE)。

    实现步骤:

    1. ``tile_grid_size`` 先钳制为 ``min(grid, 图像宽/高)``, 保证每块非空;
    2. 每块统计 256-bin 直方图, 裁剪上限 ``clip_limit * 块像素数 / 256``,
       超出部分均匀摊回各 bin (余数从低位 bin 起逐 bin +1, 保证确定性);
    3. 每块用与 :func:`equalize_global` 相同的 CDF 映射生成 LUT (常量块退化为
       恒等映射, 保持平坦区域不被拉成渐变);
    4. 对四个相邻块中心的 LUT 做双线性插值, 得到全图输出。

    输出 ``uint8``、与原图同 shape, 结果确定且不依赖 OpenCV。
    """
    arr = _as_gray_uint8(img)
    height, width = int(arr.shape[0]), int(arr.shape[1])
    if height == 0 or width == 0:
        return arr

    grid_x = max(1, min(int(tile_grid_size[0]), width))
    grid_y = max(1, min(int(tile_grid_size[1]), height))
    edges_x = np.linspace(0, width, grid_x + 1).astype(np.int64)
    edges_y = np.linspace(0, height, grid_y + 1).astype(np.int64)

    luts = np.empty((grid_y, grid_x, _HIST_BINS), dtype=np.uint8)
    for ty in range(grid_y):
        y0, y1 = int(edges_y[ty]), int(edges_y[ty + 1])
        for tx in range(grid_x):
            x0, x1 = int(edges_x[tx]), int(edges_x[tx + 1])
            tile = arr[y0:y1, x0:x1]
            hist = np.bincount(tile.reshape(-1), minlength=_HIST_BINS)
            if np.count_nonzero(hist) <= 1:
                luts[ty, tx] = np.arange(_HIST_BINS, dtype=np.uint8)
                continue
            limit = float(clip_limit) * float(tile.size) / float(_HIST_BINS)
            luts[ty, tx] = _histogram_lut(_clip_histogram(hist, limit))

    tile_w = width / float(grid_x)
    tile_h = height / float(grid_y)
    ys = np.arange(height, dtype=np.float64) / tile_h - 0.5
    xs = np.arange(width, dtype=np.float64) / tile_w - 0.5
    y0f = np.floor(ys)
    x0f = np.floor(xs)
    wy = (ys - y0f)[:, None]
    wx = (xs - x0f)[None, :]
    iy0 = np.clip(y0f.astype(np.int64), 0, grid_y - 1)[:, None]
    iy1 = np.clip(iy0 + 1, 0, grid_y - 1)
    ix0 = np.clip(x0f.astype(np.int64), 0, grid_x - 1)[None, :]
    ix1 = np.clip(ix0 + 1, 0, grid_x - 1)

    pix = arr
    top = luts[iy0, ix0, pix] * (1.0 - wy) * (1.0 - wx)
    top += luts[iy0, ix1, pix] * (1.0 - wy) * wx
    top += luts[iy1, ix0, pix] * wy * (1.0 - wx)
    top += luts[iy1, ix1, pix] * wy * wx
    return np.ascontiguousarray(np.clip(np.round(top), 0.0, 255.0).astype(np.uint8))


def _as_gray_uint8(img: np.ndarray) -> np.ndarray:
    """把输入规整成 2D uint8 灰度图 (3D 走 Rec.601 亮度)。"""
    arr = np.asarray(img)
    if arr.ndim == 3:
        return grayscale(arr)
    if arr.ndim != 2:
        raise ValueError(f"期望 2D/3D 图像, 收到 ndim={arr.ndim}")
    return to_uint8(arr)


def _clip_histogram(hist: np.ndarray, limit: float) -> np.ndarray:
    """按 clip_limit 裁剪直方图并把超出部分均匀摊回被裁剪的 bin。

    只向超过上限的 bin 摊回, 避免向空 bin 摊入幻象计数而压缩实际数据
    范围 (否则稀疏直方图的 tile 会被稀释成接近恒等映射, 局部对比度
    拉不开)。
    """
    limit = max(float(limit), 1.0)
    clipped = np.minimum(hist, limit).astype(np.float64)
    clipped_mask = hist > limit
    if not np.any(clipped_mask):
        return clipped
    excess = int(np.sum(hist[clipped_mask] - limit))
    if excess <= 0:
        return clipped
    n_clipped = int(clipped_mask.sum())
    share, remainder = divmod(excess, n_clipped)
    if share:
        clipped[clipped_mask] += float(share)
    if remainder:
        order = np.flatnonzero(clipped_mask)
        clipped[order[:remainder]] += 1.0
    return clipped


def _histogram_lut(hist: np.ndarray) -> np.ndarray:
    """由 (已裁剪) 直方图生成 256 项 uint8 CDF 映射。"""
    cdf = np.cumsum(hist)
    total = float(cdf[-1]) if cdf.size else 0.0
    nonzero = np.flatnonzero(hist > 0.0)
    if nonzero.size <= 1 or total <= 0.0:
        return np.arange(_HIST_BINS, dtype=np.uint8)
    cdf_min = float(cdf[nonzero[0]])
    denom = total - cdf_min
    if denom <= 0.0:
        return np.arange(_HIST_BINS, dtype=np.uint8)
    lut = np.clip(np.round((cdf - cdf_min) * (255.0 / denom)), 0.0, 255.0)
    return lut.astype(np.uint8)
