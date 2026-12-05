"""processing 热路径的可选 Numba 单遍内核后端。

本模块只暴露两个函数，由 :mod:`ao_shaping.tools.dual_spot_fsm._backends`
惰性导入并按 ``Numba → NumPy`` 优先级选择：

- :func:`available` —— 本机是否真的装有 numba；
- :func:`process` —— 单遍内核，返回与 C++ ``processor.cpp`` 逐像素循环
  逐位一致的统一元组。

``numba_compat.njit`` 在 numba 缺失时退化为透传装饰器（纯 Python 循环，
很慢），因此 :func:`available` 必须检查 ``numba_compat.numba`` 而不是该
``njit`` 是否存在；否则 ``_backends`` 会在 numba 缺失时误选一个慢内核。

数值语义（与 ``processor.cpp`` 的逐像素循环一致）::

    raw = max(0, int(image[y, x]) - (int(dark[y, x]) if dark is not None else 0))
    v   = max(0, raw - thr)          # 有符号整型，绝不使用无符号减法
    dst[y, x] = v & 0xFF             # 按位与回绕，禁止 np.uint8(v) 直接截断
    lo = min(lo, v); hi = max(hi, v)
    mass += v                        # float64，行主序逐像素累加
    sum_x += float(x) * v
    sum_y += float(y) * v
    valid = mass > 0 and hi > 0

本模块不导入任何 Qt / gxipy / 硬件 SDK。
"""

from __future__ import annotations

import numpy as np

from ao_shaping.utils import numba_compat
from ao_shaping.utils.numba_compat import njit

# 阈值后 ``v`` 在 int64 域内计算；``lo`` 需要一个空值哨兵，用一个远大于任何
# 位深像素值（uint16 最多 65535）的整数即可。
_LO_SENTINEL = 1 << 62


@njit(cache=True)
def _kernel(
    image: np.ndarray,
    dark: np.ndarray | None,
    thr: int,
) -> tuple[np.ndarray, int, int, float, float, float]:
    """单遍核心内核：一遍遍历算出 dst/lo/hi/mass/sum_x/sum_y。

    Args:
        image: 二维 ``uint8`` / ``uint16`` 图像。
        dark: 与 ``image`` 同尺寸的暗场，或 ``None``。
        thr: 已按位深放大的整型阈值（与 ``image`` 同一数值标度）。

    Returns:
        ``(dst, lo, hi, mass, sum_x, sum_y)``；``lo`` / ``hi`` 为阈值后
        有符号整型 ``v`` 的最小 / 最大值。
    """
    h = image.shape[0]
    w = image.shape[1]
    dst = np.empty((h, w), dtype=np.uint8)
    lo = _LO_SENTINEL
    hi = 0
    mass = 0.0
    sum_x = 0.0
    sum_y = 0.0
    for y in range(h):
        for x in range(w):
            raw = np.int64(image[y, x])
            if dark is not None:
                raw -= np.int64(dark[y, x])
            if raw < 0:
                raw = 0
            v = raw - thr
            if v < 0:
                v = 0
            dst[y, x] = np.uint8(v & 0xFF)
            if v < lo:
                lo = v
            if v > hi:
                hi = v
            mass += np.float64(v)
            sum_x += np.float64(x) * np.float64(v)
            sum_y += np.float64(y) * np.float64(v)
    return dst, lo, hi, mass, sum_x, sum_y


def available() -> bool:
    """本机 numba 是否真的可用（缺失时返回 ``False``，避免选到慢内核）。"""
    return numba_compat.numba is not None


def process(
    image: np.ndarray,
    dark: np.ndarray | None,
    thr: int,
) -> tuple[np.ndarray, int, int, bool, float, float, float]:
    """调用单遍内核并返回规定元组。

    Args:
        image: 二维 ``uint8`` / ``uint16`` 图像。
        dark: 与 ``image`` 同尺寸的暗场，或 ``None``。
        thr: 已按位深放大的整型阈值。

    Returns:
        ``(dst_uint8, lo, hi, valid, mass, sum_x, sum_y)``，``lo`` / ``hi``
        转为 Python ``int``，其余为 float64 / bool。
    """
    dst, lo, hi, mass, sum_x, sum_y = _kernel(image, dark, thr)
    hi_int = int(hi)
    valid = mass > 0.0 and hi_int > 0
    return dst, int(lo), hi_int, valid, float(mass), float(sum_x), float(sum_y)
