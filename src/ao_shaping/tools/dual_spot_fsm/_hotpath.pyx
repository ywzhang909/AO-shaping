# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
"""dual_spot_fsm processing 热路径的 Cython 3 原生实现（可选加速后端）。

本模块由同目录的 ``setup.py`` 编译为 ``_hotpath_cython`` 扩展，供
:mod:`ao_shaping.tools.dual_spot_fsm._backends` 惰性导入。未编译时该扩展不存在，
``_backends`` 的 ``try/except ImportError`` 会自动回退到 NumPy 后端。

对外只暴露 :func:`process`，语义与 ``_backends._compute_numpy`` /
``processor.cpp`` 的逐像素循环逐位一致：

- ``raw = max(0, image - dark)``（``dark`` 为 ``None`` 时按 0 处理）；
- ``v = max(0, raw - thr)``，其中 ``thr`` 是已按位深放大的阈值；
- 显示图 ``dst = v & 0xFF``（按位与回绕，而不是直接截断为 uint8）；
- ``lo`` / ``hi`` 为阈值后整型 ``v`` 的 min / max；
- ``mass`` / ``sum_x`` / ``sum_y`` 用 ``float64`` 行主序逐像素累加；
- ``valid = mass > 0 and hi > 0``，无效时质心分量归零。

本模块不做任何导入期的磁盘或硬件访问，也不依赖 Qt / gxipy / 相机 SDK。
"""

import numpy as np
cimport numpy as cnp

cnp.import_array()

# 显示图最小值初始化上界（远大于任何可能的 v）。
cdef Py_ssize_t _LO_INIT = 0x7FFFFFFF


cdef tuple _reduce_u8_dark(cnp.uint8_t[:, ::1] image, cnp.uint8_t[:, ::1] dark,
                           cnp.uint8_t[:, ::1] dst, Py_ssize_t thr):
    """uint8 + 暗场：单遍扣暗场、阈值、显示图与统计量。"""
    cdef Py_ssize_t h = image.shape[0]
    cdef Py_ssize_t w = image.shape[1]
    cdef Py_ssize_t x, y, raw, v
    cdef Py_ssize_t lo = _LO_INIT
    cdef Py_ssize_t hi = 0
    cdef double mass = 0.0
    cdef double sum_x = 0.0
    cdef double sum_y = 0.0

    for y in range(h):
        for x in range(w):
            raw = <Py_ssize_t>image[y, x] - <Py_ssize_t>dark[y, x]
            if raw < 0:
                raw = 0
            v = raw - thr
            if v < 0:
                v = 0
            dst[y, x] = <cnp.uint8_t>(v & 0xFF)
            if v < lo:
                lo = v
            if v > hi:
                hi = v
            mass += <double>v
            sum_x += <double>x * <double>v
            sum_y += <double>y * <double>v

    return lo, hi, mass, sum_x, sum_y


cdef tuple _reduce_u8_plain(cnp.uint8_t[:, ::1] image, cnp.uint8_t[:, ::1] dst,
                            Py_ssize_t thr):
    """uint8 无暗场版本，避免 None memoryview。"""
    cdef Py_ssize_t h = image.shape[0]
    cdef Py_ssize_t w = image.shape[1]
    cdef Py_ssize_t x, y, raw, v
    cdef Py_ssize_t lo = _LO_INIT
    cdef Py_ssize_t hi = 0
    cdef double mass = 0.0
    cdef double sum_x = 0.0
    cdef double sum_y = 0.0

    for y in range(h):
        for x in range(w):
            raw = <Py_ssize_t>image[y, x]
            v = raw - thr
            if v < 0:
                v = 0
            dst[y, x] = <cnp.uint8_t>(v & 0xFF)
            if v < lo:
                lo = v
            if v > hi:
                hi = v
            mass += <double>v
            sum_x += <double>x * <double>v
            sum_y += <double>y * <double>v

    return lo, hi, mass, sum_x, sum_y


cdef tuple _reduce_u16_dark(cnp.uint16_t[:, ::1] image, cnp.uint16_t[:, ::1] dark,
                            cnp.uint8_t[:, ::1] dst, Py_ssize_t thr):
    """uint16 + 暗场：单遍扣暗场、阈值、显示图与统计量。"""
    cdef Py_ssize_t h = image.shape[0]
    cdef Py_ssize_t w = image.shape[1]
    cdef Py_ssize_t x, y, raw, v
    cdef Py_ssize_t lo = _LO_INIT
    cdef Py_ssize_t hi = 0
    cdef double mass = 0.0
    cdef double sum_x = 0.0
    cdef double sum_y = 0.0

    for y in range(h):
        for x in range(w):
            raw = <Py_ssize_t>image[y, x] - <Py_ssize_t>dark[y, x]
            if raw < 0:
                raw = 0
            v = raw - thr
            if v < 0:
                v = 0
            dst[y, x] = <cnp.uint8_t>(v & 0xFF)
            if v < lo:
                lo = v
            if v > hi:
                hi = v
            mass += <double>v
            sum_x += <double>x * <double>v
            sum_y += <double>y * <double>v

    return lo, hi, mass, sum_x, sum_y


cdef tuple _reduce_u16_plain(cnp.uint16_t[:, ::1] image, cnp.uint8_t[:, ::1] dst,
                             Py_ssize_t thr):
    """uint16 无暗场版本，避免 None memoryview。"""
    cdef Py_ssize_t h = image.shape[0]
    cdef Py_ssize_t w = image.shape[1]
    cdef Py_ssize_t x, y, raw, v
    cdef Py_ssize_t lo = _LO_INIT
    cdef Py_ssize_t hi = 0
    cdef double mass = 0.0
    cdef double sum_x = 0.0
    cdef double sum_y = 0.0

    for y in range(h):
        for x in range(w):
            raw = <Py_ssize_t>image[y, x]
            v = raw - thr
            if v < 0:
                v = 0
            dst[y, x] = <cnp.uint8_t>(v & 0xFF)
            if v < lo:
                lo = v
            if v > hi:
                hi = v
            mass += <double>v
            sum_x += <double>x * <double>v
            sum_y += <double>y * <double>v

    return lo, hi, mass, sum_x, sum_y


def process(image, dark, thr):
    """对一帧图像执行扣暗场、阈值与质心统计，返回统一后端元组。

    参数:
        image: uint8 或 uint16 的二维 numpy 帧。
        dark: 与 ``image`` 同尺寸的暗场帧，或 ``None``。
        thr: 已按位深放大的整型阈值（uint8 为原值，uint16 ×257）。

    返回:
        ``(dst, lo, hi, valid, mass, sum_x, sum_y)``，其中 ``dst`` 为 uint8
        二维显示图，``lo``/``hi`` 为 int，``valid`` 为 bool，其余为 float。
    """
    cdef cnp.uint8_t[:, ::1] dst_view
    cdef Py_ssize_t thr_c = int(thr)

    image_arr = np.ascontiguousarray(image)
    if image_arr.ndim != 2:
        raise ValueError("image 必须是二维数组")
    if image_arr.dtype != np.uint8 and image_arr.dtype != np.uint16:
        raise ValueError("图像必须是 uint8 或 uint16 类型")

    h, w = image_arr.shape
    dst = np.empty((h, w), dtype=np.uint8)
    dst_view = dst

    if dark is not None:
        dark_arr = np.ascontiguousarray(dark)
        if dark_arr.shape != image_arr.shape:
            raise ValueError("dark 与 image 尺寸不一致")
        if dark_arr.dtype != image_arr.dtype:
            raise ValueError("dark 与 image 位深不一致")
        if image_arr.dtype == np.uint8:
            stats = _reduce_u8_dark(image_arr, dark_arr, dst_view, thr_c)
        else:
            stats = _reduce_u16_dark(image_arr, dark_arr, dst_view, thr_c)
    else:
        if image_arr.dtype == np.uint8:
            stats = _reduce_u8_plain(image_arr, dst_view, thr_c)
        else:
            stats = _reduce_u16_plain(image_arr, dst_view, thr_c)

    lo, hi, mass, sum_x, sum_y = stats
    valid = mass > 0.0 and hi > 0
    if not valid:
        sum_x = 0.0
        sum_y = 0.0
    return dst, int(lo), int(hi), bool(valid), float(mass), float(sum_x), float(sum_y)
