"""processing 热路径后端：NumPy 融合快路径（基线）+ 可选 Numba / Cython 加速。

:func:`process_frame` 的公开签名与语义完全不变；本模块在运行时探测可用后端，
按 ``Cython → Numba → NumPy`` 优先级自动选择，全部加速后端不可用时回退到
纯 NumPy。可用 :func:`set_backend` / :func:`get_backend` 强制或查询当前后端。

数值一致性（三种后端共同保证）：

- uint8 → int16、uint16 → int32 工作数组语义不变；
- 阈值 0..255 按 ``full_scale`` 线性放大（uint16 ×257）不变；
- 显示图 uint8 回绕 = ``v & 0xFF`` 不变；
- ``lo`` / ``hi`` 取阈值后整型 ``v`` 的 min / max 不变；
- 质心为 float64 累加，与 C++ 逐像素参考实现差异 ≤ 1e-9 px；
- ``image`` / ``minimum`` / ``maximum`` / ``valid`` 逐位一致。

各后端 ``_compute(image, dark, thr)`` 返回统一元组
``(dst_uint8, lo, hi, valid, mass, sum_x, sum_y)``，由 :func:`process_frame`
统一构造 :class:`SpotResult`，保证对外行为零变化。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

# ---- 后端名 ---------------------------------------------------------------
BACKEND_NUMPY = "numpy"
BACKEND_NUMBA = "numba"
BACKEND_CYTHON = "cython"
BACKEND_NAMES: tuple[str, ...] = (BACKEND_CYTHON, BACKEND_NUMBA, BACKEND_NUMPY)

# 后端 compute 的统一返回类型：(显示图, 最小值, 最大值, 有效, 质量, sum_x, sum_y)
_ComputeResult = tuple[np.ndarray, int, int, bool, float, float, float]

_UINT8_FULL_SCALE = 255
_UINT16_FULL_SCALE = 65535

# ---- NumPy 融合快路径（基线，始终可用）------------------------------------

_RAMP_CACHE: dict[int, np.ndarray] = {}
_RAMP_CACHE_MAX = 16


def _ramp(n: int) -> np.ndarray:
    """返回长度 ``n`` 的 float64 坐标 ramp，带小容量缓存避免重复分配。"""
    cached = _RAMP_CACHE.get(n)
    if cached is not None:
        return cached
    ramp = np.arange(n, dtype=np.float64)
    if len(_RAMP_CACHE) >= _RAMP_CACHE_MAX:
        _RAMP_CACHE.clear()
    _RAMP_CACHE[n] = ramp
    return ramp


def _work_dtype(image: np.ndarray) -> tuple[np.dtype, int]:
    """按位深返回 (工作数组 dtype, full_scale)；与移植版语义一致。"""
    if image.dtype == np.uint8:
        return np.dtype(np.int16), _UINT8_FULL_SCALE
    if image.dtype == np.uint16:
        return np.dtype(np.int32), _UINT16_FULL_SCALE
    raise ValueError("图像必须是 uint8 或 uint16 类型")


def _compute_numpy(
    image: np.ndarray, dark: np.ndarray | None, thr: int
) -> _ComputeResult:
    """纯 NumPy 融合快路径。

    相比逐操作版本，把 ``max(0, max(0, image-dark) - thr)`` 融合为
    ``max(0, image-dark-thr)``（数学上恒等），省去一次中间 ``maximum``；
    并用 ``np.subtract(..., out=buf)`` 直接写入预分配工作数组，避免
    ``image.astype`` / ``dark.astype`` 的额外临时数组。
    """
    work, _full_scale = _work_dtype(image)
    buf = np.empty(image.shape, dtype=work)
    if dark is not None:
        np.subtract(image, dark, dtype=work, out=buf)
    else:
        buf[:] = image
    if thr != 0:
        np.subtract(buf, thr, out=buf)
    np.maximum(buf, 0, out=buf)

    lo = int(buf.min())
    hi = int(buf.max())
    mass = float(buf.sum(dtype=np.float64))
    dst = buf.astype(np.uint8)  # 越界按 uchar 回绕，与 C++ 一致
    valid = mass > 0.0 and hi > 0
    if valid:
        h, w = buf.shape
        sum_x = float(buf.sum(axis=0, dtype=np.float64) @ _ramp(w))
        sum_y = float(buf.sum(axis=1, dtype=np.float64) @ _ramp(h))
    else:
        sum_x = 0.0
        sum_y = 0.0
    return dst, lo, hi, valid, mass, sum_x, sum_y


# ---- 可选后端探测（惰性、结果缓存）------------------------------------------

_NUMBA_OK: bool | None = None
_NUMBA_PROCESS: Any = None
_CYTHON_OK: bool | None = None
_CYTHON_PROCESS: Any = None


def _probe_numba() -> bool:
    """探测 Numba 后端是否可用（导入 ``_numba_kernel`` 并检查 numba 存在）。"""
    global _NUMBA_OK, _NUMBA_PROCESS
    if _NUMBA_OK is not None:
        return _NUMBA_OK
    try:
        from ao_shaping.tools.dual_spot_fsm._numba_kernel import (
            available as _avail,
        )
        from ao_shaping.tools.dual_spot_fsm._numba_kernel import (
            process as _proc,
        )

        _NUMBA_PROCESS = _proc
        _NUMBA_OK = bool(_avail())
    except Exception as exc:  # policy: 可选后端探测——依赖缺失/编译/初始化任何异常一律记因并降级纯 Python 实现
        logger.debug("Numba 后端不可用: {}", exc)
        _NUMBA_OK = False
        _NUMBA_PROCESS = None
    return _NUMBA_OK


def _probe_cython() -> bool:
    """探测 Cython 原生扩展是否已编译并可导入。"""
    global _CYTHON_OK, _CYTHON_PROCESS
    if _CYTHON_OK is not None:
        return _CYTHON_OK
    try:
        from ao_shaping.tools.dual_spot_fsm._hotpath_cython import (
            process as _proc,
        )

        _CYTHON_PROCESS = _proc
        _CYTHON_OK = True
    except Exception as exc:  # policy: 可选后端探测——依赖缺失/编译/初始化任何异常一律记因并降级纯 Python 实现
        logger.debug("Cython 后端不可用: {}", exc)
        _CYTHON_OK = False
        _CYTHON_PROCESS = None
    return _CYTHON_OK


def available_backends() -> list[str]:
    """返回当前环境可用的后端名列表（按探测顺序）。"""
    available: list[str] = []
    if _probe_cython():
        available.append(BACKEND_CYTHON)
    if _probe_numba():
        available.append(BACKEND_NUMBA)
    available.append(BACKEND_NUMPY)
    return available


# ---- 后端选择 -------------------------------------------------------------

_FORCED_BACKEND: str | None = None
_ACTIVE_BACKEND: str | None = None


def set_backend(name: str | None) -> str:
    """强制指定后端；``None`` 恢复自动选择。返回实际生效的后端名。

    若指定的加速后端在当前环境不可用，记录警告并回退到自动选择。
    """
    global _FORCED_BACKEND, _ACTIVE_BACKEND
    if name is not None and name not in BACKEND_NAMES:
        raise ValueError(f"未知后端 {name!r}，可选：{BACKEND_NAMES}")
    _FORCED_BACKEND = name
    _ACTIVE_BACKEND = None  # 强制重新解析
    return get_backend()


def get_backend() -> str:
    """返回当前实际生效的后端名（首次调用时惰性解析并缓存）。"""
    global _ACTIVE_BACKEND
    if _ACTIVE_BACKEND is not None:
        return _ACTIVE_BACKEND

    if _FORCED_BACKEND is not None:
        forced = _FORCED_BACKEND
        if forced == BACKEND_CYTHON:
            ok = _probe_cython()
        elif forced == BACKEND_NUMBA:
            ok = _probe_numba()
        else:
            ok = True
        if ok:
            _ACTIVE_BACKEND = forced
            return forced
        logger.warning("后端 {} 不可用，回退到自动选择", forced)

    # 自动选择：Cython → Numba → NumPy
    if _probe_cython():
        _ACTIVE_BACKEND = BACKEND_CYTHON
    elif _probe_numba():
        _ACTIVE_BACKEND = BACKEND_NUMBA
    else:
        _ACTIVE_BACKEND = BACKEND_NUMPY
    return _ACTIVE_BACKEND


def _compute(image: np.ndarray, dark: np.ndarray | None, thr: int) -> _ComputeResult:
    """按当前生效后端分发到具体实现。"""
    backend = get_backend()
    if backend == BACKEND_CYTHON and _CYTHON_PROCESS is not None:
        return _CYTHON_PROCESS(image, dark, thr)
    if backend == BACKEND_NUMBA and _NUMBA_PROCESS is not None:
        return _NUMBA_PROCESS(image, dark, thr)
    return _compute_numpy(image, dark, thr)
