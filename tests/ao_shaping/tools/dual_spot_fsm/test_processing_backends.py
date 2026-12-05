"""强制各处理后端（NumPy / Numba / Cython）逐一比对 C++ 逐像素参考实现的逐位一致性。

本文件把 :mod:`ao_shaping.tools.dual_spot_fsm.processing` 的参考矩阵在
``set_backend`` 强制指定的每个后端下各跑一遍，验证 ``process_frame`` 的对外
语义（显示图、min / max、valid、质心）在三种后端之间完全一致，用于覆盖
加速后端（Numba / Cython）的等价性。

强制后端后一律在 fixture 收尾时 ``set_backend(None)`` 恢复自动选择，避免
后端状态泄漏到其它测试。
"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.tools.dual_spot_fsm._backends import (
    available_backends,
    get_backend,
    set_backend,
)
from ao_shaping.tools.dual_spot_fsm.processing import process_frame

# 冻结矩阵与阈值，与 tests/.../test_processing.py 完全一致。
_MATRIX = [
    ((7, 9), np.uint8),
    ((1, 1), np.uint8),
    ((64, 64), np.uint8),
    ((400, 400), np.uint8),
    ((7, 9), np.uint16),
    ((1, 1), np.uint16),
    ((64, 64), np.uint16),
    ((400, 400), np.uint16),
]
_THRESHOLDS = (0, 1, 40, 200, 255)


def _reference_threshold(threshold: int, dtype: np.dtype) -> int:
    """与移植版一致：0..255 标度阈值按位深线性放大。"""
    full_scale = 255 if np.dtype(dtype) == np.uint8 else 65535
    value = int(threshold)
    if value == 0:
        return 0
    return (value * full_scale) // 255


def reference_process(image: np.ndarray, dark, threshold: int) -> dict:
    """processor.cpp 逐像素 C++ 循环的直接翻译（uint16 仅阈值标度不同）。"""
    # 镜像 test_processing.py::reference_process（C++ processor.cpp 逐像素翻译），勿改动语义
    h, w = image.shape
    limit = _reference_threshold(threshold, image.dtype)
    lo = 1 << 30
    hi = 0
    mass = 0.0
    sum_x = 0.0
    sum_y = 0.0
    dst = np.empty_like(image)
    for y in range(h):
        for x in range(w):
            raw = max(
                0,
                int(image[y, x]) - (int(dark[y, x]) if dark is not None else 0),
            )
            v = max(0, raw - limit)
            dst[y, x] = v & 0xFF  # uchar 回绕
            lo = min(lo, v)
            hi = max(hi, v)
            mass += v
            sum_x += float(x) * v
            sum_y += float(y) * v
    valid = mass > 0 and hi > 0
    return {
        "image": dst,
        "minimum": lo,
        "maximum": hi,
        "valid": valid,
        "centroid": (sum_x / mass, sum_y / mass) if valid else (0.0, 0.0),
    }


@pytest.fixture(params=("numpy", "numba", "cython"))
def backend(request: pytest.FixtureRequest) -> str:
    """强制指定后端，测试结束后恢复自动选择。"""
    avail = available_backends()
    if request.param not in avail:
        pytest.skip(
            f"backend {request.param!r} unavailable; available_backends()={avail}",
            allow_module_level=False,
        )
    set_backend(request.param)
    assert get_backend() == request.param
    try:
        yield request.param
    finally:
        set_backend(None)


@pytest.mark.parametrize("shape,dtype", _MATRIX)
@pytest.mark.parametrize("threshold", _THRESHOLDS)
def test_backend_matches_reference(backend, shape, dtype, threshold):
    """强制后端下前端输出与 C++ 逐像素参考实现逐位一致。"""
    rng = np.random.default_rng(42)
    dtype = np.dtype(dtype)
    high = 256 if dtype == np.dtype(np.uint8) else 65536
    image = rng.integers(0, high, size=shape, dtype=dtype)
    dark = rng.integers(0, high, size=shape, dtype=dtype)

    ref = reference_process(image, dark, threshold)
    got = process_frame(image, dark, threshold)

    assert got.minimum == ref["minimum"]
    assert got.maximum == ref["maximum"]
    assert got.valid == ref["valid"]
    assert np.array_equal(got.image, ref["image"])
    assert got.centroid[0] == pytest.approx(ref["centroid"][0], abs=1e-9)
    assert got.centroid[1] == pytest.approx(ref["centroid"][1], abs=1e-9)
