"""图像算子 CPU/GPU 等价性测试的共享断言。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.utils.image import backend

GPU_AVAILABLE = backend.available()
requires_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="当前环境无可用 CUDA GPU")


def assert_same(cpu: object, gpu: object) -> None:
    """整型逐位相等；浮点相对误差 1e-5，零附近允许 1e-6 绝对误差。"""
    if isinstance(cpu, np.ndarray) or isinstance(gpu, np.ndarray):
        cpu_array = np.asarray(cpu)
        gpu_array = np.asarray(gpu)
        assert cpu_array.shape == gpu_array.shape
        if cpu_array.dtype.kind in "iub" and gpu_array.dtype.kind in "iub":
            np.testing.assert_array_equal(cpu_array, gpu_array)
            return
        np.testing.assert_allclose(
            cpu_array.astype(np.float64),
            gpu_array.astype(np.float64),
            rtol=1e-5,
            atol=1e-6,
            equal_nan=True,
        )
        return
    np.testing.assert_allclose(
        float(np.asarray(cpu)),
        float(np.asarray(gpu)),
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
    )
