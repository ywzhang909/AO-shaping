"""连通域、盒式统计和梯度分位数的 CPU/GPU 等价性。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.utils.image import region_ops
from _spot_ops_helpers import assert_same, requires_gpu

_CASES = {
    "empty": np.zeros((0, 0), dtype=np.float32),
    "single": np.array([[7]], dtype=np.float32),
    "zeros": np.zeros((3, 4), dtype=np.float32),
    "nan": np.array([[1, 2, 3], [4, np.nan, 6], [7, 8, 9]], dtype=np.float32),
    "random": np.random.default_rng(11).integers(0, 256, (37, 53)).astype(np.float32),
}


@pytest.mark.parametrize("case", sorted(_CASES))
@requires_gpu
def test_box_stats_equivalence(case: str) -> None:
    image = _CASES[case]
    for operation in (
        region_ops.box_mean,
        region_ops.box_std,
        region_ops.local_max,
    ):
        assert_same(operation(image, 3, backend="cpu"), operation(image, 3, backend="gpu"))


@pytest.mark.parametrize("case", sorted(_CASES))
@requires_gpu
def test_gradient_equivalence(case: str) -> None:
    image = _CASES[case]
    assert_same(
        region_ops.sobel_magnitude(image, backend="cpu"),
        region_ops.sobel_magnitude(image, backend="gpu"),
    )
    assert_same(
        region_ops.gradient_quantile(image, 0.9, backend="cpu"),
        region_ops.gradient_quantile(image, 0.9, backend="gpu"),
    )


@requires_gpu
def test_box_stats_reference_and_uint8_bitwise() -> None:
    image = np.random.default_rng(3).integers(0, 256, (17, 23), dtype=np.uint8)
    stats = region_ops.box_stats(image, 5, backend="gpu")
    expected = np.mean(
        np.lib.stride_tricks.sliding_window_view(
            image.astype(np.float64), (5, 5), writeable=False
        ),
        axis=(-2, -1),
    )
    np.testing.assert_allclose(stats.mean[2:-2, 2:-2], expected, rtol=1e-9)
    assert stats.maximum.dtype == np.uint8


@pytest.mark.parametrize("mask_name", ["empty", "zero", "single", "random"])
@requires_gpu
def test_connected_components_equivalence(mask_name: str) -> None:
    if mask_name == "empty":
        mask = np.zeros((0, 0), dtype=np.uint8)
    elif mask_name == "zero":
        mask = np.zeros((9, 11), dtype=np.uint8)
    elif mask_name == "single":
        mask = np.zeros((9, 11), dtype=np.uint8)
        mask[4, 5] = 1
    else:
        mask = (
            np.random.default_rng(5).integers(0, 256, (37, 53), dtype=np.uint8) > 180
        )
    cpu = region_ops.connected_components(mask, backend="cpu")
    gpu = region_ops.connected_components(mask, backend="gpu")
    assert cpu.count == gpu.count
    np.testing.assert_array_equal(cpu.labels, gpu.labels)
    np.testing.assert_array_equal(cpu.stats, gpu.stats)

