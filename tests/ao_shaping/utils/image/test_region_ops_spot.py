"""连通域、盒式统计和梯度分位数的 CPU/GPU 等价性。"""

from __future__ import annotations

import cv2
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



def test_connected_components_preserve_order_matches_cv2() -> None:
    """跳过标签重排时，标签与统计与 OpenCV 原生输出逐位一致。"""
    rng = np.random.default_rng(20261223)
    for connectivity in (4, 8):
        for shape in ((9, 11), (65, 81)):
            for density in (0.0, 0.03, 0.55):
                mask = (rng.random(shape) < density).astype(np.uint8)
                count, labels, stats, _ = cv2.connectedComponentsWithStats(
                    mask, connectivity=connectivity, ltype=cv2.CV_32S
                )
                result = region_ops.connected_components(
                    mask, connectivity, backend="cpu", preserve_order=True
                )
                assert result.count == count - 1
                np.testing.assert_array_equal(result.labels, labels)
                np.testing.assert_array_equal(result.stats, stats)




def _cv2_ref(mask: np.ndarray, connectivity: int):
    binary = (np.asarray(mask) != 0).astype(np.uint8)
    total, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=connectivity, ltype=cv2.CV_32S
    )
    return int(total) - 1, labels, stats
@pytest.mark.parametrize("connectivity", (4, 8))
@pytest.mark.parametrize("preserve_order", (False, True))
def test_cc_bool_matches_legacy(connectivity: int, preserve_order: bool) -> None:
    rng = np.random.default_rng(7)
    for density in (0.0, 0.05, 0.5, 0.95, 1.0):
        mask = rng.random((37, 53)) < density
        before = mask.copy()
        fast = region_ops.connected_components(
            mask, connectivity=connectivity, backend="cpu", preserve_order=preserve_order
        )
        assert np.array_equal(mask, before), "input mask must not be modified"
        legacy = region_ops.connected_components(
            mask.astype(np.uint8),
            connectivity=connectivity,
            backend="cpu",
            preserve_order=preserve_order,
        )
        assert fast.count == legacy.count
        assert fast.labels.dtype == legacy.labels.dtype == np.int32
        assert fast.stats.dtype == legacy.stats.dtype == np.int32
        assert np.array_equal(fast.labels, legacy.labels)
        assert np.array_equal(fast.stats, legacy.stats)
        if preserve_order:
            ref_count, ref_labels, ref_stats = _cv2_ref(mask, connectivity)
            assert fast.count == ref_count
            assert np.array_equal(fast.labels, ref_labels)
            assert np.array_equal(fast.stats, ref_stats)
def test_cc_bool_fast_path_empty_masks() -> None:
    mask = np.zeros((0, 7), dtype=bool)
    result = region_ops.connected_components(mask, backend="cpu")
    assert result.count == 0
    assert result.labels.shape == mask.shape
    assert result.stats.shape == (1, 5)
@pytest.mark.parametrize("connectivity", (4, 8))
@pytest.mark.parametrize("preserve_order", (False, True))
def test_cc_non_contiguous_and_non_bool_fallback(
    connectivity: int, preserve_order: bool
) -> None:
    rng = np.random.default_rng(11)
    full = rng.random((40, 60)) < 0.4
    nc_bool = full[::2, ::3]
    assert nc_bool.dtype == np.bool_ and not nc_bool.flags.c_contiguous
    masks = [
        nc_bool,
        rng.integers(0, 4, (25, 31), dtype=np.uint8),
        rng.integers(-2, 3, (25, 31), dtype=np.int16),
    ]
    for mask in masks:
        before = mask.copy()
        result = region_ops.connected_components(
            mask, connectivity=connectivity, backend="cpu", preserve_order=preserve_order
        )
        assert np.array_equal(mask, before)
        ref_mask = (np.asarray(mask) != 0).astype(np.uint8)
        if preserve_order:
            ref_count, ref_labels, ref_stats = _cv2_ref(ref_mask, connectivity)
            assert result.count == ref_count
            assert np.array_equal(result.labels, ref_labels)
            assert np.array_equal(result.stats, ref_stats)
        else:
            legacy = region_ops.connected_components(
                ref_mask,
                connectivity=connectivity,
                backend="cpu",
                preserve_order=False,
            )
            assert result.count == legacy.count
            assert np.array_equal(result.labels, legacy.labels)
            assert np.array_equal(result.stats, legacy.stats)
