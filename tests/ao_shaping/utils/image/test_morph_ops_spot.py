"""形态学、高斯模糊与双线性缩放的 CPU/GPU 等价性。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.utils.image import morph_ops
from _spot_ops_helpers import assert_same, requires_gpu

_CASES = {
    "empty": np.zeros((0, 0), dtype=np.float32),
    "single": np.array([[7]], dtype=np.float32),
    "zeros": np.zeros((3, 4), dtype=np.float32),
    "nan": np.array([[1, 2, 3], [4, np.nan, 6], [7, 8, 9]], dtype=np.float32),
    "random": np.random.default_rng(13).integers(0, 256, (37, 53)).astype(np.float32),
}
_OPERATIONS = ("erode", "dilate", "open", "close", "white_tophat")


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("case", sorted(_CASES))
@requires_gpu
def test_morphology_equivalence(operation: str, case: str) -> None:
    image = _CASES[case]
    assert_same(
        morph_ops.morphology(image, operation, 3, backend="cpu"),
        morph_ops.morphology(image, operation, 3, backend="gpu"),
    )


@pytest.mark.parametrize("case", sorted(_CASES))
@requires_gpu
def test_gaussian_and_resize_equivalence(case: str) -> None:
    image = _CASES[case]
    assert_same(
        morph_ops.gaussian_blur(image, 1.4, 5, backend="cpu"),
        morph_ops.gaussian_blur(image, 1.4, 5, backend="gpu"),
    )
    assert_same(
        morph_ops.resize_bilinear(image, (2, 3), backend="cpu"),
        morph_ops.resize_bilinear(image, (2, 3), backend="gpu"),
    )


@requires_gpu
def test_uint8_integer_results_are_bitwise_equal() -> None:
    image = np.random.default_rng(17).integers(0, 256, (41, 31), dtype=np.uint8)
    for operation in _OPERATIONS:
        cpu = morph_ops.morphology(image, operation, 5, backend="cpu")
        gpu = morph_ops.morphology(image, operation, 5, backend="gpu")
        np.testing.assert_array_equal(cpu, gpu)
    np.testing.assert_array_equal(
        morph_ops.gaussian_blur(image, 1.5, 5, backend="cpu"),
        morph_ops.gaussian_blur(image, 1.5, 5, backend="gpu"),
    )
    np.testing.assert_array_equal(
        morph_ops.resize_bilinear(image, (21, 16), backend="cpu"),
        morph_ops.resize_bilinear(image, (21, 16), backend="gpu"),
    )

