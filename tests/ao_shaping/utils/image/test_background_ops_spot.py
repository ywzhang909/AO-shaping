"""逐像素中值/众数背景的 CPU/GPU 等价性。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.utils.image import background_ops
from _spot_ops_helpers import requires_gpu


def _stacks() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(19)
    return {
        "odd": rng.integers(0, 256, (9, 37, 53), dtype=np.uint8),
        "even": rng.integers(0, 256, (10, 37, 53), dtype=np.uint8),
        "zeros": np.zeros((8, 7, 6), dtype=np.uint8),
        "single": rng.integers(0, 256, (3, 1, 1), dtype=np.uint8),
        "ties": np.repeat(
            rng.integers(0, 4, (1, 7, 9), dtype=np.uint8), 4, axis=0
        ),
    }


@pytest.mark.parametrize("name", sorted(_stacks()))
@requires_gpu
def test_median_equivalence_and_reference(name: str) -> None:
    stack = _stacks()[name]
    cpu = background_ops.median_uint8(stack, backend="cpu")
    gpu = background_ops.median_uint8(stack, backend="gpu")
    np.testing.assert_array_equal(cpu, gpu)
    np.testing.assert_array_equal(cpu, np.median(stack, axis=0).astype(np.uint8))


@pytest.mark.parametrize("name", sorted(_stacks()))
@requires_gpu
def test_mode_equivalence_and_reference(name: str) -> None:
    stack = _stacks()[name]
    cpu = background_ops.mode_uint8(stack, backend="cpu")
    gpu = background_ops.mode_uint8(stack, backend="gpu")
    np.testing.assert_array_equal(cpu, gpu)
    if name == "ties":
        np.testing.assert_array_equal(cpu, stack[0])


@requires_gpu
def test_row_band_does_not_change_result() -> None:
    stack = _stacks()["even"]
    for function in (background_ops.median_uint8, background_ops.mode_uint8):
        np.testing.assert_array_equal(
            function(stack, row_band=3, backend="cpu"),
            function(stack, row_band=16, backend="gpu"),
        )

