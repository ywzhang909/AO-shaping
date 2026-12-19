"""归一化互相关平移估计的 CPU/GPU 等价性。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.utils.image import correlation_ops
from _spot_ops_helpers import assert_same, requires_gpu


@pytest.mark.parametrize("case", ["random", "zeros", "single", "nan"])
@requires_gpu
def test_ncc_equivalence(case: str) -> None:
    rng = np.random.default_rng(23)
    if case == "random":
        reference = rng.integers(0, 256, (37, 53)).astype(np.float64)
        template = np.roll(reference, (2, -1), axis=(0, 1))[4:-4, 4:-4]
    elif case == "zeros":
        reference = np.zeros((9, 11), dtype=np.float64)
        template = np.zeros((5, 7), dtype=np.float64)
    elif case == "single":
        reference = np.array([[5.0]])
        template = np.array([[5.0]])
    else:
        reference = np.ones((7, 9), dtype=np.float64)
        reference[3, 4] = np.nan
        template = np.ones((5, 5), dtype=np.float64)
    cpu = correlation_ops.ncc_translation(reference, template, backend="cpu")
    gpu = correlation_ops.ncc_translation(reference, template, backend="gpu")
    assert cpu.dx == gpu.dx
    assert cpu.dy == gpu.dy
    assert_same(cpu.ncc, gpu.ncc)
    assert_same(cpu.response, gpu.response)


@requires_gpu
def test_known_translation_and_auto_backend() -> None:
    reference = np.random.default_rng(29).integers(0, 256, (41, 47)).astype(np.float64)
    moving = np.roll(reference, (-2, 3), axis=(0, 1))
    result = correlation_ops.estimate_translation_ncc(
        reference, moving, 5, backend="auto"
    )
    assert (result.dx, result.dy) == (3, -2)
    assert result.response > 0.9

