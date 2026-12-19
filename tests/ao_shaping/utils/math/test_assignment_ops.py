"""贪心与全局指派算子的最小行为与参考实现对比。"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from ao_shaping.utils.math import assignment_ops
from ao_shaping.utils.math import greedy_assignment, hungarian_assignment


@pytest.mark.parametrize(
    "cost",
    [
        np.zeros((0, 0)),
        np.array([[1.0]]),
        np.array([[4.0, 1.0, 3.0], [2.0, 9.0, 5.0]]),
        np.arange(12, dtype=float).reshape(4, 3),
    ],
)
def test_hungarian_matches_scipy(cost: np.ndarray) -> None:
    rows, cols = hungarian_assignment(cost)
    expected_rows, expected_cols = linear_sum_assignment(cost)
    np.testing.assert_array_equal(rows, expected_rows)
    np.testing.assert_array_equal(cols, expected_cols)
    if cost.size:
        assert cost[rows, cols].sum() == pytest.approx(cost[expected_rows, expected_cols].sum())


def test_greedy_assignment_and_cost_limit() -> None:
    cost = np.array([[4.0, 1.0], [2.0, 9.0]])
    rows, cols = greedy_assignment(cost)
    np.testing.assert_array_equal(rows, [0, 1])
    np.testing.assert_array_equal(cols, [1, 0])
    rows, cols = greedy_assignment(cost, max_cost=1.5)
    np.testing.assert_array_equal(rows, [0])
    np.testing.assert_array_equal(cols, [1])


def test_invalid_cost_shape() -> None:
    with pytest.raises(ValueError):
        assignment_ops.hungarian_assignment(np.zeros(3))
