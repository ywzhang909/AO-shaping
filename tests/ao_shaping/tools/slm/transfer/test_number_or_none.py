"""共享数值转换 ``number_or_none``：保留 bool/None、NaN、Inf 与转换异常原语义 (免设备)。"""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

from ao_shaping.tools.slm.transfer.optical_session import number_or_none


@pytest.mark.parametrize("value", [True, False, None])
def test_bool_and_none_become_none(value):
    assert number_or_none(value) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (3, 3.0),
        (-2.5, -2.5),
        ("12.5", 12.5),
        (" 7 ", 7.0),
        (Decimal("1.25"), 1.25),
    ],
)
def test_numeric_values_convert_to_float(value, expected):
    result = number_or_none(value)

    assert isinstance(result, float)
    assert result == expected


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), "nan", "inf", "-Infinity"],
)
def test_non_finite_numbers_pass_through(value):
    expected = float(value) if isinstance(value, str) else value
    result = number_or_none(value)

    assert isinstance(result, float)
    if math.isnan(expected):
        assert math.isnan(result)
    else:
        assert result == expected


@pytest.mark.parametrize(
    "value",
    ["", "abc", [], [1], {}, complex(1, 2), object()],
)
def test_unconvertible_values_become_none(value):
    assert number_or_none(value) is None
