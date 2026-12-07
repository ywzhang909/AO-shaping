"""每相机坐标方向映射的单元测试（无硬件、无 Qt）。

覆盖：swap_xy / flip_x / flip_y 八种组合的先后顺序、A/B 独立映射、
恒等映射逐位一致，以及 ``UPC/axis_mapping.json`` 缺失 / 损坏 / 往返。
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import pytest

from ao_shaping.tools.dual_spot_fsm.axis_mapping import (
    IDENTITY_MAPPING,
    AxisMapping,
    map_to_fsm,
)
from ao_shaping.tools.dual_spot_fsm.storage import Storage

#: (swap_xy, flip_x, flip_y) → 输入 (3, -2) 的期望输出（先翻转、后交换）。
_EXPECTED: dict[tuple[bool, bool, bool], tuple[float, float]] = {
    (False, False, False): (3.0, -2.0),
    (False, True, False): (-3.0, -2.0),
    (False, False, True): (3.0, 2.0),
    (False, True, True): (-3.0, 2.0),
    (True, False, False): (-2.0, 3.0),
    (True, True, False): (-2.0, -3.0),
    (True, False, True): (2.0, 3.0),
    (True, True, True): (2.0, -3.0),
}


@pytest.mark.parametrize("flags", list(itertools.product((False, True), repeat=3)))
def test_all_eight_axis_mapping_combinations(
    flags: tuple[bool, bool, bool],
) -> None:
    """八种组合均须按「先翻转、后交换」计算，且不修改入参。"""
    swap_xy, flip_x, flip_y = flags
    mapping = AxisMapping(swap_xy=swap_xy, flip_x=flip_x, flip_y=flip_y)
    point = (3.0, -2.0)
    assert map_to_fsm(point, mapping) == _EXPECTED[flags]
    assert point == (3.0, -2.0)


def test_identity_mapping_preserves_values_bit_for_bit() -> None:
    """恒等映射逐位保持输入（整数原值与 NaN 均不得被改写）。"""
    integer_point = (7, -11)
    mapped = map_to_fsm(integer_point, IDENTITY_MAPPING)
    assert mapped == integer_point
    assert type(mapped[0]) is int and type(mapped[1]) is int

    nan = float("nan")
    mapped_nan = map_to_fsm((nan, 2.5), IDENTITY_MAPPING)
    assert math.isnan(mapped_nan[0])
    assert mapped_nan[1] == 2.5


def test_a_and_b_hold_independent_mappings() -> None:
    """A/B 各自的映射互不影响：同一原始点得到不同闭环坐标。"""
    a_mapping = AxisMapping(swap_xy=True)
    b_mapping = AxisMapping(flip_x=True, flip_y=True)
    point = (10.0, 20.0)
    assert map_to_fsm(point, a_mapping) == (20.0, 10.0)
    assert map_to_fsm(point, b_mapping) == (-10.0, -20.0)
    assert a_mapping == AxisMapping(swap_xy=True)


def test_axis_mapping_config_round_trip(tmp_path: Path) -> None:
    """A/B 配置写入后按原顺序读回，未知附加字段不影响解析。"""
    storage = Storage(tmp_path)
    mappings = (AxisMapping(swap_xy=True), AxisMapping(flip_x=True, flip_y=True))
    assert storage.save_axis_mappings(mappings)
    payload = (tmp_path / "UPC" / "axis_mapping.json").read_text(encoding="utf-8")
    assert '"swap_xy": true' in payload
    loaded, ok = storage.load_axis_mappings()
    assert ok
    assert loaded == mappings


def test_axis_mapping_config_missing_is_identity(tmp_path: Path) -> None:
    """文件缺失是可恢复状态：恒等映射且不触发闭环锁止。"""
    storage = Storage(tmp_path)
    assert not (tmp_path / "UPC" / "axis_mapping.json").exists()
    loaded, ok = storage.load_axis_mappings()
    assert ok
    assert loaded == (IDENTITY_MAPPING, IDENTITY_MAPPING)


@pytest.mark.parametrize(
    "raw",
    [
        "{not json",
        '"just a string"',
        '{"A": {"swap_xy": false, "flip_x": false, "flip_y": false}}',
        '{"A": {"swap_xy": 1, "flip_x": false, "flip_y": false},'
        ' "B": {"swap_xy": false, "flip_x": false, "flip_y": false}}',
    ],
)
def test_axis_mapping_config_corrupt_falls_back_and_reports_failure(
    tmp_path: Path, raw: str
) -> None:
    """配置损坏时恒等回退且 ``ok=False``，调用方据此保持闭环停止。"""
    storage = Storage(tmp_path)
    path = storage.upc_path("axis_mapping.json")
    path.write_text(raw, encoding="utf-8")
    loaded, ok = storage.load_axis_mappings()
    assert not ok
    assert loaded == (IDENTITY_MAPPING, IDENTITY_MAPPING)
