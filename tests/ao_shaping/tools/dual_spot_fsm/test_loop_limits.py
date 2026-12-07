"""快反软行程限制的纯逻辑测试（对齐原工程 ``looplimits.h`` / ``looplimits.cpp``）。

不访问任何硬件：只验证常量、校验、钳位与每步限幅。
"""

from __future__ import annotations

import pytest

from ao_shaping.tools.dual_spot_fsm.control import _clamp
from ao_shaping.tools.dual_spot_fsm.loop_limits import (
    FSM_HARD_MAX,
    FSM_HARD_MIN,
    FSM_HARD_RESOLUTION,
    LoopLimits,
    bounded,
    in_bounds,
    step_clamped,
    validate_loop_limits,
)
from ao_shaping.tools.dual_spot_fsm.types import POSITION_LIMIT


def test_default_limits_are_full_hard_range() -> None:
    """默认软限制等于驱动硬范围（等价于旧行为“不额外限步”）。"""
    limits = LoopLimits()
    assert FSM_HARD_MIN == -POSITION_LIMIT == -24000.0
    assert FSM_HARD_MAX == POSITION_LIMIT == 24000.0
    assert FSM_HARD_RESOLUTION == 1.0
    assert limits.max_step == FSM_HARD_MAX - FSM_HARD_MIN == 48000.0
    assert (limits.min_x, limits.max_x) == (-24000.0, 24000.0)
    assert (limits.min_y, limits.max_y) == (-24000.0, 24000.0)
    assert validate_loop_limits(limits) is None


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        (LoopLimits(max_step=0.0), "每次迭代最大增量必须是有限正数"),
        (LoopLimits(max_step=-5.0), "每次迭代最大增量必须是有限正数"),
        (LoopLimits(max_step=float("nan")), "每次迭代最大增量必须是有限正数"),
        (LoopLimits(max_step=float("inf")), "每次迭代最大增量必须是有限正数"),
        (LoopLimits(min_x=float("nan")), "X/Y 边界必须是有穷数"),
        (LoopLimits(max_y=float("-inf")), "X/Y 边界必须是有穷数"),
        (LoopLimits(min_x=10.0, max_x=-10.0), "X 或 Y 的下界不能大于上界"),
        (LoopLimits(min_y=5.0, max_y=-5.0), "X 或 Y 的下界不能大于上界"),
        (LoopLimits(min_x=-24001.0), "X/Y 边界超出驱动硬范围(±24000)"),
        (LoopLimits(max_x=24001.0), "X/Y 边界超出驱动硬范围(±24000)"),
        (LoopLimits(min_y=-24001.0), "X/Y 边界超出驱动硬范围(±24000)"),
        (LoopLimits(max_y=24001.0), "X/Y 边界超出驱动硬范围(±24000)"),
    ],
)
def test_validate_rejects_invalid_limits(limits: LoopLimits, message: str) -> None:
    """非法限制给出与原工程一致的中文原因。"""
    assert validate_loop_limits(limits) == message


def test_bounded_clamps_to_soft_bounds() -> None:
    """``bounded`` 只收敛边界：界内原样返回，越界钳到边界。"""
    limits = LoopLimits(min_x=-10.0, max_x=10.0, min_y=-20.0, max_y=20.0)
    assert bounded((5.0, -7.0), limits) == (5.0, -7.0)
    assert bounded((1500.0, -1500.0), limits) == (10.0, -20.0)


def test_in_bounds_rejects_nan_and_outside() -> None:
    """界内为真；越界与 NaN 均为假。"""
    limits = LoopLimits(min_x=-10.0, max_x=10.0, min_y=-10.0, max_y=10.0)
    assert in_bounds((0.0, 0.0), limits)
    assert in_bounds((10.0, -10.0), limits)
    assert not in_bounds((10.0001, 0.0), limits)
    assert not in_bounds((0.0, float("nan")), limits)


def test_step_clamped_limits_step_then_bounds() -> None:
    """先限每轴增量到 ``max_step``，再收敛到软边界。"""
    limits = LoopLimits(max_step=1.0, min_x=-5.0, max_x=5.0, min_y=-5.0, max_y=5.0)
    assert step_clamped((10.0, 0.0), (0.0, 0.0), limits) == (1.0, 0.0)
    assert step_clamped((-10.0, -10.0), (0.0, 0.0), limits) == (-1.0, -1.0)
    # 增量受限后仍越界时收敛到边界。
    assert step_clamped((10.0, 0.0), (4.5, 0.0), limits) == (5.0, 0.0)
    assert step_clamped((10.0, 7.0), (5.0, 5.0), limits) == (5.0, 5.0)


@pytest.mark.parametrize(
    "target",
    [
        (1500.0, 0.0),
        (-1500.0, 0.0),
        (0.0, 2000.0),
        (25.0, -30.0),
        (1000.0, -1000.0),
        (24000.0, -24000.0),
    ],
)
def test_default_step_clamp_equals_protocol_clamp(target: tuple[float, float]) -> None:
    """默认限制下闭环限幅与 ±24000 命令限幅逐位一致（PID 语义未变）。"""
    limits = LoopLimits()
    clamped = step_clamped(target, (0.0, 0.0), limits)
    assert clamped == (_clamp(target[0]), _clamp(target[1]))
