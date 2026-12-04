"""快反行程限制的纯逻辑层（对齐原工程 ``looplimits.h`` / ``looplimits.cpp``）。

限位口径与原工程一致：驱动命令路径在 ``fsm.cpp`` 里把位置压到 ``±1000``
（分辨率 ``0.05``）；反馈解码可达 ``±1638.35``，但命令与闭环只允许落在
``±1000`` 之内，这就是硬范围。用户可配置的软边界必须是硬范围的子集，
默认等于全行程（等价于旧行为“不额外限步”）。

本模块不依赖 Qt / 串口，GUI 与 :class:`~ao_shaping.tools.dual_spot_fsm.control.ControlWorker`
共用同一份判定逻辑，便于离线单测。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ao_shaping.tools.dual_spot_fsm.types import POSITION_LIMIT, Point

#: 驱动硬范围下界（``-POSITION_LIMIT``，与 ``types.POSITION_LIMIT`` 同源）。
FSM_HARD_MIN = -POSITION_LIMIT
#: 驱动硬范围上界（``POSITION_LIMIT``）。
FSM_HARD_MAX = POSITION_LIMIT
#: 驱动命令最小单位（``fsm.cpp`` 用 ``int16_t(qRound(clamp(v,-1000,1000)/0.05))`` 编码）。
FSM_HARD_RESOLUTION = 0.05


@dataclass(frozen=True, slots=True)
class LoopLimits:
    """用户可配置的快反软行程限制（必须是驱动硬范围的子集）。

    Attributes:
        max_step: 单次迭代每轴最大增量（有限正数）；默认全行程 2000，
            即不额外限步。闭环按此逐帧限幅，防大跳变与积分饱和。
        min_x: X 轴软下界，默认硬范围下界。
        max_x: X 轴软上界，默认硬范围上界。
        min_y: Y 轴软下界，默认硬范围下界。
        max_y: Y 轴软上界，默认硬范围上界。
    """

    max_step: float = FSM_HARD_MAX - FSM_HARD_MIN
    min_x: float = FSM_HARD_MIN
    max_x: float = FSM_HARD_MAX
    min_y: float = FSM_HARD_MIN
    max_y: float = FSM_HARD_MAX


def validate_loop_limits(limits: LoopLimits) -> str | None:
    """校验限制是否合法。

    拒绝 NaN/Inf、非正 ``max_step``、下界大于上界、越出驱动硬范围。

    Args:
        limits: 待校验的软限制。

    Returns:
        ``None`` 表示合法；否则返回中文原因（供状态栏与日志使用）。
    """
    if not math.isfinite(limits.max_step) or limits.max_step <= 0.0:
        return "每次迭代最大增量必须是有限正数"
    bounds = (limits.min_x, limits.max_x, limits.min_y, limits.max_y)
    if not all(math.isfinite(value) for value in bounds):
        return "X/Y 边界必须是有穷数"
    if limits.min_x > limits.max_x or limits.min_y > limits.max_y:
        return "X 或 Y 的下界不能大于上界"
    if (
        limits.min_x < FSM_HARD_MIN
        or limits.max_x > FSM_HARD_MAX
        or limits.min_y < FSM_HARD_MIN
        or limits.max_y > FSM_HARD_MAX
    ):
        return "X/Y 边界超出驱动硬范围(±1000)"
    return None


def clamp_axis(value: float, low: float, high: float) -> float:
    """把单轴数值收敛到 ``[low, high]``（NaN 原样返回，由调用方判越界）。"""
    if value < low:
        return low
    if value > high:
        return high
    return value


def bounded(position: Point, limits: LoopLimits) -> Point:
    """只做软边界收敛（对应原工程 ``LoopLimitGuard::bounded``）。

    手动输出路径用它作为最后一道防线；越界值被钳到边界，不拒绝。
    """
    return (
        clamp_axis(position[0], limits.min_x, limits.max_x),
        clamp_axis(position[1], limits.min_y, limits.max_y),
    )


def in_bounds(position: Point, limits: LoopLimits) -> bool:
    """判断位置是否落在软边界内（NaN 视为越界）。"""
    return (
        limits.min_x <= position[0] <= limits.max_x
        and limits.min_y <= position[1] <= limits.max_y
    )


def step_clamped(
    next_position: Point,
    current_position: Point,
    limits: LoopLimits,
) -> Point:
    """每轴先限 ``|增量| <= max_step``，再收敛到软边界（对应 ``stepClamped``）。

    闭环用它在“当前命令 + PID 增量”之后限幅，``max_step`` 本身即防积分饱和。
    """
    step = limits.max_step

    def axis(next_value: float, current_value: float, low: float, high: float) -> float:
        delta = next_value - current_value
        if delta > step:
            delta = step
        elif delta < -step:
            delta = -step
        return clamp_axis(current_value + delta, low, high)

    return (
        axis(next_position[0], current_position[0], limits.min_x, limits.max_x),
        axis(next_position[1], current_position[1], limits.min_y, limits.max_y),
    )
