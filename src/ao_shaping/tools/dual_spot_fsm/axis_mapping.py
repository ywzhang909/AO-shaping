"""双光斑快反的每相机坐标方向映射（仅作用于闭环控制方向）。

A/B 两台相机各自持有一份 :class:`AxisMapping`，彼此独立。映射顺序固定为
**先翻转、后交换**：

1. ``flip_x`` / ``flip_y``：把质心（或标定参考点）的对应分量取反；
2. ``swap_xy``：交换两个分量。

界面显示另用同一份配置做画幅镜像（按 ROI 宽高取镜像，不转置），但本模块只
负责闭环控制侧的坐标变换，不含任何 Qt / 相机依赖。质心数值、曲线与
``Position_*.txt`` 始终保持原始 CCD 像素坐标，不经过本模块。
"""

from __future__ import annotations

from dataclasses import dataclass

from ao_shaping.tools.dual_spot_fsm.types import Point


@dataclass(frozen=True)
class AxisMapping:
    """单台相机的坐标方向配置（冻结，可作为默认值安全共享）。

    Attributes:
        swap_xy: 是否交换 X/Y 分量；只作用于闭环控制误差。
        flip_x: 是否翻转 X 方向；同时作用于闭环质心符号与显示画幅镜像。
        flip_y: 是否翻转 Y 方向；同时作用于闭环质心符号与显示画幅镜像。
    """

    swap_xy: bool = False
    flip_x: bool = False
    flip_y: bool = False


#: 恒等映射：不做任何翻转或交换，用于缺失配置文件与默认设置。
IDENTITY_MAPPING = AxisMapping()


def map_to_fsm(point: Point, mapping: AxisMapping) -> Point:
    """把原始 CCD 质心（或参考点）变换到闭环控制坐标系。

    Args:
        point: 原始 CCD 像素坐标 ``(x, y)``；函数不修改入参。
        mapping: 该相机的坐标方向配置。

    Returns:
        变换后的 ``(x, y)``。恒等映射时逐位保持入参值（含整数/浮点原值）。
    """
    x, y = point
    if mapping.flip_x:
        x = -x
    if mapping.flip_y:
        y = -y
    if mapping.swap_xy:
        x, y = y, x
    return x, y
