"""双光斑位移差的纯逻辑计算（对齐原工程 ``spotmath.h:13-20``）。

位移差定义为“B 的位移 − A 的位移”（单位：像素，二维向量）。只有双相机、
A/B 均检测到光斑、且已完成质心标定时才有效；单相机模式（B 帧为空）或任一
光斑丢失时返回 ``valid=False``，不做任何替代计算——这一点与上游逐字一致，
避免把“缺失”悄悄当成“零误差”送进闭环。
"""

from __future__ import annotations

from dataclasses import dataclass

from ao_shaping.tools.dual_spot_fsm.types import Point, SpotResult


@dataclass(frozen=True, slots=True)
class DisplacementError:
    """双光斑位移差结果。

    Attributes:
        valid: 结果是否有效；``False`` 时 ``error`` 恒为 ``(0.0, 0.0)``。
        error: 位移差 ``(dx, dy)``，口径为 ``(B.centroid - refB) - (A.centroid - refA)``。
    """

    valid: bool = False
    error: Point = (0.0, 0.0)


def compute_spot_displacement(
    a: SpotResult,
    b: SpotResult,
    ref_a: Point,
    ref_b: Point,
    calibrated: bool,
) -> DisplacementError:
    """计算双光斑位移差（对应 ``spotmath.h:13-20`` 的 ``computeSpotDisplacement``）。

    Args:
        a: A 相机当前光斑结果。
        b: B 相机当前光斑结果。
        ref_a: A 相机标定质心 ``(x, y)``。
        ref_b: B 相机标定质心 ``(x, y)``。
        calibrated: 是否已完成质心标定。

    Returns:
        有效时 ``valid=True`` 且 ``error`` 为位移差；未标定或任一光斑无效时
        ``valid=False``、``error`` 为 ``(0.0, 0.0)``，不做替代计算。
    """
    if not calibrated or not a.valid or not b.valid:
        return DisplacementError(False, (0.0, 0.0))
    error_x = (b.centroid[0] - ref_b[0]) - (a.centroid[0] - ref_a[0])
    error_y = (b.centroid[1] - ref_b[1]) - (a.centroid[1] - ref_a[1])
    return DisplacementError(True, (error_x, error_y))


__all__ = ["DisplacementError", "compute_spot_displacement"]
