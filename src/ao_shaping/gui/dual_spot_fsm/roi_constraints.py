"""开窗（ROI）参数的设备约束校验（对齐原工程 ``roiconstraints.h/.cpp``）。

相机把 ROI 暴露成四个整数特征（宽度、高度、偏移 X、偏移 Y），每个特征都
带有真实设备约束：合法值必须落在 ``[min, max]`` 之内，且满足
``(value - min) % inc == 0`` 的步进网格（GenICam 语义：合法值 = min + k×inc）。
本模块只做判定，**不截断、不四舍五入**——非法值原样拒绝并给出中文原因，
避免“看起来设置成功、实际相机用了别的值”的静默偏差。

``valid=False`` 表示该特征尚未从设备读取（此时沿用保守默认或探测失败）；
``float_roi=True`` 表示设备把 ROI 暴露为浮点特征，当前构建只支持整数像素，
会明确提示而不是假设或取整。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class RoiFeatureConstraint:
    """单个整数 ROI 特征的真实约束。

    Attributes:
        min: 合法值下界（含）。
        max: 合法值上界（含）。
        inc: 步进；合法值满足 ``(value - min) % inc == 0``。
        valid: 是否已从设备读取到真实约束；``False`` 表示仍是保守默认。
    """

    min: int = 0
    max: int = 0
    inc: int = 1
    valid: bool = False


@dataclass(slots=True)
class RoiConstraintSet:
    """四个开窗特征的约束集合。

    Attributes:
        width: 开窗宽度约束。
        height: 开窗高度约束。
        offset_x: 偏移 X 约束。
        offset_y: 偏移 Y 约束。
        from_device: 是否来自设备实际读取（``False`` 表示保守默认）。
        float_roi: 设备是否以浮点特征暴露 ROI（当前仅支持整数像素）。
    """

    width: RoiFeatureConstraint = field(default_factory=RoiFeatureConstraint)
    height: RoiFeatureConstraint = field(default_factory=RoiFeatureConstraint)
    offset_x: RoiFeatureConstraint = field(default_factory=RoiFeatureConstraint)
    offset_y: RoiFeatureConstraint = field(default_factory=RoiFeatureConstraint)
    from_device: bool = False
    float_roi: bool = False

    @classmethod
    def conservative(cls) -> RoiConstraintSet:
        """构造保守默认约束（无相机连接时使用，对应 roiconstraints.cpp:17-26）。

        宽度/高度取 ``[1, 10000]``、偏移取 ``[0, 10000]``，步进均为 1 且标记
        为有效——即便未连接设备，接受前仍按这份默认范围校验。

        Returns:
            四个特征均为 ``inc=1``、``valid=True`` 的约束集合，
            ``from_device=False``、``float_roi=False``。
        """
        return cls(
            width=RoiFeatureConstraint(min=1, max=10000, inc=1, valid=True),
            height=RoiFeatureConstraint(min=1, max=10000, inc=1, valid=True),
            offset_x=RoiFeatureConstraint(min=0, max=10000, inc=1, valid=True),
            offset_y=RoiFeatureConstraint(min=0, max=10000, inc=1, valid=True),
            from_device=False,
            float_roi=False,
        )


@dataclass(slots=True)
class RoiValues:
    """待校验的一组开窗数值（整数像素）。

    Attributes:
        width: 开窗宽度。
        height: 开窗高度。
        offset_x: 偏移 X。
        offset_y: 偏移 Y。
    """

    width: int = 0
    height: int = 0
    offset_x: int = 0
    offset_y: int = 0


def valid_feature(
    value: int,
    constraint: RoiFeatureConstraint,
    error: list[str] | None = None,
) -> bool:
    """校验单个整数特征值是否满足设备约束（对应 roiconstraints.cpp:30-51）。

    依次检查：步进必须为正 → 值落在 ``[min, max]`` → 值落在步进网格上。
    不通过时把中文原因追加进 ``error``（若提供），并原样拒绝该值，不做截断
    或四舍五入。

    Args:
        value: 待校验的整数值。
        constraint: 该特征的设备约束。
        error: 可选的原因输出列表；不通过时追加一条中文原因。

    Returns:
        满足全部约束返回 ``True``，否则 ``False``。
    """
    if constraint.inc <= 0:
        _push(error, f"设备步进无效（{constraint.inc}），拒绝该值")
        return False
    if value < constraint.min or value > constraint.max:
        _push(error, f"值 {value} 超出设备范围 [{constraint.min}, {constraint.max}]")
        return False
    if (value - constraint.min) % constraint.inc != 0:
        _push(
            error,
            f"值 {value} 不在设备步进网格上（最小 {constraint.min}，步进 {constraint.inc}）",
        )
        return False
    return True


def valid(
    values: RoiValues,
    constraints: RoiConstraintSet,
    error: list[str] | None = None,
) -> bool:
    """校验整组开窗数值（对应 roiconstraints.cpp:65-76）。

    先判浮点 ROI（当前构建不支持），再依次校验宽度、高度、偏移 X、偏移 Y；
    某一项失败即返回 ``False``，并把带字段名的中文原因追加进 ``error``。

    Args:
        values: 待校验的开窗数值。
        constraints: 对应的设备约束集合。
        error: 可选的原因输出列表；失败时追加一条形如
            ``开窗宽度：<原因>`` 的中文说明。

    Returns:
        四项全部合法返回 ``True``，否则 ``False``。
    """
    if constraints.float_roi:
        _push(error, "该相机以浮点特征暴露 ROI，当前仅支持整数像素，暂不能在此设置")
        return False
    fields: tuple[tuple[str, int, RoiFeatureConstraint], ...] = (
        ("开窗宽度", values.width, constraints.width),
        ("开窗高度", values.height, constraints.height),
        ("偏移 X", values.offset_x, constraints.offset_x),
        ("偏移 Y", values.offset_y, constraints.offset_y),
    )
    for name, value, constraint in fields:
        reason: list[str] = []
        if valid_feature(value, constraint, reason):
            continue
        _push(error, f"{name}：{reason[0]}")
        return False
    return True


def describe(constraint: RoiFeatureConstraint) -> str:
    """生成中文约束摘要（对应 roiconstraints.cpp:78-81）。

    Args:
        constraint: 待描述的特征约束。

    Returns:
        已读取约束时为 ``范围 [min, max] / 步进 inc``；尚未读取时为
        ``未读取设备约束``。
    """
    if not constraint.valid:
        return "未读取设备约束"
    return f"范围 [{constraint.min}, {constraint.max}] / 步进 {constraint.inc}"


def _push(error: list[str] | None, message: str) -> None:
    """把原因追加进可选列表（``error`` 为 ``None`` 时忽略）。

    Args:
        error: 原因输出列表，可为 ``None``。
        message: 要追加的中文原因。
    """
    if error is not None:
        error.append(message)


__all__ = [
    "RoiConstraintSet",
    "RoiFeatureConstraint",
    "RoiValues",
    "describe",
    "valid",
    "valid_feature",
]
