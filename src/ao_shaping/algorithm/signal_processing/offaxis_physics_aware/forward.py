"""光瞳与远场强度损失（离线可微前向 / 反传）。

远场传播与离轴物理前向保持同一约定：``fft2(..., norm="ortho")`` 后取强度；
默认不平移频谱（与 ``offaxis_physical_shaper.forward_roi_128`` 的索引约定一致），
需要居中观察时可显式传 ``shift=True``。光瞳掩膜 / 目标强度不做任何隐式假设，
形状不一致直接报错。
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "far_field_intensity",
    "far_field_intensity_loss",
    "field_intensity",
    "offaxis_physics_loss",
    "pupil_intensity",
    "pupil_intensity_loss",
]

_REDUCTIONS = ("mean", "sum", "none")


def _validate_complex_field(field: torch.Tensor) -> None:
    if not isinstance(field, torch.Tensor):
        raise TypeError("field 必须是 torch.Tensor")
    if not field.is_complex():
        raise ValueError("field 必须是复数张量（complex64/complex128）")
    if field.ndim < 2:
        raise ValueError(f"field 至少需要 2 维空间，实际 ndim={field.ndim}")


def _as_mask(mask: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor | None:
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor):
        mask = torch.as_tensor(mask)
    if tuple(mask.shape) != tuple(like.shape):
        raise ValueError(
            f"掩膜形状 {tuple(mask.shape)} 与场 / 强度形状 {tuple(like.shape)} 不一致"
        )
    if mask.is_complex():
        raise ValueError("掩膜必须为实数")
    mask_t = mask.to(device=like.device, dtype=like.dtype)
    if not torch.isfinite(mask_t).all():
        raise ValueError("掩膜必须全部有限")
    if bool((mask_t < 0).any()):
        raise ValueError("掩膜权重不能为负")
    return mask_t


def _prepare_target(target: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if not isinstance(target, torch.Tensor):
        target = torch.as_tensor(target)
    if tuple(target.shape) != tuple(like.shape):
        raise ValueError(
            f"目标强度形状 {tuple(target.shape)} 与预测强度形状 "
            f"{tuple(like.shape)} 不一致"
        )
    if target.is_complex():
        raise ValueError("目标强度必须为实数")
    target_t = target.to(device=like.device, dtype=like.dtype)
    if not torch.isfinite(target_t).all():
        raise ValueError("目标强度必须全部有限")
    if bool((target_t < 0).any()):
        raise ValueError("目标强度不能为负")
    return target_t


def _validate_reduction(reduction: str) -> None:
    if reduction not in _REDUCTIONS:
        raise ValueError(f"reduction 必须是 {_REDUCTIONS} 之一，实际 {reduction!r}")


def _reduce_squared_error(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    reduction: str,
) -> torch.Tensor:
    _validate_reduction(reduction)
    target_t = _prepare_target(target, prediction)
    diff2 = (prediction - target_t).square()
    mask_t = _as_mask(mask, prediction)
    if mask_t is not None:
        weighted = diff2 * mask_t
        if reduction == "none":
            return weighted
        if reduction == "sum":
            return weighted.sum()
        denom = mask_t.sum().clamp_min(1e-12)
        return weighted.sum() / denom
    if reduction == "none":
        return diff2
    if reduction == "sum":
        return diff2.sum()
    return diff2.mean()


def field_intensity(field: torch.Tensor) -> torch.Tensor:
    """复场强度 ``|field|^2``，保持对复场实部 / 虚部的可微性。"""
    _validate_complex_field(field)
    return field.real.square() + field.imag.square()


def pupil_intensity(
    field: torch.Tensor, pupil_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """光瞳面强度；可选乘光瞳权重 / 二值门控掩膜。"""
    intensity = field_intensity(field)
    mask_t = _as_mask(pupil_mask, intensity)
    if mask_t is not None:
        intensity = intensity * mask_t
    return intensity


def pupil_intensity_loss(
    field: torch.Tensor,
    target_intensity: torch.Tensor,
    *,
    pupil_mask: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """光瞳强度平方误差；支持 ``mean`` / ``sum`` / ``none`` 归约。"""
    predicted = field_intensity(field)
    return _reduce_squared_error(predicted, target_intensity, pupil_mask, reduction)


def far_field_intensity(
    pupil_field: torch.Tensor, *, shift: bool = False
) -> torch.Tensor:
    """光瞳复场 -> 远场强度；``norm="ortho"`` 保持能量守恒。"""
    _validate_complex_field(pupil_field)
    if not isinstance(shift, bool):
        raise ValueError("shift 必须是 bool")
    spectrum = torch.fft.fft2(pupil_field, norm="ortho")
    if shift:
        spectrum = torch.fft.fftshift(spectrum, dim=(-2, -1))
    return field_intensity(spectrum)


def far_field_intensity_loss(
    pupil_field: torch.Tensor,
    target_intensity: torch.Tensor,
    *,
    shift: bool = False,
    far_field_mask: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """远场强度平方误差，可直接对生成 ``pupil_field`` 的 logits 反传。"""
    predicted = far_field_intensity(pupil_field, shift=shift)
    return _reduce_squared_error(predicted, target_intensity, far_field_mask, reduction)


def offaxis_physics_loss(
    field: torch.Tensor,
    *,
    pupil_target: torch.Tensor | None = None,
    far_field_target: torch.Tensor | None = None,
    pupil_mask: torch.Tensor | None = None,
    far_field_mask: torch.Tensor | None = None,
    pupil_weight: float = 1.0,
    far_field_weight: float = 1.0,
    far_shift: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    """光瞳 + 远场联合强度损失；至少提供一个目标强度。"""
    if pupil_target is None and far_field_target is None:
        raise ValueError("pupil_target 与 far_field_target 至少提供一个")
    for name, weight in (
        ("pupil_weight", pupil_weight),
        ("far_field_weight", far_field_weight),
    ):
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError(f"{name} 必须是非负有限数值，实际 {weight!r}")
    total: torch.Tensor | None = None
    if pupil_target is not None:
        loss_p = pupil_intensity_loss(
            field,
            pupil_target,
            pupil_mask=pupil_mask,
            reduction=reduction,
        )
        total = float(pupil_weight) * loss_p
    if far_field_target is not None:
        loss_f = far_field_intensity_loss(
            field,
            far_field_target,
            shift=far_shift,
            far_field_mask=far_field_mask,
            reduction=reduction,
        )
        term = float(far_field_weight) * loss_f
        total = term if total is None else total + term
    assert total is not None
    return total
