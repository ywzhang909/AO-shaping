"""局部稀疏候选灰度的 Gumbel–Softmax 硬采样直通梯度与复场组合。

* 训练路径（``stochastic=True``）：Gumbel–Softmax 采样 + 硬 one-hot 直通
  （``hard - soft.detach() + soft``）。前向复场严格等于所选中物理灰度对应的
  实测 LUT 复场，反向通过 soft 概率回传到候选 logits。
* 推理路径（``stochastic=False`` / ``infer``）：对 logits 取 ``argmax``，直接
  输出确定性整数物理灰度图，无 Gumbel 噪声。
* 稀疏性：候选以 ``(support_count, candidate_count)`` 局部张量保存，只在
  支撑像素上组合复场，不构造全屏 × 全灰度张量。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ao_shaping.algorithm.signal_processing.offaxis_physics_aware.gray_lut import (
    TorchGrayLut,
)

__all__ = [
    "GrayFieldOutput",
    "LocalGrayCandidates",
    "SparseGrayField",
    "deterministic_gray_selection",
    "gumbel_softmax_hard",
]


def _validate_logits(logits: torch.Tensor) -> None:
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits 必须是 torch.Tensor")
    if not logits.is_floating_point():
        raise ValueError("logits 必须是浮点张量")
    if logits.ndim < 1:
        raise ValueError("logits 至少需要 1 维")
    if logits.shape[-1] < 1:
        raise ValueError("候选维度 K 必须 >= 1")
    if not torch.isfinite(logits).all():
        raise ValueError("logits 必须全部有限（不能含 NaN/Inf）")


def gumbel_softmax_hard(
    logits: torch.Tensor,
    tau: float = 1.0,
    *,
    generator: torch.Generator | None = None,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对最后一维做 Gumbel–Softmax 硬采样，返回直通 one-hot 与选中下标。

    Args:
        logits: 任意前导维 + 候选维 ``K`` 的 logits。
        tau: 温度，必须严格为正且有限。
        generator: 可选随机数发生器（用于可复现采样）；设备必须与 logits 一致。
        eps: Gumbel 噪声的数值边界，``0 < eps < 0.5``。

    Returns:
        ``(one_hot_st, selected_index)``：前值严格 one-hot，反向梯度等于
        softmax 概率的雅可比；``selected_index`` 形状为 ``logits.shape[:-1]``。
    """
    _validate_logits(logits)
    if not isinstance(tau, (int, float)) or isinstance(tau, bool):
        raise ValueError("tau 必须是数值")
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"tau 必须 > 0 且有限，实际 {tau!r}")
    if not isinstance(eps, (int, float)) or isinstance(eps, bool):
        raise ValueError("eps 必须是数值")
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps 必须在 (0, 0.5) 内，实际 {eps!r}")
    if generator is not None:
        if not isinstance(generator, torch.Generator):
            raise TypeError("generator 必须是 torch.Generator")
        if generator.device != logits.device:
            raise ValueError(
                f"generator 设备 {generator.device} 与 logits 设备 "
                f"{logits.device} 不一致"
            )

    eps = max(eps, torch.finfo(logits.dtype).tiny)
    u = torch.rand(
        logits.shape,
        generator=generator,
        device=logits.device,
        dtype=logits.dtype,
    ).clamp_(eps, 1.0 - eps)
    gumbel = -torch.log(-torch.log(u))
    scores = logits + gumbel
    best, selected = scores.max(dim=-1)
    y_soft = F.softmax((scores - best.unsqueeze(-1)) / float(tau), dim=-1)
    y_hard = F.one_hot(selected, logits.shape[-1]).to(dtype=y_soft.dtype)
    y_st = y_hard + (y_soft - y_soft.detach())
    return y_st, selected


def deterministic_gray_selection(
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """确定性推理选择：``argmax``（并列时取候选表中最靠前者），无噪声。"""
    _validate_logits(logits)
    selected = logits.argmax(dim=-1)
    one_hot = F.one_hot(selected, logits.shape[-1]).to(dtype=logits.dtype)
    return one_hot.detach(), selected


@dataclass(frozen=True)
class LocalGrayCandidates:
    """局部稀疏候选集：仅覆盖 ``support_flat`` 指向的像素。

    Attributes:
        image_shape: 全屏空间尺寸 ``(H, W)``。
        support_flat: 一维 int64、严格递增且唯一的展平像素下标，长度 ``N``。
        gray_codes: ``(N, K)`` 的整数物理灰度码；每行是局部像素的候选灰度，
            同一行内不允许重复。
        background_gray: 非支撑像素的整数物理灰度（默认 0，必须在 LUT 中）。
    """

    image_shape: tuple[int, int]
    support_flat: torch.Tensor
    gray_codes: torch.Tensor
    background_gray: int = 0

    def __post_init__(self) -> None:
        shape_raw = self.image_shape
        if (
            not isinstance(shape_raw, (tuple, list))
            or len(shape_raw) != 2
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, np.integer))
                or int(v) <= 0
                for v in shape_raw
            )
        ):
            raise ValueError(f"image_shape 必须是两个正整数，实际 {shape_raw!r}")
        image_shape = (int(shape_raw[0]), int(shape_raw[1]))
        numel = image_shape[0] * image_shape[1]

        raw_support = self.support_flat
        if not isinstance(raw_support, torch.Tensor):
            raw_support = torch.as_tensor(raw_support)
        if (
            raw_support.dtype == torch.bool
            or raw_support.is_floating_point()
            or raw_support.is_complex()
            or raw_support.ndim != 1
        ):
            raise ValueError("support_flat 必须是整数张量")
        support = raw_support.to(dtype=torch.long).reshape(-1)
        if support.numel() < 1:
            raise ValueError("support_flat 不能为空（局部稀疏至少 1 个支撑像素）")
        if support.numel() > numel:
            raise ValueError("support_flat 数量不能超过全图像素数")
        if int(support.min()) < 0 or int(support.max()) >= numel:
            raise ValueError(f"support_flat 下标必须落在 [0, {numel}) 内")
        if support.numel() > 1 and bool((support[1:] <= support[:-1]).any()):
            raise ValueError("support_flat 必须严格递增且不重复")

        raw_codes = self.gray_codes
        if not isinstance(raw_codes, torch.Tensor):
            raw_codes = torch.as_tensor(raw_codes)
        if (
            raw_codes.dtype == torch.bool
            or raw_codes.is_floating_point()
            or raw_codes.is_complex()
        ):
            raise ValueError("gray_codes 必须是整数张量")
        codes = raw_codes.to(dtype=torch.long)
        if codes.ndim != 2:
            raise ValueError(
                f"gray_codes 必须是 (N, K) 二维张量，实际 ndim={codes.ndim}"
            )
        if codes.shape[0] != support.numel():
            raise ValueError(
                f"gray_codes 第一维 {codes.shape[0]} 与支撑像素数 "
                f"{support.numel()} 不一致"
            )
        if codes.shape[1] < 1:
            raise ValueError("每个支撑像素至少需要 1 个候选灰度")
        if int(codes.min()) < 0:
            raise ValueError("gray_codes 不能包含负值")
        if codes.shape[1] > 1:
            sorted_codes = torch.sort(codes, dim=-1).values
            if bool((sorted_codes[:, 1:] == sorted_codes[:, :-1]).any()):
                raise ValueError("同一支撑像素的候选灰度不能重复")

        bg = self.background_gray
        if isinstance(bg, bool) or not isinstance(bg, (int, np.integer)):
            raise ValueError("background_gray 必须是整数")
        if int(bg) < 0:
            raise ValueError("background_gray 不能为负")

        object.__setattr__(self, "image_shape", image_shape)
        object.__setattr__(self, "support_flat", support.contiguous())
        object.__setattr__(self, "gray_codes", codes.contiguous())
        object.__setattr__(self, "background_gray", int(bg))

    @property
    def num_support(self) -> int:
        return int(self.support_flat.numel())

    @property
    def num_candidates(self) -> int:
        return int(self.gray_codes.shape[1])

    @classmethod
    def from_support_mask(
        cls,
        support_mask: torch.Tensor | np.ndarray,
        gray_codes: torch.Tensor | np.ndarray | Sequence[int],
        *,
        background_gray: int = 0,
    ) -> LocalGrayCandidates:
        """由布尔 / 0-1 支撑掩膜构建；一维候选灰度会广播到所有支撑像素。"""
        mask = torch.as_tensor(support_mask)
        if mask.ndim != 2 or mask.is_complex() or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("support_mask 必须是二维布尔或0/1掩膜")
        return cls.from_support_indices(
            tuple(mask.shape),
            mask.flatten().nonzero().flatten(),
            gray_codes,
            background_gray=background_gray,
        )

    @classmethod
    def from_support_indices(
        cls,
        image_shape: tuple[int, int],
        support_flat: torch.Tensor | np.ndarray | Sequence[int],
        gray_codes: torch.Tensor | np.ndarray | Sequence[int],
        *,
        background_gray: int = 0,
    ) -> LocalGrayCandidates:
        """由显式展平支撑下标构建；一维候选灰度会广播到所有支撑像素。"""
        support = torch.as_tensor(support_flat)
        codes = torch.as_tensor(gray_codes)
        if codes.ndim == 1:
            codes = codes.reshape(1, -1).expand(support.numel(), -1).clone()
        return cls(
            image_shape=image_shape,
            support_flat=support,
            gray_codes=codes,
            background_gray=background_gray,
        )

    def resolve_positions(self, lut: TorchGrayLut) -> tuple[torch.Tensor, torch.Tensor]:
        """把物理灰度候选与背景灰度映射为 LUT 下标（校验精确存在）。"""
        positions = lut.positions_of(self.gray_codes)
        background_pos = lut.positions_of(np.asarray(self.background_gray)).reshape(())
        return positions.to(dtype=torch.long), background_pos.to(dtype=torch.long)


@dataclass(frozen=True)
class GrayFieldOutput:
    """离散灰度组合输出的一个前向结果。"""

    complex_field: torch.Tensor
    gray_image: torch.Tensor
    one_hot: torch.Tensor
    selected_candidate_index: torch.Tensor


class SparseGrayField(nn.Module):
    """局部稀疏候选灰度上的可微离散复场层。

    ``logits`` 形状 ``(N, K)``（N 为支撑像素数），前向通过 Gumbel–Softmax
    硬采样直通或确定性 argmax 输出全屏复场与整数物理灰度图。支持随模块
    ``.to(device)`` 迁移缓冲；LUT 常量保存在 buffer 中不参与优化。
    """

    def __init__(
        self,
        lut: TorchGrayLut,
        candidates: LocalGrayCandidates,
        *,
        init_logits: torch.Tensor | None = None,
    ) -> None:
        if not isinstance(lut, TorchGrayLut):
            raise TypeError("lut 必须是 TorchGrayLut")
        if not isinstance(candidates, LocalGrayCandidates):
            raise TypeError("candidates 必须是 LocalGrayCandidates")
        super().__init__()
        self.lut = lut
        self.candidates = candidates
        self.image_shape = candidates.image_shape
        self.num_support = candidates.num_support
        self.num_candidates = candidates.num_candidates

        positions, background_pos = candidates.resolve_positions(lut)
        device = lut.device
        self.register_buffer("_candidate_positions", positions.to(device=device))
        self.register_buffer(
            "_support_flat",
            candidates.support_flat.to(device=device, dtype=torch.long),
        )
        self.register_buffer("_background_pos", background_pos.to(device=device))
        self.register_buffer(
            "_gray_codes",
            candidates.gray_codes.to(device=device, dtype=torch.long),
        )
        self.register_buffer("_lut_real", lut.real.detach().clone())
        self.register_buffer("_lut_imag", lut.imag.detach().clone())

        shape = (self.num_support, self.num_candidates)
        if init_logits is None:
            logits = torch.zeros(shape, dtype=lut.dtype, device=device)
        else:
            if not isinstance(init_logits, torch.Tensor):
                raise TypeError("init_logits 必须是 torch.Tensor")
            if tuple(init_logits.shape) != shape:
                raise ValueError(
                    f"init_logits 形状必须为 {shape}，实际 {tuple(init_logits.shape)}"
                )
            if not torch.isfinite(init_logits).all():
                raise ValueError("init_logits 必须全部有限")
            logits = init_logits.detach().to(device=device, dtype=lut.dtype).clone()
        self.logits = nn.Parameter(logits)

    def forward(
        self,
        *,
        tau: float = 1.0,
        generator: torch.Generator | None = None,
        stochastic: bool | None = None,
    ) -> GrayFieldOutput:
        """输出复场与整数灰度；``stochastic=False`` 时确定性 argmax 推理。"""
        if stochastic is None:
            stochastic = self.training
        if not isinstance(stochastic, bool):
            raise ValueError("stochastic 必须是 bool")
        if stochastic:
            one_hot, selected = gumbel_softmax_hard(
                self.logits, tau=tau, generator=generator
            )
        else:
            one_hot, selected = deterministic_gray_selection(self.logits)
        responses = torch.complex(self._lut_real, self._lut_imag)
        selected_field = (one_hot * responses[self._candidate_positions]).sum(dim=-1)

        numel = self.image_shape[0] * self.image_shape[1]
        device = self._support_flat.device
        background_field = responses[self._background_pos]
        base_field = background_field.expand(numel)
        dense_field = base_field.index_put(
            (self._support_flat,), selected_field
        ).reshape(self.image_shape)

        arange = torch.arange(self.num_support, device=device)
        selected_codes = self._gray_codes[arange, selected].detach()
        gray_base = torch.full(
            (numel,),
            int(self.candidates.background_gray),
            dtype=torch.long,
            device=device,
        )
        gray_image = gray_base.index_put_(
            (self._support_flat,), selected_codes
        ).reshape(self.image_shape)

        return GrayFieldOutput(
            complex_field=dense_field,
            gray_image=gray_image,
            one_hot=one_hot,
            selected_candidate_index=selected,
        )

    @torch.no_grad()
    def infer(self) -> GrayFieldOutput:
        """确定性推理：无 Gumbel 噪声，输出整数物理灰度图。"""
        return self.forward(stochastic=False)
