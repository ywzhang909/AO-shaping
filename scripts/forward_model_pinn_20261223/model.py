"""训练均值图背景 + 小权重相位敏感传播 + 共享低幅残差相位的正向预测模型。

纯 torch 实现，不含设备驱动；传播沿用冻结几何，仅修正批次维移位，
使单图与批量预测逐值一致。残差相位由物理约束正则约束在 [-0.5, 0.5] rad。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ml.sim2f.pinn import ResidualPhase, zernike_band_basis

from scripts.forward_model_20261222.models import (
    APERTURE_RADIUS,
    CROP_SIZE,
    FFT_SIZE,
    FROZEN_PSF_SIGMA,
    FROZEN_SCALE,
    PUPIL_SIZE,
    _blur,
    _grid,
)

BACKGROUND_FRACTION = 0.98
RESIDUAL_AMPLITUDE = 0.5
PHASE_GAIN = 1.0
WEIGHTS = {"data": 1.0, "support": 0.01, "band": 0.01, "exposure": 0.0, "smooth": 0.001}
STEPS = 1200
BATCH_SIZE = 32
LEARNING_RATE = 0.002
SEED = 20261223


def pupil_mask_and_amplitude(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the frozen pupil disc mask and Gaussian entrance amplitude."""
    yy, xx = _grid(PUPIL_SIZE, device, torch.float64)
    rad = torch.sqrt(yy**2 + xx**2)
    mask = (rad < APERTURE_RADIUS).to(torch.float32)
    amp = torch.exp(-((rad / (0.72 * APERTURE_RADIUS)) ** 2)) * (rad < APERTURE_RADIUS)
    return mask, amp.to(torch.float32)


def residual_basis(device: torch.device, n_modes: int = 20) -> torch.Tensor:
    """Return the Noll 4..n_modes band basis on the frozen pupil grid."""
    mask, _ = pupil_mask_and_amplitude(torch.device("cpu"))
    flat, _, _ = zernike_band_basis(mask.cpu().numpy(), n_modes)
    return torch.as_tensor(flat.reshape(-1, PUPIL_SIZE, PUPIL_SIZE), dtype=torch.float64, device=device)


class PinnResidualModel(nn.Module):
    """冻结均值背景 + 相位敏感小扰动传播 + 共享受限残差相位。"""

    def __init__(
        self,
        mean_image: torch.Tensor,
        *,
        device: torch.device,
        use_residual: bool = True,
        background_fraction: float = BACKGROUND_FRACTION,
    ) -> None:
        super().__init__()
        if mean_image.ndim != 2 or mean_image.shape != (CROP_SIZE, CROP_SIZE):
            raise ValueError(f"mean_image must be ({CROP_SIZE}, {CROP_SIZE}), got {tuple(mean_image.shape)}")
        self.register_buffer("mean_image", mean_image.detach().to(device=device, dtype=torch.float32))
        self.use_residual = bool(use_residual)
        self.background_fraction = float(background_fraction)
        mask, amp = pupil_mask_and_amplitude(device)
        self.register_buffer("pupil", mask, persistent=False)
        self.register_buffer("amplitude", amp, persistent=False)
        fy, fx = _grid(CROP_SIZE, device, torch.float32)
        self.register_buffer("sample_y", fy, persistent=False)
        self.register_buffer("sample_x", fx, persistent=False)
        self.head = ResidualPhase(residual_basis(device)).to(device) if self.use_residual else None

    def residual(self, batch: int) -> torch.Tensor:
        """Shared bounded residual phase in radians, expanded to the batch."""
        if self.head is None:
            return torch.zeros(batch, PUPIL_SIZE, PUPIL_SIZE, device=self.mean_image.device, dtype=self.mean_image.dtype)
        return RESIDUAL_AMPLITUDE * torch.tanh(self.head(batch).to(dtype=self.mean_image.dtype))

    def sampled(self, phase: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Differentiable Fourier propagation with frozen geometry."""
        b = phase.shape[0]
        field = torch.exp(1j * (PHASE_GAIN * (phase + delta))) * self.amplitude.to(phase.dtype)
        pad = (FFT_SIZE - PUPIL_SIZE) // 2
        padded = F.pad(field, (pad, pad, pad, pad))
        # Only spatial dims are shifted; shifting the batch dim corrupts batch order.
        spectrum = torch.fft.fftshift(
            torch.fft.fft2(torch.fft.ifftshift(padded, dim=(-2, -1)), dim=(-2, -1)), dim=(-2, -1)
        )
        intensity = spectrum.real**2 + spectrum.imag**2
        conv = 2.0 / FFT_SIZE
        gy = (self.sample_y.to(phase.dtype) * FROZEN_SCALE * conv)[None, :, :]
        gx = (self.sample_x.to(phase.dtype) * FROZEN_SCALE * conv)[None, :, :]
        grid = torch.stack((gx, gy), dim=-1).expand(b, -1, -1, -1)
        sampled = F.grid_sample(intensity[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        sampled = sampled / (sampled.sum(dim=(-2, -1), keepdim=True) + 1e-12)
        sigma = torch.exp(torch.tensor(math.log(FROZEN_PSF_SIGMA), dtype=sampled.dtype, device=sampled.device))
        sampled = _blur(sampled, sigma)
        return (sampled / (sampled.sum(dim=(-2, -1), keepdim=True) + 1e-12))[:, 0]

    def forward(self, phase: torch.Tensor, exposure_ms: torch.Tensor) -> torch.Tensor:
        b = phase.shape[0]
        delta = self.residual(b)
        sampled = self.sampled(phase, delta)
        bg = self.mean_image.to(dtype=sampled.dtype)[None].expand(b, -1, -1)
        return self.background_fraction * bg + (1.0 - self.background_fraction) * sampled


class MeanImageModel(nn.Module):
    """训练均值图常数预测器，用于分离背景与相位贡献。"""

    def __init__(self, mean_image: torch.Tensor, *, device: torch.device) -> None:
        super().__init__()
        self.register_buffer("mean_image", mean_image.detach().to(device=device, dtype=torch.float32))

    def forward(self, phase: torch.Tensor, exposure_ms: torch.Tensor) -> torch.Tensor:
        return self.mean_image[None].expand(phase.shape[0], -1, -1)
