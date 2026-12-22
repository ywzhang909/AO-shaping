"""四类候选正向传播模型（P 纯物理 / D 纯深度学习 / H 物理+NN残差 / L 可学习物理+残差）。

全部在纯 torch 中实现，不含设备驱动，前向对输入相位与物理参数可微。
几何量来自冻结预注册与既有平场实测标定，不读取留出集。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FFT_SIZE = 512
PUPIL_SIZE = 128
CROP_SIZE = 128
APERTURE_RADIUS = 45.3  # 128 采样光瞳网格上的半宽（184 SLM px × 128/520）
REFERENCE_EXPOSURE_MS = 0.02
FROZEN_SCALE = 4.8  # 每 FFT 频域采样对应的 CCD 像素数（平场 FWHM 14.5 px / 3 频域采样）
FROZEN_PSF_SIGMA = 1.0
FROZEN_DIFFUSE_SIGMA = 10.0


def _grid(size: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    coord = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    return torch.meshgrid(coord, coord, indexing="ij")


def _gaussian_kernel(sigma: torch.Tensor, size: int = 11) -> torch.Tensor:
    """Differentiable 1D Gaussian kernel normalized to unit sum."""
    coord = torch.arange(size, device=sigma.device, dtype=sigma.dtype) - (size - 1) / 2.0
    safe_sigma = sigma.clamp(min=0.2)
    kernel = torch.exp(-0.5 * (coord / safe_sigma) ** 2)
    return kernel / kernel.sum()


def _blur(image: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Separable, reflect-padded Gaussian blur with autograd through sigma."""
    kernel = _gaussian_kernel(sigma)
    pad = kernel.numel() // 2
    x = F.pad(image, (pad, pad, pad, pad), mode="reflect")
    x = F.conv2d(x, kernel[None, None, :, None], groups=1)
    x = F.conv2d(x, kernel[None, None, None, :], groups=1)
    return x


class PhysicsForward(nn.Module):
    """标量衍射傅里叶传播 + 冻结光瞳/像差/PSF + 漫射本底。

    ``learnable=False`` 时只有 ``alpha_raw`` 可为参数（P 的全局标量漂移）；
    ``learnable=True`` 时物理参数（相位增益、离焦、尺度、平移、PSF、曝光依赖本底）
    全部端到端可微。
    """

    def __init__(self, *, learnable: bool = False, fit_alpha: bool = False, scale: float = FROZEN_SCALE, alpha_init: float = -4.0) -> None:
        super().__init__()
        self.learnable = bool(learnable)
        yy, xx = _grid(PUPIL_SIZE, torch.device("cpu"), torch.float64)
        rad = torch.sqrt(yy**2 + xx**2)
        amp = torch.exp(-((rad / (0.72 * APERTURE_RADIUS)) ** 2)) * (rad < APERTURE_RADIUS)
        self.register_buffer("amplitude", amp.to(torch.float32), persistent=False)
        self.register_buffer("defocus_basis", ((rad / APERTURE_RADIUS) ** 2).to(torch.float32), persistent=False)

        fy, fx = _grid(CROP_SIZE, torch.device("cpu"), torch.float32)
        diffuse = torch.exp(-0.5 * ((fx**2 + fy**2) / FROZEN_DIFFUSE_SIGMA**2))
        diffuse = diffuse / diffuse.sum()
        self.register_buffer("diffuse", diffuse[None, None], persistent=False)

        yy_f, xx_f = _grid(CROP_SIZE, torch.device("cpu"), torch.float32)
        self.register_buffer("sample_y", yy_f, persistent=False)
        self.register_buffer("sample_x", xx_f, persistent=False)

        def par(value: float) -> nn.Parameter:
            return nn.Parameter(torch.tensor(float(value), dtype=torch.float32), requires_grad=True)

        self.phase_gain = par(0.0 if not self.learnable else 1.0)
        self.defocus = par(0.0)
        self.scale = par(scale)
        self.shift_x = par(0.0)
        self.shift_y = par(0.0)
        self.psf_log_sigma = par(math.log(FROZEN_PSF_SIGMA))
        self.alpha_raw = par(alpha_init)
        self.alpha_exp = par(0.0)

        if not self.learnable:
            for name, p in self.named_parameters():
                p.requires_grad = bool(fit_alpha and name == "alpha_raw")
        # Pure-physics fixed parameters are plain buffers, not optimizable tensors.
        if not self.learnable:
            for name in ("phase_gain", "defocus", "scale", "shift_x", "shift_y", "psf_log_sigma", "alpha_exp"):
                val = getattr(self, name).detach().clone()
                delattr(self, name)
                self.register_buffer(name, val, persistent=False)

    def physics_parameters(self) -> dict[str, float]:
        """Snapshot of physical parameters for audit and gradient checks."""
        return {
            name: float(getattr(self, name).detach().cpu())
            for name in ("defocus", "scale", "shift_x", "shift_y", "psf_log_sigma", "alpha_raw", "alpha_exp")
        }

    def alpha(self, exposure_ms: torch.Tensor) -> torch.Tensor:
        """Diffuse-background fraction with explicit exposure conditioning."""
        logit = self.alpha_raw + self.alpha_exp * torch.log(exposure_ms / REFERENCE_EXPOSURE_MS)
        return torch.sigmoid(logit)

    def forward(self, phase: torch.Tensor, exposure_ms: torch.Tensor) -> torch.Tensor:
        """Map pupil phase (B,128,128) to normalized CCD intensity (B,128,128)."""
        b = phase.shape[0]
        field = torch.exp(1j * (self.phase_gain * phase + self.defocus * self.defocus_basis))
        field = field * self.amplitude
        pad = (FFT_SIZE - PUPIL_SIZE) // 2
        padded = F.pad(field, (pad, pad, pad, pad))
        spectrum = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(padded), dim=(-2, -1)), dim=(-2, -1))
        intensity = spectrum.real**2 + spectrum.imag**2

        conv = 2.0 / FFT_SIZE
        gy = (self.sample_y * self.scale * conv)[None, :, :] + 2.0 * self.shift_y / CROP_SIZE
        gx = (self.sample_x * self.scale * conv)[None, :, :] + 2.0 * self.shift_x / CROP_SIZE
        grid = torch.stack((gx, gy), dim=-1).expand(b, -1, -1, -1)
        sampled = F.grid_sample(intensity[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        sampled = sampled / (sampled.sum(dim=(-2, -1), keepdim=True) + 1e-12)
        sampled = _blur(sampled, torch.exp(self.psf_log_sigma))
        sampled = sampled / (sampled.sum(dim=(-2, -1), keepdim=True) + 1e-12)
        alpha = self.alpha(exposure_ms).view(b, 1, 1, 1)
        return ((1.0 - alpha) * sampled + alpha * self.diffuse)[:, 0]


class _ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualNet(nn.Module):
    """Compact U-Net returning a bounded residual correction."""

    def __init__(self, in_channels: int = 2, out_scale: float = 0.15) -> None:
        super().__init__()
        self.out_scale = out_scale
        self.enc1 = _ConvBlock(in_channels, 16)
        self.enc2 = _ConvBlock(16, 32)
        self.enc3 = _ConvBlock(32, 48)
        self.pool = nn.AvgPool2d(2)
        self.up2 = nn.ConvTranspose2d(48, 32, 2, stride=2)
        self.dec2 = _ConvBlock(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = _ConvBlock(32, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, phase: torch.Tensor, exposure_ms: torch.Tensor) -> torch.Tensor:
        if phase.ndim == 3:
            phase = phase[:, None]
        exp = torch.log(exposure_ms / REFERENCE_EXPOSURE_MS).clamp(-4.0, 4.0)
        exp_map = exp.view(-1, 1, 1, 1).expand(-1, 1, phase.shape[-2], phase.shape[-1])
        x = torch.cat((phase, exp_map), dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat((self.up2(e3), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        return self.out_scale * torch.tanh(self.head(d1))


class DirectCNN(nn.Module):
    """Pure deep-learning candidate: full-panel phase downsample -> normalized intensity."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = _ConvBlock(2, 16)
        self.enc2 = _ConvBlock(16, 32)
        self.enc3 = _ConvBlock(32, 48)
        self.pool = nn.AvgPool2d(2)
        self.up2 = nn.ConvTranspose2d(48, 32, 2, stride=2)
        self.dec2 = _ConvBlock(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = _ConvBlock(32, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, phase_full: torch.Tensor, exposure_ms: torch.Tensor) -> torch.Tensor:
        if phase_full.ndim == 3:
            phase_full = phase_full[:, None]
        phase = F.interpolate(phase_full, size=(CROP_SIZE, CROP_SIZE), mode="bilinear", align_corners=False)
        exp = torch.log(exposure_ms / REFERENCE_EXPOSURE_MS).clamp(-4.0, 4.0)
        exp_map = exp.view(-1, 1, 1, 1).expand(-1, 1, CROP_SIZE, CROP_SIZE)
        x = torch.cat((phase, exp_map), dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat((self.up2(e3), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        raw = torch.exp(torch.clamp(self.head(d1), max=5.0))
        return (raw / (raw.sum(dim=(-2, -1), keepdim=True) + 1e-12))[:, 0]


class HybridModel(nn.Module):
    """Fixed physics plus neural residual (H)."""

    def __init__(self, physics: PhysicsForward, *, out_scale: float = 0.5) -> None:
        super().__init__()
        self.physics = physics
        for p in self.physics.parameters():
            p.requires_grad = False
        self.residual = ResidualNet(out_scale=out_scale)

    def forward(self, phase: torch.Tensor, exposure_ms: torch.Tensor) -> torch.Tensor:
        base = self.physics(phase, exposure_ms)
        out = base[:, None] * torch.exp(self.residual(phase, exposure_ms))
        return (out / (out.sum(dim=(-2, -1), keepdim=True) + 1e-12))[:, 0]


class LearnedPhysicsModel(nn.Module):
    """End-to-end learnable physics plus neural residual (L)."""

    def __init__(self, *, alpha_init: float = -4.0) -> None:
        super().__init__()
        self.physics = PhysicsForward(learnable=True, alpha_init=alpha_init)
        self.residual = ResidualNet(out_scale=0.3)

    def forward(self, phase: torch.Tensor, exposure_ms: torch.Tensor) -> torch.Tensor:
        base = self.physics(phase, exposure_ms)
        out = base[:, None] * torch.exp(self.residual(phase, exposure_ms))
        return (out / (out.sum(dim=(-2, -1), keepdim=True) + 1e-12))[:, 0]


def normalized_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error on sum-normalized images."""
    return F.mse_loss(pred, target)


def predict_numpy(model: nn.Module, phase: np.ndarray, exposure: np.ndarray, *, phase_full: np.ndarray | None = None, batch_size: int = 32) -> np.ndarray:
    """Batched inference returning float32 normalized images."""
    model.eval()
    device = next(model.parameters()).device
    out: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(phase), batch_size):
            ph = torch.as_tensor(phase[start : start + batch_size], dtype=torch.float32, device=device)
            ex = torch.as_tensor(exposure[start : start + batch_size], dtype=torch.float32, device=device)
            if isinstance(model, DirectCNN):
                assert phase_full is not None
                pf = torch.as_tensor(phase_full[start : start + batch_size], dtype=torch.float32, device=device)
                pred = model(pf, ex)
            else:
                pred = model(ph, ex)
            out.append(pred.cpu().numpy())
    return np.concatenate(out, axis=0)


def save_checkpoint(model: nn.Module, path: Any, meta: dict[str, Any] | None = None) -> None:
    """Persist model weights and audit metadata."""
    import json
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)
    (path.with_suffix(".json")).write_text(json.dumps(meta or {}, ensure_ascii=False, indent=2), encoding="utf-8")
