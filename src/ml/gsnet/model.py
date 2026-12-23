"""FourierGSNet: deep-unrolled Gerchberg-Saxton network for beam shaping phase retrieval.

Implementation of the algorithm from:

    S. Yan, M. J. Holenderski, N. Meratnia,
    "Efficient Gerchberg–Saxton algorithm deep unrolling for phase retrieval
    with a complex forward path",
    Advanced Photonics Nexus 5(2):026005 (2026). DOI 10.1117/1.APN.5.2.026005

Core idea: the classical Gerchberg–Saxton (GS) iteration is *unrolled* into a
fixed-depth neural network. Each layer performs the physical amplitude-constraint
exchange (source plane → FFT → far plane → replace amplitude with ``sqrt(target)``
→ IFFT → source plane → replace amplitude with ``sqrt(source)``) and then a
learned CNN (`ConditionUNet`) refines the phase, conditioned on the complex
far-field produced by the physics step.

Once trained, the network predicts an SLM phase mask from
``(source_intensity, target_intensity)`` in a *single forward pass* — no
iterative optimisation at inference time.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ConditionUNet(nn.Module):
    """Compact U-Net with FiLM-style conditioning for GS-phase refinement.

    The network learns a *residual phase update* given the current source-plane
    phase and the requested far-field (target) intensity. The physics state
    (back-propagated constraint phase and the complex far-field real/imag parts)
    is injected as a conditioning signal via feature-wise linear modulation
    (FiLM) at each decoder stage.

    Args:
        base_channels: Channel width of the first encoder stage. The encoder
            grows ``base → 2*base → 4*base``, the bottleneck is ``4*base``.
    """

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        if base_channels < 4:
            raise ValueError(f"base_channels must be >= 4, got {base_channels}")

        c1, c2, c3 = base_channels, 2 * base_channels, 4 * base_channels

        # --- Encoder (2 input channels: source phase + target intensity) ---
        self.down1 = self._conv_block(2, c1)
        self.down2 = self._conv_block(c1, c2, stride=2)
        self.down3 = self._conv_block(c2, c3, stride=2)
        self.bottleneck = self._conv_block(c3, c3)

        # --- Decoder (skip connections + FiLM conditioning) ---
        self.up2 = self._up_block(c3, c2)          # 2x upsample + merge w/ down2
        self.cond2 = FiLMLayer(3, c2)              # condition at scale 2
        self.up1 = self._up_block(c2, c1)          # 2x upsample + merge w/ down1
        self.cond1 = FiLMLayer(3, c1)              # condition at scale 1
        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

    @staticmethod
    def _conv_block(
        in_ch: int, out_ch: int, stride: int = 1,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _up_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Refine the phase map.

        Args:
            x: Input tensor ``(B, 2, H, W)`` — concat(source_phase, target_intensity).
            condition: Conditioning tensor ``(B, 3, H, W)`` —
                concat(pupil_phase, far_real, far_imag) from the physics step.

        Returns:
            Phase update ``(B, 1, H, W)`` (residual to add to the GS phase).
        """
        x1 = self.down1(x)                                  # (B, c1, H, W)
        x2 = self.down2(x1)                                 # (B, c2, H/2, W/2)
        x3 = self.down3(x2)                                 # (B, c3, H/4, W/4)
        xb = self.bottleneck(x3)                            # (B, c3, H/4, W/4)

        d2 = self.up2(xb)                                   # (B, c2, H/2, W/2)
        d2 = d2 + x2[:, : d2.shape[1]]                       # skip-connect (crop)
        d2 = self.cond2(d2, condition)                      # FiLM condition

        d1 = self.up1(d2)                                   # (B, c1, H, W)
        d1 = d1 + x1[:, : d1.shape[1]]                       # skip-connect
        d1 = self.cond1(d1, condition)                      # FiLM condition

        return self.out_conv(d1)                            # (B, 1, H, W)


class FiLMLayer(nn.Module):
    """Feature-wise linear modulation from a (smaller) conditioning tensor.

    The condition is encoded to a per-channel scale/shift pair and applied as
    ``out = gamma * feat + beta``. The condition is spatially *global* (pooled),
    which keeps the injection cost flat and is well suited to conditioning on a
    physics-state tensor.
    """

    def __init__(self, cond_channels: int, feat_channels: int) -> None:
        super().__init__()
        self.cond_net = nn.Sequential(
            nn.Conv2d(cond_channels, feat_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.gamma_beta = nn.Linear(feat_channels, 2 * feat_channels)

    def forward(self, feat: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        cond_code = self.cond_net(condition).flatten(1)          # (B, feat)
        gamma, beta = self.gamma_beta(cond_code).chunk(2, dim=1)  # (B, feat) each
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma * feat + beta


class FFTLayer(nn.Module):
    """One unrolled Gerchberg–Saxton iteration with a learned phase update.

    ⚠️ **The forward/backward pair here is deliberately FFT, not angular-spectrum
    propagation.** The canonical ASM lives in
    ``ao_shaping/algorithm/signal_processing/angular_spectrum.py`` and is a valid
    propagator — but it is *not* a drop-in for the Fourier-plane FFT on a 2f
    bench. Measured on the bench geometry (12 mm aperture, ``f = 0.125 m``,
    ``lambda = 532 nm``): the FFT peaks at the array centre with
    ``max|F| = 4057``, whereas ASM at ``z = f`` gives ``max|out| = 1.0066`` — the
    *input* modulus — and peaks at the **pupil** position. ASM returns the
    propagated beam; a 2f bench's Fourier plane is the **lens's** transform. A
    genuine Fraunhofer pattern via ASM needs ``z >> a**2/lambda = 271 m``.
    Boundary locked by
    ``tests/ao_shaping/algorithm/test_angular_spectrum.py::TestNotAFraunhoferSubstitute``.
    Note also that the forward and backward half-array shifts of an ASM
    propagator would have to cancel exactly for GS to stay self-consistent,
    which is why the shift convention is pinned rather than incidental.

    Each layer performs:

    1. **Forward physics**: build the source-plane field ``source_amp * e^{jφ}``
       and FFT to the far (Fourier) plane.
    2. **Far-plane amplitude constraint**: replace the Fourier magnitude with
       ``sqrt(target_intensity)``.
    3. **Backward physics**: IFFT back to the source plane.
    4. **Near-plane amplitude constraint**: replace the source magnitude with
       ``sqrt(source_intensity)`` (implicit in the next layer's field build).
    5. **Learned refinement**: a `ConditionUNet` maps
       ``(current phase, target intensity)`` → phase residual, conditioned on
       the physics state ``(constrained back-propagated phase, far real, far imag)``.

    Args:
        base_channels: CNN width (see `ConditionUNet`).
    """

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        self.phase_net = ConditionUNet(base_channels)

    def forward(
        self,
        phase: torch.Tensor,
        source_amp: torch.Tensor,
        target_amp: torch.Tensor,
    ) -> torch.Tensor:
        """Run one unrolled GS step.

        Args:
            phase: Current source-plane phase ``(B, 1, H, W)`` radians.
            source_amp: Source-plane amplitude ``(B, 1, H, W)``.
            target_amp: Far-field (target) amplitude ``(B, 1, H, W)``.

        Returns:
            Updated source-plane phase ``(B, 1, H, W)`` radians.
        """
        # ---- 1. Forward propagation to far field ----
        pupil_field = source_amp * torch.exp(1j * phase)
        far_field = torch.fft.fftshift(torch.fft.fft2(pupil_field), dim=(-2, -1))
        far_phase = torch.angle(far_field)
        torch.abs(far_field) ** 2

        # ---- 2. Far-plane amplitude constraint ----
        far_field_c = target_amp * torch.exp(1j * far_phase)

        # ---- 3. Back-propagate to source plane ----
        pupil_back = torch.fft.ifft2(
            torch.fft.ifftshift(far_field_c, dim=(-2, -1))
        )
        pupil_phase = torch.angle(pupil_back)

        # ---- 5. Learned phase refinement ----
        cnn_input = torch.cat([phase, target_amp**2], dim=1)      # (B, 2, H, W)
        condition = torch.cat(
            [pupil_phase, far_field_c.real, far_field_c.imag], dim=1
        )                                                        # (B, 3, H, W)

        delta = self.phase_net(cnn_input, condition)
        return pupil_phase + delta


class FourierGSNet(nn.Module):
    """Deep-unrolled Gerchberg–Saxton network for beam-shaping phase retrieval.

    Stack of :math:`N` `FFTLayer` blocks. The initial phase is taken from the
    back-propagated target amplitude (a strong classical GS initialisation),
    then refined through the unrolled layers.

    Args:
        num_layers: Number of unrolled GS iterations (10 in the paper).
        base_channels: CNN width of each `FFTLayer`.
    """

    def __init__(
        self, num_layers: int = 10, base_channels: int = 32,
        shared_weights: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.num_layers = num_layers
        self.base_channels = base_channels
        self.shared_weights = shared_weights
        self.layers = nn.ModuleList(
            [FFTLayer(base_channels) for _ in range(1 if shared_weights else num_layers)]
        )

    def forward(
        self,
        source_intensity: torch.Tensor,
        target_intensity: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the SLM phase mask.

        Args:
            source_intensity: Source-plane intensity ``(B, 1, H, W)``, non-negative.
            target_intensity: Desired far-field intensity ``(B, 1, H, W)``,
                non-negative.

        Returns:
            Phase mask ``(B, 1, H, W)`` radians, unwrapped-free (mod 2π).
        """
        if source_intensity.ndim != 4 or target_intensity.ndim != 4:
            raise ValueError(
                "Expected 4D inputs (B, 1, H, W), got "
                f"{tuple(source_intensity.shape)} and {tuple(target_intensity.shape)}"
            )
        if source_intensity.shape != target_intensity.shape:
            raise ValueError(
                "source_intensity and target_intensity shapes must match: "
                f"{tuple(source_intensity.shape)} vs {tuple(target_intensity.shape)}"
            )

        source_amp = torch.sqrt(source_intensity.clamp_min(0.0) + 1e-12)
        target_amp = torch.sqrt(target_intensity.clamp_min(0.0) + 1e-12)

        # Initial phase: back-propagated target (classical GS warm start).
        init_field = torch.fft.ifft2(
            torch.fft.ifftshift(target_amp, dim=(-2, -1))
        )
        phase = torch.angle(init_field)

        for step in range(self.num_layers):
            layer = self.layers[0] if self.shared_weights else self.layers[step]
            phase = layer(phase, source_amp, target_amp)

        return phase


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def angular_difference(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Shortest signed angular distance ``pred - target`` wrapped to (-π, π]."""
    return torch.remainder(pred - target + math.pi, 2 * math.pi) - math.pi


def wrap_phase(phase: torch.Tensor) -> torch.Tensor:
    """Wrap ``phase`` to ``[-π, π)`` (elementwise)."""
    return torch.remainder(phase + math.pi, 2 * math.pi) - math.pi


class ResidualPhasePolicy(nn.Module):
    """U-Net mapping intensity-domain features to a SLM phase residual ``δφ``.

    Unlike :class:`ConditionUNet` (which is conditioned on the complex physics
    state inside an unrolled GS step), this policy is a *pure* CNN: it consumes
    the requested target intensity and the current far-field intensity residual
    and emits the phase increment to apply. The optical forward model lives
    outside the network (a single FFT in the simulation twin), so no second FFT
    is introduced here.

    The encoder downsamples by ``2**num_down``; the decoder restores the input
    resolution with skip connections, so the output ``δφ`` shares the input
    working grid. Input and output grids are equal by construction.

    Args:
        base_channels: Width of the first encoder stage.
        in_channels: Number of input feature channels (default 2: target
            intensity + intensity residual).
        num_down: Number of stride-2 downsampling stages (input side must be
            divisible by ``2**num_down``).
    """

    def __init__(
        self,
        base_channels: int = 32,
        in_channels: int = 2,
        num_down: int = 3,
    ) -> None:
        super().__init__()
        if base_channels < 4:
            raise ValueError(f"base_channels must be >= 4, got {base_channels}")
        if num_down < 1:
            raise ValueError(f"num_down must be >= 1, got {num_down}")
        self.num_down = num_down

        channels = [base_channels * (2 ** i) for i in range(num_down + 1)]
        self.encoders = nn.ModuleList()
        prev = in_channels
        for i in range(num_down):
            stride = 1 if i == 0 else 2
            self.encoders.append(self._conv_block(prev, channels[i], stride=stride))
            prev = channels[i]
        self.bottleneck = self._conv_block(channels[num_down - 1], channels[num_down])

        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in range(num_down - 1, -1, -1):
            self.ups.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(channels[i + 1], channels[i], kernel_size=3, padding=1),
                    nn.GroupNorm(min(8, channels[i]), channels[i]),
                    nn.GELU(),
                )
            )
            # merge skip (channels[i]) + upsampled (channels[i])
            self.decoders.append(self._conv_block(2 * channels[i], channels[i]))
        self.out_conv = nn.Conv2d(channels[0], 1, kernel_size=1)

    @staticmethod
    def _conv_block(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, in_channels, G, G)`` → ``δφ`` ``(B, 1, G, G)`` radians."""
        skips: list[torch.Tensor] = []
        h = x
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)
        h = self.bottleneck(h)
        for i, (up, dec) in enumerate(zip(self.ups, self.decoders)):
            h = up(h)
            skip = skips[self.num_down - 1 - i]
            if h.shape[-2:] != skip.shape[-2:]:
                h = nn.functional.interpolate(
                    h, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            h = dec(torch.cat([h, skip], dim=1))
        return self.out_conv(h)


class ResidualFourierGSNet(nn.Module):
    """Residual closed-loop beam-shaping policy.

    Reformulation of :class:`FourierGSNet` for iterative closed-loop control:

    * **Input** — the target far-field intensity and the *residual* between the
      current far-field intensity and the target, both on a working grid ``G``.
    * **Output** — the SLM phase *increment* ``δφ`` (radians) on the phase grid.
    * **Update rule** — ``φ_{t+1} = wrap(φ_t + δφ)`` (see :meth:`wrap_update`).

    The optical forward model is external (a single FFT in the simulation twin);
    this module is a pure CNN policy and adds no second FFT. The original
    :class:`FourierGSNet` single-pass contract is left untouched.

    The working grid ``G`` (intensity input) and the phase grid ``R`` (δφ output)
    are equal by construction; the caller downsamples the physical far field to
    ``G`` before feeding the network. When ``G`` differs from the phase patch
    side, set ``phase_grid`` to resize the output accordingly.

    Args:
        base_channels: CNN width (see :class:`ResidualPhasePolicy`).
        num_down: Number of downsampling stages.
        phase_grid: Optional phase patch side ``R``; if given and different from
            the input grid, the output ``δφ`` is bilinearly resized to ``R×R``.
        residual_input: If ``True`` (default) the second input channel is the
            residual ``current - target``; if ``False`` it is the raw current
            intensity.
    """

    def __init__(
        self,
        base_channels: int = 32,
        num_down: int = 3,
        phase_grid: int | None = None,
        residual_input: bool = True,
    ) -> None:
        super().__init__()
        self.policy = ResidualPhasePolicy(base_channels, in_channels=2, num_down=num_down)
        self.phase_grid = phase_grid
        self.residual_input = residual_input

    def forward(
        self,
        target_intensity: torch.Tensor,
        current_intensity: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the phase increment ``δφ``.

        Args:
            target_intensity: Requested far-field intensity ``(B, 1, G, G)``.
            current_intensity: Current far-field intensity ``(B, 1, G, G)``.

        Returns:
            Phase increment ``δφ`` ``(B, 1, R, R)`` radians (``R = G`` unless
            ``phase_grid`` overrides).
        """
        if target_intensity.shape != current_intensity.shape:
            raise ValueError(
                "target and current intensity must share shape, got "
                f"{tuple(target_intensity.shape)} vs {tuple(current_intensity.shape)}"
            )
        second = (
            current_intensity - target_intensity
            if self.residual_input
            else current_intensity
        )
        x = torch.cat([target_intensity, second], dim=1)
        delta = self.policy(x)
        if self.phase_grid is not None and delta.shape[-1] != self.phase_grid:
            delta = nn.functional.interpolate(
                delta,
                size=(self.phase_grid, self.phase_grid),
                mode="bilinear",
                align_corners=False,
            )
        return delta

    @staticmethod
    def wrap_update(phase: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Closed-loop phase update ``φ_{t+1} = wrap(φ_t + δφ)`` to ``[-π, π)``."""
        return wrap_phase(phase + delta)
