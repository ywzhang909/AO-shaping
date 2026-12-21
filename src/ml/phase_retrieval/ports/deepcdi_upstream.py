"""Faithful PyTorch port of the upstream deep-CDI Keras CNN.

Source
------
``data/debug/yan2026_phase_retrieval/upstream/FourierGSNet/Benchmarked_Phase_Retrieval_Methods/Medium-complexity_forward_path-NearField_Xray_Imaging-Fresnel/deepcdi_Fresnel/0_train-cnn/subfunctions.py``
(``create_model``, ``add_residual_block``, ``add_residual_downsampling_block``,
``add_residual_upsampling_block``, ``add_down_residual_layer``,
``add_up_residual_layer``).

The earlier simplified port in :class:`ml.phase_retrieval.adapters.DeepCDINet`
omitted the second residual block of every ``add_down_residual_layer`` /
``add_up_residual_layer`` and halved the decoder channel schedule. This module
reproduces the upstream layer schedule and Keras batch-normalization defaults
(``momentum=0.99`` in Keras corresponds to ``momentum=0.01`` in PyTorch;
``epsilon=1e-3``). It is a standalone candidate port: it does not modify the
frozen adapter, its saved weights, or any frozen verdict.
"""

from __future__ import annotations

import torch
import torch.nn as nn

#: Upstream ``create_model`` channel schedule for ``base_channels=16``.
UPSTREAM_CHANNELS: tuple[int, int, int, int, int] = (16, 32, 64, 128, 256)


class _KerasResidualBlock(nn.Module):
    """Upstream ``add_residual_block``: BN -> ReLU -> Conv -> BN -> ReLU -> Conv + proj."""

    def __init__(self, channels: int, in_channels: int, *, eps: float = 1e-3) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels, momentum=0.01, eps=eps)
        self.conv1 = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(channels, momentum=0.01, eps=eps)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.proj = nn.Conv2d(in_channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.norm1(x))
        h = self.conv1(h)
        h = torch.relu(self.norm2(h))
        h = self.conv2(h)
        return h + self.proj(x)


class _KerasDownResidualBlock(nn.Module):
    """Upstream ``add_residual_downsampling_block`` (stride-2 conv + stride-2 proj)."""

    def __init__(self, channels: int, in_channels: int, *, eps: float = 1e-3) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels, momentum=0.01, eps=eps)
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride=2, padding=1)
        self.norm2 = nn.BatchNorm2d(channels, momentum=0.01, eps=eps)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.proj = nn.Conv2d(in_channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.norm1(x))
        h = self.conv1(h)
        h = torch.relu(self.norm2(h))
        h = self.conv2(h)
        return h + self.proj(x)


class _KerasUpResidualBlock(nn.Module):
    """Upstream ``add_residual_upsampling_block`` (stride-2 ConvTranspose + proj)."""

    def __init__(self, channels: int, in_channels: int, *, eps: float = 1e-3) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels, momentum=0.01, eps=eps)
        self.deconv1 = nn.ConvTranspose2d(
            in_channels, channels, 3, stride=2, padding=1, output_padding=1
        )
        self.norm2 = nn.BatchNorm2d(channels, momentum=0.01, eps=eps)
        self.deconv2 = nn.ConvTranspose2d(channels, channels, 3, padding=1)
        self.proj = nn.ConvTranspose2d(
            in_channels, channels, 3, stride=2, padding=1, output_padding=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.norm1(x))
        h = self.deconv1(h)
        h = torch.relu(self.norm2(h))
        h = self.deconv2(h)
        return h + self.proj(x)


class _DownResidualLayer(nn.Module):
    """Upstream ``add_down_residual_layer``: stride-2 residual block + residual block."""

    def __init__(self, channels: int, in_channels: int, *, eps: float = 1e-3) -> None:
        super().__init__()
        self.down = _KerasDownResidualBlock(channels, in_channels, eps=eps)
        self.post = _KerasResidualBlock(channels, channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.post(self.down(x))


class _UpResidualLayer(nn.Module):
    """Upstream ``add_up_residual_layer``: stride-2 transpose residual block + residual block."""

    def __init__(self, channels: int, in_channels: int, *, eps: float = 1e-3) -> None:
        super().__init__()
        self.up = _KerasUpResidualBlock(channels, in_channels, eps=eps)
        self.post = _KerasResidualBlock(channels, channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.post(self.up(x))


class DeepCDIUpstreamNet(nn.Module):
    """Exact layer schedule of upstream ``create_model(dr_rate)``.

    Args:
        base_channels: channel unit; 16 reproduces the upstream architecture.
        dropout: upstream ``DR_RATE`` (0.2 in ``train_cnn_xray.py``).
        bn_eps: Keras ``BatchNormalization`` epsilon (1e-3 by default).
    """

    def __init__(
        self,
        base_channels: int = 16,
        dropout: float = 0.2,
        *,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        if base_channels < 1:
            raise ValueError("base_channels must be positive")
        scale = base_channels // 16
        if scale * 16 != base_channels:
            raise ValueError("base_channels must be a multiple of 16")
        c1, c2, c3, c4, c5 = tuple(c * scale for c in UPSTREAM_CHANNELS)
        self.dropout = nn.Dropout(dropout)
        self.enc1 = _KerasResidualBlock(c1, 1, eps=bn_eps)
        self.enc2 = _DownResidualLayer(c2, c1, eps=bn_eps)
        self.enc3 = _DownResidualLayer(c3, c2, eps=bn_eps)
        self.enc4 = _DownResidualLayer(c4, c3, eps=bn_eps)
        self.bottleneck = _DownResidualLayer(c5, c4, eps=bn_eps)
        self.dec1 = _UpResidualLayer(c5, c5, eps=bn_eps)
        self.dec2 = _UpResidualLayer(c4, c5 + c4, eps=bn_eps)
        self.dec3 = _UpResidualLayer(c3, c4 + c3, eps=bn_eps)
        self.dec4 = _UpResidualLayer(c2, c3 + c2, eps=bn_eps)
        self.final1 = _KerasResidualBlock(c2, c2 + c1, eps=bn_eps)
        self.final2 = _KerasResidualBlock(1, c2, eps=bn_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upstream applies two independent Dropout calls at each encoder skip:
        # one for the skip connection and one for the continuing main path.
        e1 = self.enc1(x)
        conn1 = self.dropout(e1)
        e2 = self.enc2(self.dropout(e1))
        conn2 = self.dropout(e2)
        e3 = self.enc3(self.dropout(e2))
        conn3 = self.dropout(e3)
        e4 = self.enc4(self.dropout(e3))
        conn4 = self.dropout(e4)
        b = self.dropout(self.bottleneck(self.dropout(e4)))
        u1 = self.dropout(self.dec1(b))
        u2 = self.dropout(self.dec2(torch.cat([u1, conn4], dim=1)))
        u3 = self.dropout(self.dec3(torch.cat([u2, conn3], dim=1)))
        u4 = self.dropout(self.dec4(torch.cat([u3, conn2], dim=1)))
        out = self.final1(torch.cat([u4, conn1], dim=1))
        return self.final2(out)
