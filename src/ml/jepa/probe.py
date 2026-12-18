"""Frozen-encoder probes used to test what a JEPA latent actually encodes."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ml.jepa.acjepa import ActionJEPA
from ml.jepa.ijepa import IJepa


@dataclass(frozen=True)
class ProbeConfig:
    output_dim: int
    hidden_dim: int = 0
    pooling: str = "cls"
    epochs: int = 200
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0


class FrozenProbe(nn.Module):
    """Frozen JEPA encoder plus a linear or one-hidden-layer readout."""

    def __init__(self, encoder: IJepa | ActionJEPA, config: ProbeConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        dim = self.encoder.context_encoder.embed_dim
        layers: list[nn.Module] = [nn.LayerNorm(dim)]
        if config.hidden_dim > 0:
            layers += [nn.Linear(dim, config.hidden_dim), nn.GELU()]
            dim = config.hidden_dim
        layers.append(nn.Linear(dim, config.output_dim))
        self.head = nn.Sequential(*layers)
        self.encoder.eval()

    def features(self, frames: Tensor) -> Tensor:
        with torch.no_grad():
            tokens = self.encoder.context_encoder(frames)
        if self.config.pooling == "cls":
            return tokens[:, 0]
        if self.config.pooling == "mean":
            return tokens[:, 1:].mean(dim=1)
        raise ValueError(f"unknown pooling: {self.config.pooling}")

    def forward(self, frames: Tensor) -> Tensor:
        return self.head(self.features(frames))


@torch.no_grad()
def predict(probe: FrozenProbe, frames: Tensor, batch_size: int = 256) -> Tensor:
    """Batched inference that avoids allocating the whole feature matrix at once."""
    probe.eval()
    chunks = [
        probe(frames[start : start + batch_size])
        for start in range(0, frames.shape[0], batch_size)
    ]
    return torch.cat(chunks, dim=0)


def fit_probe(
    probe: FrozenProbe,
    frames: Tensor,
    targets: Tensor,
    *,
    epochs: int | None = None,
    lr: float | None = None,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> list[float]:
    """Train only the probe head; return the per-epoch MSE history."""
    epochs = probe.config.epochs if epochs is None else epochs
    lr = probe.config.lr if lr is None else lr
    generator = torch.Generator().manual_seed(int(seed))
    probe.to(device)
    params = [p for p in probe.head.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(
        params, lr=lr, weight_decay=probe.config.weight_decay
    )
    # The encoder is frozen (``requires_grad_(False)``) and in eval mode, so its
    # pooled features are a constant function of the frame; computing them once
    # instead of once per epoch is exactly the same optimisation problem at a
    # fraction of the cost (A5 ran ~200 encoder passes over 1776 frames).
    feats: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, frames.shape[0], 256):
            feats.append(probe.features(frames[start : start + 256].to(device)))
    frozen = torch.cat(feats, dim=0)
    history: list[float] = []
    for _ in range(epochs):
        order = torch.randperm(frozen.shape[0], generator=generator)
        probe.train()
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, order.numel(), probe.config.batch_size):
            batch = order[start : start + probe.config.batch_size]
            x = frozen[batch]
            y = targets[batch].to(device)
            loss = F.mse_loss(probe.head(x), y)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
        history.append(epoch_loss / max(1, n_batches))
    probe.eval()
    return history
