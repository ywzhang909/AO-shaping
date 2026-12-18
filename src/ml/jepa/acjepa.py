"""Simplified action-conditioned JEPA for closed-loop optical control.

The mechanism matches the action-conditioned branch of the V-JEPA 2 family:
an EMA target encoder supplies the next latent, and a predictor consumes the
stop-gradient current latent plus an action embedding.  It is trained on
offline simulation rollouts only; no pretrained weights are used.
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ml.jepa.config import ActionJepaConfig, EncoderConfig
from ml.jepa.encoder import PatchEncoder, TransformerBlock


class ActionJEPA(nn.Module):
    """Latent transition model ``(frame_t, action_t) -> frame_{t+1}``."""

    def __init__(self, config: ActionJepaConfig) -> None:
        super().__init__()
        self.config = config
        enc: EncoderConfig = config.encoder
        kwargs = dict(
            image_size=enc.image_size,
            patch_size=enc.patch_size,
            in_channels=enc.in_channels,
            embed_dim=enc.embed_dim,
            depth=enc.depth,
            num_heads=enc.num_heads,
            mlp_ratio=enc.mlp_ratio,
            dropout=enc.dropout,
        )
        self.context_encoder = PatchEncoder(**kwargs)
        self.target_encoder = copy.deepcopy(self.context_encoder).eval()
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)

        dim = enc.embed_dim
        self.action_proj = nn.Sequential(
            nn.Linear(config.action_dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.action_type = nn.Parameter(torch.zeros(1, 1, dim))
        pred_heads = config.predictor_num_heads or enc.num_heads
        self.predictor = nn.ModuleList(
            TransformerBlock(dim, pred_heads, enc.mlp_ratio, 0.0)
            for _ in range(config.predictor_depth)
        )
        self.predictor_norm = nn.LayerNorm(dim)
        self.reward_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    @torch.no_grad()
    def update_target(self) -> None:
        decay = float(self.config.ema_decay)
        for target, context in zip(
            self.target_encoder.parameters(), self.context_encoder.parameters()
        ):
            target.mul_(decay).add_(context, alpha=1.0 - decay)
        for target, context in zip(self.target_encoder.buffers(), self.context_encoder.buffers()):
            target.copy_(context)

    def target_latent(self, frames: Tensor) -> Tensor:
        with torch.no_grad():
            return self.target_encoder(frames)[:, 0]

    def encode(self, frames: Tensor, *, use_target: bool = False) -> Tensor:
        if use_target:
            return self.target_latent(frames)
        return self.context_encoder(frames)[:, 0]

    def predict_latent(self, latent: Tensor, actions: Tensor) -> Tensor:
        """Predict the next latent from a stop-gradient latent and an action."""
        tokens = torch.cat(
            [latent.detach().unsqueeze(1), self.action_proj(actions).unsqueeze(1) + self.action_type],
            dim=1,
        )
        for block in self.predictor:
            tokens = block(tokens)
        return self.predictor_norm(tokens)[:, 0]

    def reward(self, latent: Tensor) -> Tensor:
        """Predicted scalar control score (e.g. Strehl) from a latent."""
        return self.reward_head(latent.detach()).squeeze(-1)

    def forward(
        self,
        frames: Tensor,
        actions: Tensor,
        next_frames: Tensor,
        *,
        rewards: Tensor | None = None,
    ) -> dict[str, Tensor]:
        latent = self.encode(frames)
        predicted = self.predict_latent(latent, actions)
        target = self.target_latent(next_frames)
        if self.config.loss == "smooth_l1":
            transition = F.smooth_l1_loss(predicted, target)
        else:
            transition = F.mse_loss(predicted, target)
        out = {"transition": transition}
        if rewards is not None and self.config.reward_weight > 0:
            reward_loss = F.mse_loss(self.reward(latent), rewards.float())
            out["reward"] = reward_loss
            out["total"] = transition + self.config.reward_weight * reward_loss
        else:
            out["total"] = transition
        return out
