"""Configuration objects for the small hand-written JEPA family.

These configs intentionally stay small: the AO-shaping bench runs on one shared
laptop GPU, and the experiments are *reduced-scale reproductions with optical
adaptations*, not reproductions of the 90K-image / 16xA100 originals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EncoderConfig:
    """Patch-token encoder shared by the I-JEPA and action-JEPA variants."""

    image_size: int = 128
    patch_size: int = 8
    in_channels: int = 2
    embed_dim: int = 192
    depth: int = 4
    num_heads: int = 6
    mlp_ratio: float = 2.0
    dropout: float = 0.0


@dataclass(frozen=True)
class IJepaConfig:
    """I-JEPA style context/target masking and EMA target encoder."""

    encoder: EncoderConfig = EncoderConfig()
    predictor_depth: int = 2
    predictor_num_heads: int | None = None  # defaults to encoder heads
    context_blocks: int = 4
    target_blocks: int = 2
    block_size: int = 2
    ema_decay: float = 0.996
    loss: Literal["smooth_l1", "mse"] = "smooth_l1"
    sigreg_weight: float = 0.0
    sigreg_projections: int = 64


@dataclass(frozen=True)
class ActionJepaConfig:
    """Simplified action-conditioned latent transition (V-JEPA 2-AC flavour)."""

    encoder: EncoderConfig = EncoderConfig()
    action_dim: int = 64
    predictor_depth: int = 2
    predictor_num_heads: int | None = None  # defaults to encoder heads
    ema_decay: float = 0.996
    loss: Literal["smooth_l1", "mse"] = "smooth_l1"
    reward_weight: float = 0.0
