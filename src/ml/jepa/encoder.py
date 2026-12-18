"""Small patch-token transformer encoder used by every JEPA variant here.

This is deliberately a plain PyTorch implementation: the environment has neither
``timm`` nor ``transformers`` nor ``einops`` installed, and adding a dependency
would make the offline benchmark harder to reproduce.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with ``batch_first`` attention."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = max(1, int(round(embed_dim * mlp_ratio)))
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: Tensor, *, key_padding_mask: Tensor | None = None
    ) -> Tensor:
        normed = self.norm1(x)
        attended, _ = self.attn(
            normed,
            normed,
            normed,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attended
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEncoder(nn.Module):
    """Image -> patch tokens plus a learned 2D positional embedding.

    The forward pass returns every patch token; callers select context / target
    subsets by index.  A convolution implements patchification so the whole
    module stays a single differentiable graph.
    """

    def __init__(
        self,
        *,
        image_size: int,
        patch_size: int,
        in_channels: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.n_side = self.image_size // self.patch_size
        self.n_patches = self.n_side * self.n_side
        self.embed_dim = int(embed_dim)
        self.patchify = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList(
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        """``(B, C, H, W)`` -> ``(B, 1 + N, D)``; token 0 is the cls token.

        Keeping the cls token at index 0 makes mask indices in :mod:`ml.jepa.ijepa`
        one-based on the patch grid, which is also what the positional embedding
        expects.
        """
        if x.ndim != 4:
            raise ValueError(f"expected (B, C, H, W), got {tuple(x.shape)}")
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"expected {self.image_size}x{self.image_size}, got {tuple(x.shape[-2:])}"
            )
        tokens = self.patchify(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + torch.cat(
            [torch.zeros_like(cls), self.pos_embed.expand(x.shape[0], -1, -1)],
            dim=1,
        )
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)

    @property
    def n_tokens(self) -> int:
        return self.n_patches + 1

    def token_grid(self) -> torch.Tensor:
        """Patch indices arranged as ``(n_side, n_side)`` (cls excluded)."""
        return torch.arange(1, self.n_tokens).reshape(self.n_side, self.n_side)
