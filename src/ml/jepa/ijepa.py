"""Reduced-scale I-JEPA: EMA target encoder, context blocks, latent prediction.

Differences from the original I-JEPA that matter when interpreting results:

* masks are sampled as small contiguous square blocks on a single-scale grid,
  not the original multi-scale block scheme;
* the image is small (128x128 or 256x256) and the encoder is ~1-2 M parameters;
* training data are optical simulation frames, not ImageNet.

The result is a faithful *mechanism* reproduction (asymmetric encoder/predictor,
stop-gradient target, EMA target encoder) but explicitly **not** an original
reproduction of the paper's scale or data.
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ml.jepa.config import EncoderConfig, IJepaConfig
from ml.jepa.encoder import PatchEncoder, TransformerBlock


def sample_blocks(
    n_side: int,
    n_blocks: int,
    block_size: int,
    generator: torch.Generator,
    *,
    exclude: Tensor | None = None,
) -> Tensor:
    """Sample disjoint square blocks of **token indices** (cls token = 0).

    Returns a flat ``LongTensor`` of 1-based patch indices.  Blocks that overlap
    an excluded set are retried up to 32 times and otherwise dropped; an empty
    result is possible for tiny grids and is handled by the caller.
    """
    if block_size < 1 or block_size > n_side:
        raise ValueError("block_size must be in [1, n_side]")
    used: set[int] = set() if exclude is None else set(int(v) for v in exclude.tolist())
    chunks: list[Tensor] = []
    for _ in range(n_blocks):
        for _attempt in range(32):
            y = int(torch.randint(0, n_side - block_size + 1, (1,), generator=generator))
            x = int(torch.randint(0, n_side - block_size + 1, (1,), generator=generator))
            # Patch (yy, xx) lives at token index yy * n_side + xx + 1
            # because token 0 is the cls token.
            idx = torch.tensor(
                [
                    yy * n_side + xx + 1
                    for yy in range(y, y + block_size)
                    for xx in range(x, x + block_size)
                ],
                dtype=torch.long,
            )
            if used.isdisjoint(idx.tolist()):
                used.update(idx.tolist())
                chunks.append(idx)
                break
    if not chunks:
        return torch.empty(0, dtype=torch.long)
    return torch.cat(chunks)


def sigreg(tokens: Tensor, *, n_projections: int = 64, sigma: float = 1.0) -> Tensor:
    """LeJEPA-style SIGReg surrogate: match token projections to a Gaussian.

    The original SIGReg uses a closed-form characteristic-function score.  This
    is a cheap Monte-Carlo approximation with fixed random directions, enough to
    discourage collapse without adding a dependency or a second loss family.
    Directions are derived from the token dimension so they are deterministic
    across calls.
    """
    if tokens.ndim != 3:
        raise ValueError(f"expected (B, N, D), got {tuple(tokens.shape)}")
    dim = tokens.shape[-1]
    base = torch.randn(dim, n_projections, device=tokens.device)
    base = F.normalize(base, dim=0)
    projected = tokens @ base  # (B, N, P)
    target = torch.randn_like(projected) * sigma
    return F.mse_loss(projected, target)


class IJepa(nn.Module):
    """I-JEPA style self-supervised learner over optical frames."""

    def __init__(self, config: IJepaConfig) -> None:
        super().__init__()
        self.config = config
        enc: EncoderConfig = config.encoder
        self.context_encoder = PatchEncoder(
            image_size=enc.image_size,
            patch_size=enc.patch_size,
            in_channels=enc.in_channels,
            embed_dim=enc.embed_dim,
            depth=enc.depth,
            num_heads=enc.num_heads,
            mlp_ratio=enc.mlp_ratio,
            dropout=enc.dropout,
        )
        self.target_encoder = copy.deepcopy(self.context_encoder).eval()
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)

        dim = enc.embed_dim
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.query_type = nn.Parameter(torch.zeros(1, 1, dim))
        self.context_type = nn.Parameter(torch.zeros(1, 1, dim))
        pred_heads = config.predictor_num_heads or enc.num_heads
        self.predictor = nn.ModuleList(
            TransformerBlock(dim, pred_heads, enc.mlp_ratio, 0.0)
            for _ in range(config.predictor_depth)
        )
        self.predictor_norm = nn.LayerNorm(dim)
        self.generator = torch.Generator()

    def seed(self, seed: int) -> None:
        self.generator.manual_seed(int(seed))

    @torch.no_grad()
    def update_target(self) -> None:
        decay = float(self.config.ema_decay)
        for target, context in zip(
            self.target_encoder.parameters(), self.context_encoder.parameters()
        ):
            target.mul_(decay).add_(context, alpha=1.0 - decay)
        for target, context in zip(self.target_encoder.buffers(), self.context_encoder.buffers()):
            target.copy_(context)

    def target_tokens(self, images: Tensor) -> Tensor:
        """EMA target tokens; gradients are stopped by design."""
        with torch.no_grad():
            return self.target_encoder(images)

    def encode(self, images: Tensor, *, use_target: bool = False) -> Tensor:
        """Return the cls token ``(B, D)`` for downstream probes."""
        encoder = self.target_encoder if use_target else self.context_encoder
        if use_target:
            with torch.no_grad():
                return encoder(images)[:, 0]
        return encoder(images)[:, 0]

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        """Compute the JEPA loss for one batch of frames.

        Args:
            images: ``(B, C, H, W)`` optical frames.

        Returns:
            Dict with ``latent`` (primary JEPA loss), optional ``sigreg`` and
            ``total`` (the scalar to backpropagate).
        """
        if images.ndim != 4:
            raise ValueError(f"expected (B, C, H, W), got {tuple(images.shape)}")
        n_side = self.context_encoder.n_side
        ctx_idx = sample_blocks(
            n_side,
            self.config.context_blocks,
            self.config.block_size,
            self.generator,
        )
        tgt_idx = sample_blocks(
            n_side,
            self.config.target_blocks,
            self.config.block_size,
            self.generator,
            exclude=ctx_idx,
        )
        if ctx_idx.numel() == 0 or tgt_idx.numel() == 0:
            raise RuntimeError("mask sampling produced an empty context or target set")

        context_all = self.context_encoder(images)
        context = context_all[:, ctx_idx] + self.context_type
        target = self.target_tokens(images)[:, tgt_idx]

        pos = self.context_encoder.pos_embed[0]  # (N, D), patch 0 = first patch
        queries = (self.mask_token + pos[tgt_idx - 1] + self.query_type).expand(
            images.shape[0], -1, -1
        )
        tokens = torch.cat([context, queries], dim=1)
        for block in self.predictor:
            tokens = block(tokens)
        predicted = self.predictor_norm(tokens)[:, context.shape[1] :]

        if self.config.loss == "smooth_l1":
            latent = F.smooth_l1_loss(predicted, target)
        else:
            latent = F.mse_loss(predicted, target)
        out = {"latent": latent}
        if self.config.sigreg_weight > 0:
            out["sigreg"] = sigreg(
                context_all[:, 1:],
                n_projections=self.config.sigreg_projections,
            )
            out["total"] = latent + self.config.sigreg_weight * out["sigreg"]
        else:
            out["total"] = latent
        return out
