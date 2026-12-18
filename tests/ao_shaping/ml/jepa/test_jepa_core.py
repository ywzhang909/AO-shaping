"""Smoke tests for the reduced-scale JEPA implementation.

These tests lock the *mechanism* (stop-gradient target, EMA update, disjoint
masks, trainable probe) rather than any numerical benchmark result.
"""

from __future__ import annotations

import torch

from ml.jepa import (
    ActionJepaConfig,
    ActionJEPA,
    EncoderConfig,
    FrozenProbe,
    IJepa,
    IJepaConfig,
    ProbeConfig,
    fit_probe,
    sample_blocks,
    sigreg,
)


def _encoder() -> EncoderConfig:
    return EncoderConfig(
        image_size=64,
        patch_size=8,
        in_channels=1,
        embed_dim=64,
        depth=2,
        num_heads=4,
    )


def test_sample_blocks_returns_disjoint_valid_token_indices() -> None:
    generator = torch.Generator().manual_seed(7)
    ctx = sample_blocks(8, 3, 2, generator)
    tgt = sample_blocks(8, 2, 2, generator, exclude=ctx)
    assert ctx.numel() > 0 and tgt.numel() > 0
    assert ctx.min() >= 1 and ctx.max() <= 64
    assert tgt.min() >= 1 and tgt.max() <= 64
    assert set(ctx.tolist()).isdisjoint(tgt.tolist())


def test_sigreg_is_finite() -> None:
    value = sigreg(torch.randn(3, 12, 16), n_projections=8)
    assert torch.isfinite(value)
    assert value.item() >= 0.0


def test_ijepa_forward_backward_and_ema() -> None:
    model = IJepa(IJepaConfig(encoder=_encoder(), sigreg_weight=0.05))
    model.seed(0)
    before = model.target_encoder.patchify.weight.detach().clone()
    out = model(torch.randn(4, 1, 64, 64))
    out["total"].backward()
    assert torch.isfinite(out["latent"])
    assert torch.isfinite(out["sigreg"])
    grad = model.context_encoder.patchify.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert model.target_encoder.patchify.weight.grad is None
    model.update_target()
    assert not torch.equal(before, model.target_encoder.patchify.weight.detach())


def test_action_jepa_forward_backward() -> None:
    model = ActionJEPA(
        ActionJepaConfig(encoder=_encoder(), action_dim=6, reward_weight=0.5)
    )
    out = model(
        torch.randn(3, 1, 64, 64),
        torch.randn(3, 6),
        torch.randn(3, 1, 64, 64),
        rewards=torch.rand(3),
    )
    out["total"].backward()
    assert torch.isfinite(out["transition"])
    assert torch.isfinite(out["reward"])
    assert model.action_proj[0].weight.grad is not None


def test_frozen_probe_trains_only_head() -> None:
    encoder = IJepa(IJepaConfig(encoder=_encoder()))
    frames = torch.randn(8, 1, 64, 64)
    targets = torch.randn(8, 3)
    probe = FrozenProbe(encoder, ProbeConfig(output_dim=3, epochs=2, batch_size=4))
    assert all(not p.requires_grad for p in probe.encoder.parameters())
    history = fit_probe(probe, frames, targets, seed=1)
    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(v)) for v in history)
    assert probe(frames).shape == (8, 3)
