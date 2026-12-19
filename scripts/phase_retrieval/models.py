"""Model factories for the Yan et al. (2026) PhaseGAN training/eval runners.

The four neural methods reuse the vendored upstream model definitions in
:mod:`ml.phase_retrieval.ports` (except deep-CDI, a documented PyTorch port).
The two iterative fitting methods have no training phase and are handled by
``evaluate_phasegan.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from ml.phase_retrieval.adapters import DeepCDINet

DEFAULT_SEEDS = {
    "fourier_gsnet": 22,
    "gs_direct_unrolling": 22,
    "sisprnet": 123,
    "deep_cdi": 22,
}

# Fresnel config used by upstream PhaseGAN / Fresnel scripts.
FRESNEL_ARGS = SimpleNamespace(gridsize=256e-6, wavelength=1e-10, prop_dist=0.1)


def patch_cached_fresnel_propagator() -> None:
    """Swap the upstream ASM propagator for the validated cached kernel.

    ``ports/fresnel_asm.Fresnel_propagator`` rebuilds a NumPy quadratic-phase
    kernel on every call. ``ml.phase_retrieval.propagation.propagate`` caches
    the same kernel and was verified to match the upstream output to <1e-6
    relative difference (tests/ao_shaping/ml/phase_retrieval). This only
    speeds up the GS direct unrolling training loop; the numerical result is
    equivalent to the vendored definition.
    """
    import ml.phase_retrieval.ports.iclr_upstream as iclr_upstream
    from ml.phase_retrieval.propagation import propagate

    class CachedFresnelPropagator(nn.Module):
        def __init__(self, args):
            super().__init__()
            self.gridsize = args.gridsize
            self.wavelength = args.wavelength

        def forward(self, fin, z):
            return propagate(fin, self.gridsize, self.wavelength, z)

    iclr_upstream.Fresnel_propagator = CachedFresnelPropagator


def build_trainable_model(
    algorithm: str,
    *,
    seed: int,
    num_layers: int = 10,
    base_channels: int = 16,
    device: str | torch.device = "cuda",
) -> nn.Module:
    """Construct one trainable model with upstream-compatible initialization."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if algorithm == "sisprnet":
        from ml.phase_retrieval.ports.sisprnet_upstream import SiSPRNet

        return SiSPRNet().to(dev)
    if algorithm == "deep_cdi":
        return DeepCDINet(base_channels=base_channels).to(dev)
    if algorithm == "gs_direct_unrolling":
        patch_cached_fresnel_propagator()
        from ml.phase_retrieval.ports.iclr_upstream import GSNet_Fresnel

        phase_init = torch.zeros(1, 256, 256, device=dev)
        intensity_init = torch.rand(1, 256, 256, device=dev) * 2.0
        return GSNet_Fresnel(
            phase_init, intensity_init, FRESNEL_ARGS, num_layers=num_layers
        ).to(dev)
    if algorithm == "fourier_gsnet":
        from ml.phase_retrieval.ports.gsnet_upstream import GSNet_Fourier

        gen_phase = (torch.rand(1, 256, 256, device=dev) * 2.0 - 1.0) * torch.pi
        gs_phase = (torch.rand(1, 256, 256, device=dev) * 2.0 - 1.0) * torch.pi
        gs_intensity = torch.rand(1, 256, 256, device=dev) * 2.0
        return GSNet_Fourier(
            gen_phase, gs_phase, gs_intensity, FRESNEL_ARGS, num_layers=num_layers
        ).to(dev)
    raise ValueError(f"no trainable model factory for {algorithm}")


def forward_phase(
    model: nn.Module, algorithm: str, intensity: torch.Tensor
) -> torch.Tensor:
    """Run a model on an intensity batch and return phase shaped (B, H, W).

    ``intensity`` is (B, H, W). SiSPRNet expects (B, 1, H, W); the unrolling
    models are called one sample at a time because upstream relied on
    DataParallel per-GPU micro-batches of size 1 and their squeeze logic is
    not safe for B > 1.
    """
    if algorithm == "sisprnet":
        out = model(intensity.unsqueeze(1))
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.squeeze(1)
    if algorithm == "deep_cdi":
        out = model(intensity.unsqueeze(1))
        return out.squeeze(1)
    if algorithm in ("gs_direct_unrolling", "fourier_gsnet"):
        outs = []
        for i in range(intensity.shape[0]):
            item = intensity[i]
            out = model(item)
            out = out.squeeze()
            if out.ndim == 0:
                out = out.reshape(1, 1)
            outs.append(out.reshape(intensity.shape[1], intensity.shape[2]))
        return torch.stack(outs, dim=0)
    raise ValueError(f"unknown algorithm: {algorithm}")
