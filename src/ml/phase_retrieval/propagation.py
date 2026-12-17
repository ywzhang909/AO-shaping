"""Cached angular-spectrum Fresnel propagation matching upstream ``fresnel_asm``.

The upstream propagator rebuilds the NumPy quadratic-phase kernel on every
call, which dominates per-iteration cost for gradient/Newton fitting. This
module caches the kernel per (shape, grid, wavelength, distance, device) while
applying the exact same operations (checkerboard signs, FFT kernel, phase
factor) so results match the vendored implementation bit-for-bit up to
floating-point ordering.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=16)
def _cached_kernels(
    n: int,
    gridsize: float,
    wavelength: float,
    z_signed: float,
    device_str: str,
) -> tuple[torch.Tensor, torch.Tensor, complex]:
    size = gridsize
    lam = wavelength
    z = abs(z_signed)
    _2pi = 2.0 * np.pi

    kz = _2pi / lam * z
    phase_factor = complex(np.cos(kz), np.sin(kz))

    ii_n = np.ones((n,), dtype=float)
    ii_n[1::2] = -1
    ii_ij = torch.from_numpy(np.outer(ii_n, ii_n)).to(device=device_str)

    z1 = z * lam / 2.0
    no2 = int(n / 2)
    sw = np.arange(-no2, n - no2) / size
    sw *= sw
    ssw = sw.reshape((-1, 1)) + sw
    bus = z1 * ssw
    ir = bus.astype(int)
    abus = _2pi * (ir - bus)
    cc = torch.from_numpy(np.cos(abus) + 1j * np.sin(abus)).to(device=device_str)
    return ii_ij, cc, phase_factor


def propagate(
    fin: torch.Tensor,
    gridsize: float,
    wavelength: float,
    z: float,
) -> torch.Tensor:
    """Propagate a complex field by ``z`` using the upstream ASM convention."""
    if z == 0:
        return fin
    n = fin.size(-1)
    device_str = str(fin.device)
    ii_ij, cc, phase_factor = _cached_kernels(n, gridsize, wavelength, float(z), device_str)
    field = fin * ii_ij.to(dtype=fin.dtype)
    if z >= 0.0:
        field = torch.fft.fft2(field)
        field = field * cc.to(dtype=fin.dtype)
        field = torch.fft.ifft2(field)
    else:
        field = torch.fft.ifft2(field)
        field = field * cc.conj().to(dtype=fin.dtype)
        field = torch.fft.fft2(field)
    field = field * phase_factor
    field = field * ii_ij.to(dtype=fin.dtype)
    return field
