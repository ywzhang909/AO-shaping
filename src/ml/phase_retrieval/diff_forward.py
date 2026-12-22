"""Differentiable forward model of :func:`bench_recover_analysis_20261220.simulate_far_field`.

Why this module exists
----------------------
``bench.simulate_far_field`` is numpy: the phase goes in as an array and never
carries a gradient. Every loop that wanted to compare a predicted phase against
a *measured* far field therefore had to detach, and the self-supervised objective
the issue #270 brief asks for could not be built at all.

This module is the same operator written in torch so ``loss.backward()`` reaches
the phase. There is one physical recipe only:

1. embed the phase and the pupil amplitude from the model grid to the pupil box
   with the same linear interpolation ``bench._embed_box`` uses;
2. centre the pupil box in a ``crop_side x crop_side`` Fourier canvas;
3. ``|fftshift(fft2(field))|^2``;
4. crop around the optical axis and resample to ``grid`` with the same
   ``crop_bin`` recipe (Gaussian anti-alias + linear zoom).

All constants (pupil amplitude, interpolation matrices) are cached so repeated
optimisation steps only pay for the FFT.

Numeric comparison
------------------
The numpy path computes the transform in ``complex64`` / ``float32``; on a
far-field peak of order ``1e9`` that alone costs ``~1e-6`` relative error. The
comparison recorded by
``scripts/phase_retrieval/differentiable_forward_20261221.py`` therefore uses
the same physical recipe in ``float64`` on both sides. The torch port computes
the Fourier canvas in ``complex128`` even when the phase is ``float32``, so a
``float32`` phase keeps ``float32`` gradients while matching the reference.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

__all__ = [
    "crop_resample",
    "far_field_intensity",
    "linear_resample_matrix",
    "pupil_amplitude",
    "reference_far_field_float64",
]

#: Canonical crop side used by the issue #270 bench analysis.
DEFAULT_CROP_SIDE = 1944
#: Canonical model grid used by the frozen phase-retrieval adapters.
DEFAULT_GRID = 256
#: Gaussian truncation used by ``skimage.transform.resize`` (``scipy`` default).
AA_TRUNCATE = 4.0


def linear_resample_matrix(
    n_in: int,
    n_out: int,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Separable linear-interpolation matrix mapping ``n_in`` samples to ``n_out``.

    Sample ``i`` of the output sits at ``i * n_in / n_out`` in the input, the
    same ``grid_mode=True`` placement ``skimage.transform.resize`` uses for
    ``order=1``. Indices are clamped at the borders (edge replication).

    Returns:
        ``(n_out, n_in)`` tensor such that ``W @ x`` is the 1-D resample and
        ``W @ A @ W.T`` the 2-D one.
    """
    if n_in <= 0 or n_out <= 0:
        raise ValueError(f"resample sizes must be positive, got {n_in}->{n_out}")
    scale = float(n_in) / float(n_out)
    src = (torch.arange(n_out, dtype=dtype) + 0.5) * scale - 0.5
    left = torch.floor(src)
    frac = src - left
    idx0 = torch.clamp(left.long(), 0, n_in - 1)
    idx1 = torch.clamp(left.long() + 1, 0, n_in - 1)
    weights = torch.zeros((n_out, n_in), dtype=dtype)
    rows = torch.arange(n_out)
    weights[rows, idx0] += 1.0 - frac
    weights[rows, idx1] += frac
    return weights


def _anti_alias_sigma(n_in: int, n_out: int) -> float:
    """Sigma used by ``skimage.transform.resize(anti_aliasing=True)``."""
    return max(0.0, (float(n_in) / float(n_out) - 1.0) / 2.0)


def _gaussian_kernel(
    sigma: float, *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    radius = int(np.ceil(AA_TRUNCATE * sigma))
    positions = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    kernel = torch.exp(-(positions**2) / (2.0 * sigma * sigma))
    return (kernel / kernel.sum()).reshape(1, 1, -1, 1)


def _blur(
    values: torch.Tensor,
    sigma: float,
    *,
    kernel: torch.Tensor | None = None,
) -> torch.Tensor:
    """Separable Gaussian blur with replicate padding (``scipy`` mode=mirror)."""
    kx = (
        kernel
        if kernel is not None
        else _gaussian_kernel(sigma, dtype=values.dtype, device=values.device)
    )
    # A cached kernel may be stored at another precision than the map it blurs
    # (``precompute(dtype=float32)`` still caches float64 weights); conv2d needs
    # both operands at the same dtype, so follow the input.
    kx = kx.to(dtype=values.dtype, device=values.device)
    pad = (kx.shape[2] - 1) // 2
    out = (
        torch.nn.functional.conv2d(
            torch.nn.functional.pad(
                values.unsqueeze(0).unsqueeze(0), (pad, pad, 0, 0), mode="replicate"
            ),
            kx,
            groups=1,
        )
        .squeeze(0)
        .squeeze(0)
    )
    ky = kx.transpose(2, 3)
    return (
        torch.nn.functional.conv2d(
            torch.nn.functional.pad(
                out.unsqueeze(0).unsqueeze(0), (0, 0, pad, pad), mode="replicate"
            ),
            ky,
            groups=1,
        )
        .squeeze(0)
        .squeeze(0)
    )


def pupil_amplitude(
    grid: int = DEFAULT_GRID,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Pupil amplitude of the frozen model: ``sqrt(make_source_intensity(grid, "gaussian"))``."""
    from ml.gsnet.dataset import make_source_intensity

    intensity = np.asarray(make_source_intensity(grid, "gaussian"), dtype=np.float64)
    return torch.sqrt(torch.clamp(torch.from_numpy(intensity), min=0.0)).to(dtype)


def _embed(
    values: torch.Tensor,
    box: int,
    *,
    matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resample a square model-grid map to the ``box x box`` pupil box."""
    grid = int(values.shape[-1])
    if values.ndim != 2 or values.shape[0] != grid:
        raise ValueError(f"expected a square 2-D map, got {tuple(values.shape)}")
    weights = (
        matrix
        if matrix is not None
        else linear_resample_matrix(grid, box, dtype=values.dtype)
    )
    return weights @ values @ weights.T


def crop_resample(
    intensity: torch.Tensor,
    *,
    crop_side: int = DEFAULT_CROP_SIDE,
    grid: int = DEFAULT_GRID,
    centre: tuple[int, int] | None = None,
    matrix: torch.Tensor | None = None,
    kernel: torch.Tensor | None = None,
) -> torch.Tensor:
    """Crop a square around ``centre`` (zero padded outside) and resample to ``grid``."""
    if intensity.ndim != 2:
        raise ValueError(f"expected a 2-D intensity, got {tuple(intensity.shape)}")
    h, w = (int(s) for s in intensity.shape)
    cx, cy = centre if centre is not None else (crop_side // 2, crop_side // 2)
    y0 = int(cy) - crop_side // 2
    x0 = int(cx) - crop_side // 2
    crop = torch.zeros(
        (crop_side, crop_side), dtype=intensity.dtype, device=intensity.device
    )
    dst_y0 = max(0, -y0)
    dst_x0 = max(0, -x0)
    src_y0 = max(0, y0)
    src_x0 = max(0, x0)
    height = min(crop_side - dst_y0, h - src_y0)
    width = min(crop_side - dst_x0, w - src_x0)
    if height > 0 and width > 0:
        crop[dst_y0 : dst_y0 + height, dst_x0 : dst_x0 + width] = intensity[
            src_y0 : src_y0 + height, src_x0 : src_x0 + width
        ]
    sigma = _anti_alias_sigma(crop_side, grid)
    blurred = _blur(crop, sigma, kernel=kernel) if sigma > 0.0 else crop
    weights = (
        matrix.to(dtype=blurred.dtype, device=blurred.device)
        if matrix is not None
        else linear_resample_matrix(crop_side, grid, dtype=blurred.dtype)
    )
    return weights @ blurred @ weights.T


def far_field_intensity(
    phase: torch.Tensor,
    *,
    amplitude: torch.Tensor | None = None,
    crop_side: int = DEFAULT_CROP_SIDE,
    grid: int = DEFAULT_GRID,
    centre: tuple[int, int] | None = None,
    phase_matrix: torch.Tensor | None = None,
    resample_matrix: torch.Tensor | None = None,
    aa_kernel: torch.Tensor | None = None,
) -> torch.Tensor:
    """Far-field intensity of a pupil phase, differentiably.

    Args:
        phase: pupil phase in radians, square on the model grid. Any float dtype,
            including ``float64``; gradients flow back to it.
        amplitude: pupil amplitude on the model grid; defaults to the frozen
            model's Gaussian ``sqrt(source_intensity)``. A zero map gives a zero
            far field (no NaNs).
        crop_side: Fourier canvas side, matching the bench analysis.
        grid: output model grid.
        centre: crop centre; ``None`` means the canvas centre (optical axis).
        phase_matrix/resample_matrix/aa_kernel: precomputed constants, for
            repeated calls.

    Returns:
        Non-negative intensity ``(grid, grid)`` in the dtype of ``phase``.
    """
    if phase.ndim != 2 or phase.shape[0] != phase.shape[1]:
        raise ValueError(f"phase must be square and 2-D, got {tuple(phase.shape)}")
    grid = int(phase.shape[0])
    box = 2 * int(round(grid * 0.5))
    if box > crop_side:
        raise ValueError(f"pupil box {box} exceeds crop side {crop_side}")
    dtype = phase.dtype
    amp = pupil_amplitude(grid, dtype=dtype) if amplitude is None else amplitude
    if amp.shape != phase.shape:
        raise ValueError(
            f"amplitude shape {tuple(amp.shape)} != phase {tuple(phase.shape)}"
        )
    phase_box = _embed(phase, box, matrix=phase_matrix)
    amp_box = _embed(amp, box, matrix=phase_matrix)
    # The Fourier canvas follows the requested precision. ``complex128`` is the
    # certified path; ``float32`` was added only for speed and must not be used
    # where a frozen number is reproduced.
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    field = torch.zeros(
        (crop_side, crop_side), dtype=complex_dtype, device=phase.device
    )
    y0 = (crop_side - box) // 2
    field[y0 : y0 + box, y0 : y0 + box] = amp_box.to(complex_dtype) * torch.exp(
        1j * phase_box.to(complex_dtype)
    )
    far = torch.abs(torch.fft.fftshift(torch.fft.fft2(field))) ** 2
    return crop_resample(
        far,
        crop_side=crop_side,
        grid=grid,
        centre=centre,
        matrix=resample_matrix,
        kernel=aa_kernel,
    )


def precompute(
    *,
    crop_side: int = DEFAULT_CROP_SIDE,
    grid: int = DEFAULT_GRID,
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    """Cache the constant weights and amplitude of one forward configuration."""
    box = 2 * int(round(grid * 0.5))
    sigma = _anti_alias_sigma(crop_side, grid)
    return {
        "amplitude": pupil_amplitude(grid, dtype=dtype),
        "phase_matrix": linear_resample_matrix(grid, box, dtype=dtype),
        "resample_matrix": linear_resample_matrix(crop_side, grid, dtype=dtype),
        "aa_kernel": (
            _gaussian_kernel(sigma, dtype=dtype, device=torch.device("cpu"))
            if sigma > 0.0
            else None
        ),
    }


def reference_far_field_float64(
    phase: np.ndarray,
    *,
    crop_side: int = DEFAULT_CROP_SIDE,
    grid: int = DEFAULT_GRID,
) -> np.ndarray:
    """Numpy reference in ``float64`` of exactly the recipe used above.

    ``bench.simulate_far_field`` is frozen in ``float32``/``complex64`` and must
    not be edited. This function keeps the same operations but promotes the
    Fourier canvas to ``complex128`` so a numerical comparison does not confuse
    rounding with a physics difference.
    """
    box = 2 * int(round(grid * 0.5))
    if box > crop_side:
        raise ValueError(f"pupil box {box} exceeds crop side {crop_side}")
    from scipy.ndimage import gaussian_filter, zoom

    from ml.gsnet.dataset import make_source_intensity

    # scipy warns that ``mode='constant', grid_mode=True`` usually wants
    # ``grid-constant``. skimage deliberately uses this combination, so the
    # warning is noise here; the numpy reference must stay bit-for-bit faithful.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*grid-constant.*")
        phase_box = np.ascontiguousarray(
            zoom(
                phase.astype(np.float64),
                box / grid,
                order=1,
                mode="constant",
                cval=0.0,
                grid_mode=True,
            )
        )
    amp = np.sqrt(np.maximum(make_source_intensity(grid, "gaussian"), 0.0)).astype(
        np.float64
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*grid-constant.*")
        amp_box = np.ascontiguousarray(
            zoom(
                amp,
                box / grid,
                order=1,
                mode="constant",
                cval=0.0,
                grid_mode=True,
            )
        )
    field = np.zeros((crop_side, crop_side), dtype=np.complex128)
    y0 = (crop_side - box) // 2
    field[y0 : y0 + box, y0 : y0 + box] = amp_box * np.exp(1j * phase_box)
    far = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
    sigma = _anti_alias_sigma(crop_side, grid)
    if sigma > 0.0:
        far = gaussian_filter(far, sigma, mode="mirror", truncate=AA_TRUNCATE)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*grid-constant.*")
        final = zoom(
            far, grid / crop_side, order=1, mode="constant", cval=0.0, grid_mode=True
        )
    return np.ascontiguousarray(final)
