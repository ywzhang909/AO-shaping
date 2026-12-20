"""Frozen known-phase probes for the issue #270 bench recovery test.

Why this module exists
----------------------
The frozen effective algorithm (``fourier_gsnet``) was certified on a
source-unknown Fourier phase-recovery task: measured far-field intensity ->
pupil-plane phase. Its ``design_phase`` output is a recovery-network surrogate,
was already captured on the bench in 2026-12-18 and returned no target structure;
it is not a valid shaping candidate. This module therefore generates the
*ground-truth phases* used to test the certified capability on the bench:
put a known deterministic phase on the SLM, measure the far field, and ask the
frozen model to recover the phase.

The probes are defined on the frozen PhaseGAN model grid (256x256), inside a
disk of radius ``PUPIL_FRAC * grid``. Phases are kept continuous (no 2*pi branch
cuts) so panel embedding by linear interpolation cannot corrupt them.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

#: Model grid used by the frozen phase-retrieval adapters.
MODEL_GRID = 256

#: Radius of the illuminated region on the model grid, as a fraction of the grid.
PUPIL_FRAC = 0.5

#: Frozen seed of the random probes.
SEED = 20261220

#: Upper bound of the absolute phase, radians. Keeps every probe branch-cut free.
PHASE_LIMIT_RAD = 2.4

#: Captured probe order. ``flat`` and ``black`` are references, not probes.
PROBE_ORDER: tuple[str, ...] = ("zern", "rand_lp", "rand_hp")

#: Zernike terms (n, m) used by the smooth probe, with frozen amplitudes.
ZERN_TERMS: tuple[tuple[int, int, float], ...] = (
    (2, -2, 0.90),
    (2, 0, -1.05),
    (2, 2, 0.75),
    (3, -1, 0.55),
    (3, 1, -0.45),
    (4, 0, 0.35),
)


def sha256_array(array: np.ndarray) -> str:
    """SHA256 of a raw array byte stream (little-endian, C order)."""
    arr = np.ascontiguousarray(array)
    return hashlib.sha256(np.asarray(arr).astype(arr.dtype, copy=False).tobytes()).hexdigest()


def _coordinates(grid: int = MODEL_GRID) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalised radius, angle and pupil mask on the model grid."""
    idx = np.arange(grid, dtype=np.float64) - (grid - 1) / 2.0
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    rho = np.sqrt(xx**2 + yy**2) / (PUPIL_FRAC * grid)
    theta = np.arctan2(yy, xx)
    return rho, theta, rho <= 1.0


def zernike_basis(rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Columns of the six frozen Zernike terms, evaluated on the unit disk."""
    r = np.clip(np.asarray(rho, dtype=np.float64), 0.0, 1.0)
    t = np.asarray(theta, dtype=np.float64)
    columns: list[np.ndarray] = []
    for n, m, _ in ZERN_TERMS:
        a = abs(m)
        if n == 2 and a == 0:
            radial = 2.0 * r**2 - 1.0
        elif n == 2 and a == 2:
            radial = r**2
        elif n == 3 and a == 1:
            radial = 3.0 * r**3 - 2.0 * r
        elif n == 4 and a == 0:
            radial = 6.0 * r**4 - 6.0 * r**2 + 1.0
        else:  # pragma: no cover - guarded by ZERN_TERMS
            raise ValueError(f"unsupported Zernike term ({n}, {m})")
        angular = np.cos(m * t) if m >= 0 else np.sin(-m * t)
        columns.append((radial * angular).astype(np.float64))
    return np.stack(columns, axis=-1)


def _bandlimited_noise(
    rng: np.random.Generator,
    grid: int,
    low: float,
    high: float,
) -> np.ndarray:
    """Deterministic real field with spatial frequencies in ``[low, high)``."""
    noise = rng.standard_normal((grid, grid))
    spectrum = np.fft.fftshift(np.fft.fft2(noise))
    fy = np.fft.fftshift(np.fft.fftfreq(grid))[:, None] * grid
    fx = np.fft.fftshift(np.fft.fftfreq(grid))[None, :] * grid
    radius = np.sqrt(fx**2 + fy**2)
    keep = (radius >= low) & (radius < high)
    spectrum = np.where(keep, spectrum, 0.0)
    field = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum)))
    peak = float(np.max(np.abs(field)))
    if peak <= 0.0:  # pragma: no cover - numerical guard
        raise RuntimeError("empty band-limited probe")
    return (field / peak * PHASE_LIMIT_RAD * 0.85).astype(np.float32)


def known_phases(grid: int = MODEL_GRID) -> dict[str, np.ndarray]:
    """Return the frozen continuous probes, zero outside the model pupil disk.

    All values lie in ``[-PHASE_LIMIT_RAD, PHASE_LIMIT_RAD]``; no wrapped phase
    jump occurs anywhere on the disk.
    """
    rho, theta, disk = _coordinates(grid)
    phases: dict[str, Any] = {}
    smooth = zernike_basis(rho, theta) @ np.asarray(
        [amplitude for _, _, amplitude in ZERN_TERMS], dtype=np.float64
    )
    rng = np.random.default_rng(SEED)
    zern_peak = float(np.max(np.abs(smooth)))
    phases["zern"] = (smooth / zern_peak * PHASE_LIMIT_RAD * 0.85).astype(np.float32)
    phases["rand_lp"] = _bandlimited_noise(rng, grid, 1.0, 8.0)
    phases["rand_hp"] = _bandlimited_noise(rng, grid, 16.0, 48.0)
    out: dict[str, np.ndarray] = {}
    for name in PROBE_ORDER:
        arr = np.asarray(phases[name], dtype=np.float32)
        if float(np.max(np.abs(arr))) > PHASE_LIMIT_RAD + 1e-6:
            raise RuntimeError(f"probe {name!r} exceeds the frozen phase limit")
        out[name] = np.where(disk, arr, 0.0).astype(np.float32)
    return out


def probe_manifest() -> dict[str, dict[str, Any]]:
    """Frozen probe identity: shape, limit, seed and byte hash."""
    return {
        name: {
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "max_abs_rad": float(np.max(np.abs(arr))),
            "sha256": sha256_array(arr),
        }
        for name, arr in known_phases().items()
    }
