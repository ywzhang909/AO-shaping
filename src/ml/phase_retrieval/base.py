"""Unified phase-retrieval / phase-design contract for the six methods of Yan et al. (2026).

Two tasks are kept strictly separate:

* :class:`Mode.RECOVER` -- recover an object phase from a measured intensity.
  Metrics such as MAE / SSIM / FRCM are *reconstruction* diagnostics only and
  must never be reported as beam-shaping quality.
* :class:`Mode.DESIGN` -- design a phase from a target output intensity (and a
  known source intensity / pupil). Quality is judged by forward-model or
  measured output intensity, never by reconstruction error.

All adapters return a wrapped phase map in radians with shape ``(H, W)``; the
migration helpers convert it into the project SLM panel / uint16 grayscale
conventions through :func:`ao_shaping.utils.slm.phase_display.phase_to_slm_grayscale`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import torch

from loguru import logger


class Mode(str, Enum):
    """Task family exposed by every adapter."""

    RECOVER = "recover_phase"
    DESIGN = "design_phase"


class AlgorithmUnavailableError(RuntimeError):
    """Raised when an adapter cannot run a requested mode in this environment."""


@dataclass(frozen=True)
class SLMPanelConfig:
    """Project SLM panel and frozen pupil geometry (panel pixels)."""

    height: int = 1200
    width: int = 1920
    pupil_center_y: float = 712.5
    pupil_center_x: float = 1050.0
    pupil_radius: float = 262.0
    two_pi_grayscale: int = 1023


@dataclass(frozen=True)
class PhaseResult:
    """Standard output of every phase-retrieval / phase-design adapter.

    Attributes:
        phase: Wrapped phase map in radians, ``float32``, shape ``(H, W)``,
            values in ``[-pi, pi)``.
        algorithm: Stable algorithm identifier (e.g. ``fourier_gsnet``).
        mode: Task family the phase was produced for.
        meta: Free-form provenance (seed, iterations, notes).
    """

    phase: np.ndarray
    algorithm: str
    mode: Mode
    meta: dict[str, Any] = field(default_factory=dict)


def wrap_phase(phase: np.ndarray) -> np.ndarray:
    """Wrap phase radians into ``[-pi, pi)`` and return ``float32``."""
    arr = np.asarray(phase, dtype=np.float64)
    wrapped = np.mod(arr + np.pi, 2.0 * np.pi) - np.pi
    # mod can return +pi for tiny negative values; keep the half-open interval.
    wrapped = np.where(wrapped >= np.pi, wrapped - 2.0 * np.pi, wrapped)
    return wrapped.astype(np.float32)


def set_deterministic(seed: int) -> None:
    """Seed the RNGs and force the deterministic cuDNN kernel selection.

    ConvTranspose2d runs as cuDNN convolution-backward-data on the GPU, whose
    default kernels accumulate with atomics; two identical forwards then
    differ by ~1e-3. ``cudnn.deterministic=True`` with ``benchmark=False``
    pins an atomics-free algorithm so repeated calls are bit-reproducible.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def validate_intensity(array: np.ndarray, name: str = "intensity") -> np.ndarray:
    """Validate a 2-D finite, non-negative intensity map."""
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (H, W), got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return arr


def validate_phase(phase: np.ndarray, name: str = "phase") -> np.ndarray:
    """Validate a 2-D finite phase map (radians)."""
    arr = np.asarray(phase, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (H, W), got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def ensure_square(intensity: np.ndarray, name: str = "intensity") -> np.ndarray:
    """Require a square intensity map (upstream PhaseGAN models assume square)."""
    arr = validate_intensity(intensity, name)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be square, got shape {arr.shape}")
    return arr


def phase_to_slm_grayscale(
    phase: np.ndarray,
    max_grayscale: int = 1023,
) -> np.ndarray:
    """Convert phase radians to SLM uint16 grayscale via the project entry point.

    Delegates to :func:`ao_shaping.utils.slm.phase_display.phase_to_slm_grayscale`
    when importable so offline output is bit-identical to the driver path.
    """
    validate_phase(phase)
    try:
        from ao_shaping.utils.slm.phase_display import (  # noqa: PLC0415
            phase_to_slm_grayscale as _project_convert,
        )

        return _project_convert(phase, max_grayscale=max_grayscale)
    except ImportError:  # pragma: no cover - project package always present in repo
        logger.warning("ao_shaping package unavailable; using local grayscale fallback")
        mod = np.mod(np.asarray(phase, dtype=np.float32), 2.0 * np.pi)
        gray = (mod / (2.0 * np.pi)) * float(max_grayscale)
        return np.clip(gray, 0.0, float(max_grayscale)).astype(np.uint16)


def phase_to_slm_panel(
    phase: np.ndarray,
    config: SLMPanelConfig | None = None,
) -> np.ndarray:
    """Embed a square phase map into the project SLM panel (radians, raw).

    The phase is resized to the pupil bounding square (diameter ``2*radius``)
    and placed at the frozen pupil centre; pixels outside the circular pupil
    are set to 0. Panels that already match the requested shape are returned
    unchanged (masking is the caller's responsibility in that case).

    Args:
        phase: 2-D phase map in radians.
        config: SLM panel / pupil geometry; defaults to :class:`SLMPanelConfig`.

    Returns:
        ``float32`` panel array of shape ``(height, width)`` in radians.
    """
    cfg = config or SLMPanelConfig()
    arr = validate_phase(phase)
    if arr.shape == (cfg.height, cfg.width):
        return arr.copy()

    diameter = int(round(2.0 * cfg.pupil_radius))
    if diameter <= 0:
        raise ValueError("pupil_radius must be positive")

    if arr.shape != (diameter, diameter):
        try:
            from skimage.transform import resize  # noqa: PLC0415

            resized = resize(
                arr.astype(np.float64),
                (diameter, diameter),
                order=1,
                mode="constant",
                cval=0.0,
                anti_aliasing=True,
                preserve_range=True,
            )
            arr = resized.astype(np.float32)
        except ImportError:  # pragma: no cover
            arr = np.kron(
                arr,
                np.ones((1, 1), dtype=np.float32),
            )

    panel = np.zeros((cfg.height, cfg.width), dtype=np.float32)
    cy, cx = cfg.pupil_center_y, cfg.pupil_center_x
    y0 = int(round(cy - diameter / 2.0))
    x0 = int(round(cx - diameter / 2.0))
    # Guard against rounding placing part of the box outside the panel.
    if y0 < 0 or x0 < 0 or y0 + diameter > cfg.height or x0 + diameter > cfg.width:
        raise ValueError(
            f"pupil box diameter={diameter} at centre ({cy}, {cx}) exceeds panel"
        )
    yy, xx = np.mgrid[0:diameter, 0:diameter]
    mask = (yy - (diameter - 1) / 2.0) ** 2 + (xx - (diameter - 1) / 2.0) ** 2 <= (
        cfg.pupil_radius
    ) ** 2
    patch = np.where(mask, arr, 0.0).astype(np.float32)
    panel[y0 : y0 + diameter, x0 : x0 + diameter] = patch
    return panel


def read_phasegan_h5(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a PhaseGAN ``.h5`` file into ``(intensity, phase_rad)``.

    Args:
        path: Path to an upstream PhaseGAN sample file.

    Returns:
        ``intensity`` float32 ``(256, 256)`` and wrapped phase ``atan2(imag, real)``.
    """
    import h5py  # noqa: PLC0415

    with h5py.File(path, "r") as handle:
        group = handle["ph"]
        real = np.asarray(group["real"][:], dtype=np.float32)
        imag = np.asarray(group["imag"][:], dtype=np.float32)
        intensity = np.asarray(group["intensity"][:], dtype=np.float32)
    phase = np.arctan2(imag, real)
    return intensity, phase


def phase_is_valid(phase: np.ndarray) -> bool:
    """Return True when ``phase`` is a finite 2-D array inside ``[-pi, pi]``."""
    arr = np.asarray(phase)
    return bool(
        arr.ndim == 2
        and arr.size > 0
        and np.all(np.isfinite(arr))
        and np.min(arr) >= -np.pi - 1e-5
        and np.max(arr) <= np.pi + 1e-5
    )
