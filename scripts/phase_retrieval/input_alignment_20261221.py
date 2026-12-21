"""Input-domain alignment for feeding real bench far fields to the frozen models.

Why this module exists
----------------------
The frozen ``fourier_gsnet`` model was certified on PhaseGAN far-field maps whose
global mean is ``0.81`` and whose peak/mean ratio is about ``2.47``. A real bench
frame is a camera image: a constant pedestal (median about 15 counts), a peak on
the order of a few thousand counts and a peak/mean ratio on the order of 10^2.
Feeding that map to the model puts the whole measurement outside the input domain
the network ever saw, so a poor phase estimate cannot be attributed to the
algorithm. This module defines the *only* transformation used here to move a
measured far field into the training domain, and records every parameter it used.

What is (and is not) changed
----------------------------
``normalise_intensity`` in ``bench_recover_analysis_20261220.py`` (divide by the
global maximum) is **untouched**; the frozen analysis keeps producing its
published numbers. This module is additive:

* :func:`subtract_pedestal` -- 扣台基. Uses a black-reference frame, not the
  frame's own median: on these captures the dark-reference pedestal is
  ``15.0`` counts while an individual frame's median can sit at the same value
  only because the pedestal dominates it, so the reference is the physical
  measurement of the offset. The residual is clipped at zero.
* :func:`domain_scale` -- affine map into ``[domain_min, domain_max]`` with a
  per-frame *linear* gain ``alpha`` and offset ``beta``; ``alpha`` has no
  exponent, so the map is a pure intensity gain, not a gamma stretch.
* :func:`pupil_gate` -- zero everything outside a disk. The frozen SLM puts phase
  only inside the pupil; light that reaches the sensor from outside it is not
  modulated and cannot carry the probe phase.
* :func:`align_far_field` -- the pipeline ``pedestal -> scale -> gate`` (each
  stage can be switched off), returning the aligned map plus the parameters, the
  black-reference mean and a SHA256 of the aligned array so every reported
  number can be reproduced bit for bit.

Absolute level matters to the upstream network
----------------------------------------------
``FourierGSNetAdapter`` builds ``source_amp = sqrt(gs_intensity_init)`` for an
unknown source, and the reference build samples ``gs_intensity_init`` uniformly
in ``[0, 2)``, i.e. a source amplitude of order one. The measurement enters
``FFT_layer`` as ``Fourier_amp = sqrt(Fourier_intensity)``, so the *scale* of the
far field selects the operating point of the pupil clamp
``clamp(|pupil_field|^2, 0, 2)``. Mapping to ``[0, 1]`` -- the convention the
PhaseGAN data uses -- is therefore what makes the clamp behave as in training.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

#: Training-domain intensity range the PhaseGAN far fields live in.
DOMAIN_MIN = 0.0
DOMAIN_MAX = 1.0

#: Default pupil gate radius as a fraction of the model grid side.
#:
#: The frozen probes occupy ``PUPIL_FRAC = 0.5`` of the grid radius, so the disk
#: of radius ``0.5 * grid`` on the model grid is the illuminated region. A bench
#: crop is centred on the optical axis and its scale is set by ``crop_side``; with
#: the frozen ``crop_side = 1944`` the far-field illumination of one probe fills
#: a comparable fraction of the crop, so the same fraction is the neutral choice.
PUPIL_GATE_FRAC = 0.5

Stage = Literal["pedestal", "scale", "gate"]

#: Canonical ablation order: status quo -> scale -> pedestal -> pupil gate.
STATUS_QUO: tuple[Stage, ...] = ()
ABLATION_STEPS: tuple[tuple[Stage, ...], ...] = (
    STATUS_QUO,
    ("scale",),
    ("scale", "pedestal"),
    ("scale", "pedestal", "gate"),
)


def sha256_array(array: np.ndarray) -> str:
    """Content hash of an array, identical to ``frozen_probe_phases.sha256_array``."""
    arr = np.ascontiguousarray(array)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _as_frame(array: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr.astype(np.float64)


def subtract_pedestal(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """扣台基: subtract the black-reference frame and clip negatives at zero.

    Args:
        frame: measured far field (any non-negative counts scale).
        background: black-reference frame with the same shape (SLM at zero).

    Returns:
        ``float32`` residual in counts, ``max(frame - background, 0)``.

    Raises:
        ValueError: shape mismatch or non-finite input.
    """
    f = _as_frame(frame, "frame")
    b = _as_frame(background, "background")
    if f.shape != b.shape:
        raise ValueError(f"frame and background shapes differ: {f.shape} vs {b.shape}")
    return np.clip(f - b, 0.0, None).astype(np.float32)


def domain_scale(
    intensity: np.ndarray,
    *,
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
) -> tuple[np.ndarray, dict[str, float]]:
    """Affine map of a non-negative map onto ``[domain_min, domain_max]``.

    ``alpha`` and ``beta`` are derived from the map's own min and max, so the map
    is a pure gain (no exponent) and is applied to the **whole** frame, not the
    pupil only: gating before scaling would make the gate radius depend on the
    intensity scale.

    Returns:
        ``(scaled float32 array, {"alpha", "beta", "src_min", "src_max"})``.

    Raises:
        ValueError: non-square, non-finite, negative, or constant input.
    """
    arr = _as_frame(intensity, "intensity")
    if np.any(arr < 0.0):
        raise ValueError("intensity must be non-negative before domain scaling")
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo <= 0.0:
        raise ValueError("cannot domain-scale a constant map")
    alpha = (float(domain_max) - float(domain_min)) / (hi - lo)
    beta = float(domain_min) - alpha * lo
    scaled = (arr * alpha + beta).astype(np.float32)
    return scaled, {
        "alpha": float(alpha),
        "beta": float(beta),
        "src_min": lo,
        "src_max": hi,
    }


def pupil_disk(shape: tuple[int, int], radius_frac: float = PUPIL_GATE_FRAC) -> np.ndarray:
    """Centred disk mask with radius ``radius_frac * min(shape)``."""
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"invalid shape {shape}")
    if not 0.0 < float(radius_frac) <= 0.5:
        raise ValueError(f"radius_frac must be in (0, 0.5], got {radius_frac}")
    h, w = int(shape[0]), int(shape[1])
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.meshgrid(np.arange(h) - cy, np.arange(w) - cx, indexing="ij")
    r = np.sqrt(xx**2 + yy**2)
    return r <= float(radius_frac) * min(h, w)


def pupil_gate(
    intensity: np.ndarray, *, radius_frac: float = PUPIL_GATE_FRAC
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero every pixel outside the centred pupil disk.

    Returns:
        ``(gated float32 array, {"radius_frac", "radius_px", "pupil_px", "energy_retained"})``
        where ``energy_retained`` is the share of the input energy inside the disk.
    """
    arr = _as_frame(intensity, "intensity")
    disk = pupil_disk(arr.shape, radius_frac)
    gated = np.where(disk, arr, 0.0).astype(np.float32)
    total = float(arr.sum())
    inside = float(arr[disk].sum())
    return gated, {
        "radius_frac": float(radius_frac),
        "radius_px": float(radius_frac) * min(arr.shape),
        "pupil_px": int(np.count_nonzero(disk)),
        "energy_retained": (inside / total) if total > 0.0 else 0.0,
    }


@dataclass(frozen=True)
class AlignmentResult:
    """Aligned map plus every parameter needed to reproduce it."""

    array: np.ndarray
    steps: tuple[Stage, ...]
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return sha256_array(self.array)

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": list(self.steps),
            "params": dict(self.params),
            "sha256": self.sha256,
            "shape": list(self.array.shape),
            "dtype": str(self.array.dtype),
            "min": float(self.array.min()),
            "max": float(self.array.max()),
            "mean": float(self.array.mean()),
            "peak_over_mean": (
                float(self.array.max() / self.array.mean())
                if self.array.mean() > 0.0
                else None
            ),
        }


def align_far_field(
    frame: np.ndarray,
    *,
    background: np.ndarray | None = None,
    steps: tuple[Stage, ...] = ("scale", "pedestal", "gate"),
    domain_min: float = DOMAIN_MIN,
    domain_max: float = DOMAIN_MAX,
    radius_frac: float = PUPIL_GATE_FRAC,
) -> AlignmentResult:
    """Run the alignment pipeline and record every parameter it used.

    Args:
        frame: measured far field, raw counts.
        background: black-reference frame; required when ``"pedestal"`` is in
            ``steps``.
        steps: any subset of ``("pedestal", "scale", "gate")``; order of
            execution is fixed to pedestal -> scale -> gate regardless of the
            order given, so ``("scale", "pedestal")`` and ``("pedestal",
            "scale")`` describe the same map.
        domain_min/domain_max: training-domain intensity bounds.
        radius_frac: pupil gate radius, as a fraction of the grid side.
    """
    unknown = [s for s in steps if s not in ("pedestal", "scale", "gate")]
    if unknown:
        raise ValueError(f"unknown alignment steps: {unknown}")
    canonical = tuple(s for s in ("pedestal", "scale", "gate") if s in steps)
    params: dict[str, Any] = {"domain": [float(domain_min), float(domain_max)]}
    work = _as_frame(frame, "frame").astype(np.float32)
    params["input"] = {
        "min": float(work.min()),
        "max": float(work.max()),
        "mean": float(work.mean()),
    }
    if "pedestal" in canonical:
        if background is None:
            raise ValueError("step 'pedestal' needs a black-reference background frame")
        bg = _as_frame(background, "background")
        if bg.shape != work.shape:
            raise ValueError(f"background shape {bg.shape} != frame shape {work.shape}")
        params["background_mean"] = float(bg.mean())
        params["background_median"] = float(np.median(bg))
        work = subtract_pedestal(work, bg)
    if "scale" in canonical:
        work, scale_params = domain_scale(work, domain_min=domain_min, domain_max=domain_max)
        params["scale"] = scale_params
    if "gate" in canonical:
        work, gate_params = pupil_gate(work, radius_frac=radius_frac)
        params["gate"] = gate_params
    return AlignmentResult(array=work, steps=canonical, params=params)
