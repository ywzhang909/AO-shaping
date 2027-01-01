"""Shaping metrics and the reliability index, both shared by every arm.

The metric functions are thin call-throughs to the frozen implementations:
``ml.zernike.metrics.roi_shape_terms`` / ``per_sample_beam_metrics`` for the
protocol metrics and ``ml.sim2f.losses`` for the training-side loss.  Nothing
here redefines a metric.

The reliability index is the one hardware-derived quantity the JEPA branch
needs, and it is *formation physics*, not a fit to measured data: a capture is
reliable when the recorder's CLIP is active and irrelevant when only shot noise
(a Poisson excitation) blurs the frame.  The Poisson excitation is subtractive,
so for a near-SLM interferogram the reliability of the recorded frame
``I = 1 + (m/2) * eps * cos(psi)`` is

    sigma_rel**2 = ((snr * eps)**2 + 2 * f^2) / (2 * f**2)
    sigma_rel    = sqrt(1 + 0.5 * (snr * eps / f)**2) / sqrt(2)

with ``snr`` the SNR of the recorded image, ``eps`` the observable contrast and
``f = 1/dsqrt`` the fraction of the FFT spectrum the object occupies.  Quoted as
``sigma * sqrt(2)`` (i.e. relative to the shot-noise-only floor) it reads
``sqrt(1 + 0.5 * (snr*eps/f)**2)`` -- exactly 1 for a meaningless pattern,
4.58 for a clean binary one.  We use the per-frame version with
``eps = 1/sqrt(n_px)`` and ``snr = 1/sigma`` of the frame; both reduce to the
same information content when centred, which keeps the index scale-free across
targets of different size.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from ml.jepa.losses import reliability_sigma as _reliability_sigma


def reliability_sigma(frames: Tensor) -> Tensor:
    """Per-frame reliability scale ``sqrt(mean(I**2) / n_px)``.

    A uniform frame -- every pixel carrying the same share of the total -- sits
    at 1.0; a frame that concentrates its energy into a few pixels returns the
    fraction of the field it occupies.  Arms divide their truth distance by this
    quantity so that "how wrong" is measured against "how much information the
    frame actually carries", which is what makes a residual PIB of 0.2 mean
    different things on a clean square and on a pure speckle field.
    """
    return _reliability_sigma(frames)


def reliability_index(residual: float, sigma: float) -> float:
    """Dimensionless "information used" index; ``None``-safe for degenerate frames."""
    if sigma <= 0.0:
        return float("nan")
    return float(residual) / float(sigma)


#: Frozen metric column order for task A (protocol §3.3 plus diagnostics).
TASK_A_METRICS: tuple[str, ...] = (
    "pib_term",
    "uniformity",
    "shape_sum",
    "target_shape_sum",
    "shape_sum_delta",
    "correlation",
    "efficiency",
    "centroid_offset_px",
    "spot_diameter_ratio",
    "peak_ratio",
)


def task_a_row(frame: np.ndarray, scenario: Any) -> dict[str, float]:
    """Score one far-field frame against one scenario, in the frozen order."""
    from ml.zernike.metrics import per_sample_beam_metrics, roi_shape_terms

    frame = np.asarray(frame, dtype=np.float64)
    target = np.asarray(scenario.target, dtype=np.float64)
    roi = scenario.roi
    row = roi_shape_terms(
        frame,
        target,
        center=tuple(roi["center"]),
        size=float(roi["size"]),
        aspect_ratio=float(roi["aspect_ratio"]),
        shape=str(roi["shape"]),
    )
    row.update(per_sample_beam_metrics(frame, target))
    return {k: float(row[k]) for k in TASK_A_METRICS}


def truth_ratio(candidate: Tensor, label: Tensor) -> Tensor:
    """Unit-sum intensity L1 between a candidate and a label (the teacher's own term)."""
    c = candidate.float()
    t = label.to(dtype=c.dtype, device=c.device).float()
    c = c / c.flatten(1).sum(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
    t = t / t.flatten(1).sum(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
    return (c - t).abs().flatten(1).sum(dim=1)
