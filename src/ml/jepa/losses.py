"""Frame-scale and loss helpers shared by the offline JEPA experiment.

The one definition of the reliability scale lives here so the environment
(``ml.jepa.bench.task_a``) and the metrics module
(``ml.jepa.bench.eval``) cannot drift apart.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def reliability_sigma(frames: Tensor) -> Tensor:
    """Per-frame reliability scale ``sqrt(mean(I**2) * n_px)``.

    A frame carrying the same share in every pixel sits at 1.0 after unit-sum
    normalisation; concentration raises it.  Arms divide a truth distance by
    this quantity so residuals are compared against how much information the
    frame actually carries.
    """
    if frames.ndim == 3:
        frames = frames.unsqueeze(1)
    n_px = frames.shape[-1] * frames.shape[-2]
    return frames.pow(2).flatten(1).mean(dim=1).clamp_min(1e-24).sqrt() * math.sqrt(n_px)
