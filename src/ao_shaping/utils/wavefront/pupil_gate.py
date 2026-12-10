"""Pupil gate: stop commanding phase outside the *illuminated* pupil.

Why
---
:class:`~ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity.
FrozenDefocusForward` models the beam as a Gaussian amplitude over the whole
1920x1200 panel (``amplitude_center=[957.35, 598.59]``,
``amplitude_width=[424.77, 284.49]``). The bench does not illuminate the panel
that way: the lit footprint is a hard-edged disc of radius ~262 px centred at
panel (1050, 712.5) (half-plane boundary sweep, 2026-12-02 and 2026-12-08).

Outside that disc a commanded phase is attached to *no* light, so it can only
send the zero-order somewhere the model never sees; inside it the phase is the
one the model was trained on. The consequence measured on the 20261128 pilot:
the model predicted EE_ROI 0.10-0.13 where the bench measured 0.26-0.32.

What it does
------------
The gate is a post-processing step on the *commanded* phase, so it sits on top of
the frozen forward model and never adds an FFT:

``phi_out = wrap(phi * gate + (1 - gate) * piston)``

* inside the disc the command is untouched;
* outside it the panel is driven to a uniform ``piston`` (default ``0`` gray,
  i.e. the flat phase), which is what a *nothing-commanded* panel already does.

Wrapping is the physical action of the device (a 2*pi piston is the same phase),
so ``wrap`` is applied unconditionally and keeps the command inside the driver's
``[0, 2*pi)`` range.

The mask is a hard-edged disc by construction -- that is what the boundary sweep
measures. A soft edge is available (``edge_taper_px``) only to record that the
pupil's own edge is not infinitely sharp; the measured fall width is one scan
step (30-37.5 px on the 2026-12-02 sweep), so anything smaller is inside noise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ao_shaping.utils.slm.bench_constants import SLM_PANEL_H, SLM_PANEL_W
from ao_shaping.utils.wavefront.phase_unwrap import wrap

#: Default pupil centre in panel px (x, y): the 2026-12-02 sweep centre, unchanged
#: by the 2026-12-08 re-measurement (see report/shape_trials/pupil_extent_20261202).
DEFAULT_PUPIL_CENTRE_PX = (1050.0, 712.5)
#: Default pupil radius in panel px (2026-12-02 sweep: x 270, y 262, smaller axis).
DEFAULT_PUPIL_RADIUS_PX = 262.0
#: Illumination ceiling of the model's control grid, in panel px from the top:
#: rows below it can never carry light (see ``defocus_forward_core.panel_grid``).
PANEL_ROW_CEILING_PX = 1200.0


@dataclass(frozen=True)
class PupilGate:
    """A hard-edged illuminated-pupil mask in panel pixels."""

    centre_xy_px: tuple[float, float] = DEFAULT_PUPIL_CENTRE_PX
    radius_px: float = DEFAULT_PUPIL_RADIUS_PX
    panel_shape: tuple[int, int] = (SLM_PANEL_H, SLM_PANEL_W)

    def __post_init__(self) -> None:
        if not np.isfinite(self.radius_px) or self.radius_px <= 0:
            raise ValueError(f"radius_px must be finite and > 0, got {self.radius_px!r}")
        if len(self.centre_xy_px) != 2 or not np.isfinite(self.centre_xy_px).all():
            raise ValueError(f"centre_xy_px must be a finite (x, y) pair, got {self.centre_xy_px!r}")
        if len(self.panel_shape) != 2 or min(self.panel_shape) <= 0:
            raise ValueError(f"panel_shape must be (h, w) > 0, got {self.panel_shape!r}")

    def mask(self) -> npt.NDArray[np.bool_]:
        """``(h, w)`` boolean mask, ``True`` inside the illuminated disc."""
        h, w = self.panel_shape
        yy, xx = np.mgrid[0:h, 0:w]
        return np.hypot(xx - self.centre_xy_px[0], yy - self.centre_xy_px[1]) <= self.radius_px

    def area_fraction(self) -> float:
        """Fraction of the panel the gate lets the command through."""
        return float(self.mask().mean())

    def apply(
        self, phase_rad: npt.NDArray[np.floating], *, piston_rad: float = 0.0
    ) -> npt.NDArray[np.float64]:
        """Wrap ``phase_rad`` and replace everything outside the pupil by ``piston_rad``."""
        phase = np.asarray(phase_rad, dtype=np.float64)
        if phase.shape != tuple(self.panel_shape):
            raise ValueError(
                f"phase shape {phase.shape} does not match panel {self.panel_shape}"
            )
        gated = np.where(self.mask(), phase, float(piston_rad))
        return np.asarray(wrap(gated), dtype=np.float64)

    # -- control-grid adapter ---------------------------------------------------
    def grid_mask(self, panel_x, panel_y):
        """The same disc, rasterised on the forward model's control grid.

        Grid node ``(r, c)`` sits at panel px ``(c * pitch, r * pitch)`` -- the
        convention :func:`~ao_shaping.algorithm.signal_processing.defocus_forward_core.panel_grid`
        applies to the illumination amplitude -- so the gate is a plain
        ``radius <= self.radius_px`` test on those coordinates.  The disc keeps
        ``2 * radius / pitch ~= 52`` nodes across, so the pupil is resolved on the
        grid instead of being squeezed into one edge sample.
        """
        return ((panel_x - self.centre_xy_px[0]) ** 2
                + (panel_y - self.centre_xy_px[1]) ** 2 <= self.radius_px ** 2)

    def total_phase_grid(self, torch, total, panel_x, panel_y, grid_size: int):
        """Gate a panel-space command as it is read on the model's control grid.

        The command must be in panel *array* coordinates: after
        :func:`~ao_shaping.algorithm.signal_processing.defocus_forward_core.apply_command_panel_layout`
        both supported layouts leave one command value per grid node, so the node
        owns the value it already holds -- this method only multiplies by the disc
        and does **no** resampling of the light (no FFT, no new propagation):

        * inside the pupil the commanded phase goes through unchanged;
        * outside it the command is dropped, which sends that light to the zero
          order exactly as an un-illuminated panel region does.
        """
        grid = total
        while grid.dim() > 2:
            grid = grid[0]
        if grid.shape != (int(grid_size), int(grid_size)):
            raise ValueError(
                f"command {tuple(grid.shape)} does not sit on the grid {(int(grid_size),) * 2}")
        return grid * self.grid_mask(panel_x, panel_y).to(grid.dtype)

    # -- how much command the gate throws away ----------------------------------


@dataclass(frozen=True)
class PupilResidual:
    """How much of a command the gate discards, and where.

    ``phase_energy_inside_rad2`` / ``phase_energy_outside_rad2`` are the
    summed-squared wrapped phase over the two regions (the flux-weighted energy
    ledger for the record: pupil fraction ``inside / (inside + outside)``
    <=> 1 - ``discarded_fraction`` when the sum is nonzero).  The RMS fields
    normalize by pixel count and remain the primary fit criterion.
    """

    phase_rms_inside_rad: float
    phase_rms_outside_rad: float
    wrapped_inside_rad: npt.NDArray[np.float64]
    wrapped_outside_rad: npt.NDArray[np.float64]
    discarded_fraction: float
    phase_energy_inside_rad2: float = 0.0
    phase_energy_outside_rad2: float = 0.0


def pupil_residual(
    phase_rad: npt.NDArray[np.floating], gate: PupilGate, *, piston_rad: float = 0.0
) -> PupilResidual:
    """Split a command into the part the gate keeps and the part it discards.

    ``wrapped_*`` are already wrapped, so adding the outside part back to the
    gated command recovers the original piston-referenced command exactly.
    """
    phase = np.asarray(phase_rad, dtype=np.float64)
    if phase.shape != tuple(gate.panel_shape):
        raise ValueError(f"phase shape {phase.shape} does not match panel {gate.panel_shape}")
    mask = gate.mask()
    wrapped = np.asarray(wrap(phase - float(piston_rad)), dtype=np.float64)
    inside = np.where(mask, wrapped, 0.0)
    outside = np.where(mask, 0.0, wrapped)
    energy_in = float(np.sum(inside ** 2))
    energy_out = float(np.sum(outside ** 2))
    total = energy_in + energy_out
    return PupilResidual(
        phase_rms_inside_rad=float(np.sqrt(energy_in / max(int(mask.sum()), 1))),
        phase_rms_outside_rad=float(np.sqrt(energy_out / max(int((~mask).sum()), 1))),
        wrapped_inside_rad=inside,
        wrapped_outside_rad=outside,
        discarded_fraction=0.0 if total <= 0 else energy_out / total,
        phase_energy_inside_rad2=energy_in,
        phase_energy_outside_rad2=energy_out,
    )
