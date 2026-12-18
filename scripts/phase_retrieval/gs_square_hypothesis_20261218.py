"""GS square shaping panels under a **hypothesis** zero-order delay.

Why this panel exists
---------------------
The 2026-12-18 ``zerosquare`` panel lowered the on-axis peak 2712 -> 426 but left
the bright-pixel bounding box where it was (y 1132..1188 vs 1132..1180), so the
energy that left the peak still sits inside the pupil footprint. That is the old
"light not carried away from the zero order" failure, and on this bench it has a
plausible mechanism: a phase that does not separate the zero order leaves the
unmodulated core where the target is.

This panel attacks the same question with two changes, and states which facts it
rests on:

1. **Constant phase over the pupil.** A constant phase ``zero_delay_rad`` on a
   pupil of diameter ``D`` shifts its far field by ``Δx = f λ φ / (2π D)``. The
   bench mapping is ``f λ / (2π D · Δ_panel) = S / 2π`` camera px per radian,
   with ``S = 7739`` camera px per grating period (the 12-03 ramp sweep), so
   ``π`` moves the spot by ``S/2 = 3870`` camera px — far outside the camera.
   Two consequences follow, and this panel checks the first: the spot must
   **disappear** from its old place.
2. **Off-axis square.** The GS target is displaced from the axis, in camera
   pixels, converted to grid cells with the measured panel-to-camera scale.

What this rests on and what it does not
---------------------------------------
The delay law and ``S`` are measured (``data/model_in_loop_hw_shortloop_20261203/
bench_geometry.json``: ``S``, ``spot_fwhm_camera_px = 15.5``). The pupil footprint
used to cut the phase is the **frozen, disputed** geometry (centre (1050.0, 712.5),
radius 262.0): the 2026-12-16/17 knife-edge evidence puts the real pupil near
R 235, centre ~(1016-1038, ~700-718), so part of this phase may land on glass
outside the beam. The record says so in ``geometry_hypothesis``. Nothing here is a
shaping-quality claim: spot displacement and disappearance are structure, not
uniformity.

Usage
-----
Built by ``panel_atomic_capture_20261218.py --panel gssquare``; the panel is
reproducible from the constants returned in ``meta``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Measured far-field scale: camera px displaced by a one-panel-pixel grating
#: period (12-03 ramp sweep, axis y).
CAM_PX_PER_PERIOD = 7739.0
#: Panel px per grating period along the steering axis: 1024 (the GS grid side),
#: not 1. One panel pixel of a grating is a **spatial frequency**, not a period,
#: and with a period this long the delay is millimetres, not "3870 px".
GRATING_PERIOD_PANEL_PX = 1024.0
#: Camera px of displacement per radian of constant pupil phase: ``S / 2π``
#: where ``S`` is the ``1/period`` slope, i.e. the linear tilt response.
CAM_PX_PER_RAD = CAM_PX_PER_PERIOD / (2.0 * np.pi)
#: Panel px per camera px: a target given in steering cells becomes panel px by
#: ``period/(2π S)``. The control grid spans the pupil box in ``grid`` cells, so
#: the constant is grid-relative as well and is carried in ``meta``.


def _target_grid(
    grid: int, radius_px: float, side_px: float, offset_px: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Aperture mask, target mask, and the mapping constants between the two planes.

    The spacing of the target pattern is not the pupil spacing: a grating of one
    panel pixel displaces the field by ``S`` camera px, so along a steering
    direction the cell is ``2*radius/grid * S`` camera px, not ``2*radius/grid``.
    The target is therefore built in steering units (10 cells ≈ 671 camera px, a
    third of a period), and the record says which units were used.
    """
    y, x = np.mgrid[0:grid, 0:grid].astype(np.float64)
    c = (grid - 1) / 2.0
    panel_cell = 2.0 * float(radius_px) / grid
    steering_cell_cam = panel_cell * CAM_PX_PER_PERIOD / GRATING_PERIOD_PANEL_PX
    aperture = np.hypot(x - c, y - c) * panel_cell <= float(radius_px)
    half = max(float(side_px) / 2.0, 0.5)
    dx, dy = float(offset_px[0]), float(offset_px[1])
    target = (np.abs(x - c - dx) <= half) & (np.abs(y - c - dy) <= half)
    target = target.astype(np.float64) * aperture
    if target.sum() < 4:
        raise ValueError(
            f"target covers {int(target.sum())} cells: side {side_px} or offset "
            f"{offset_px} steering cells is too small for grid {grid}"
        )
    return (
        aperture,
        target,
        {
            "target_units": "steering cells (one cell = one panel px of ramp)",
            "target_side_steering_px": 2.0 * half,
            "offset_steering_px": [dx, dy],
            "steering_cell_camera_px": steering_cell_cam,
            "target_side_equiv_camera_px": 2.0 * half * steering_cell_cam,
        },
    )


def gs_square_panel(
    *,
    grid: int = 512,
    radius_px: float = 262.0,
    side_px: float = 10.0,
    offset_px: tuple[float, float] = (0.0, 0.0),
    zero_delay_rad: float = float(np.pi),
    n_iters: int = 200,
    seed: int = 7,
) -> tuple[np.ndarray, dict[str, Any]]:
    """GS phase for a square target, plus a constant zero-order delay.

    Args:
        grid: control grid side (power of two; resampled to the pupil box by
            ``phase_to_slm_panel``).
        radius_px: pupil radius in panel px, used for the aperture and the pitch.
        side_px: target square side in **steering cells** (one cell = one panel
            px of ramp), the units in which ``f/(d)`` maps to camera px; the
            record also gives the equivalent in camera px.
        offset_px: target centre offset from the optical axis, steering cells.
            It cannot separate the spot from the zero order because steering is
            periodic (one cell = a full 7739-camera-px period); the constant delay
            is what displaces the spot, so the default is on-axis.
        zero_delay_rad: constant phase over the pupil; ``π`` moves the spot by
            ``S/2`` = 3870 camera px, i.e. off the camera.
        n_iters: GS iterations (error-reducing, then HIO blend).
        seed: RNG seed for the initial phase.

    Returns:
        ``(phase_rad, meta)``: ``phase_rad`` is a ``float32`` ``grid x grid``
        array, 0 outside the aperture; ``meta`` carries every constant needed to
        rebuild it.
    """
    aperture, target, geom = _target_grid(grid, radius_px, side_px, offset_px)

    rng = np.random.default_rng(seed)
    amp_source = aperture.astype(np.float64)
    amp_target = np.sqrt(target / target.max())
    phase = rng.uniform(-np.pi, np.pi, (grid, grid))
    past = np.zeros_like(phase)
    for it in range(n_iters):
        field = amp_source * np.exp(1j * phase)
        ff = np.fft.fftshift(np.fft.fft2(field))
        ff = amp_target * np.exp(1j * np.angle(ff))
        near = np.fft.ifft2(np.fft.ifftshift(ff))
        new = np.angle(near)
        new = np.where(aperture, new, 0.0)
        phase = (
            new
            if it < n_iters // 2
            else np.angle(np.exp(1j * (new + 0.6 * (past - new))))
        )
        past = new
    phase = np.where(aperture, phase + zero_delay_rad, 0.0)
    phase = np.angle(np.exp(1j * phase))  # keep in (-π, π] before 2π -> gray

    return phase.astype(np.float32), {
        "grid": grid,
        "pupil_radius_px": radius_px,
        "side_px": side_px,
        **geom,
        "offset_px": list(geom["offset_steering_px"]),
        "zero_delay_rad": zero_delay_rad,
        "zero_delay_cam_px": zero_delay_rad * CAM_PX_PER_RAD,
        "cam_px_per_period": CAM_PX_PER_PERIOD,
        "grating_period_panel_px": GRATING_PERIOD_PANEL_PX,
        "n_iters": n_iters,
        "seed": seed,
        "aperture": "frozen pupil disc, windowed by the box",
        "design_is_surrogate": False,
        "target": "square + constant pupil delay (zero order displaced)",
        "geometry_hypothesis": (
            "pupil centre/radius are the frozen (1050.0, 712.5)/262.0 which the "
            "2026-12-16/17 knife-edge evidence disputes (R ~235, centre ~(1016, "
            "718)); the phase may partly land outside the real beam"
        ),
        "phase_min": float(phase.min()),
        "phase_max": float(phase.max()),
    }
