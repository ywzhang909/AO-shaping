"""Objective / metric computations on CCD frames.

Part of the :mod:`ao_shaping.utils.image.target` package (split by type).
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from loguru import logger

from ao_shaping.utils.image.exposure_fusion import _gaussian_kernel_1d
from ao_shaping.utils.image.ranks import NDIM_SINGLE_CHANNEL
from ao_shaping.utils.image.target.patterns import TargetShape, create_target_shape

__all__ = [
    "DIFFERENTIABLE_SHAPE_CHOICES",
    "LOGGRAD_EPS",
    "LOGGRAD_SIGMA",
    "POLYGON_SHAPE_CHOICES",
    "SHAPE_STAGE_WEIGHTS",
    "TARGET_SHAPE_CHOICES",
    "TargetShape",
    "log_gradient_difference_from_fields",
    "log_gradient_difference_metric",
    "log_gradient_field",
    "pearson_shape_metric",
    "rmse_out_metric",
    "rmse_shape_metric",
    "rms_pib_terms",
    "roi_energy_loss",
    "roi_pib_metric",
    "shape_metric",
    "shape_stage",
    "shape_stage_from_energy",
    "shape_tile_coverage",
    "spot_waist_sigma",
    "target_shape_roi",
]

#: Every target shape the closed-loop chain accepts -- the **single vocabulary**
#: (issue #199 P1). It mirrors :data:`ao_shaping.utils.image.target.patterns.
#: TargetShape` one-for-one (the rasteriser's full support set), so any name here
#: is guaranteed to rasterise. Domain subsets are *views* of this tuple, never
#: private copies:
#:
#: * :data:`POLYGON_SHAPE_CHOICES` -- the polygon family of the physical-forward
#:   transfer tooling (seed captures / blur calibration / capability reports);
#: * :data:`DIFFERENTIABLE_SHAPE_CHOICES` -- the shapes
#:   :func:`ao_shaping.algorithm.signal_processing.differentiable_shaping.
#:   create_target_mask` maps onto its geometry kwargs.
#:
#: ``"spot"`` is the documented alias of ``"circle"`` (focused disk); it stays in
#: the vocabulary because the differentiable family has always accepted it.
TARGET_SHAPE_CHOICES: tuple[str, ...] = (
    "circle",
    "square",
    "rectangle",
    "annular",
    "grid",
    "cross",
    "gaussian",
    "pentagon",
    "triangle",
    "star",
    "spot",
    "airy",
)

#: Polygon family accepted by the physical-forward transfer tooling. Subset view
#: of :data:`TARGET_SHAPE_CHOICES` (order preserved); the single source for
#: ``utils.image.target.masks`` / transfer CLI choices / blur calibration.
POLYGON_SHAPE_CHOICES: tuple[str, ...] = tuple(
    s for s in TARGET_SHAPE_CHOICES if s in {"square", "rectangle", "triangle", "star"}
)

#: Shapes accepted by ``differentiable_shaping.create_target_mask`` (its
#: parameter mapping only covers these). Subset view of
#: :data:`TARGET_SHAPE_CHOICES`; also the end-to-end supported set of the
#: model-in-loop chain (``slm_model_in_loop`` scores non-square targets through
#: that factory).
DIFFERENTIABLE_SHAPE_CHOICES: tuple[str, ...] = tuple(
    s
    for s in TARGET_SHAPE_CHOICES
    if s in {"square", "rectangle", "triangle", "star", "circle", "gaussian", "spot"}
)

#: The polygon family **plus the uniform disc and the diffraction-limited
#: spot** -- the shape set the physical-forward transfer tooling can seed and
#: validate (transfer CLI choices, the shape-general non-GS back-projection
#: seed). Subset view of :data:`TARGET_SHAPE_CHOICES` (order preserved). Neither
#: the disc nor the Airy pattern is a polygon, so neither is in
#: :data:`POLYGON_SHAPE_CHOICES`; both are target rasters
#: (``create_target_shape``) rather than polygon masks (``target.masks``),
#: which is why the mask family stays polygon-only.
TRANSFER_SHAPE_CHOICES: tuple[str, ...] = tuple(
    s
    for s in TARGET_SHAPE_CHOICES
    if s in {"square", "rectangle", "triangle", "star", "circle", "airy"}
)

# The views above must never drift out of the canonical vocabulary.
assert set(POLYGON_SHAPE_CHOICES) <= set(TARGET_SHAPE_CHOICES)
assert set(DIFFERENTIABLE_SHAPE_CHOICES) <= set(TARGET_SHAPE_CHOICES)
assert set(TRANSFER_SHAPE_CHOICES) <= set(TARGET_SHAPE_CHOICES)


def target_shape_roi(
    image_shape: tuple[int, int],
    center: tuple[float, float],
    shape: str,
    size: float,
    aspect_ratio: float = 4.0 / 3.0,
) -> np.ndarray:
    """Build a target-shaped ROI centred at ``(x, y)`` in an image.

    ``size`` is the shape's characteristic size: square edge / circle, pentagon
    and ``airy`` (first-zero) diameter / rectangle short side. For ``airy`` the
    ROI is the main lobe (``r <= r0``); its rings are not part of the support.
    """
    if len(image_shape) != 2:
        raise ValueError(f"image_shape must be (height, width), got {image_shape!r}")
    height, width = (int(image_shape[0]), int(image_shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError(f"image_shape must be positive, got {image_shape!r}")
    if not np.isfinite(size) or size <= 0:
        raise ValueError(f"size must be positive, got {size!r}")
    if not np.isfinite(aspect_ratio) or aspect_ratio <= 0:
        raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio!r}")

    shape = str(shape).lower()
    if shape not in TARGET_SHAPE_CHOICES:
        raise ValueError(f"Unknown target shape: {shape!r}")
    typed_shape = cast(TargetShape, shape)
    if shape == "rectangle":
        template_h = max(1, int(round(float(size))))
        template_w = max(1, int(round(float(size) * aspect_ratio)))
    else:
        template_h = template_w = max(1, int(round(float(size))))

    # The template MUST fit the frame. A 4:3 rectangle is 33% wider than its short
    # side, so clamping only by ``min(image_shape)`` (the old auto-size clamp) let
    # the box run past the window edge and get silently clipped - the metric then
    # scored a *partial* box while ``energy`` was still divided by the window total.
    # Scale down uniformly to fit instead, and say so.
    _fit_scale = min(1.0, height / template_h, width / template_w)
    if _fit_scale < 1.0:
        logger.warning(
            "target ROI {}x{}px does not fit the {}x{} frame - scaled x{:.3f} to "
            "{}x{}px (increase the camera window / cam_size)",
            template_w,
            template_h,
            width,
            height,
            _fit_scale,
            max(1, int(round(template_w * _fit_scale))),
            max(1, int(round(template_h * _fit_scale))),
        )
        template_h = max(1, int(round(template_h * _fit_scale)))
        template_w = max(1, int(round(template_w * _fit_scale)))

    kwargs: dict[str, Any] = {}
    if shape in {"square", "rectangle"}:
        kwargs["side"] = template_h
        kwargs["aspect_ratio"] = aspect_ratio
    elif shape in {
        "circle",
        "spot",
        "annular",
        "gaussian",
        "pentagon",
        "triangle",
        "star",
        "airy",
    }:
        # ``spot`` is the documented alias of ``circle``; ``triangle`` / ``star``
        # take their circumradius from ``size`` exactly like ``pentagon``.
        # ``airy`` reads ``radius`` as its first-zero radius ``r0``, so
        # ``radius_ratio=1.0`` gives ``r0 = size / 2``: ``size`` is the
        # first-zero (main-lobe) diameter, the same reading as ``circle``'s
        # diameter.
        kwargs["radius_ratio"] = 1.0
    if shape == "annular":
        kwargs["outer_radius"] = template_h / 2.0

    template = create_target_shape(typed_shape, (template_h, template_w), **kwargs)
    cx, cy = (float(center[0]), float(center[1]))
    x_start = int(np.floor(cx - template_w / 2.0))
    y_start = int(np.floor(cy - template_h / 2.0))
    x_end = x_start + template_w
    y_end = y_start + template_h

    roi = np.zeros((height, width), dtype=bool)
    dst_y0 = max(0, y_start)
    dst_y1 = min(height, y_end)
    dst_x0 = max(0, x_start)
    dst_x1 = min(width, x_end)
    if dst_y0 >= dst_y1 or dst_x0 >= dst_x1:
        return roi

    src_y0 = dst_y0 - y_start
    src_y1 = dst_y1 - y_start
    src_x0 = dst_x0 - x_start
    src_x1 = dst_x1 - x_start
    roi[dst_y0:dst_y1, dst_x0:dst_x1] = template[src_y0:src_y1, src_x0:src_x1] > 0
    if shape == "airy":
        # An Airy pattern never reaches zero on the pixel grid (the sampled
        # minimum is ~1e-9), so a plain ``> 0`` test would return the whole
        # square template. Its support is the main lobe, ``r <= r0``, matching
        # the documented ``size`` == first-zero diameter.
        grid_y, grid_x = np.mgrid[0:template_h, 0:template_w]
        r0_t = 0.5 * min(template_h, template_w)
        main_lobe = (
            np.hypot(grid_y - (template_h - 1) / 2.0, grid_x - (template_w - 1) / 2.0)
            <= r0_t
        )
        roi[dst_y0:dst_y1, dst_x0:dst_x1] = main_lobe[src_y0:src_y1, src_x0:src_x1]
    if shape == "gaussian":
        roi[dst_y0:dst_y1, dst_x0:dst_x1] &= (
            template[src_y0:src_y1, src_x0:src_x1] >= 0.01
        )
    return roi


def spot_waist_sigma(
    img: np.ndarray,
    center: tuple[float, float] | None = None,
    threshold_ratio: float = 0.1,
) -> float:
    """Estimate the flat-field spot **waist** radius ``w0`` (second-moment RMS).

    Only pixels above ``threshold_ratio * max`` contribute, so the broad stray
    halo (which makes the 99%-encircled-radius estimate far too large) does not
    inflate the number. For a Gaussian beam the returned RMS radius equals ``w0``;
    a target box of ``2 * w0`` is the waist diameter.
    """
    frame = np.asarray(img, dtype=np.float64)
    if frame.ndim != NDIM_SINGLE_CHANNEL:
        raise ValueError(f"img must be 2D, got {frame.ndim}D")
    peak = float(frame.max())
    if not np.isfinite(peak) or peak <= 0.0:
        return 0.0
    mask = frame >= float(threshold_ratio) * peak
    weights = np.where(mask, np.clip(frame, 0.0, None), 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0
    ys, xs = np.indices(frame.shape, dtype=np.float64)
    if center is None:
        cx = float((weights * xs).sum() / total)
        cy = float((weights * ys).sum() / total)
    else:
        cx, cy = float(center[0]), float(center[1])
    var_x = float((weights * (xs - cx) ** 2).sum() / total)
    var_y = float((weights * (ys - cy) ** 2).sum() / total)
    return float(np.sqrt((max(var_x, 0.0) + max(var_y, 0.0)) / 2.0))


def roi_energy_loss(reference: float, current: float) -> float:
    """Fractional loss of in-ROI energy relative to a reference (0.0 = no loss).

    ``(reference - current) / reference``. A non-positive / non-finite reference
    means "no protection" and yields ``0.0``. Used by the safety guard: an
    evaluation whose loss exceeds ``max_roi_energy_loss`` is **abandoned** - it is
    scored far worse than any valid state so the search never adopts it.
    """
    ref = float(reference)
    cur = float(current)
    if not np.isfinite(ref) or ref <= 0.0:
        return 0.0
    return float((ref - cur) / ref)


def roi_pib_metric(
    img: np.ndarray,
    center: tuple[float, float],
    target_shape: str = "rectangle",
    target_size: float = 44.0,
    target_aspect_ratio: float = 4.0 / 3.0,
) -> tuple[float, float]:
    """Maximise the brightness inside the **target-shaped** ROI ("ROI PIB").

    Returns ``(score, energy)`` with ``score = energy = sum(I[roi]) / sum(I)`` —
    the fraction of the (in-window) light that lands inside the target rectangle,
    i.e. the bucket ratio evaluated over the target SHAPE instead of a radius
    bucket. Properties:

    * exposure / laser-drift invariant (a pure ratio);
    * unlike a ``-CV``-only objective it cannot be "won" by emptying the target
      box (an empty box scores 0);
    * no uniformity / peak / displacement penalty — this is the pure
      "put as much light as possible into the target" objective.
    """
    frame = np.asarray(img, dtype=np.float64)
    if frame.ndim != NDIM_SINGLE_CHANNEL:
        raise ValueError(f"img must be 2D, got {frame.ndim}D")
    height, width = frame.shape
    roi = target_shape_roi(
        (height, width),
        center,
        target_shape,
        target_size,
        target_aspect_ratio,
    )
    total = float(frame.sum())
    if not np.isfinite(total) or total <= 0.0:
        return 0.0, 0.0
    energy = float(frame[roi].sum()) / total
    return float(energy), float(energy)


def rms_pib_terms(
    img: np.ndarray,
    center: tuple[float, float],
    target_shape: str = "rectangle",
    target_size: float | None = None,
    target_aspect_ratio: float = 4 / 3,
) -> tuple[float, float]:
    """Combined PIB + in-ROI RMS objective terms for target-shape shaping.

    Returns ``(pib_term, rms_term)``:

    * ``pib_term`` = fraction of the (in-window) light inside the target ROI
      (the exposure-invariant bucket ratio over the target shape);
    * ``rms_term`` = ``1 - u/(1+u)`` with ``u = std/mean`` over the ROI pixels
      (``1`` = perfectly flat, ``0`` = maximally non-uniform).

    Both terms are in ``[0, 1]``; the combined objective is
    ``J = w_pib * pib_term + w_rms * rms_term`` with adaptively-weighted terms
    (see :func:`_update_dynamic_weights`).
    """
    frame = np.asarray(img, dtype=np.float64)
    if frame.ndim != NDIM_SINGLE_CHANNEL:
        raise ValueError(f"img must be 2D, got {frame.ndim}D")
    height, width = frame.shape
    size = float(target_size) if target_size is not None else float(min(height, width))
    roi = target_shape_roi(
        (height, width),
        center,
        target_shape,
        size,
        target_aspect_ratio,
    )
    total = float(frame.sum())
    if not np.isfinite(total) or total <= 0.0:
        return 0.0, 0.0
    roi_vals = frame[roi]
    if roi_vals.size == 0:
        return 0.0, 0.0
    pib_term = float(roi_vals.sum()) / total
    mean = float(roi_vals.mean())
    if mean <= np.finfo(np.float64).eps:
        return 0.0, 0.0
    u = float(roi_vals.std()) / mean
    rms_term = 1.0 - u / (1.0 + u)
    return float(pib_term), float(rms_term)


def rmse_shape_metric(
    img: np.ndarray,
    center: tuple[float, float],
    target_shape: str = "rectangle",
    target_size: float = 44.0,
    target_aspect_ratio: float = 4.0 / 3.0,
) -> tuple[float, float]:
    """Minimisable RMSE between the sum-normalised frame and the target shape.

    Both sides are normalised to unit sum (``sum(img) = sum(target) = 1.0``)
    so the comparison is exposure / laser-drift invariant. The target is the
    uniform-intensity target-shaped ROI (1 inside, 0 outside — from
    ``target_shape_roi``) normalised to unit sum, and the frame is divided by
    its own total. The metric is the pixelwise RMSE of the two normalised maps:

        RMSE = sqrt(mean((img / sum(img) - target / sum(target)) ** 2))

    Minimising it drives the beam to a flat, uniform intensity inside the
    target shape and zero elsewhere — a non-PIB beam-shaping objective.

    Returns ``(rmse, energy)`` with ``energy = sum(I[roi]) / sum(I)`` (the
    in-ROI energy fraction) for logging. A dark/NaN/un-normalisable frame
    returns a strong penalty ``(1e3, 0.0)`` so the search never adopts it.
    """
    frame = np.asarray(img, dtype=np.float64)
    if frame.ndim != NDIM_SINGLE_CHANNEL:
        raise ValueError(f"img must be 2D, got {frame.ndim}D")
    height, width = frame.shape
    roi = target_shape_roi(
        (height, width),
        center,
        target_shape,
        target_size,
        target_aspect_ratio,
    )
    total = float(frame.sum())
    if not np.isfinite(total) or total <= 0.0 or not roi.any():
        # Un-normalisable frame (dark / NaN) or an off-frame target: score far
        # worse than any valid state so the search never adopts it.
        return 1e3, 0.0
    roi_total = float(frame[roi].sum())
    energy = roi_total / total
    target_n = roi.astype(np.float64) / float(roi.sum())
    frame_n = frame / total
    rmse = float(np.sqrt(np.mean((frame_n - target_n) ** 2)))
    return rmse, energy


def rmse_out_metric(
    img: np.ndarray,
    center: tuple[float, float],
    target_shape: str = "rectangle",
    target_size: float = 44.0,
    target_aspect_ratio: float = 4.0 / 3.0,
    w_outside: float = 1.0,
) -> tuple[float, float]:
    """Normalised-RMSE shaping objective with an explicit outside-target penalty.

    ``J = RMSE_norm + w_outside * (1 - in_target_energy)`` (**MINIMISED**).
    ``RMSE_norm`` is :func:`rmse_shape_metric` (the sum-normalised frame vs the
    unit-sum target ROI), and ``1 - energy`` is the fraction of the light landing
    OUTSIDE the target ROI. The penalty term makes light that misses the target
    explicitly worse instead of counting only as an RMSE residual.

    Returns ``(j, energy)`` with ``energy = sum(I[roi]) / sum(I)`` (in-ROI energy
    fraction, for logging). A dark / un-normalisable frame keeps
    :func:`rmse_shape_metric`'s strong penalty ``1e3`` and adds ``w_outside``
    (since ``energy == 0``).
    """
    rmse, energy = rmse_shape_metric(
        img, center, target_shape, target_size, target_aspect_ratio
    )
    outside = 1.0 - float(energy)
    return float(rmse) + float(w_outside) * outside, float(energy)


def pearson_shape_metric(
    img: np.ndarray,
    center: tuple[float, float],
    target_shape: str = "rectangle",
    target_size: float = 44.0,
    target_aspect_ratio: float = 4.0 / 3.0,
) -> tuple[float, float]:
    """Minimisable ``1 - Pearson`` correlation loss (FourierGSNet ``shaping_loss``).

    Port of ``ml.gsnet.losses.ShapingLosses.shaping_loss`` to the hardware /
    NumPy path. Both sides are mean-centred over the **full flattened frame**
    (not the ROI) and the correlation is

        p    = img.flatten()  - mean(img)
        t    = target.flatten() - mean(target)
        corr = (p * t).sum() / (sqrt((p**2).sum() * (t**2).sum()) + 1e-12)
        loss = 1 - corr

    where ``target`` is the uniform-intensity target-shaped ROI from
    :func:`target_shape_roi` normalised to unit sum. ``loss`` is ``0`` for a
    perfect match and ``2`` for a perfectly anti-correlated frame. The ``1e-12``
    epsilon reproduces the reference formula: a constant (zero-variance) frame
    yields ``corr = 0`` and therefore ``loss = 1.0``.

    Because correlation is computed after mean-centring, the loss is invariant
    to global intensity scale and to any additive DC offset. It is therefore
    **blind to absolute energy** and cannot, on its own, stop the search from
    pushing light out of the target box — pair it with the ROI energy guard
    (see ``GUARDED_OBJECTIVES``) or use :func:`rmse_out_metric` when that
    matters. The returned ``energy`` is provided so callers can log/monitor it.

    Returns ``(loss, energy)`` with ``energy = sum(I[roi]) / sum(I)``. A dark /
    NaN / un-normalisable frame, or an off-frame target, returns the same strong
    penalty ``(1e3, 0.0)`` as :func:`rmse_shape_metric` so the search never
    adopts it.
    """
    frame = np.asarray(img, dtype=np.float64)
    if frame.ndim != NDIM_SINGLE_CHANNEL:
        raise ValueError(f"img must be 2D, got {frame.ndim}D")
    height, width = frame.shape
    roi = target_shape_roi(
        (height, width),
        center,
        target_shape,
        target_size,
        target_aspect_ratio,
    )
    total = float(frame.sum())
    if not np.isfinite(total) or total <= 0.0 or not roi.any():
        return 1e3, 0.0
    energy = float(frame[roi].sum()) / total

    target_n = roi.astype(np.float64) / float(roi.sum())
    pred = frame.ravel()
    tgt = target_n.ravel()
    p = pred - pred.mean()
    t = tgt - tgt.mean()
    denom = float(np.sqrt(float((p**2).sum()) * float((t**2).sum()))) + 1e-12
    corr = float((p * t).sum()) / denom
    loss = 1.0 - corr
    if not np.isfinite(loss):
        return 1e3, float(energy)
    return float(loss), float(energy)


SHAPE_STAGE_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "coarse": (0.0, 0.0, 0.0),
    "middle": (2.0, 0.0, 0.0),
    "fine": (3.0, 0.5, 0.5),
}


def shape_stage(progress: float) -> str:
    """Map optimisation progress in ``[0, 1]`` to a coarse/middle/fine stage."""
    p = float(min(max(progress, 0.0), 1.0))
    if p < 0.33:
        return "coarse"
    if p < 0.66:
        return "middle"
    return "fine"


def shape_stage_from_energy(energy: float) -> str:
    """Energy-driven stage for the coarse→fine shaping schedule.

    Keys off the best in-box energy reached so far rather than the iteration
    index, so it works for the gradient loop *and* for the heuristic searches
    (which never see an epoch counter): attract power first (``coarse``),
    then flatten it (``middle``), then shave hot spots / drift (``fine``).
    """
    e = float(min(max(energy, 0.0), 1.0))
    if e < 0.5:
        return "coarse"
    if e < 0.8:
        return "middle"
    return "fine"


def shape_tile_coverage(img: np.ndarray, roi: np.ndarray, bins: int = 5) -> float:
    """Overlap of measured and uniform target energy across spatial tiles.

    A concentrated spot can have high in-box energy while leaving most of a
    large target dark. This term measures broad spatial coverage separately
    from the pixel-level CV. Corner median subtraction removes the camera's
    approximately constant pedestal before computing tile energy fractions.
    """
    frame = np.asarray(img, dtype=np.float64)
    mask = np.asarray(roi, dtype=bool)
    if frame.ndim != NDIM_SINGLE_CHANNEL or mask.shape != frame.shape:
        raise ValueError("img and roi must be 2D arrays of the same shape")
    if bins < 1:
        raise ValueError(f"bins must be positive, got {bins}")
    ys, xs = np.nonzero(mask)
    if not ys.size:
        return 0.0
    corner_h = max(1, frame.shape[0] // 10)
    corner_w = max(1, frame.shape[1] // 10)
    corners = np.concatenate(
        (
            frame[:corner_h, :corner_w].ravel(),
            frame[:corner_h, -corner_w:].ravel(),
            frame[-corner_h:, :corner_w].ravel(),
            frame[-corner_h:, -corner_w:].ravel(),
        )
    )
    background = float(np.median(corners))
    signal = np.clip(frame - background, 0.0, None)
    signal = np.where(mask, signal, 0.0)
    if not np.isfinite(signal).all() or signal.sum() <= 0.0:
        return 0.0

    observed: list[float] = []
    expected: list[float] = []
    y_tiles = np.array_split(np.arange(ys.min(), ys.max() + 1), bins)
    x_tiles = np.array_split(np.arange(xs.min(), xs.max() + 1), bins)
    for y_tile in y_tiles:
        for x_tile in x_tiles:
            if not y_tile.size or not x_tile.size:
                continue
            tile = np.ix_(y_tile, x_tile)
            observed.append(float(signal[tile].sum()))
            expected.append(float(mask[tile].sum()))
    measured = np.asarray(observed) / float(signal.sum())
    target = np.asarray(expected) / float(mask.sum())
    return float(np.minimum(measured, target).sum())


def shape_metric(
    img: np.ndarray,
    center: tuple[float, float],
    reference_center: tuple[float, float] | None = None,
    target_shape: str = "rectangle",
    target_size: float = 44.0,
    target_aspect_ratio: float = 4.0 / 3.0,
    w_uniformity: float = 2.0,
    w_peak: float = 0.5,
    w_displacement: float = 0.5,
    stage: str | None = None,
    log_uniformity: bool = False,
    w_pearson: float = 0.0,
    w_coverage: float = 0.0,
) -> tuple[float, float]:
    """Return the dynamic-ROI shaping score and encircled-energy ratio.

    ``score = energy - w_u*u - w_pk*pk - w_d*d + w_rho*rho + w_cov*coverage`` where every penalty term is
    bounded to ``[0, 1)`` (``u = std/mean`` mapped by ``u/(1+u)``,
    ``pk = max/mean`` mapped by ``(pk-1)/(pk+1)``) so the weights stay
    comparable and cannot swamp the energy term.

    Args:
        stage: ``"coarse"``/``"middle"``/``"fine"`` selects the schedule weights
            from :data:`SHAPE_STAGE_WEIGHTS` (use :func:`shape_stage` on the
            progress fraction). ``None`` uses the explicit ``w_*`` weights.
        log_uniformity: use ``log1p(u)`` instead of ``u/(1+u)`` to keep the
            gradient visible once the ROI is nearly flat.
        w_coverage: weight on 5x5 spatial tile overlap with the uniform target.
            Zero preserves the existing score.
    """
    frame = np.asarray(img, dtype=np.float64)
    if frame.ndim != NDIM_SINGLE_CHANNEL:
        raise ValueError(f"img must be 2D, got {frame.ndim}D")
    height, width = frame.shape
    if reference_center is None:
        reference_center = ((width - 1) / 2.0, (height - 1) / 2.0)

    roi = target_shape_roi(
        (height, width),
        center,
        target_shape,
        target_size,
        target_aspect_ratio,
    )
    roi_values = frame[roi]
    total = float(frame.sum())
    encircled = float(roi_values.sum())
    energy = encircled / total if np.isfinite(total) and total > 0.0 else 0.0
    mean = float(roi_values.mean()) if roi_values.size else 0.0
    if np.isfinite(mean) and mean > np.finfo(np.float64).eps:
        uniformity = float(roi_values.std() / mean)
        peak = float(roi_values.max() / mean)
    else:
        uniformity = 0.0
        peak = 0.0

    dx = float(center[0]) - float(reference_center[0])
    dy = float(center[1]) - float(reference_center[1])
    displacement = float(np.hypot(dx, dy) / max(height, width))

    # Bound each penalty to [0, 1) so a poorly-conditioned term (the ROI std/mean
    # and max/mean of a sparse box can reach 10+) cannot dominate the energy term.
    u_term = (
        float(np.log1p(uniformity))
        if log_uniformity
        else float(uniformity / (1.0 + uniformity))
    )
    pk_term = float((peak - 1.0) / (peak + 1.0)) if peak > 1.0 else 0.0
    d_term = float(np.clip(displacement, 0.0, 1.0))

    if stage is not None:
        if stage not in SHAPE_STAGE_WEIGHTS:
            raise ValueError(
                f"stage must be one of {tuple(SHAPE_STAGE_WEIGHTS)}, got {stage!r}"
            )
        w_u, w_pk, w_d = SHAPE_STAGE_WEIGHTS[stage]
    else:
        w_u, w_pk, w_d = float(w_uniformity), float(w_peak), float(w_displacement)

    score = energy - w_u * u_term - w_pk * pk_term - w_d * d_term
    if w_pearson:
        pearson_loss, _ = pearson_shape_metric(
            frame, center, target_shape, target_size, target_aspect_ratio
        )
        # The Pearson helper returns 1e3 for dark or invalid frames. Such a
        # frame has no defined correlation and must not dominate this score.
        if 0.0 <= pearson_loss <= 2.0:
            score += float(w_pearson) * (1.0 - pearson_loss)
    if w_coverage:
        score += float(w_coverage) * shape_tile_coverage(frame, roi)
    return float(score), float(energy)


# ---------------------------------------------------------------------------
# Log-intensity gradient difference
# ---------------------------------------------------------------------------

#: Explicit floor for the log transform in
#: :func:`log_gradient_difference_metric`.
#:
#: Deliberately NOT ``np.finfo(np.float64).eps`` (~2.2e-16). Read noise puts many
#: pixels a few counts below zero (clipped to 0), and a 1e-16 floor would turn
#: that clipped floor into a ~36-unit log jump - the score would measure read
#: noise instead of structure.
LOGGRAD_EPS: float = 1e-8

#: Blur width, in pixels, applied to both frames before the log transform.
LOGGRAD_SIGMA: float = 1.0


def _loggrad_kernel(sigma: float) -> np.ndarray:
    """Normalised 1D Gaussian kernel; ``sigma == 0`` is the identity kernel.

    Thin delegation to the single kernel implementation in
    :mod:`ao_shaping.utils.image.exposure_fusion` (issue #199 R4: the repo had
    three byte-identical copies). Kept as a private alias so this module's
    call sites and docstrings read unchanged.
    """
    return _gaussian_kernel_1d(sigma)


def _loggrad_blur(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Separable convolution with reflect padding, pure NumPy.

    Hand-rolled on purpose: ``target`` is a leaf of :mod:`ao_shaping.utils`, so
    it must not import ``scipy.ndimage`` to save ~10 lines. Keep it that way.
    """
    radius = (kernel.size - 1) // 2
    height, width = img.shape
    padded = np.pad(img, radius, mode="reflect")
    rows = np.zeros((height, width), dtype=np.float64)
    for offset, weight in enumerate(kernel):
        rows += weight * padded[:height, offset : offset + width]
    padded = np.pad(rows, radius, mode="reflect")
    out = np.zeros((height, width), dtype=np.float64)
    for offset, weight in enumerate(kernel):
        out += weight * padded[offset : offset + height, :width]
    return out


def _loggrad_prepare(
    frame: np.ndarray, eps: float, kernel: np.ndarray
) -> np.ndarray | None:
    """Clip negatives, peak-normalise, blur, then log one frame.

    Returns ``None`` when clipping leaves no dynamic range (constant frame, or
    one that was entirely negative): its log field is flat, so its gradient
    magnitude is identically zero and the caller scores it as a flat match -
    the same answer two different constants already get.
    """
    clipped = np.clip(frame, 0.0, None)
    peak = float(clipped.max())
    if not np.isfinite(peak) or peak <= eps:
        return None
    blurred = _loggrad_blur(clipped / peak, kernel)
    # The kernel weights are non-negative, so ``blurred`` is non-negative too:
    # the explicit floor below is the only clamp needed. It must be the CALLER's
    # ``eps``, not the module default, or the keyword would be a no-op.
    return np.log(np.maximum(blurred, eps))


def _loggrad_magnitude(log_field: np.ndarray) -> np.ndarray:
    """``|grad|`` of a log-intensity field."""
    dy, dx = np.gradient(log_field)
    return np.hypot(dy, dx)


def _sanitize_frame(frame: np.ndarray, name: str) -> np.ndarray:
    """Coerce to float64 2D and replace non-finite samples with ``0.0``.

    Non-finite samples are SANITISED, not rejected. This module is called once per
    epoch inside the closed loop, so raising on one bad pixel would abort a
    multi-hour run with the SLM left holding an arbitrary phase. Non-finite
    camera frames are an expected condition, not a programming error, and the
    repo already standardises on ``np.where(isfinite, frame, 0.0)`` in
    ``ao_shaping.utils.image.beam_metrics.prepare_frame`` and both
    ``tools/slm/bench_kernels.py``
    prep kernels; matching that convention keeps this term from becoming a new
    failure mode. Shape/eps/sigma mistakes still raise - those are caller bugs.
    """
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim != NDIM_SINGLE_CHANNEL:
        raise ValueError(f"{name} must be 2D, got {arr.ndim}D")
    return np.where(np.isfinite(arr), arr, 0.0)


def _validate_tolerances(eps: float, sigma: float) -> tuple[float, float]:
    eps = float(eps)
    sigma = float(sigma)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be a finite positive float, got {eps!r}")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f"sigma must be a finite non-negative float, got {sigma!r}")
    return eps, sigma


def log_gradient_field(
    frame: np.ndarray,
    *,
    eps: float = LOGGRAD_EPS,
    sigma: float = LOGGRAD_SIGMA,
) -> np.ndarray | None:
    """Peak-normalised-input ``|grad log I|`` of one frame.

    This is the cacheable half of :func:`log_gradient_difference_metric`: the
    expensive part (peak normalisation, the separable blur, the log, and the
    gradient magnitude) depends only on the frame. A caller comparing many frames
    against ONE fixed reference should build that reference's field once with
    this function and then use :func:`log_gradient_difference_from_fields`,
    instead of re-blurring the reference on every call (measured 2x saving).

    Args:
        frame: any 2D image; non-finite samples are replaced by ``0.0``.
        eps: floor for the log transform; must be finite and positive.
        sigma: blur width in pixels; ``0`` disables blurring.

    Returns:
        The gradient-magnitude field, or ``None`` when the frame has no dynamic
        range (constant, or entirely non-positive before clipping) and therefore
        a flat log field.

    Raises:
        ValueError: on non-2D input, ``eps <= 0`` or ``sigma < 0``.
    """
    eps, sigma = _validate_tolerances(eps, sigma)
    arr = _sanitize_frame(frame, "frame")
    if arr.size == 0 or min(arr.shape) < 2:
        # No axis along which to differentiate: the log gradient is zero.
        return None
    log_field = _loggrad_prepare(arr, eps, _loggrad_kernel(sigma))
    if log_field is None:
        return None
    # NOTE: deliberately NOT renormalised by its own peak. The gain invariance
    # this metric promises comes from peak-normalising each INPUT frame before
    # the log (see ``_loggrad_prepare``); dividing the gradient magnitude by its
    # own maximum as well lets a single spike dominate the whole field and
    # inverts the (well-behaved) monotonicity in sigma.
    return _loggrad_magnitude(log_field)


def log_gradient_difference_from_fields(
    meas_field: np.ndarray | None,
    target_field: np.ndarray | None,
) -> float:
    """Mean absolute difference of two fields from :func:`log_gradient_field`.

    Returns ``0.0`` when either field is ``None`` (a flat frame), which matches
    what two identical frames already score.
    """
    if meas_field is None or target_field is None:
        return 0.0
    if meas_field.shape != target_field.shape:
        raise ValueError(
            f"gradient fields must have the same shape, got "
            f"{meas_field.shape} and {target_field.shape}"
        )
    return float(np.clip(np.abs(meas_field - target_field).mean(), 0.0, 1.0))


def log_gradient_difference_metric(
    meas: np.ndarray,
    target: np.ndarray,
    *,
    eps: float = LOGGRAD_EPS,
    sigma: float = LOGGRAD_SIGMA,
) -> float:
    """Mean absolute difference of the log-intensity gradient magnitudes.

    A structure-aware companion to the power-ratio objectives: a speckled frame
    and a smooth one can enclose the same power but have very different log
    gradients, so this separates them where ``roi_pib`` / ``rms_pib`` cannot.

    The pipeline is clip -> independent peak normalisation -> shared Gaussian
    blur -> log -> gradient magnitude -> mean absolute difference, clipped to
    ``[0, 1]``. Normalising each frame by its own peak is what makes the score
    exposure- and laser-drift-invariant for non-negative frames.

    A frame with no dynamic range (constant, or entirely negative before
    clipping) has a zero log gradient and therefore scores ``0.0`` - the same
    answer as "identical frames". Non-finite samples are replaced by ``0.0``
    (the repo's standard prep convention) rather than raising, because this runs
    once per epoch in the closed loop; only genuine caller mistakes raise.

    Args:
        meas: measured camera frame, any 2D shape.
        target: reference frame of the same shape.
        eps: floor for the log transform; must be finite and positive.
        sigma: blur width in pixels; ``0`` disables blurring.

    Returns:
        The score in ``[0, 1]``; ``0.0`` when both frames are identical or
        either one is flat.

    Raises:
        ValueError: on non-2D input, mismatched shapes, ``eps <= 0`` or
            ``sigma < 0``.
    """
    eps, sigma = _validate_tolerances(eps, sigma)
    meas_frame = _sanitize_frame(meas, "meas")
    target_frame = _sanitize_frame(target, "target")
    if meas_frame.shape != target_frame.shape:
        raise ValueError(
            f"meas and target must have the same shape, got "
            f"{meas_frame.shape} and {target_frame.shape}"
        )
    return log_gradient_difference_from_fields(
        log_gradient_field(meas_frame, eps=eps, sigma=sigma),
        log_gradient_field(target_frame, eps=eps, sigma=sigma),
    )
