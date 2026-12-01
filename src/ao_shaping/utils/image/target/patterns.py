"""Parametric target-pattern generation on the SLM / image grid.

Part of the :mod:`ao_shaping.utils.image.target` package (split by type).

``"airy"`` is the ideal diffraction-limited spot: its ``radius`` -- i.e. the
``radius_ratio * min(height, width) / 2`` this module derives from the caller's
ratio -- is the **first zero** ``r0`` of the Airy intensity, so ``side`` (where
callers derive it from the ratio) equals the first-zero **diameter** ``2*r0``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, cast

import numpy as np

from ao_shaping.utils.image.target.geometry import points_in_polygon


#: Every shape accepted by :func:`create_target_shape`. Kept as a named alias
#: so callers that forward a runtime ``str`` (e.g. the differentiable-shaping
#: delegate) can ``cast`` to it without a ``# type: ignore``.
TargetShape = Literal[
    "gaussian",
    "circle",
    "spot",
    "square",
    "annular",
    "grid",
    "cross",
    "rectangle",
    "pentagon",
    "triangle",
    "star",
    "airy",
]


def _pat_gaussian(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """#205 batch-9: gaussian branch of the former if/elif chain."""
    sigma = radius / 2
    pattern = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))
    return pattern


def _pat_disk(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """#205 batch-9: circle|spot branch of the former if/elif chain."""
    pattern = (r <= radius).astype(np.float32)
    return pattern


def _pat_airy(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """Ideal diffraction-limited (Airy) intensity; ``radius`` is its first zero.

    ``I(v) = (2*J1(v)/v)**2`` with ``v = 3.8317 * r / r0``, so ``r == radius``
    is the first dark ring (``J1``'s first zero) and ``I -> 1`` at the core.
    Imported locally: the ``target`` package is a leaf of ``utils`` and stays
    free of a module-level scipy import (see ``metrics`` module docs).
    """
    from scipy.special import j1

    r0 = float(radius)
    if not np.isfinite(r0) or r0 <= 0:
        raise ValueError(f"airy needs a positive first-zero radius r0, got {radius!r}")
    v = 3.8317 * np.asarray(r, dtype=np.float64) / r0
    pattern = np.ones(v.shape, dtype=np.float64)
    off_core = np.abs(v) >= 1e-6
    pattern[off_core] = (2.0 * j1(v[off_core]) / v[off_core]) ** 2
    return pattern.astype(np.float32)


def _pat_square(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """#205 batch-9: square branch of the former if/elif chain."""
    half = (side if side is not None else int(radius)) / 2.0
    pattern = ((np.abs(x - cx) <= half) & (np.abs(y - cy) <= half)).astype(
        np.float32
    )
    return pattern


def _pat_annular(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """#205 batch-9: annular branch of the former if/elif chain."""
    inner_r = float(inner_radius if inner_radius is not None else 0.2 * radius)
    outer_r = float(
        outer_radius if outer_radius is not None else 0.5 * min(height, width) / 2
    )
    pattern = ((r >= inner_r) & (r <= outer_r)).astype(np.float32)
    return pattern


def _pat_grid(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """#205 batch-9: grid branch of the former if/elif chain."""
    nx = int(nx if nx is not None else 5)
    ny = int(ny if ny is not None else 5)
    lw = float(line_width) * min(height, width) / 2
    pattern = np.zeros((height, width), dtype=np.float32)
    for i in range(nx):
        x_pos = cx + (2 * i / max(nx - 1, 1) - 1) * (width / 2)
        pattern[np.abs(x - x_pos) <= lw] = 1.0
    for j in range(ny):
        y_pos = cy + (2 * j / max(ny - 1, 1) - 1) * (height / 2)
        pattern[np.abs(y - y_pos) <= lw] = 1.0
    return pattern


def _pat_cross(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """#205 batch-9: cross branch of the former if/elif chain."""
    th = float(thickness) * min(height, width) / 2
    pattern = ((np.abs(x - cx) <= th) | (np.abs(y - cy) <= th)).astype(np.float32)
    return pattern


def _pat_rectangle(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """#205 batch-9: rectangle branch of the former if/elif chain."""
    short_side = side if side is not None else int(radius)
    half_h = short_side / 2.0
    half_w = short_side * aspect_ratio / 2.0
    pattern = ((np.abs(x - cx) <= half_w) & (np.abs(y - cy) <= half_h)).astype(
        np.float32
    )
    return pattern


def _pat_pentagon(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """#205 batch-9: pentagon branch of the former if/elif chain."""
    angles = -np.pi / 2 + 2 * np.pi * np.arange(5) / 5
    vx = cx + radius * np.cos(angles)
    vy = cy + radius * np.sin(angles)
    inside = np.ones((height, width), dtype=bool)
    for i in range(5):
        x1, y1 = vx[i], vy[i]
        x2, y2 = vx[(i + 1) % 5], vy[(i + 1) % 5]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        inside &= cross >= 0
    pattern = inside.astype(np.float32)
    return pattern


def _pat_poly(
    *,
    aspect_ratio: object,
    cx: object,
    cy: object,
    height: object,
    inner_radius: object,
    line_width: object,
    nx: object,
    ny: object,
    outer_radius: object,
    r: object,
    radius: object,
    shape: object,
    side: object,
    thickness: object,
    width: object,
    x: object,
    y: object,
) -> np.ndarray:
    """#205 batch-9: triangle|star branch of the former if/elif chain."""
    if shape == "triangle":
        angles = np.deg2rad([-90.0, 30.0, 150.0])
        radii = np.full(3, radius)
    else:
        angles = np.deg2rad(-90.0 + np.arange(10) * 36.0)
        radii = np.where(np.arange(10) % 2 == 0, radius, radius * 0.42)
    vertices = np.column_stack(
        (cx + radii * np.cos(angles), cy + radii * np.sin(angles))
    )
    inside = points_in_polygon(x, y, vertices)
    pattern = inside.astype(np.float32)
    return pattern


_SHAPE_HELPERS: dict[str, object] = {
    "gaussian": _pat_gaussian,
    "circle": _pat_disk,
    "spot": _pat_disk,
    "square": _pat_square,
    "annular": _pat_annular,
    "grid": _pat_grid,
    "cross": _pat_cross,
    "rectangle": _pat_rectangle,
    "pentagon": _pat_pentagon,
    "triangle": _pat_poly,
    "star": _pat_poly,
    "airy": _pat_airy,
}

def _dispatch_shape(shape: str, *, aspect_ratio, cx, cy, height, inner_radius, line_width, nx, ny, outer_radius, r, radius, side, thickness, width, x, y) -> np.ndarray:
    """#205 batch-9: table dispatch replacing the 9-deep if/elif chain."""
    handler = _SHAPE_HELPERS.get(shape)
    if handler is None:
        raise ValueError(
            f"Unknown shape: {shape}. Use 'gaussian', 'circle', 'spot', "
            "'square', 'annular', 'grid', 'cross', 'rectangle', 'pentagon', "
            "'triangle', 'star', or 'airy'."
        )
    return handler(
        aspect_ratio=aspect_ratio,
        cx=cx,
        cy=cy,
        height=height,
        inner_radius=inner_radius,
        line_width=line_width,
        nx=nx,
        ny=ny,
        outer_radius=outer_radius,
        r=r,
        radius=radius,
        shape=shape,
        side=side,
        thickness=thickness,
        width=width,
        x=x,
        y=y,
    )


def create_target_shape(
    shape: TargetShape,
    size: int | tuple[int, int],
    radius_ratio: float = 0.3,
    side: float | None = None,
    as_amplitude: bool = False,
    inner_radius: float | None = None,
    outer_radius: float | None = None,
    nx: int | None = None,
    ny: int | None = None,
    line_width: float = 0.02,
    thickness: float = 0.05,
    aspect_ratio: float = 2.0,
    center: tuple[float, float] | None = None,
) -> np.ndarray:
    """Create a 2D target intensity or amplitude pattern.

    Args:
        shape: Pattern type. ``"gaussian"``, ``"circle"``, ``"spot"``
            (focused disk, identical to ``"circle"``), ``"square"``,
            ``"annular"`` (ring), ``"grid"`` (grid lines), ``"cross"``,
            ``"rectangle"`` (aspect-ratio rectangle, long axis horizontal),
            ``"pentagon"`` (regular pentagon, point-up), ``"triangle"``
            (point-up), ``"star"`` (5-pointed) or ``"airy"`` (ideal
            diffraction-limited spot: ``radius`` is its first zero ``r0``, so
            ``side`` -- when callers derive it from ``radius_ratio`` -- is the
            first-zero **diameter** ``2*r0``).
        size: Side length of the square output array, or ``(height, width)``
            tuple for a rectangular grid (e.g. the SLM panel 1200x1920).
        radius_ratio: Fraction of half-size defining the base radius
            (used for gaussian sigma, circle radius, airy first zero ``r0``,
            and annular defaults).
        side: Side length in grid pixels. For ``"square"`` it is the full
            side; for ``"rectangle"`` it is the SHORT side (the long side is
            ``side * aspect_ratio``). Defaults to the radius-derived size.
        as_amplitude: If True, return ``sqrt(intensity)`` instead of
            intensity. Useful for Gerchberg-Saxton style algorithms that
            operate on amplitude masks.
        inner_radius: Inner radius of an annular ring (pixels). Defaults to
            ``0.2 * radius``.
        outer_radius: Outer radius of an annular ring (pixels). Defaults to
            ``0.5 * min(height, width) / 2``.
        nx: Number of vertical grid lines. Only used when ``shape == "grid"``.
        ny: Number of horizontal grid lines. Only used when ``shape == "grid"``.
        line_width: Grid line width as a fraction of half-size. Only used when
            ``shape == "grid"`` or ``shape == "cross"``.
        thickness: Cross arm half-width as a fraction of half-size. Only used
            when ``shape == "cross"``.
        aspect_ratio: Width:height ratio of the rectangle (long axis
            horizontal). Only used when ``shape == "rectangle"``.
        center: ``(x, y)`` pixel coordinates for the pattern center. Defaults
            to the array center.

    Returns:
        Float32 array of shape ``(height, width)`` with values in ``[0, 1]``
        (intensity by default, or amplitude when ``as_amplitude=True``).

    Raises:
        ValueError: If ``shape`` is not recognized.
    """
    if isinstance(size, tuple):
        height, width = int(size[0]), int(size[1])
    else:
        height = width = int(size)

    y, x = np.mgrid[0:height, 0:width]
    cx, cy = center if center is not None else ((width - 1) / 2, (height - 1) / 2)
    radius = radius_ratio * min(height, width) / 2
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    pattern = _dispatch_shape(
        shape,
        aspect_ratio=aspect_ratio,
        cx=cx,
        cy=cy,
        height=height,
        inner_radius=inner_radius,
        line_width=line_width,
        nx=nx,
        ny=ny,
        outer_radius=outer_radius,
        r=r,
        radius=radius,
        side=side,
        thickness=thickness,
        width=width,
        x=x,
        y=y,
    )

    if as_amplitude:
        return np.sqrt(pattern).astype(np.float32)
    return (
        (pattern / pattern.max()).astype(np.float32) if pattern.max() > 0 else pattern
    )


def create_target_mask(
    shape: str,
    grid_size: tuple[int, int],
    size: int,
    *,
    sigma: float | None = None,
) -> np.ndarray:
    """Create a normalised target intensity mask.

    Unified target generation helper that supports all shapes used by both the
    differentiable beam-shaping runners (``diff_beam_runner`` /
    ``diff_shaping_runner``). Shapes ``square``, ``circle``, ``gaussian`` and
    ``spot`` are supported.

    Args:
        shape: One of ``"square"``, ``"circle"``, ``"gaussian"``, ``"spot"``.
        grid_size: ``(H, W)`` of the output array.
        size: Characteristic dimension in pixels.
            * square — side length
            * circle — diameter
            * gaussian — ``sigma`` defaults to ``size / 6`` if not given
            * spot — diameter (focused spot, same as circle)
        sigma: Override for the Gaussian standard deviation (pixels).

    Returns:
        ``(H, W)`` ``float64`` mask with values in ``[0, 1]``, centred.

    Note:
        Thin wrapper over :func:`create_target_shape` (the single rasteriser in
        this module); it only maps ``size`` to the factory's geometry kwargs and
        widens the dtype ``float32`` -> ``float64``. ``center`` is passed
        explicitly as the boundary-centred ``(W/2, H/2)`` — *not* the factory's
        default pixel-centred ``((W-1)/2, (H-1)/2)`` — because that is what the
        documented ``(7, 7) -> center (3.5, 3.5)`` contract requires. Shape and
        ``grid_size`` validation stay in this wrapper so its public error
        messages are unchanged by the delegation.
    """
    valid_shapes = {"square", "circle", "gaussian", "spot"}
    if shape not in valid_shapes:
        raise ValueError(f"Invalid shape {shape!r}. Must be one of {valid_shapes}")
    if len(grid_size) != 2:
        raise ValueError(f"grid_size must be a 2-tuple, got {len(grid_size)}D")

    H, W = grid_size
    height, width = int(H), int(W)
    m = min(height, width)
    center = (width / 2.0, height / 2.0)

    if shape == "square":
        mask = create_target_shape(
            cast(TargetShape, shape), (height, width), side=size, center=center
        )
    elif shape in {"circle", "spot"}:
        mask = create_target_shape(
            cast(TargetShape, shape),
            (height, width),
            radius_ratio=size / m,
            center=center,
        )
    else:  # gaussian
        sig = sigma if sigma is not None else size / 6.0
        mask = create_target_shape(
            cast(TargetShape, shape),
            (height, width),
            radius_ratio=4.0 * sig / m,
            center=center,
        )

    return mask.astype(np.float64)


def load_target_image(path: str | Path) -> np.ndarray:
    """Load a grayscale image as a normalized float target intensity.

    The file may be a ``.npy`` (array) or an image (``.png``/``.jpg``/...).
    The result is normalized to ``[0, 1]`` and cast to float32.

    Args:
        path: File path to the target image or ``.npy`` array.

    Returns:
        Float32 2D array with values in ``[0, 1]``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Target image not found: {path}")

    if path.suffix.lower() == ".npy":
        target = np.load(path)
    else:
        try:
            from skimage import io  # type: ignore

            target = io.imread(str(path))
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "scikit-image required to load image targets. "
                "Install with: pip install scikit-image"
            ) from exc

    if target.ndim > 2:
        target = target[..., 0] if target.shape[-1] > 0 else target.mean(axis=-1)
    target = target.astype(np.float32)
    tmax = target.max()
    if tmax > 0:
        target = target / tmax
    return target
