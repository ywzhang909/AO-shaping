"""PSF low-pass kernel: stored-parameter convention vs actual Gaussian sigma.

``FrozenDefocusForward`` convolves the camera-sampled intensity with a separable
25x25 Gaussian.  The historical builder writes the denominator as
``sigma_ccd_px / 2``, so the **actual** Gaussian standard deviation of that kernel
is half the stored ``sigma_ccd_px`` value.  That /2 is a convention, not a
physical constant, and it was the reason a historical fit of ``4.33`` was
mistaken for a 4.33-px-wide PSF when the kernel was only 2.17 px wide.

This module makes the conversion explicit and provides an *actual-sigma* API so
callers can configure the deploy PSF from the measured flat-field width without
repeating the /2 at scattered call sites.  The legacy stored-parameter path is
preserved bit-for-bit in ``FrozenDefocusForward``; the two paths never mix.

Evidence: ``report/shape_trials/forward_recalib_offline_20261210/`` §2.
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

#: Standard Gaussian FWHM = 2 * sqrt(2 ln 2) * sigma.
GAUSSIAN_FWHM_TO_SIGMA: float = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

#: Half-width of the separable kernel: grid ``[-12, 12]`` -> 25 taps.
BLAZE_KERNEL_HALF_WIDTH_PX: int = 12

#: Measured 20261209 flat-field FWHM, ``(x, y)`` CCD px (report §2.2).
DEPLOY_FLAT_FWHM_CCD_PX: tuple[float, float] = (16.0, 14.0)

#: Deploy target: actual Gaussian sigma per axis, ``(x, y)`` CCD px.
#: 16 / 2.3548 = 6.79, 14 / 2.3548 = 5.94.  The equivalent *stored* parameter
#: would be about 13.6 / 11.9 (report §2.3, option B).
DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX: tuple[float, float] = (6.79, 5.94)

#: Half-width used with the deploy sigma above.  The historical 12-tap kernel
#: truncates a sigma=6.79 Gaussian at 1.8 sigma, so its *measured* sigma falls
#: to ~5.73 px even with the right denominator.  24 taps (49x49, ~3.5 sigma)
#: bring the measured sigma back to within 0.3% of the configured value.
#: The legacy stored-parameter path keeps its original 12-tap kernel.
DEPLOY_BLAZE_KERNEL_HALF_WIDTH_PX: int = 24


def stored_to_actual_sigma_ccd_px(sigma_ccd_px: float) -> float:
    """Actual kernel Gaussian sigma (CCD px) of the legacy stored parameter."""
    value = float(sigma_ccd_px)
    if not np.isfinite(value):
        raise ValueError(f"sigma_ccd_px must be finite, got {sigma_ccd_px!r}")
    return value / 2.0


def actual_to_stored_sigma_ccd_px(sigma_actual_ccd_px: float) -> float:
    """Stored-parameter value that yields ``sigma_actual_ccd_px`` in the legacy kernel."""
    value = float(sigma_actual_ccd_px)
    if not np.isfinite(value):
        raise ValueError(f"sigma_actual_ccd_px must be finite, got {sigma_actual_ccd_px!r}")
    return 2.0 * value


def sigma_from_fwhm_ccd_px(fwhm_xy: tuple[float, float]) -> tuple[float, float]:
    """Convert an ``(x, y)`` Gaussian FWHM pair in CCD px to actual sigma."""
    fx, fy = (float(v) for v in fwhm_xy)
    if min(fx, fy) <= 0:
        raise ValueError(f"fwhm must be positive, got {fwhm_xy!r}")
    return (fx * GAUSSIAN_FWHM_TO_SIGMA, fy * GAUSSIAN_FWHM_TO_SIGMA)


def blaze_kernel_xy(
    sigma_actual_xy: tuple[float, float], *, half_width: int = BLAZE_KERNEL_HALF_WIDTH_PX
) -> npt.NDArray[np.float32]:
    """Separable ``(y, x)`` Gaussian kernel with *actual* sigma per axis.

    ``sigma_actual_xy`` is ``(sigma_x, sigma_y)`` in CCD px and is used directly
    as the Gaussian denominator (no /2).  The returned array is
    ``(2*half_width+1, 2*half_width+1)``, normalised to unit sum, arranged so
    that axis 0 is image ``y`` and axis 1 is image ``x``.
    """
    sx, sy = (float(v) for v in sigma_actual_xy)
    if not np.isfinite(sx) or not np.isfinite(sy) or sx <= 0 or sy <= 0:
        raise ValueError(
            f"sigma_actual_xy must be finite positive (x, y), got {sigma_actual_xy!r}"
        )
    if int(half_width) < 1:
        raise ValueError(f"half_width must be >= 1, got {half_width!r}")
    grid = np.arange(-int(half_width), int(half_width) + 1, dtype=np.float32)
    kx = np.exp(-0.5 * (grid / np.float32(sx)) ** 2)
    ky = np.exp(-0.5 * (grid / np.float32(sy)) ** 2)
    kx = (kx / kx.sum()).astype(np.float32)
    ky = (ky / ky.sum()).astype(np.float32)
    return (ky[:, None] * kx[None, :]).astype(np.float32)


def kernel_sigma_ccd_px(kernel: npt.ArrayLike) -> tuple[float, float]:
    """Measure a kernel's actual Gaussian sigma ``(x, y)`` by second moments.

    The kernel may be a 2-D array or a conv2d weight with leading singleton
    axes.  The grid is ``[-half_width, half_width]`` so a delta kernel measures
    0 and an isotropic Gaussian of denominator ``s`` measures ``(s, s)``.
    """
    arr = np.asarray(kernel, dtype=np.float64).squeeze()
    if arr.ndim != 2 or min(arr.shape) < 2:
        raise ValueError(f"kernel must be a 2-D array, got shape {arr.shape}")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"kernel must be square, got shape {arr.shape}")
    total = float(arr.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"kernel must have a positive finite sum, got {total!r}")
    prob = arr / total
    half = (arr.shape[0] - 1) // 2
    grid = np.arange(-half, half + 1, dtype=np.float64)
    p_y = prob.sum(axis=1)  # row index -> y
    p_x = prob.sum(axis=0)  # column index -> x

    def _sigma(p: npt.NDArray[np.float64]) -> float:
        mean = float(np.dot(p, grid))
        var = float(np.dot(p, (grid - mean) ** 2))
        return float(np.sqrt(max(var, 0.0)))

    return (_sigma(p_x), _sigma(p_y))
