"""Bench-physics switches for the differentiable far-field forward.

Why this module exists
----------------------
The frozen :func:`ml.phase_retrieval.diff_forward.far_field_intensity` models an
*ideal* panel: the phase covers the whole model grid, the grey encoding is one of
the two linear laws, the far field is a pure Fourier transform, and the camera is
an ideal sampler. The 2026-12-21 discrimination experiment (issue #270) showed
that this model cannot explain the measured frames. This module adds the four
bench facts that the ideal model omits, each behind its own switch, so every one
of them can be turned on alone and its effect measured:

* :class:`EncodeMode` / :func:`encode_phase_to_gray` -- grey encoding (2*pi maps
  to 1023 or to the LUT's calibrated 993, or the inverse LUT itself).
* :func:`gated_amplitude` -- the phase only acts inside the illuminated pupil;
  outside it the panel leaves the light unmodulated (zero-order), so the pupil
  edge and the halo carry an unmodulated amplitude instead of the probe phase.
* :class:`CameraModel` / :func:`camera_sample` -- the crop sampling (``crop_bin``)
  and the detector point spread against the measured flat-field PSF.
* :class:`PropagationModel` / :func:`defocus_phase` -- the defocus term as a
  pupil-plane quadratic phase at the SLM pitch. The forward is a Fraunhofer
  transform, so a free-space ASM kernel applied to the pupil field is
  dimensionally wrong (the CCD-pitch step implies a field of view smaller than
  any defocus structure and the band limit collapses to 1 bin); that route was
  removed after it reported a flat 1 px PSF at every ``dz``.
* :meth:`PropagationModel.focal_length_from_scale` -- the transform focal length
  implied by the measured flat-field width, replacing the ``1789 mm``
  defocus-compensation value (which is *not* the transform lens and inflates the
  PSF to about 1.1 mm).

Every public function is additive: with ``EncodeMode.LINEAR1023``, no gate, no
camera model and zero defocus, the result is bit-identical to the frozen recipe,
so no existing product changes. Note that :func:`encode_phase_to_gray` itself
defaults to ``LINEAR993`` (the measured panel ``gray_for_2pi``): the *engine* is
additive, but a caller that wants the historical law must say ``"linear1023"``,
as the bench driver does for its reference arm.

Measured anchors (2026-12-08 / 2026-12-21 bench, *measured*, not inferred)
-------------------------------------------------------------------------
* flat-field far-field FWHM: ``16 x 13`` CCD pixels, pixel pitch ``2.2 um``
  -> ``35.2 x 28.6 um``.
* camera full frame: ``2592 x 1944`` (``data/debug/.../bench_recover_...``
  manifests), 8-bit, exposure ``0.025 ms`` for the probes.
* probe capture crop: side ``1944`` centred on the optical axis, resampled to the
  frozen ``256 x 256`` model grid -> ``7.5938`` CCD px per grid pixel.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "EncodeMode",
    "GrayEncoding",
    "CameraModel",
    "PropagationModel",
    "SLM_LUT_ROOT",
    "MEASURED_FLAT_FWHM_PX",
    "PIXEL_PITCH_UM",
    "SLM_GRID_PITCH_UM",
    "SLM_PANEL_W",
    "PUPIL_RADIUS_PANEL_PX",
    "encode_phase_to_gray",
    "gated_amplitude",
    "camera_sample",
    "defocus_phase",
    "flat_psf_sigma_grid",
]

#: SLM serial whose LUT ships with the repo (the only calibrated panel here).
#: The directory name is deliberately *not* hard-coded: the serial is a data
#: identifier, so the module reads it from the captured LUT metadata instead.
SLM_LUT_ROOT = Path(__file__).resolve().parents[3] / "data" / "calib" / "lut"

#: Measured flat-field far-field FWHM, CCD pixels (``{shape}_flat_light_read_001``).
MEASURED_FLAT_FWHM_PX: tuple[float, float] = (16.0, 13.0)

#: Daheng MER2-507 pixel pitch, micrometres.
PIXEL_PITCH_UM = 2.2

#: Frozen probe-capture crop side on the camera, CCD pixels.
BENCH_CROP_SIDE = 1944

#: Frozen model grid side.
MODEL_GRID = 256

#: SLM-200 pixel pitch, micrometres (``bench_constants.SLM_PITCH_M``). The pupil
#: plane is sampled at this pitch; using the CCD pitch there is the error that
#: made a defocus propagate over a 3.9 um step and drop to a flat field.
SLM_GRID_PITCH_UM = 8.0

#: SLM panel width in pixels, used to convert a measured pupil radius in panel
#: pixels into the model grid.
SLM_PANEL_W = 1920

#: Measured illuminated-pupil radius, SLM panel pixels (2026-12-02 measurement at
#: ``(1050, 712.5)``). The forward's probe disk is ``PUPIL_FRAC`` of the grid,
#: i.e. ``0.5 * 1920 = 960`` panel px; the bench sees 262, so the aperture the
#: diffraction limit is computed from is this one.
PUPIL_RADIUS_PANEL_PX = 262.0


class EncodeMode(str, Enum):
    """How a phase in radians is turned into panel grey levels."""

    LINEAR1023 = "linear1023"
    LINEAR993 = "linear993"
    LUT = "lut"


@dataclass(frozen=True)
class GrayEncoding:
    """A grey encoding plus what it is (and is not) allowed to claim.

    Attributes:
        mode: which encoding produced the grey map.
        used_path: LUT directory actually read, ``None`` for the linear laws.
        gray_for_2pi: grey level the encoding maps ``2*pi`` onto.
        lut_status: LUT metadata ``status`` reported by ``meta.json``; ``None``
            for the linear laws. The shipped LUT is ``provisional`` and its note
            says the inversion was judged untrustworthy.
        lut_notes: the LUT metadata note, verbatim.
        gray_for_2pi_device: the device-measured ``2*pi`` grey from ``meta.json``.
    """

    mode: EncodeMode
    used_path: str | None
    gray_for_2pi: float
    lut_status: str | None = None
    lut_notes: str | None = None
    gray_for_2pi_device: float | None = None

    @property
    def trustworthy(self) -> bool:
        """Whether this encoding may be quoted as the accurate one."""
        return self.mode is not EncodeMode.LUT or self.lut_status == "validated"

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly record, with the provisional disclosure spelled out."""
        return {
            "mode": self.mode.value,
            "used_path": self.used_path,
            "gray_for_2pi": self.gray_for_2pi,
            "lut_status": self.lut_status,
            "lut_notes": self.lut_notes,
            "gray_for_2pi_device": self.gray_for_2pi_device,
            "trustworthy": self.trustworthy,
            "disclosure": _lut_disclosure(self.mode, self.lut_status),
        }


def _lut_disclosure(mode: EncodeMode, status: str | None) -> str:
    if mode is not EncodeMode.LUT:
        return "linear law; no LUT involved"
    if status == "validated":
        return "LUT validated; may be quoted as the calibrated encoding"
    return (
        "LUT is provisional and its inversion is annotated as untrustworthy; "
        "this arm is reported as a lower bound of what the LUT would do, never "
        "as evidence that the LUT is more accurate than the linear law"
    )


def _lut_path(mode: EncodeMode, lut_dir: Path | None) -> Path | None:
    if mode is not EncodeMode.LUT:
        return None
    if lut_dir is not None:
        return Path(lut_dir)
    if not SLM_LUT_ROOT.exists():
        return SLM_LUT_ROOT
    candidates = sorted(p for p in SLM_LUT_ROOT.iterdir() if (p / "lut.npz").exists())
    return candidates[0] if candidates else SLM_LUT_ROOT


def encode_phase_to_gray(
    phase: np.ndarray,
    *,
    mode: EncodeMode | str = EncodeMode.LINEAR993,
    lut_dir: Path | None = None,
) -> tuple[np.ndarray, GrayEncoding]:
    """Encode a phase map in radians to SLM grey levels.

    Args:
        phase: phase in radians, any shape.
        mode: ``"linear1023"`` (historical default), ``"linear993"`` (the
            device-measured ``gray_for_2pi``, used when a panel actually
            responds there) or ``"lut"`` (inverse LUT from
            :func:`ao_shaping.utils.slm.slm_lut.load_lut`). The default is
            ``"linear993"``: the on-air path here is a *linear* grey law, and the
            only graded panel measurement says its ``2*pi`` sits at 993.
        lut_dir: override for the LUT directory; defaults to the shipped panel.

    Returns:
        ``(gray uint16 array, GrayEncoding)``.

    Raises:
        ValueError: unknown mode, or a LUT request when the directory is absent.
    """
    mode = EncodeMode(mode)
    arr = np.mod(np.asarray(phase, dtype=np.float64), 2.0 * np.pi)
    if mode is EncodeMode.LINEAR1023:
        gray = arr / (2.0 * np.pi) * 1023.0
        return np.clip(np.rint(gray), 0, 1023).astype(np.uint16), GrayEncoding(
            mode=mode, used_path=None, gray_for_2pi=1023.0
        )
    if mode is EncodeMode.LINEAR993:
        gray = arr / (2.0 * np.pi) * 993.0
        return np.clip(np.rint(gray), 0, 993).astype(np.uint16), GrayEncoding(
            mode=mode, used_path=None, gray_for_2pi=993.0
        )
    path = _lut_path(mode, lut_dir)
    if path is None or not path.exists():
        raise ValueError(f"LUT directory not found: {path}")
    from ao_shaping.utils.slm.slm_lut import load_lut

    lut = load_lut(path)
    meta = dict(lut.meta or {})
    inverse = np.asarray(lut.inverse_gray).astype(np.float64)
    index = arr / (2.0 * np.pi) * (inverse.size - 1)
    lo = np.clip(np.floor(index).astype(np.int64), 0, inverse.size - 1)
    hi = np.clip(lo + 1, 0, inverse.size - 1)
    frac = index - np.floor(index)
    gray = inverse[lo] * (1.0 - frac) + inverse[hi] * frac
    return np.clip(np.rint(gray), 0, 1023).astype(np.uint16), GrayEncoding(
        mode=mode,
        used_path=str(path),
        gray_for_2pi=float(meta.get("gray_for_2pi", 993.0)),
        lut_status=meta.get("status"),
        lut_notes=meta.get("notes"),
        gray_for_2pi_device=float(meta.get("gray_for_2pi", 993.0)),
    )


def gray_to_phase(gray: np.ndarray, encoding: GrayEncoding) -> np.ndarray:
    """Apply the *device* response of an encoding to a grey map.

    The linear laws map ``gray -> 2*pi * gray / max``; the LUT arm uses its
    forward table (``g_values`` -> ``phi``) first. This is the round trip that
    matters physically: a linear-encoded map sent to a panel whose real ``2*pi``
    sits at 993 grey comes out scaled by ``993 / 1023``.

    Args:
        gray: grey levels (any numeric array).
        encoding: the encoding the grey map was produced with.

    Returns:
        Phase in radians, same shape as ``gray``.
    """
    g = np.asarray(gray, dtype=np.float64)
    if encoding.mode is not EncodeMode.LUT:
        return g / encoding.gray_for_2pi * (2.0 * np.pi)
    from ao_shaping.utils.slm.slm_lut import load_lut

    lut = load_lut(Path(encoding.used_path))
    order = np.argsort(np.asarray(lut.g_values, dtype=np.float64))
    return np.interp(
        g,
        np.asarray(lut.g_values, dtype=np.float64)[order],
        np.asarray(lut.phi, dtype=np.float64)[order],
    )


def pupil_amplitude_numpy(grid: int = 256) -> np.ndarray:
    """Amplitude of the frozen model, same definition as the torch helper.

    Duplicated here only so the bench switches can build a gated amplitude
    without importing torch; the definition is ``sqrt`` of the Gaussian source
    intensity, nothing else.
    """
    from ml.gsnet.dataset import make_source_intensity

    intensity = np.asarray(make_source_intensity(grid, "gaussian"), dtype=np.float64)
    return np.sqrt(np.maximum(intensity, 0.0))


def gated_amplitude(
    amplitude: np.ndarray,
    *,
    radius_frac: float,
    inside_amplitude: np.ndarray | None = None,
    outside_amplitude: float | None = None,
) -> np.ndarray:
    """Split a pupil amplitude into an inside and an outside part by a disk.

    The frozen forward applies one amplitude (the Gaussian source) everywhere on
    the grid because nothing is gated. On the bench only the light inside the
    illuminated pupil carries the panel phase; light outside it reaches the camera
    unmodulated, so it must keep an amplitude while its phase stays zero.

    Args:
        amplitude: amplitude map on the model grid.
        radius_frac: gate radius as a fraction of the grid side (``0.5`` equals
            the radius of the frozen probes' illuminated disk: ``0.5 * grid``).
        inside_amplitude: amplitude kept inside the gate; defaults to
            ``amplitude`` itself.
        outside_amplitude: scalar amplitude kept outside the gate; ``None``
            means zero (fully blocked). A value between zero and the flat level
            models the zero-order halo that the measured mats show.

    Returns:
        The gated amplitude map, same shape as ``amplitude``.
    """
    amp = np.asarray(amplitude, dtype=np.float64)
    if radius_frac <= 0.0:
        raise ValueError(f"radius_frac must be positive, got {radius_frac}")
    grid = amp.shape[0]
    idx = np.arange(grid, dtype=np.float64) - (grid - 1) / 2.0
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    mask = np.sqrt(xx**2 + yy**2) <= radius_frac * grid
    inside = amp if inside_amplitude is None else np.asarray(inside_amplitude, float)
    if outside_amplitude is None:
        outside = np.zeros_like(amp)
    else:
        outside = np.full_like(amp, float(outside_amplitude))
    return np.where(mask, inside, outside).astype(np.float64)


def flat_psf_sigma_grid(
    *,
    fwhm_px: tuple[float, float] = MEASURED_FLAT_FWHM_PX,
    crop_side: int = BENCH_CROP_SIDE,
    grid: int = MODEL_GRID,
) -> float:
    """Measured flat-field PSF width, converted to model-grid pixels.

    The measured FWHM is quoted in *CCD* pixels; the model grid samples the crop
    with ``crop_side / grid`` CCD pixels per grid pixel, so the same physical PSF
    is that many times narrower on the grid.

    Returns:
        Geometric-mean FWHM in grid pixels.
    """
    if crop_side <= 0 or grid <= 0:
        raise ValueError("crop_side and grid must be positive")
    scale = crop_side / float(grid)
    return float(np.sqrt(fwhm_px[0] * fwhm_px[1]) / scale)


@dataclass(frozen=True)
class CameraModel:
    """Sampling and detector response between the crop and the model grid.

    Attributes:
        crop_side: camera pixels spanned by the model grid side.
        binning: detector binning factor (1 for the bench captures).
        psf_fwhm_ccd_px: measured flat-field FWHM in CCD pixels.
        interp: interpolation order used by the resample (``1`` = linear, the
            frozen recipe; ``3`` = cubic).
        psf_blur: whether the measured PSF is convolved in after resampling.
        grid_out: output sample count; defaults to the model grid. A value below
            it models a detector that samples the crop coarser than the forward.
        rotation_deg: sensor rotation about the optical axis, degrees, positive
            counter-clockwise.
        axis_xy: measured optical-axis position in the output grid; ``None``
            keeps the forward's own convention (canvas centre).
    """

    crop_side: int = BENCH_CROP_SIDE
    binning: int = 1
    psf_fwhm_ccd_px: tuple[float, float] = MEASURED_FLAT_FWHM_PX
    interp: int = 1
    psf_blur: bool = False
    grid_out: int = MODEL_GRID
    rotation_deg: float = 0.0
    axis_xy: tuple[float, float] | None = None

    @property
    def sample_factor(self) -> float:
        """Detector samples per grid sample (``1.0`` when the model grid is it)."""
        if self.grid_out <= 0:
            raise ValueError(f"grid_out must be positive, got {self.grid_out}")
        return self.grid_out / float(MODEL_GRID)

    @property
    def ccd_px_per_grid_px(self) -> float:
        """How many (possibly binned) CCD pixels one model-grid pixel spans."""
        if self.binning <= 0:
            raise ValueError(f"binning must be positive, got {self.binning}")
        return self.crop_side / float(MODEL_GRID) * self.binning

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly record."""
        return {
            "crop_side": self.crop_side,
            "binning": self.binning,
            "ccd_px_per_grid_px": self.ccd_px_per_grid_px,
            "psf_fwhm_ccd_px": list(self.psf_fwhm_ccd_px),
            "psf_sigma_grid_px": flat_psf_sigma_grid(
                fwhm_px=self.psf_fwhm_ccd_px, crop_side=self.crop_side
            ),
            "interp": self.interp,
            "psf_blur": self.psf_blur,
            "grid_out": self.grid_out,
            "sample_factor": self.sample_factor,
            "rotation_deg": self.rotation_deg,
            "axis_xy": None if self.axis_xy is None else list(self.axis_xy),
        }


def camera_sample(
    intensity: np.ndarray,
    *,
    model: CameraModel,
    binning: int | None = None,
    psf_blur: bool | None = None,
) -> np.ndarray:
    """Apply a detector model to an already-resampled far field.

    Only the parts the frozen recipe omits are applied here: detector binning
    (area averaging, which is what a binned readout does) and the measured PSF
    blur. The crop and the interpolation to the grid stay in
    :func:`ml.phase_retrieval.diff_forward.crop_resample`, so this function is
    idempotent on an unbinned, unblurred model.

    Args:
        intensity: non-negative far field on the model grid.
        model: detector model.
        binning: override for ``model.binning``.
        psf_blur: override for ``model.psf_blur``.

    Returns:
        The detector-domain intensity (same shape when ``binning == 1``).
    """
    from scipy.ndimage import gaussian_filter

    arr = np.asarray(intensity, dtype=np.float64)
    out = arr
    factor = model.binning if binning is None else int(binning)
    if factor > 1:
        if arr.ndim != 2:
            raise ValueError(f"intensity must be 2-D, got shape {arr.shape}")
        height, width = arr.shape
        if height % factor or width % factor:
            raise ValueError(
                f"grid {height}x{width} is not divisible by binning {factor}"
            )
        out = arr.reshape(height // factor, factor, width // factor, factor).mean(
            axis=(1, 3)
        )
    if model.psf_blur if psf_blur is None else psf_blur:
        fwhm = float(np.sqrt(model.psf_fwhm_ccd_px[0] * model.psf_fwhm_ccd_px[1]))
        sigma = fwhm / model.ccd_px_per_grid_px / 2.3548
        out = gaussian_filter(out, sigma=sigma, mode="constant")
    return out


@dataclass(frozen=True)
class PropagationModel:
    """Propagation between the SLM plane and the camera.

    The bench is a Fourier transform: with the ideal lens the camera sits at the
    back focal plane and the transform itself needs no propagation distance.
    The measured camera plane is additionally defocused by the compensation ``D``
    (``f_v = 1789 mm``, ``D = +0.559 m^-1``). ``D`` is a defocus in angle space,
    ``dz = D * f_t^2``, and the transform focal length ``f_t`` is **not** the
    ``1789 mm`` compensation value; it is fixed by the measured geometry
    (``lambda * f_t / pitch`` per grid pixel), see
    :meth:`focal_length_from_scale`.

    ``dz`` is applied by :func:`defocus_phase` as a quadratic phase on the pupil
    plane sampled at :data:`SLM_GRID_PITCH_UM`, before the transform. The field
    passed to that helper is the pupil field, so ``pixel_pitch_um`` there is the
    SLM pitch; the CCD pitch only enters the detector model in
    :class:`CameraModel`.

    Attributes:
        enabled: whether the defocus is applied at all.
        dz_mm: defocus distance in millimetres (``0`` keeps the pure FFT).
        wavelength_nm: laser wavelength.
        pixel_pitch_um: pupil-plane sampling pitch, micrometres.
        f_t_mm: transform lens focal length, if it is known independently.
        diopter: measured defocus compensation in ``1/m``.
    """

    enabled: bool = False
    dz_mm: float = 0.0
    wavelength_nm: float = 1064.0
    pixel_pitch_um: float = SLM_GRID_PITCH_UM
    f_t_mm: float | None = None
    diopter: float = 0.559

    def focal_length_from_scale(self, psf_fwhm_grid_px: float) -> float:
        """Transform focal length from the measured flat-field width.

        This is a *scale* inversion, not an Airy inversion: the anchor
        (:func:`flat_psf_sigma_grid`) is a Gaussian second-moment FWHM of a
        scattered, nearly flat field whose envelope sits at about the pupil edge
        (262 SLM px of 960 half-panel). With a width of less than the diffraction
        limit the Airy form would return a focal length *below* the bench, which
        is not a physical bench number.

        The Airy diffraction limit of that pupil is ``du = lambda*f/(D*cos)`` on
        the transformed grid, and resampling the grid to the capture crop scales
        it by ``crop_side / n_air``. Solving
        ``fwhm_grid = 1.028 * du * crop_side / n_air`` for ``f`` gives the value
        below. Like every other derived distance here it is a diagnostic: the
        defocus term never feeds a judgement.

        Args:
            psf_fwhm_grid_px: measured far-field FWHM in model-grid pixels.

        Returns:
            Focal length in millimetres.
        """
        lam_mm = self.wavelength_nm * 1e-6
        cos_theta = np.sqrt(1.0 - (lam_mm * 1e-3 / self.pixel_pitch_um) ** 2)
        aperture_mm = 2.0 * PUPIL_RADIUS_PANEL_PX * self.pixel_pitch_um * 1e-3
        n_air = float(BENCH_CROP_SIDE)
        return (psf_fwhm_grid_px * aperture_mm * n_air * cos_theta) / (
            1.028 * lam_mm * BENCH_CROP_SIDE
        )

    def effective_dz_mm(self) -> float:
        """``dz`` implied by ``diopter`` with the transform focal length."""
        if self.f_t_mm is None:
            raise ValueError("f_t_mm is required to convert a diopter to a distance")
        return float(self.diopter) * float(self.f_t_mm) ** 2 * 1e-3

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly record."""
        return {
            "enabled": self.enabled,
            "dz_mm": self.dz_mm,
            "wavelength_nm": self.wavelength_nm,
            "pixel_pitch_um": self.pixel_pitch_um,
            "f_t_mm": self.f_t_mm,
            "diopter": self.diopter,
            "effective_dz_mm": (
                self.effective_dz_mm() if self.f_t_mm is not None else None
            ),
        }


def defocus_phase(
    *,
    n: int,
    pixel_pitch_um: float,
    dz_mm: float,
    wavelength_nm: float,
) -> np.ndarray:
    """Quadratic phase of a defocus at the ``n x n`` plane sampled at ``pitch``.

    The bench forward is a Fraunhofer transform (an FFT), so defocus between the
    SLM and the lens belongs *at the SLM plane*, where the grid pitch is the SLM
    pitch, not the CCD pitch. Applying a free-space ASM kernel to a pupil-plane
    field sampled at the CCD pitch is dimensionally wrong: the sampling step
    implies a field of view far below the propagated structure, the angular
    spectrum is cut down to a fraction of a bin, and the result is a flat field
    whatever ``dz`` is.

    The quadratic phase below is ``exp(i*pi*a*r^2)`` with
    ``a = -1/(lambda*dz)`` and ``r`` in metres on ``n`` samples of ``pitch``;
    it reproduces a thin-lens-like defocus of ``dz`` to first order and needs no
    propagation bandwidth.

    Args:
        n: side of the square plane.
        pixel_pitch_um: plane sampling pitch in micrometres.
        dz_mm: defocus distance in millimetres; its sign sets the curvature.
        wavelength_nm: laser wavelength.

    Returns:
        Complex ``(n, n)`` phase factor of unit modulus.
    """
    if dz_mm == 0.0:
        return np.ones((n, n), dtype=np.complex128)
    lam_m = float(wavelength_nm) * 1e-9
    pitch_m = float(pixel_pitch_um) * 1e-6
    idx = (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) * pitch_m
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    a = -np.pi / (lam_m * float(dz_mm) * 1e-3)
    return np.exp(1j * a * (xx**2 + yy**2))
