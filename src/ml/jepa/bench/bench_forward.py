"""Bench-corrected far-field forward for the JEPA offline arms.

Why this module exists
----------------------
The frozen Task A / Task B forwards are *ideal* transforms. The bench is not:
``ml.phase_retrieval.bench_physics`` (issue #270) measured the four differences
that matter and parameterised them --

* only the illuminated pupil carries the panel phase (radius ``262`` SLM px of a
  ``960`` px half-panel); light outside it arrives unmodulated,
* ``2*pi`` is ``993`` grey levels on this panel, not ``1023``,
* the detector samples (and may blur),
* the camera plane carries a measured defocus ``D``.

This module is the **adapter** that carries a JEPA arm's own field into those
switches and back to the arm's native far-field shape. It re-implements none of
the four rules: every numeric one is imported from ``bench_physics``.

Two recipes
-----------
**Fourier (Task A, 2f SLM).** ``forecast_fourier`` reproduces
:func:`ml.phase_retrieval.diff_forward.reference_far_field_float64` exactly when
every switch is off, and layers the gate / encoding *before* the transform
(the panel quantises the phase where the light is) and the defocus / detector
after it. The gate is a disk of ``pupil_scale * 0.5 * grid`` grid px, i.e.
``262/960`` of the half-panel the frozen forward modulates.

**Pupil disk (Task B, DM).** ``TaskBEnv._frame`` already gates the entrance with
its own Gaussian illumination inside ``pupil_radius_px``; its transform is
therefore the bench recipe with ``pupil_scale = 1``. ``forecast_pupil``
reproduces that frame at machine precision with the switches off, and adds the
scaled pupil (``pupil_scale``) plus the measured defocus and detector.

Contract
--------
Callers pass **phase in radians** (``+phase`` is *modulated*), never volts: the
DM law is the arm's, the bench's is only what happens to the phase afterwards.
Every method returns the caller's native shape so a corrected frame drops into
the frozen arm code without a shape branch.

No claim
--------
A bench-corrected frame is a second *diagnostic* reading of the same frozen
seed; it never reopens a frozen gate (see ``docs/slm/slm_mil_transfer_methodology.md``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ml.phase_retrieval import bench_physics as bp
from ml.phase_retrieval.diff_forward import (
    DEFAULT_CROP_SIDE,
    DEFAULT_GRID,
    AA_TRUNCATE,
    _anti_alias_sigma,
    crop_resample,
    linear_resample_matrix,
)

__all__ = [
    "PANEL_HALF_PX",
    "PANEL_W_PX",
    "PANEL_H_PX",
    "pupil_area_fraction",
    "PUPIL_RADIUS_CANDIDATES",
    "TASK_B_PUPIL_R_PX",
    "MEASURED_SHAPED_OVER_FLAT_FLUX",
    "MEASURED_OUTSIDE_PUPIL_AREA_FRACTION",
    "BenchForwardConfig",
    "BenchForward",
    "bench_deficit_report",
]

#: Half-width of the panel the frozen Task A forward modulates, SLM px
#: (``0.5 * 1920``); the measured pupil is ``262`` of it.
PANEL_HALF_PX = 960.0
#: Issue #270's two indistinguishable gate candidates.
PUPIL_RADIUS_CANDIDATES = (262.0, 235.0)
#: ``TaskBConfig.pupil_radius_px`` of the frozen task-B environment.
TASK_B_PUPIL_R_PX = 30.0
#: Measured shaped/flat total-flux ratio (``pilot_multishape_20261128_4shapes``,
#: exposure-normalised). A caption constant with a citable source, not a model
#: parameter: it bounds any simulated gain and is never used as an input.
MEASURED_SHAPED_OVER_FLAT_FLUX = 0.31
#: Panel size in SLM px; the illuminated pupil's area is a fraction of it. The
#: bench's pupil is a *circle* on the full ``1920`` x ``1200`` panel, so its
#: share is ``pi*R^2/(1920*1200)``, **never** the square-panel ``(R/960)^2``
#: approximation (that is ~20% too small at ``R=262`` and matches no frozen
#: source).
PANEL_W_PX = 1920.0
PANEL_H_PX = 1200.0


def pupil_area_fraction(radius_px: float = bp.PUPIL_RADIUS_PANEL_PX) -> float:
    """Share of the full panel covered by the illuminated pupil disk.

    The single definition of pupil geometry every report, probe and gate uses:
    ``pi * R^2 / (1920 * 1200)``. At the measured ``R = 262`` this is ``0.0936``
    (outside ``0.9064``); at the ``R = 235`` candidate it is ``0.0753``.
    """
    return float(np.pi * float(radius_px) ** 2 / (PANEL_W_PX * PANEL_H_PX))


#: Measured share of panel area outside the illuminated pupil, ``1 - pi*262^2/(1920*1200)``.
MEASURED_OUTSIDE_PUPIL_AREA_FRACTION = 1.0 - pupil_area_fraction()

#: Radians of the bench's phase range (kept explicit so the encoding direction
#: cannot be confused with a units change).
_TWO_PI = 2.0 * np.pi


def quantise_grey(phase: np.ndarray, mode: bp.EncodeMode) -> np.ndarray:
    """Bench grey round-trip of a phase map: encode, round to 10 bit, read back.

    ``bench_physics`` owns the encoding law (``gray_for_2pi``) and the inverse
    (``gray_to_phase``); this function only inserts the panel's own 10-bit
    rounding between them. It is applied where the panel is, i.e. to the phase
    the illuminated pupil carries.
    """
    gray, encoding = bp.encode_phase_to_gray(phase, mode=mode)
    # ``encode_phase_to_gray`` rounds to the panel's grey grid (993 or 1023
    # levels, ``gray_for_2pi`` per ``2*pi``); ``gray_to_phase`` then reads it
    # back at the device's own scale, which is the round trip the panel makes.
    return np.asarray(bp.gray_to_phase(gray, encoding), dtype=np.float64)


def _reference_amplitude(grid: int) -> np.ndarray:
    """``reference_far_field_float64``'s own amplitude for ``grid``.

    Its ``torch.sqrt(torch.clamp(x))`` (``pupil_amplitude``) and numpy's
    ``np.sqrt(np.maximum(x, 0))`` differ by one ulp on this data, which the FFT
    turns into ``~3e-8`` on the field, so the reference's expression is repeated
    here rather than approximated when every switch is off.
    """
    from ml.gsnet.dataset import make_source_intensity

    return np.sqrt(np.maximum(make_source_intensity(grid, "gaussian"), 0.0)).astype(
        np.float64
    )


@dataclass(frozen=True)
class BenchForwardConfig:
    """Which bench switches are on. All off reproduces the frozen forwards.

    Attributes:
        encode: ``None`` is no grey law; otherwise a ``bench_physics.EncodeMode``.
        gate_pupil_radius_px: gate radius in SLM panel px; ``None`` leaves the
            phase ungated (the frozen forward). ``262`` measured, ``235`` the
            issue #270 sensitivity candidate.
        outside_amplitude: amplitude the gate passes outside; ``None`` blocks it,
            a small positive value models the unmodulated zero-order halo.
        camera: detector model, or ``None`` for ideal sampling.
        camera_blur: whether the detector PSF is convolved in.
        defocus_diopter: defocus compensation ``D`` in ``1/m``; the bench value
            is ``0.559``. ``None`` is no defocus.
    """

    encode: bp.EncodeMode | None = None
    gate_pupil_radius_px: float | None = None
    outside_amplitude: float | None = None
    camera: bp.CameraModel | None = None
    camera_blur: bool = True
    defocus_diopter: float | None = None

    @property
    def pupil_scale(self) -> float:
        """Gate radius as a fraction of the frozen half-panel."""
        if self.gate_pupil_radius_px is None:
            return 1.0
        return float(self.gate_pupil_radius_px) / PANEL_HALF_PX

    @property
    def gated(self) -> bool:
        return self.gate_pupil_radius_px is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "encode": None if self.encode is None else self.encode.value,
            "gate_pupil_radius_px": self.gate_pupil_radius_px,
            "pupil_scale": self.pupil_scale,
            "outside_amplitude": self.outside_amplitude,
            "camera_blur": self.camera_blur,
            "defocus_diopter": self.defocus_diopter,
            "has_camera": self.camera is not None,
        }


class BenchForward:
    """Carry a JEPA arm field through ``bench_physics`` to its own far field.

    Args:
        config: bench switches (all off by default).
        grid: model-grid side (``256`` for task A, ``64`` for task B).
        wavelength_nm: laser wavelength, for the defocus quadratic phase.
    """

    def __init__(
        self,
        config: BenchForwardConfig | None = None,
        *,
        grid: int = DEFAULT_GRID,
        wavelength_nm: float = 1064.0,
    ) -> None:
        self.config = config or BenchForwardConfig()
        self.grid = int(grid)
        self.wavelength_nm = float(wavelength_nm)
        self._matrix_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._aa_cache: dict[tuple[int, int], torch.Tensor | None] = {}

    # ---------------------------------------------------------------- presets
    @classmethod
    def frozen(cls, *, grid: int, wavelength_nm: float = 1064.0) -> "BenchForward":
        """Every switch off: the frozen forward's own physics."""
        return cls(BenchForwardConfig(), grid=grid, wavelength_nm=wavelength_nm)

    @classmethod
    def bench_default(
        cls,
        *,
        grid: int,
        gate: float = bp.PUPIL_RADIUS_PANEL_PX,
        wavelength_nm: float = 1064.0,
    ) -> "BenchForward":
        """The measured bench: gated pupil, ``2*pi = 993``, detector blur, defocus.

        The composition follows issue #270: the gate is the only
        order-of-magnitude term; the encoding and the detector are relative
        corrections; the defocus is physical but is not a gate.
        """
        return cls(
            BenchForwardConfig(
                encode=bp.EncodeMode.LINEAR993,
                gate_pupil_radius_px=float(gate),
                camera=bp.CameraModel(grid_out=int(grid)),
                camera_blur=True,
                defocus_diopter=0.559,
            ),
            grid=grid,
            wavelength_nm=wavelength_nm,
        )

    # ---------------------------------------------------------------- helpers
    def _matrix(self, n_in: int, n_out: int) -> torch.Tensor:
        key = (int(n_in), int(n_out))
        mat = self._matrix_cache.get(key)
        if mat is None:
            mat = linear_resample_matrix(n_in, n_out, dtype=torch.float64)
            self._matrix_cache[key] = mat
        return mat

    def _resample_map(self, arr: np.ndarray, n_out: int) -> np.ndarray:
        n_in = int(arr.shape[-1])
        if n_in == int(n_out):
            return arr
        w = self._matrix(n_in, n_out).numpy()
        return w @ arr @ w.T

    def _disk_mask(self, canvas: int, radius: float) -> np.ndarray:
        """Disk of ``radius`` px centred on the array's own centre."""
        idx = np.arange(canvas, dtype=np.float64) - (canvas - 1) / 2.0
        yy, xx = np.meshgrid(idx, idx, indexing="ij")
        return np.sqrt(xx**2 + yy**2) <= float(radius)

    def _defocus_dz_mm(self) -> float:
        """``D`` (angle space, ``1/m``) as a distance in mm.

        ``dz = D * f_t^2`` with the transform focal length ``f_t`` recovered from
        the *measured* flat-field width at this grid (issue #270: the ``1789 mm``
        value is the compensation, not the transform length).
        """
        d = float(self.config.defocus_diopter or 0.0)
        if d == 0.0:
            return 0.0
        fwhm_grid = bp.flat_psf_sigma_grid(grid=self.grid)
        scale = bp.PropagationModel(wavelength_nm=self.wavelength_nm)
        focal_mm = scale.focal_length_from_scale(fwhm_grid)
        return bp.PropagationModel(diopter=d, f_t_mm=focal_mm).effective_dz_mm()

    def _apply_defocus(self, field: np.ndarray) -> np.ndarray:
        if not self.config.defocus_diopter:
            return field
        # ``defocus_phase`` already returns the complex quadratic factor.
        quad = bp.defocus_phase(
            n=int(field.shape[-1]),
            dz_mm=self._defocus_dz_mm(),
            wavelength_nm=self.wavelength_nm,
            pixel_pitch_um=bp.SLM_GRID_PITCH_UM,
        )
        return field * quad

    # ----------------------------------------------------------------- Fourier
    def fourier_field(
        self,
        phase: np.ndarray,
        *,
        amplitude: np.ndarray | None = None,
    ) -> np.ndarray:
        """Modulated pupil field after the switches that act at the panel.

        The field lives in the *box* domain the frozen reference uses
        (``2 * round(grid/2)`` samples, reached with the reference's own
        ``order=1`` ``grid_mode`` resampling), so a switch-off call is that
        reference's field array.
        """
        phase = np.asarray(phase, dtype=np.float64)
        grid = int(phase.shape[-1])
        box = self._box(grid)
        amp = (
            _reference_amplitude(grid)
            if amplitude is None
            else np.asarray(amplitude, dtype=np.float64)
        )
        if np.shape(amp)[-1] != grid:
            amp = self._resample_map(amp, grid)
        # Box resampling is the reference's own
        # ``scipy.ndimage.zoom(..., order=1, grid_mode=True)``; its constant
        # padding at the box border is physical here (it is what the frozen
        # numpy reference does), so it is not swapped for the interior-only
        # linear matrix.
        phase_box = self._zoom_box(phase, box)
        amp_box = self._zoom_box(np.asarray(amp), box)
        if not self.config.gated:
            if self.config.encode is not None:
                phase_box = quantise_grey(phase_box, self.config.encode)
            return amp_box * np.exp(1j * phase_box)
        # ``pupil_scale`` is a fraction of the half-panel (960 px = the grid's
        # half side), and this box shares the panel's sampling, so the radius in
        # box px is ``pupil_scale * box/2``.
        mask = self._disk_mask(box, self.config.pupil_scale * box / 2.0)
        phase_in = np.where(mask, phase_box, 0.0)
        if self.config.encode is not None:
            phase_in = np.where(
                mask, quantise_grey(phase_in, self.config.encode), phase_in
            )
        if self.config.outside_amplitude is None:
            amp_in = np.where(mask, amp_box, 0.0)
        else:
            amp_in = np.where(mask, amp_box, float(self.config.outside_amplitude))
        return amp_in * np.exp(1j * phase_in)

    def forecast_fourier(
        self,
        phase: np.ndarray,
        *,
        crop_side: int = DEFAULT_CROP_SIDE,
        centre: tuple[int, int] | None = None,
        amplitude: np.ndarray | None = None,
        aa_kernel: torch.Tensor | None = None,
    ) -> np.ndarray:
        """2f far field of a pupil phase, bench switches included.

        With every switch off this is ``diff_forward.reference_far_field_float64``
        step for step: the pupil box and its ``order=1`` ``grid_mode`` zoom, the
        complex128 padded FFT, the reference's own scipy anti-alias filter and
        its ``grid_mode`` crop. The switches come before it (gate / encoding act on
        the panel phase) or after it (defocus, detector).

        Args:
            phase: ``(grid, grid)`` radians.
            crop_side: Fourier canvas side in CCD px (frozen bench crop).
            centre: optical axis in the canvas; ``None`` is the canvas centre.
                A shifted axis is not the frozen crop and goes through
                :func:`diff_forward.crop_resample`.
            amplitude: override the frozen pupil amplitude.
            aa_kernel: precomputed anti-alias kernel (``diff_forward.precompute``).

        Returns:
            ``(grid, grid)`` intensity (float64).
        """
        phase = np.asarray(phase, dtype=np.float64)
        grid = int(phase.shape[-1])
        box = self._box(grid)
        if box > crop_side:
            raise ValueError(f"pupil box {box} exceeds crop side {crop_side}")
        field = self.fourier_field(phase, amplitude=amplitude)
        if self.config.defocus_diopter:
            field = self._apply_defocus(field)
        canvas = np.zeros((crop_side, crop_side), dtype=np.complex128)
        y0 = (crop_side - box) // 2
        canvas[y0 : y0 + box, y0 : y0 + box] = field
        far = np.abs(np.fft.fftshift(np.fft.fft2(canvas))) ** 2
        if centre is not None:
            out = crop_resample(
                torch.as_tensor(far),
                crop_side=crop_side,
                grid=grid,
                centre=centre,
                matrix=self._matrix(crop_side, grid),
                kernel=aa_kernel,
            ).numpy()
        else:
            out = self._frozen_crop(far, crop_side=crop_side, grid=grid)
        intensity = np.asarray(np.real(out), dtype=np.float64)
        cam = self.config.camera
        if cam is not None:
            intensity = np.asarray(
                bp.camera_sample(
                    intensity, model=cam, psf_blur=self.config.camera_blur
                ),
                dtype=np.float64,
            )
        return intensity

    @staticmethod
    def _zoom_box(arr: np.ndarray, n_out: int) -> np.ndarray:
        """``scipy.ndimage.zoom(order=1, grid_mode=True)`` -- the reference's box resample."""
        from scipy.ndimage import zoom

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*grid-constant.*")
            return np.ascontiguousarray(
                zoom(
                    np.asarray(arr, dtype=np.float64),
                    int(n_out) / int(arr.shape[-1]),
                    order=1,
                    mode="constant",
                    cval=0.0,
                    grid_mode=True,
                )
            )

    @staticmethod
    def _box(grid: int) -> int:
        return 2 * int(round(grid * 0.5))

    @staticmethod
    def _frozen_crop(far: np.ndarray, *, crop_side: int, grid: int) -> np.ndarray:
        """The reference's last two stages: anti-alias blur, ``grid_mode`` zoom.

        Both are the reference's own calls: scipy's ``gaussian_filter``
        (``mode="mirror"``, ``truncate=4``) and scipy's
        ``zoom(order=1, grid_mode=True)``. Routing the blur through
        :func:`diff_forward.crop_resample` is *not* equivalent -- that helper's
        torch separable kernel pads edges with zeros and differs on the last
        row by up to ``4e-4`` relative -- so the reference's own calls stand.
        """
        from scipy.ndimage import gaussian_filter, zoom

        sigma = _anti_alias_sigma(crop_side, grid)
        blurred = far
        if sigma > 0.0:
            blurred = gaussian_filter(far, sigma, mode="mirror", truncate=AA_TRUNCATE)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*grid-constant.*")
            final = zoom(
                blurred,
                int(grid) / int(crop_side),
                order=1,
                mode="constant",
                cval=0.0,
                grid_mode=True,
            )
        return np.ascontiguousarray(final)

    def observe_fourier(
        self,
        phases: np.ndarray,
        *,
        blur_sigma_px: float = 1.0,
    ) -> np.ndarray:
        """``TaskAEnv.observe``-shaped batch observation through the bench forward.

        This is the drop-in for a task-A arm: same normalised + blurred two-channel
        observation, same shapes, but the far field is the bench's instead of
        ``Sim2f``'s ideal one. With every switch off it equals what
        ``TaskAEnv.observe(TaskAEnv.frames(phases))`` would be if its forward were
        the frozen reference recipe (the two forwards differ by design, so the
        equality that is asserted is against :meth:`forecast_fourier`, not against
        ``Sim2f``).

        Args:
            phases: ``(B, grid, grid)`` radians.
            blur_sigma_px: the observation blur (task A's ``1.0``).

        Returns:
            ``(B, 2, grid, grid)`` float32: normalised and blurred channels.
        """
        from torch.nn import functional as F

        arr = np.asarray(phases, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        if arr.ndim != 3:
            raise ValueError(f"phases must be (B, g, g), got {arr.shape}")
        frames = np.stack([self.forecast_fourier(p) for p in arr]).astype(np.float64)
        k = int(4 * blur_sigma_px + 1) | 1
        out = []
        for f in frames:
            total = max(float(f.sum()), 1e-300)
            norm = f / total
            blurred = F.avg_pool2d(
                F.pad(
                    torch.as_tensor(norm)[None, None], (k // 2,) * 4, mode="replicate"
                ),
                k,
                stride=1,
            )[0, 0].numpy()
            out.append(np.stack([norm, blurred]))
        return np.asarray(out, dtype=np.float32)

    # -------------------------------------------------------------- pupil disk
    def forecast_pupil(
        self,
        phase: np.ndarray,
        *,
        illumination: np.ndarray,
        pupil_radius_grid_px: float = TASK_B_PUPIL_R_PX,
        window_side: int = 64,
        padding: int = 4,
        counts_per_unit: float = 1.0,
    ) -> np.ndarray:
        """``TaskBEnv``-style far field with the bench switches layered on.

        Args:
            phase: ``(grid, grid)`` modulated phase (``dm - truth`` in the
                environment's convention).
            illumination: the entrance amplitude the environment uses (its
                Gaussian inside the pupil, zeros outside); required so the
                caller cannot silently substitute a different beam.
            pupil_radius_grid_px: entrance-pupil radius, arm-grid px.
            window_side: far-field window side the arm reads (``ccd_px``).
            padding: FFT zero-padding factor (``far_field_padding``).
            counts_per_unit: peak counts per ms times exposure, so the result is
                in the environment's own counts (``1.0`` gives the orthonormal
                intensity).

        Returns:
            ``(window_side, window_side)`` intensity.

        With every switch off this equals ``TaskBEnv._frame(noise=False) /
        (peak_counts_per_ms * exposure_ms)`` to float64 rounding: the same
        padded FFT, the same window, the same illumination, which is what the
        frozen forward already is.
        """
        phase = np.asarray(phase, dtype=np.float64)
        amp = np.asarray(illumination, dtype=np.float64)
        if amp.shape != phase.shape:
            raise ValueError(f"illumination {amp.shape} != phase {phase.shape}")
        grid = int(phase.shape[-1])
        if self.config.gated:
            disk = self._disk_mask(
                grid, float(pupil_radius_grid_px) * self.config.pupil_scale
            )
            phase_in = np.where(disk, phase, 0.0)
            if self.config.encode is not None:
                phase_in = np.where(
                    disk, quantise_grey(phase_in, self.config.encode), phase_in
                )
            if self.config.outside_amplitude is None:
                amp_in = np.where(disk, amp, 0.0)
            else:
                amp_in = np.where(disk, amp, float(self.config.outside_amplitude))
        else:
            phase_in = (
                phase
                if self.config.encode is None
                else quantise_grey(phase, self.config.encode)
            )
            amp_in = amp
        field = self._apply_defocus(amp_in * np.exp(1j * phase_in))
        n = grid * int(padding)
        padded = np.zeros((n, n), dtype=np.complex128)
        lo = (n - grid) // 2
        padded[lo : lo + grid, lo : lo + grid] = field
        ff = np.fft.fftshift(np.abs(np.fft.fft2(padded, norm="ortho")) ** 2)
        c = n // 2
        half = int(window_side) // 2
        win = ff[
            c - half : c - half + int(window_side),
            c - half : c - half + int(window_side),
        ]
        cam = self.config.camera
        if cam is not None:
            win = np.asarray(
                bp.camera_sample(win, model=cam, psf_blur=self.config.camera_blur),
                dtype=np.float64,
            )
        return win * float(counts_per_unit)


def bench_deficit_report(
    *,
    shaped_frame: np.ndarray | None = None,
    flat_frame: np.ndarray | None = None,
    shaped_exposure_s: float | None = None,
    flat_exposure_s: float | None = None,
) -> dict[str, Any]:
    """The two flux facts that bound any simulated gain, measured where possible.

    Args:
        shaped_frame: a real shaped far field (optional).
        flat_frame: the flat far field of the same capture (optional).
        shaped_exposure_s: shaped exposure, seconds; normalises the ratio.
        flat_exposure_s: flat exposure, seconds.

    Returns:
        Outside-pupil area share, the measured shaped/flat flux when frames and
        exposures are supplied (exposure-normalised), and the citable caption
        constant labelled as a caption rather than a measurement.
    """
    report: dict[str, Any] = {
        "outside_pupil_area_fraction": MEASURED_OUTSIDE_PUPIL_AREA_FRACTION,
        "outside_pupil_area_fraction_source": "1-pi*262^2/(1920*1200), issue #270 pupil geometry",
        "caption_shaped_over_flat_flux": MEASURED_SHAPED_OVER_FLAT_FLUX,
        "caption_source": "pilot_multishape_20261128_4shapes, exposure-normalised",
        "measured_shaped_over_flat_flux": None,
        "measured_shaped_over_flat_flux_note": (
            "exposure-normalised when supplied; only matched captures can be "
            "compared with the caption constant"
        ),
    }
    if shaped_frame is not None and flat_frame is not None:
        s = float(np.asarray(shaped_frame, dtype=np.float64).sum())
        f = float(np.asarray(flat_frame, dtype=np.float64).sum())
        raw = s / f if f > 0 else None
        report["raw_shaped_over_flat_counts"] = raw
        if (
            raw is not None
            and shaped_exposure_s
            and flat_exposure_s
            and shaped_exposure_s > 0
            and flat_exposure_s > 0
        ):
            report["measured_shaped_over_flat_flux"] = raw * (
                float(flat_exposure_s) / float(shaped_exposure_s)
            )
    return report
