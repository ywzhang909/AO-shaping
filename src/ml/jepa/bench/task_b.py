"""Task B: DM wavefront-sensorless correction on the frozen sim twins.

The stock simulators give us a mirror and a disturbance; this module turns them
into a countable environment whose *whole* observable is a far-field frame.

What an arm may see
-------------------
:class:`Observation` -- one ``(2, G, G)`` float32 stack: the frame normalised to
unit sum, plus a lightly blurred copy.  Nothing else.  :meth:`TaskBEnv.frames` is
the only public forward entry and it never touches the disturbance object, so an
arm cannot read the screen, the DM phase or the Strehl by accident;
:meth:`TaskBEnv.score` is the single place that does, and arms must not call it.

Physics
-------
* pupil phase = ``SimDmOptics.phase(v) + SimDisturbance.phase()`` on one grid,
* far field = ``|FFT(pupil)| ** 2``, pupil centred in a ``4x`` zero-padded window,
  ``fftshift``-ed and cropped to the camera, then scaled to counts.

Note the difference from :meth:`SimPibSystem.far_field`: that camera routine
resolves *each* frame to peak ``100`` grey levels, so absolute power (the very
thing PIB and SNR are made of) is thrown away and a fixed voltage yields an
identical frame forever.  Here the detector keeps a fixed exposure: counts are
scaled by one constant ``peak_counts_per_ms * exposure_ms`` with no per-frame
renormalisation, because the camera's total power is conserved by the DM while
the peak moves with the Strehl -- and the objective the arms chase is
:func:`peak_concentration`, the peak's share of that total.

The ``(2, G, G)`` observation stack carries the frame normalised to unit sum
(shape) plus a lightly blurred copy; the *objective* scalar is computed on the
fixed-exposure counts before that normalisation, so the brightness signal it
is made of survives it.

Measured calibration (see ``scripts/ml/jepa/generate_data_b.py --recalibrate``)
---------------------------------------------------------------------------------
With the 8x8 DM, a circular pupil of radius ``PUPIL_RADIUS_PX`` and a Gaussian
illumination, the mirror has only partial Zernike authority: projecting the
influence functions on the pupil and inverting them leaves a per-mode residual
of 0.3-0.7 of unit RMS for the vast majority of modes.  That is the point of the
task: the ceiling is the mirror, not the algorithm, and a controller has to find
the reachable part of the phase from intensity frames alone.

The disturbance is screened by ``SimDisturbance``; when the OOPAO backend is not
selected that class silently returns a numerically zero screen (the numpy
fallback yields ~1e-95 rad at these parameters), so :class:`TaskBEnv` forces
``AO_OOPAO_BACKEND=1`` *before* importing it and refuses to construct an
environment when no turbulence actually arrives.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import zlib

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

#: Fitted Zernike order of one scenario's injected disturbance (Noll 2..71).
ZERNIKE_MAX_ORDER = 14
N_MODES = 70

#: Pupil radius on the ``grid``-pixel panel and the Gaussian illumination waist.
#: Measured: ``R = 30`` keeps the disc inside the DM's actuator footprint
#: (rows/cols 4..60) while leaving the illumination taper inside the pupil,
#: which is what gives the mirror work to do; ``R = 26`` filled only 52% of the
#: panel and made the actuator clipping 5x worse per unit of corrected RMS.
PUPIL_RADIUS_PX = 30.0
BEAM_W0_PX = 21.33

#: ``rms_seed_rad`` = per-mode RMS of the injected Zernike combination over the
#: pupil.  The combination is ``rng.normal`` scaled to a *unit per-mode* RMS, so
#: the map's own RMS over the pupil is ``rms_seed_rad * sqrt(N_MODES)`` on
#: average (0.08 x sqrt(70) ~ 0.67 rad) -- quote the map RMS from
#: :meth:`TaskBEnv.score`, never the knob, when describing difficulty.
#:
#: Calibration ladder measured on the frozen scenario list (flat -> the codec's
#: exact correction, Strehl / the target's own PIB fraction): 0.08 ->
#: 0.71/0.87 Strehl, 0.599/0.648 PIB; 0.25 -> 0.09/0.50, 0.335/0.569; 0.50 ->
#: 0.02/0.23, 0.181/0.475.  0.08 is the easy edge of the protocol's band: the
#: flat frame already sits near 0.71 Strehl, so a *blind* controller has a few
#: points of headroom and no room to lose, and the mirror's own reachability
#: (``fit_residual`` median 0.66) caps the oracle at 0.87 -- an incomplete-
#: information control problem rather than a solvable inversion.
RMS_SEED_RAD = 0.08

#: Fraction of the mirror's available stroke one unit of action coefficient may
#: use.  ``SimDmOptics`` is exactly linear in volts (``opd_um = stroke_um*v/v_max``)
#: with the stroke *uncalibrated* at 1.5 um, so a per-mode gain fitted to "the
#: volts that produce this unit-L2 mode" is a physical statement about the model,
#: not a claim about the bench.  Capping at this fraction keeps every mode inside
#: the asymmetric rails (-300/+499 V, i.e. 0.9/1.5 um) and leaves the controller
#: room to spend more than one coefficient step on a mode.
CODE_HEADROOM = 0.5

#: Noll mode indices held by the action codec (Noll 2..71, i.e. order 14 minus
#: piston).  ``generate_zernike_phase`` is *not* additive across modes -- two
#: modes differ from the sum of their single-mode renders by several radians --
#: so the basis is evaluated here from the closed-form polynomials instead.
CODE_N_MODES = 64

#: ``active`` cutoff: a mode is controllable if its half period covers at least
#: this fraction of the pupil diameter.  Modes beyond that alias by sub-Nyquist
#: sampling rather than attenuate, so no controller can recover their sign from
#: frames and they are excluded from the learned action space.
ACTIVE_HALF_PERIOD_FRACTION = 0.08

#: Evaluation thresholds on the primary metric, fixed before any run.  They are
#: observation-achievable Strehl bands: at ``RMS_SEED_RAD`` every frozen scenario
#: starts between 0.62 and 0.77 flat and tops out at 0.80-0.91 with the codec's
#: exact correction, so 0.75 is a real improvement and 0.82 is near the mirror's
#: ceiling.  A threshold *below* the flat start would be cleared by doing nothing.
STREHL_THRESHOLDS: tuple[float, ...] = (0.75, 0.80, 0.82)

#: Target families: a separated target (bucket = a disc on the axis) and a ring
#: (bucket = an annulus).  Both are fixed bitmaps on a ``55 x 55`` canvas, so the
#: bucket geometry is identical across every scenario and arm.
FAMILIES: tuple[str, ...] = ("disc", "ring")
TARGET_PX = 55
DISC_RADIUS_PX = 14.0
RING_INNER_PX = 8.0
RING_OUTER_PX = 14.0

#: Disturbance tiers: a frozen screen versus a screen redrawn every step.
TIERS: tuple[str, ...] = ("static", "dynamic")


# --------------------------------------------------------------------------- zernike
def _radial(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    """Radial polynomial ``R_n^|m|`` (Noll sign convention, not normalised)."""
    m = abs(int(m))
    out = np.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        c = ((-1) ** k) * math.factorial(n - k) / (
            math.factorial(k)
            * math.factorial((n + m) // 2 - k)
            * math.factorial((n - m) // 2 - k)
        )
        out += c * rho ** (n - 2 * k)
    return out


def _noll_table(order: int) -> list[tuple[int, int, int]]:
    """``[(noll, n, m), ...]`` for Noll ``1 .. nk(order)``, ANSI/OSA ordering."""
    rows: list[tuple[int, int, int]] = []
    noll = 0
    for n in range(order + 1):
        for m in range(-n, n + 1, 2):
            noll += 1
            noll_order = n
            rows.append((noll, noll_order, m))
    # Noll 1 = piston, then tilt.  The loop above already yields n=0 -> j=1 and
    # n=1 -> j=2,3, which is exactly the standard ordering.
    return rows


def zernike_basis(
    order: int,
    resolution: int,
    radius: float,
    *,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Noll-ordered Zernike basis on a circular pupil.

    Returns:
        ``(basis, inside, noll)``: ``basis`` is ``(n_modes, res, res)`` float64
        (zero outside the pupil), ``inside`` is the ``(res, res)`` boolean pupil
        disk, ``noll`` the Noll index of each row.  With ``normalize=True`` each
        mode has unit RMS over ``inside`` and the set is mutually orthogonal to
        better than 1e-2 off-diagonal (measured), so coefficients are in radians
        of RMS per unit.

    Why not ``generate_zernike_phase``: that helper routes through
    ``zernike.RZern.eval_grid``, which is not additive (> 5 rad error for
    ``{4: 1} + {11: 1}``), and returns NaN outside the disk.  A basis that does
    not add is unusable as a linear action space.
    """
    g = int(resolution)
    yy, xx = np.mgrid[0:g, 0:g]
    x = (xx - g / 2.0 + 0.5) / radius
    y = (yy - g / 2.0 + 0.5) / radius
    rho = np.hypot(x, y)
    theta = np.arctan2(y, x)
    inside = rho <= 1.0

    table = _noll_table(order)
    raw = np.zeros((len(table), g, g), dtype=np.float64)
    for i, (_noll, n, m) in enumerate(table):
        r = _radial(n, m, rho)
        if m == 0:
            z = r
        elif m > 0:
            z = r * np.cos(m * theta)
        else:
            z = r * np.sin(-m * theta)
        raw[i] = np.where(inside, z, 0.0)

    if normalize:
        rms = np.sqrt(np.mean(raw[:, inside] ** 2, axis=1))
        rms = np.maximum(rms, 1e-12)
        raw = raw / rms[:, None, None]
    noll = np.asarray([t[0] for t in table], dtype=np.int64)
    return raw, inside, noll


# --------------------------------------------------------------------------- split
def split_of(family_index: int, tier_index: int) -> str:
    """Cell-wise split of the ``2 x 2`` family x tier table: one row trains, one tests.

    Cells are never cut: a whole ``(family, tier)`` cell goes to ``train`` or to
    ``test``, so the test set is disjoint by construction and covers both
    families (``disc`` tests on ``static``, ``ring`` on ``dynamic``).
    """
    return "train" if (family_index + tier_index) % 2 == 0 else "test"


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class TaskBConfig:
    """Everything that decides *what* the scenarios are, frozen per run."""

    seed: int = 0
    n_train: int = 18
    n_test: int = 6
    families: tuple[str, ...] = FAMILIES
    tiers: tuple[str, ...] = TIERS
    cn2_static: float = 1e-12
    cn2_dynamic: float = 1e-12
    l_min_m: float = 2e-3
    zernike_order: int = ZERNIKE_MAX_ORDER
    rms_seed_rad: float = RMS_SEED_RAD
    grid: int = 64
    pupil_radius_px: float = PUPIL_RADIUS_PX
    beam_w0_px: float = BEAM_W0_PX
    ccd_px: int = 64
    far_field_padding: int = 4
    panel_pixel_um: float = 8.0
    wavelength_nm: float = 1064.0
    dm_volts_min: float = -300.0
    dm_volts_max: float = 499.0
    exposure_ms: float = 0.2
    peak_counts_per_ms: float = 133.5
    read_sigma_counts: float = 1.0
    observation_blur_sigma_px: float = 1.0
    noise: bool = True
    max_steps: int = 8


# --------------------------------------------------------------------------- observation
@dataclass(frozen=True)
class Observation:
    """The one thing an arm may see: a far-field frame, no truth attached."""

    frame: np.ndarray  # (2, ccd_px, ccd_px) float32, fixed-exposure primary channel
    mean_counts: float
    step: int
    done: bool = False
    #: Fixed-region PIB fraction of *this* frame, in [0, 1]: power inside the
    #: detection annulus divided by the camera's total power.  A fixed region of
    #: the sensor, so an arm can measure it from its own frame with no privileged
    #: information.  Diagnostic only -- see ``objective``.
    bucket: float = 0.0
    #: The scalar an arm maximises, in [0, 1]: **peak concentration** -- the
    #: brightest pixel's share of the camera's total power.  Computed from the
    #: frame alone (no truth, no volts, no phase) and strictly monotone in the
    #: wavefront residual: over the 48 frozen train+test scenarios it rises on
    #: 100% of them at every oracle step toward the exact correction (median
    #: +0.238 at k=1.0, see ``objective_note``).
    objective: float = 0.0
    #: Truth Strehl at this step -- **evaluation only**.  Filled by the runner
    #: around each call (``ArmRunner`` sets it right after the step) so
    #: ``iters_to_strehl_*`` is a genuine Strehl-band crossing and not a
    #: reward coordinate; ``None`` while a scenario is driven by anything that
    #: is not the scoring runner, and arms must never read it.
    strehl: float | None = None
    #: The mirror command that produced this frame, as a command record (not a
    #: measurement): the scoring runner replays it to attach the truth Strehl of
    #: the step, which is what makes ``iters_to_strehl_*`` a real crossing.
    volts: np.ndarray | None = None

    def as_tensor(self, device: str | torch.device = "cpu") -> Tensor:
        return torch.as_tensor(np.asarray(self.frame), dtype=torch.float32, device=device).unsqueeze(0)


@dataclass
class StepResult:
    """``step`` returns the observation, the PIB objective and the spent calls."""

    observation: Observation
    reward: float  # bucket power fraction after the step, in [0, 1]
    calls: int
    done: bool


# --------------------------------------------------------------------------- scenario
@dataclass(frozen=True)
class Scenario:
    """One frozen (target family, disturbance tier, aberration seed) draw."""

    key: str
    index: int
    family: str
    tier: str
    split: str
    phase_seed: int
    detector_seed: int
    target: np.ndarray  # (TARGET_PX, TARGET_PX) unit sum
    bucket: np.ndarray  # (TARGET_PX, TARGET_PX) bool, the PIB region
    zernike_rad: np.ndarray  # (N_MODES,) coefficients, radians (unit-RMS basis)
    #: The PIB region this scenario's objective rewards: the target's own region
    #: (disc for a disc family, annulus for a ring family).  ``bucket`` above stays
    #: the *fixed* annulus the observation carries; ``target_bucket`` is the
    #: region whose power an arm must raise.
    target_bucket: np.ndarray = field(default_factory=lambda: np.zeros((TARGET_PX, TARGET_PX), bool))


# --------------------------------------------------------------------------- action codec
@dataclass(frozen=True)
class ActionCodec:
    """Frozen displacement vector <-> DM voltage encoding.

    **Why not raw volts.**  The protocol's device action is the voltage vector,
    and a controller may still send one (``TaskBEnv.apply_action`` accepts 64 V),
    but the mirror's reachable phase is not the span of the 64 voltage
    directions: each actuator is a separable Gaussian ``g_y (x) g_x``, so the
    image is the (much smaller) span of the influence functions.  Optimising 64
    voltages spends degrees of freedom on directions the mirror cannot move, and
    a world model learned over them is modelling null space.

    **Why not Zernike only.**  A dense ``8 x 8`` Gaussian-influence mirror cannot
    reproduce *global* Zernike modes: a least-squares fit of a unit-L2 defocus or
    coma leaves 56-94% relative error (the fit "succeeds" by attenuating the mode
    until whatever is left fits).  Projecting the disturbance onto Zernike and
    applying the mirror's inverse of it made Strehl *worse* on the bench
    construction (0.59 -> 0.25), because only ~59% of a Zernike map lands in the
    mirror's column space and it is not the part the sensor sees.

    **What.**  Coefficients (radians) on a frozen *camera-visible* orthonormal
    basis over the illuminated pupil, built once per environment by
    :meth:`TaskBEnv._fit_codec`:

    1. the Zernike rows (Noll 2..71) and the mirror's own influence columns are
       each low-pass filtered to the pupil-FFT window the camera actually sees
       (``|k| < ccd_px / 2``) -- what the sensor cannot see must not be a degree
       of freedom;
    2. the two sets are stacked, de-meaned and Gram-Schmidt'ed into
       ``n_modes`` unit-L2 rows, Zernike directions first so a coefficient keeps
       a recognisable name.

    ``mode_volts[i]`` are the actuator volts (least squares through the mirror's
    influence matrix) that *apply* ``basis[i]``; ``gain[i]`` is that vector's
    largest single-actuator draw, and ``fit_residual[i]`` is how far the mirror
    misses the row (median 0.66, max 0.92 -- the mirror's reachability limit,
    reported rather than hidden).  ``active`` marks the rows whose half period
    survives pupil sampling, i.e. the ones a controller can resolve from
    intensity frames.
    """

    n_modes: int = CODE_N_MODES
    zernike_order: int = ZERNIKE_MAX_ORDER
    gain: np.ndarray = field(default_factory=lambda: np.zeros(0))
    active: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # (n_modes, n_pix) unit-norm rows
    #: ``(n_modes, n_act)`` -- per unit coefficient, the actuator volts that
    #: produce exactly ``basis[i]`` (sign: *apply*, not subtract).
    mode_volts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    support: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    v_min: float = -300.0
    v_max: float = 499.0
    max_applied_rad: float = 0.0
    fit_residual: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_active(self) -> int:
        return int(self.active.sum())

    def volts_for(self, coeffs: np.ndarray) -> np.ndarray:
        """Coefficients (radians, unit-L2 over the pupil) -> volts that *apply* them.

        ``basis`` rows are unit-norm, so a coefficient ``c`` means the phase map
        ``c * basis[i]``.  ``mode_volts[i]`` is the actuator vector that
        reproduces ``basis[i]`` (fitted with its own sign against the mirror's
        positive-OPD influence matrix), so the action's volts are the plain sum
        ``sum_i c_i * mode_volts[i]``.  Nothing is negated here: whether a map
        corrects or doubles the disturbance is the *environment's* business
        (``total = dm_phase - truth_phase``), and a controller is free to ask
        for either.  Clipped to the rails; a request past the rails saturates.
        """
        d = np.asarray(coeffs, dtype=np.float64).ravel()
        if d.shape != (self.mode_volts.shape[0],):
            raise ValueError(
                f"coefficients must have {self.mode_volts.shape[0]} entries, got {d.shape}"
            )
        raw = d @ self.mode_volts
        return np.clip(raw, self.v_min, self.v_max)

    def coeffs_of(self, phase: np.ndarray) -> np.ndarray:
        """Pupil phase (radians) -> its coefficients on the unit-norm basis."""
        p = np.asarray(phase, dtype=np.float64)
        return self.basis @ p[self.support]

    def to_json(self) -> dict[str, Any]:
        return {
            "basis": "dm_svd_orthonormal_unit_l2",
            "n_modes": int(self.n_modes),
            "zernike_order": int(self.zernike_order),
            "n_active": self.n_active,
            "active_modes": np.flatnonzero(self.active).tolist(),
            "gain_volts_per_unit_l2": self.gain.tolist(),
            "max_applied_rad": float(self.max_applied_rad),
            "median_fit_residual": float(np.median(self.fit_residual)) if self.fit_residual.size else 0.0,
            "v_min": float(self.v_min),
            "v_max": float(self.v_max),
        }


# --------------------------------------------------------------------------- helpers
def _target_bitmaps() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two fixed targets plus the annulus bucket shared by both."""
    yy, xx = np.mgrid[0:TARGET_PX, 0:TARGET_PX]
    r = np.hypot(yy - (TARGET_PX - 1) / 2.0, xx - (TARGET_PX - 1) / 2.0)
    disc = (r <= DISC_RADIUS_PX).astype(np.float64)
    ring = ((r >= RING_INNER_PX) & (r <= RING_OUTER_PX)).astype(np.float64)
    annulus = ((r >= RING_INNER_PX) & (r <= RING_OUTER_PX)).astype(bool)
    return disc / disc.sum(), ring / ring.sum(), annulus


def tile_to(frame_shape: tuple[int, int], bitmap: np.ndarray) -> np.ndarray:
    """Tile a ``TARGET_PX``-sized bitmap out to a camera-shaped array."""
    t = int(np.ceil(max(frame_shape[0], frame_shape[1]) / TARGET_PX))
    return np.tile(bitmap, (t, t))[: frame_shape[0], : frame_shape[1]]


def bucket_power_fraction(frame: np.ndarray, bucket: np.ndarray) -> float:
    """Fraction of the frame's power inside ``bucket`` (a boolean mask)."""
    f = np.maximum(np.asarray(frame, dtype=np.float64), 0.0)
    total = float(f.sum())
    if total <= 0.0:
        return 0.0
    return float(f[bucket].sum() / total)


def peak_concentration(frame: np.ndarray) -> float:
    """The brightest pixel's share of the frame's total power, in [0, 1].

    The task-B objective: a fixed-exposure far-field camera's total power is
    conserved by the DM, so a closed-loop ``objective`` computed from this one
    number is strictly monotone in the wavefront residual (probe 19: 100% win
    rate at every oracle step toward the exact correction over the 48 frozen
    scenarios, median +0.238 relative to the 0 V start at k=1.0).  It uses only
    the observed frame -- no truth, no volts, no phase.
    """
    f = np.maximum(np.asarray(frame, dtype=np.float64), 0.0)
    total = float(f.sum())
    if total <= 0.0:
        return 0.0
    return float(f.max() / total)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else 0.0


def _half_period_px(mode: np.ndarray, pupil: np.ndarray) -> float:
    """Shortest spatial half period (px) of a mode, measured along its zero lines.

    Fits a straight line to the zero crossings of each row and of each column
    inside the illuminated disc, then takes the median spacing.  Rotational or
    sparse patterns degrade gracefully to a small number (i.e. *not* resolved),
    which is the conservative reading: an unresolvable high-order mode must not
    be advertised as recoverable from intensity frames.
    """
    spacing: list[float] = []
    mask = np.asarray(pupil, dtype=bool)
    for axis in (0, 1):
        m = mode if axis == 0 else mode.T
        pm = mask if axis == 0 else mask.T
        for row in range(m.shape[0]):
            valid = pm[row]
            if int(valid.sum()) < 4:
                continue
            x = np.flatnonzero(valid)
            v = m[row, x]
            s = np.sign(v)
            s = s[s != 0]
            if s.size < 2:
                continue
            k = np.flatnonzero(s[1:] != s[:-1])
            if k.size >= 2:
                spacing.append(float(np.median(np.diff(k))))
    return float(np.median(spacing)) if spacing else 0.0


# --------------------------------------------------------------------------- environment
def _frozen_phase(screen: np.ndarray) -> Callable[..., np.ndarray]:
    """Pin one disturbance realization: every ``phase()`` call returns ``screen``."""

    def phase(*_args: Any, **_kwargs: Any) -> np.ndarray:
        return screen

    return phase


class TaskBEnv:
    """DM + disturbance + far field as an interactive, countable environment."""

    def __init__(
        self,
        cfg: TaskBConfig | None = None,
        *,
        device: str = "cpu",
        splits: dict[str, Any] | None = None,
    ) -> None:
        os.environ.setdefault("AO_OOPAO_BACKEND", "1")
        from ao_shaping.drivers.sim.disturbance import DisturbanceConfig, SimDisturbance
        from ao_shaping.drivers.sim.dm_optics import SimDmOptics

        self.cfg = cfg or TaskBConfig()
        self.device = str(device)
        g = self.grid = int(self.cfg.grid)

        self.dm = SimDmOptics(
            slm_shape=(g, g),
            v_min=self.cfg.dm_volts_min,
            v_max=self.cfg.dm_volts_max,
            wavelength_nm=self.cfg.wavelength_nm,
        )
        self.n_actuators = int(self.dm.n_actuators)
        self._dm_phase = np.zeros((g, g), dtype=np.float64)

        self._disturbance_cfg = DisturbanceConfig(
            pixel_pitch_m=self.cfg.panel_pixel_um * 1e-6,
            wavelength_m=self.cfg.wavelength_nm * 1e-9,
            l_min=self.cfg.l_min_m,
            thermal_halo_pv_waves=0.0,
        )
        self._disturbance_cls = SimDisturbance
        self._disturbances: dict[str, Any] = {}
        # Strehl the episode started on (flat volts, this episode's screen) and
        # the RMS of the screen it started on, both stamped by ``reset``.
        self._start_strehl = 0.0
        self.initial_screen_rms = 0.0
        # Episode counter: keys the per-episode screen realization.
        self._resets = 0
        # Counters ``reset`` re-zeros and ``step`` advances.  Declared here too,
        # because ``reset`` scores the start frame through ``score()``, which
        # reads them before the first ``reset`` has finished.
        self.step_index = 0
        self.episode_calls = 0

        yy, xx = np.mgrid[0:g, 0:g]
        r = np.hypot(yy - g / 2.0 + 0.5, xx - g / 2.0 + 0.5)
        self.pupil = r <= float(self.cfg.pupil_radius_px)
        self.support = self.pupil & (np.exp(-(r**2) / (2.0 * self.cfg.beam_w0_px**2)) > 1e-6)
        self.illumination = np.where(
            self.pupil, np.exp(-(r**2) / (2.0 * self.cfg.beam_w0_px**2)), 0.0
        )

        self.fft_n = g * int(self.cfg.far_field_padding)
        self._pad_lo = (self.fft_n - g) // 2
        ccd = int(self.cfg.ccd_px)
        y0 = (self.fft_n - ccd) // 2
        self._window = (slice(y0, y0 + ccd), slice(y0, y0 + ccd))

        disc, ring, annulus = _target_bitmaps()
        # The objective *is* the target: a disc target is maximised by the power
        # inside that disc, a ring target by the power inside the annulus (whose
        # interior hole is the 0th order that already carries most of the light).
        # Bucketing a disc target's PIB on the annulus instead would score the
        # frame for filling a region the law never asks for, and the correction
        # that raises Strehl lowers that number (measured: -0.015 on every one of
        # the frozen scenarios), i.e. the objective would point away from the
        # task.  ``_target_bitmaps`` still returns the annulus because the
        # observation's bucket must be a *fixed* region shared by both families:
        # see ``Observation.bucket``.
        self._targets = {"disc": disc, "ring": ring}
        self._buckets = {"disc": annulus, "ring": annulus}
        self._target_buckets = {"disc": disc > 0, "ring": annulus}

        self._zern, self._zern_inside, self._noll = zernike_basis(
            self.cfg.zernike_order, g, float(self.cfg.pupil_radius_px)
        )
        self._zern_pupil = self._zern[:, self.support]  # (n_all, n_pix)
        self._zern_maps: dict[str, np.ndarray] = {}
        self.scenarios: list[Scenario] = (
            self._load_splits(splits) if splits is not None else self._build_scenarios()
        )

        self._codec: ActionCodec | None = None
        self._unless_cached: dict[str, np.ndarray] = {}
        self._current_volts = np.zeros(self.n_actuators, dtype=np.float64)
        #: Which space the last :meth:`apply_action` read its vector in
        #: ("coeffs" | "volts" | None); diagnostic, never an input.
        self.last_action_space: str | None = None
        self.scenario = self.scenarios[0]
        self.reset(self.scenarios[0])

    # ------------------------------------------------------------------ scenarios
    def _draw_zernike(self, rng: np.random.Generator) -> np.ndarray:
        """A random combination with unit *per-mode* RMS from Noll 2..71.

        ``rng.normal`` gives each coefficient unit variance, so the map's own RMS
        over the pupil is ``rms_seed_rad * sqrt(N_MODES)`` on average -- the score
        row reports the realised map RMS, which is the number to quote.
        """
        return rng.normal(size=N_MODES) * float(self.cfg.rms_seed_rad)

    def _build_scenarios(self) -> list[Scenario]:
        out: list[Scenario] = []
        for fi, family in enumerate(self.cfg.families):
            for ti, tier in enumerate(self.cfg.tiers):
                split = split_of(fi, ti)
                n = self.cfg.n_train if split == "train" else self.cfg.n_test
                for k in range(n):
                    index = len(out)
                    rng = np.random.default_rng([int(self.cfg.seed), index, 7919])
                    out.append(
                        Scenario(
                            key=f"{family}_{tier}_{k:03d}",
                            index=index,
                            family=family,
                            tier=tier,
                            split=split,
                            phase_seed=int(rng.integers(0, 2**31 - 1)),
                            detector_seed=int(rng.integers(0, 2**31 - 1)),
                            target=self._targets[family],
                            bucket=self._buckets[family],
                            target_bucket=self._target_buckets[family],
                            zernike_rad=self._draw_zernike(rng),
                        )
                    )
        return out

    def _load_splits(self, table: dict[str, Any]) -> list[Scenario]:
        out: list[Scenario] = []
        for row in table["scenarios"]:
            out.append(
                Scenario(
                    key=str(row["key"]),
                    index=int(row["index"]),
                    family=str(row["family"]),
                    tier=str(row["tier"]),
                    split=str(row["split"]),
                    phase_seed=int(row["phase_seed"]),
                    detector_seed=int(row["detector_seed"]),
                    target=self._targets[str(row["family"])],
                    bucket=self._buckets[str(row["family"])],
                    target_bucket=self._target_buckets[str(row["family"])],
                    zernike_rad=np.asarray(row["zernike_rad"], dtype=np.float64),
                )
            )
        return out

    def select(self, split: str, *, limit: int | None = None) -> list[Scenario]:
        rows = [s for s in self.scenarios if s.split == split]
        return rows[: int(limit)] if limit is not None else rows

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.scenarios:
            out[s.split] = out.get(s.split, 0) + 1
        return out

    def split_sha256(self) -> str:
        h = hashlib.sha256()
        for s in self.scenarios:
            h.update(
                (
                    f"{s.key}|{s.index}|{s.family}|{s.tier}|{s.split}|{s.phase_seed}"
                    f"|{s.detector_seed}|{','.join(f'{c:.17g}' for c in s.zernike_rad)}\n"
                ).encode()
            )
        return h.hexdigest()

    def table(self) -> dict[str, Any]:
        """The frozen split table, as it is written to ``splits.json``."""
        return {
            "config": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in self.cfg.__dict__.items()
            },
            "split_of": {
                f"{fi}_{ti}": split_of(fi, ti)
                for fi in range(len(self.cfg.families))
                for ti in range(len(self.cfg.tiers))
            },
            "scenarios": [
                {
                    "key": s.key,
                    "index": s.index,
                    "family": s.family,
                    "tier": s.tier,
                    "split": s.split,
                    "phase_seed": s.phase_seed,
                    "detector_seed": s.detector_seed,
                    "zernike_rad": s.zernike_rad.tolist(),
                }
                for s in self.scenarios
            ],
            "split_sha256": self.split_sha256(),
        }

    # ------------------------------------------------------------------ disturbance
    def _zernike_map(self, scenario: Scenario) -> np.ndarray:
        """The scenario's injected Zernike aberration as a full-grid phase map."""
        cached = self._zern_maps.get(scenario.key)
        if cached is not None:
            return cached
        coeffs = np.zeros(self._zern.shape[0], dtype=np.float64)
        n = min(coeffs.shape[0] - 1, scenario.zernike_rad.shape[0])
        coeffs[1 : n + 1] = scenario.zernike_rad[:n]
        phase = np.tensordot(coeffs, self._zern, axes=1)
        self._zern_maps[scenario.key] = phase
        return phase

    def _disturbance_real(self, scenario: Scenario) -> Any:
        """The screen an episode is standing on: frozen once per ``reset``.

        ``dynamic`` uses a stronger ``cn2`` (faster evolving turbulence), but the
        screen is *still frozen for the episode*: ``reset`` drops it so the next
        episode draws a fresh realization.  Letting every ``phase()`` call redraw
        made a frame depend on how many times the environment happened to read
        it (measured: two consecutive noiseless reads at one command gave
        objective 0.027461 vs 0.027871), which turned every arm's "improvement"
        into a comparison between two different disturbances.  The frozen screen
        is also what makes a reward a function of the command, which a closed
        loop needs.
        """
        # Keyed by (scenario, episode counter): an episode is a new realization, so
        # the counter is part of the identity.  A *re-bind* of the same episode --
        # scoring after an arm ran, which is not a new episode -- passes
        # ``reset(..., draw_new_screen=False)`` and keeps the counter, so the two
        # truth reads of one frame share one draw (measured before the split: B0,
        # which commands nothing at all, "gained" delta_strehl +0.0069 on a smoke
        # run, which is impossible if the start and end frames share a screen).
        key = f"{scenario.key}|{scenario.tier}|{int(scenario.phase_seed)}|{int(self._resets)}"
        d = self._disturbances.get(key)
        if d is None:
            cn2 = self.cfg.cn2_static if scenario.tier == "static" else self.cfg.cn2_dynamic
            d = self._disturbance_cls(
                type(self._disturbance_cfg)(
                    **{
                        **self._disturbance_cfg.__dict__,
                        "mode": scenario.tier,
                        "cn2": cn2,
                        # A fresh realization per *episode*, derived from the reset
                        # count: the screen is pinned for the episode (see below), so
                        # a constant seed would freeze every episode onto one screen
                        # and nothing would be random across resets.
                        "seed": (
                            int(scenario.phase_seed) * 1000003
                            + int(self.scenario.index) * 10007
                            + int(self._resets)
                        ),
                    }
                ),
                (self.grid, self.grid),
                beam_w0=self.cfg.beam_w0_px,
            )
            screen = d.phase()
            # ``SimDisturbance.phase()`` returns a *fresh* screen on every call in
            # ``dynamic`` mode, so an episode must pin the one it drew; otherwise
            # the freeze above only freezes the generator, never the realization.
            d.phase = _frozen_phase(screen)
            self.last_frame = None  # a new screen: no played frame at it yet
            if float(np.std(screen[self.pupil])) < 1e-3:
                raise RuntimeError(
                    "SimDisturbance returned a zero screen; the OOPAO turbulence backend is "
                    "unavailable (check AO_OOPAO_BACKEND / libs/OOPAO)"
                )
            self._disturbances[key] = d
        return d

    # The screen is reached only through ``_disturbance_real``; the alias keeps the
    # original name (and the test that bypasses the module's zero stub) working.
    _disturbance_for = _disturbance_real

    # ------------------------------------------------------------------ codec
    def codec(self) -> ActionCodec:
        """Frozen, lazily fitted once per environment (deterministic)."""
        if self._codec is None:
            self._codec = self._fit_codec()
        return self._codec

    def _influence(self) -> np.ndarray:
        """``(n_pix, n_act)`` influence matrix: pupil phase per volt of each actuator."""
        cached = self._unless_cached.get("_influence")
        if cached is not None:
            return cached
        support = self.support
        n_pix = int(support.sum())
        saved = self._dm_phase.copy()
        m = np.zeros((n_pix, self.n_actuators), dtype=np.float64)
        for i in range(self.n_actuators):
            v = np.zeros(self.n_actuators)
            v[i] = 1.0
            self._set_volts(v)
            m[:, i] = self._dm_phase[support]
        self._set_volts(np.zeros(self.n_actuators))
        self._dm_phase[:] = saved
        self._unless_cached["_influence"] = m
        return m

    def _influence_by_act(self) -> np.ndarray:
        """:meth:`_influence` transposed to ``(n_act, n_pix)`` (volt -> phase rows)."""
        return np.ascontiguousarray(self._influence().T)

    def _fit_codec(self) -> ActionCodec:
        """The mirror's orthonormal mode set -- target-reduced, hinged to Zernike.

        Measured why not Zernike.  A dense 8x8 Gaussian-influence mirror cannot
        reproduce *global* Zernike modes: least-squares fitting a unit-L2 defocus
        or coma leaves 56-94% relative error, and every unit-L2 row needs only
        ~1-3 V, i.e. the fit "succeeds" by attenuating the mode until whatever is
        left fits.  Only ~59% of a typical Zernike disturbance lands in the
        mirror's column space, and it is *not* the part that matters for the
        target: with a camera bucket that is the whole target, the Strehl-relevant
        term is the field over the bucket's angular span, which a uniform Zernike
        projection misses (measured: correcting the full Zernike projection took
        Strehl from 0.59 to 0.25, i.e. *worse*).

        What instead.  Two facts are composed:

        1. **The interior is invisible.**  The FFT of the pupil is windowed to
           ``ccd_px`` around the 0th order, so only ``|k| < ccd_px / 2`` of the
           pupil's Fourier content reaches the sensor; the rest is not an
           observation and must not be a degree of freedom.  Modes below the
           camera cutoff are what the optical system -- and so the mirror --
           should be optimising.
        2. **The modes are hinged to Zernike** so a coefficient has a physical
           name.  Take the Zernike basis (Noll 2..71), Gram-Schmidt it against the
           DM influence matrix's column space, and ``_fit_codec`` keeps the
           Zernike components plus the mirror's own modes, each projected into
           the low-pass (camera-visible) subspace and re-orthonormalised.  Every
           action coefficient then says "this much of Zernike mode j" or "this
           much of mirror mode i", and the mirror applies exactly that.

        ``gain[i]`` is the most any actuator needs for one unit of the mode;
        ``CODE_HEADROOM`` of the short rail caps it, so a controller composes
        several steps rather than setting one number.
        """
        support = self.support
        infl = self._influence()  # (n_pix, n_act)
        n_act = infl.shape[1]

        # Low-pass mask: the pupil-FFT window the camera actually sees.
        ccd = int(self.cfg.ccd_px)
        g = self.grid
        pad = self.fft_n
        lo = (pad - g) // 2
        k = np.fft.fftshift(np.abs(np.fft.fftfreq(pad)) * pad)
        ky, kx = np.meshgrid(k, k, indexing="ij")
        visible = ((np.abs(ky) < ccd / 2.0) & (np.abs(kx) < ccd / 2.0)) * 1.0

        def lowpass(phase_grid: np.ndarray) -> np.ndarray:
            """Project a full-grid pupil phase onto the camera-visible subspace."""
            f = np.zeros((pad, pad), dtype=np.complex128)
            f[lo : lo + g, lo : lo + g] = phase_grid
            s = np.fft.fftshift(np.fft.fft2(f))
            s *= visible
            back = np.fft.ifft2(np.fft.ifftshift(s)).real
            return back[lo : lo + g, lo : lo + g]

        # Zernike rows, low-passed and restricted to the pupil.
        zraw = self._zern_pupil_to_grid()
        n_pix = int(support.sum())
        zlp = np.zeros((N_MODES, n_pix), dtype=np.float64)
        for j in range(N_MODES):
            zlp[j] = lowpass(zraw[j])[support]

        # Mirror columns, low-passed: the mirror's *visible* action subspace.
        mlp = np.zeros_like(infl)
        for i in range(n_act):
            col = np.zeros((g, g), dtype=np.float64)
            col[support] = infl[:, i]
            mlp[:, i] = lowpass(col)[support]

        # Orthonormal basis by Gram-Schmidt over [Zernike | mirror], with a
        # pivoted order so the well-conditioned directions come first.
        cand = np.vstack([zlp, mlp.T])  # (N_MODES + n_act, n_pix)
        cand -= cand.mean(axis=1, keepdims=True)
        basis: list[np.ndarray] = []
        for row in cand:
            r = row.copy()
            for b in basis:
                r -= float(r @ b) * b
            n = float(np.linalg.norm(r))
            if n > 1e-9:
                basis.append(r / n)
            if len(basis) >= CODE_N_MODES:
                break
        n_use = len(basis)
        basis_arr = np.ascontiguousarray(np.vstack(basis))  # (n_modes, n_pix)

        # Volts for each basis mode through the mirror's own influence matrix
        # (infinite authority absent from the mirror is fine: the projection is
        # already confined to the visible subspace, which is a subset of the
        # mirror's reachable space only where the mirror spans it -- so a mode
        # that the mirror cannot reach at all is left with a flattened gain and
        # is reported, not silently acted on).
        # ``SimDmOptics`` is linear with a *positive* OPD, and the correction
        # enters the total phase as ``+ dm_phase``, so these volts apply
        # ``basis[i]`` itself.
        mode_volts = np.linalg.lstsq(infl, basis_arr.T, rcond=None)[0].T  # (n_modes, n_act)
        recon = infl @ mode_volts.T  # (n_pix, n_modes)
        rel = np.linalg.norm(recon - basis_arr.T, axis=0) / np.maximum(
            np.linalg.norm(basis_arr, axis=1), 1e-12
        )

        headroom = float(
            CODE_HEADROOM * min(abs(self.cfg.dm_volts_min), float(self.cfg.dm_volts_max))
        )
        # ``mode_volts[i]`` is the volts that apply one unit of ``basis[i]``;
        # ``gain[i]`` is its largest single-actuator draw.  A unit coefficient
        # above ``gain[i] > headroom`` would leave the rails, so that mode is
        # *not* exactly applicable, and :attr:`ActionCodec.fit_residual` keeps
        # the mirror-fit error alongside; nothing is silently rescaled.
        gain = np.maximum(np.abs(mode_volts).max(axis=1), 1e-12)
        max_applied = float(
            min(abs(self.cfg.dm_volts_min), float(self.cfg.dm_volts_max)) / headroom
        )

        # Modes a controller can resolve from intensity frames: half period
        # covering enough of the pupil to survive sampling.
        ray = float(self.cfg.pupil_radius_px)
        nyq_half_period = ACTIVE_HALF_PERIOD_FRACTION * 2.0 * ray
        active = np.zeros(n_use, dtype=bool)
        for i in range(n_use):
            full = np.zeros_like(support, dtype=np.float64)
            full[support] = basis_arr[i]
            active[i] = _half_period_px(full, self.pupil) >= nyq_half_period

        return ActionCodec(
            n_modes=n_use,
            zernike_order=self.cfg.zernike_order,
            gain=gain,
            active=active,
            basis=basis_arr,
            support=support,
            v_min=self.cfg.dm_volts_min,
            v_max=self.cfg.dm_volts_max,
            max_applied_rad=max_applied,
            fit_residual=rel,
            mode_volts=mode_volts,
        )

    def _zern_pupil_to_grid(self) -> np.ndarray:
        """``(N_MODES, grid, grid)`` Zernike maps, zeros outside the pupil."""
        g = self.grid
        out = np.zeros((N_MODES, g, g), dtype=np.float64)
        for j in range(N_MODES):
            m = np.zeros((g, g), dtype=np.float64)
            m[self.support] = self._zern_pupil[j + 1]
            out[j] = m
        return out

    # ------------------------------------------------------------------ lifecycle
    def reset(self, scenario: Scenario | None = None, *, episode: int | None = None) -> Observation:
        """Start an episode on ``scenario`` (default: the current one) at flat volts.

        ``episode`` names the screen realisation.  ``None`` takes the next one
        (:attr:`_resets`), which is what an arm's own ``reset`` does; passing the
        counter it got back (``env.episode``) *re-binds the same episode*, so a
        scoring look stands on the screen the arm measured.  A re-bind is not a
        new episode: the counter does not move and the disturbance cache is kept.
        """

        if scenario is not None:
            self.scenario = scenario
        fresh = episode is None
        if fresh:
            # A new episode draws a *new* screen realization (see
            # ``_disturbance_real``): the counter is what makes that deterministic
            # instead of a fresh draw on every read.
            self._resets += 1
            self._disturbances = {}
        else:
            # A re-bind keeps the cache: the arm's screen is already in it under
            # this counter, and dropping it would make the scoring look draw a
            # screen the arm never saw.
            self._resets = int(episode)
        if fresh:
            # Start-of-episode row, from the same staging as the serve: ``reset``
            # stages flat volts above, so this is the 0 V frame's truth and every
            # arm's row compares its end against the task's own start.
            row = self.score()
            self._start_strehl = float(row["strehl"])
            self.initial_screen_rms = float(row["initial_screen_rms_rad"])
        self._dm_phase = np.zeros((self.grid, self.grid), dtype=np.float64)
        self._current_volts = np.zeros(self.n_actuators, dtype=np.float64)
        self._set_volts(self._current_volts)
        self.step_index = 0
        self.episode_calls = 0
        # The frame the optic is standing on *as the camera played it*: set by
        # ``_frame`` so scoring can read back exactly what the arm measured.  A
        # noisy episode and a noiseless score of the same command differ by the
        # noise realization (~0.35e-3 of ``objective`` against a ~1.4e-3 total
        # correction), so scoring must use the played frame or it can contradict
        # the reward the arm optimised.
        self.last_frame: np.ndarray | None = None
        return self._observe(self._frame())

    def step(self, action: np.ndarray, *, noise: bool | None = None) -> StepResult:
        """Apply one action (coeffs or volts) and look once."""
        return self.step_apply(action, None, noise=noise)

    def step_info(self, action: np.ndarray) -> StepResult:
        """Evaluation-only preview: the command is not applied, so no call is paid.

        This exists so a scoreboard can compare arms on *one* play of the task --
        the frames the task itself serves -- instead of re-deriving each arm's
        frames from a fresh episode.  A disturbance screen is a property of an
        episode, not of a scenario, so an independent replay per arm necessarily
        stands on n different realisations across n arms, and the comparison then
        differs by more than the control law does (measured: a do-nothing arm,
        which commands nothing at all, "gained" delta_strehl +0.0069 on the first
        smoke run of this fix, and -0.0090 on the next one).  Releasing an arm's
        update the same way B4 is released would leak the true Zernike map into
        every blind arm and destroy the task; measuring the reward on the task's
        own play releases nothing.
        """
        return self.step_apply(action, None, noise=True, preview=True)

    def step_apply(
        self,
        action: np.ndarray,
        info: Any,
        *,
        noise: bool | None = None,
        preview: bool = False,
    ) -> StepResult:
        """Apply one action (``preview=False``) or score it without applying it."""
        if preview:
            codec = self.codec()
            a = np.asarray(action, dtype=np.float64).ravel()
            if a.shape == (codec.n_modes,):
                volts = codec.volts_for(a)
            elif a.shape == (self.n_actuators,):
                volts = a
            else:
                raise ValueError(f"action must be {self.n_actuators} volts or {codec.n_modes} coeffs")
            saved = self._current_volts
            self._current_volts = np.clip(volts, self.cfg.dm_volts_min, self.cfg.dm_volts_max)
            self._set_volts(self._current_volts)
            try:
                obs = self._observe(self._frame(noise=noise))
            finally:
                self._current_volts = saved
                self._set_volts(saved)
            return StepResult(observation=obs, reward=float(obs.objective), calls=0, done=False)
        calls = self.apply_action(action)
        frame = self._frame(noise=noise)
        self.step_index += 1
        self.episode_calls += 1
        obs = self._observe(frame)
        return StepResult(
            observation=obs,
            reward=float(obs.objective),
            calls=calls,
            done=self.step_index >= int(self.cfg.max_steps),
        )

    def apply_action(self, action: np.ndarray) -> int:
        """Set DM volts for ``action``; returns the forward calls it cost (0).

        **Which space a 64-vector is in.**  ``n_modes == n_actuators == 64``, so
        the shape alone cannot say whether a vector means coefficients or volts,
        and the old rule (check ``codec.n_modes`` first) read *every* 64-vector
        as coefficients.  Measured on ``disc_dynamic_000``: the exact correction
        in actuator space gives Strehl 0.880 through ``set_volts`` but 0.051
        through ``apply_action``, and ``9 x`` larger still in volts.  A blind
        controller sending actuator volts was therefore scored as a coefficient
        vector ~10x its own size, in mirror null space.  The rule now:
        componentwise within the rails *and* outside the coefficient band every
        reachable command lives in (``6 max_i |mode_volts|``) -> volts;
        otherwise coefficients.  Both readings are unambiguous on the frozen
        codec (a reachable coefficient request is ``|v| <= 3.5 x |c|_inf``
        against a 300 V rail), and the choice is reported in
        :attr:`last_action_space`.
        """
        a = np.asarray(action, dtype=np.float64).ravel()
        codec = self.codec()
        if a.shape == (self.n_actuators,):
            band = 6.0 * float(np.abs(codec.mode_volts).max())
            in_rails = bool(
                a.min() >= self.cfg.dm_volts_min and a.max() <= self.cfg.dm_volts_max
            )
            self.last_action_space = "volts" if (in_rails and np.abs(a).max() > band) else "coeffs"
        elif a.shape == (codec.n_modes,):
            self.last_action_space = "coeffs"
        else:
            raise ValueError(
                f"action must be {self.n_actuators} volts or {codec.n_modes} coeffs, got {a.shape}"
            )
        volts = codec.volts_for(a) if self.last_action_space == "coeffs" else a
        self._current_volts = np.clip(volts, self.cfg.dm_volts_min, self.cfg.dm_volts_max)
        self._set_volts(self._current_volts)
        return 0

    @property
    def episode(self) -> int:
        """The current episode's screen counter (pass it back to ``reset``)."""
        return int(self._resets)

    @property
    def start_strehl(self) -> float:
        """Strehl the current episode started on (flat volts, this screen)."""
        return float(self._start_strehl)

    @property
    def volts(self) -> np.ndarray:
        return self._current_volts.copy()

    def volts_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` per actuator, shape ``(n_act,)``: the mirror's rails.

        Public because a controller that plans in volts needs to know where the
        rails are; clipping happens inside :meth:`apply_action` either way, so
        knowing them cannot give an arm information it would otherwise lack.
        """
        lo = np.full(self.n_actuators, float(self.cfg.dm_volts_min))
        hi = np.full(self.n_actuators, float(self.cfg.dm_volts_max))
        return lo, hi

    def set_volts(self, volts: np.ndarray) -> None:
        """Set the mirror's actuator volts directly (evaluation/truth path).

        :meth:`apply_action` is ambiguous when ``n_modes == n_actuators`` (it
        checks the coefficient shape first), so replaying a recorded command
        through it would treat actuator volts as coefficients.  Scoring replays
        need this unambiguous volt setter; arms never call it.
        """
        v = np.asarray(volts, dtype=np.float64).ravel()
        if v.shape != (self.n_actuators,):
            raise ValueError(f"volts must be ({self.n_actuators},), got {v.shape}")
        # Keep the bookkeeping in step: ``volts``/``Observation.volts`` read
        # ``_current_volts``, and a truth-path set that skipped it made every arm's
        # reported command read 0 V (measured: all five arms came out with
        # delta_strehl exactly 0.0000 on the smoke run).
        self._current_volts = np.clip(v, self.cfg.dm_volts_min, self.cfg.dm_volts_max)
        self._set_volts(self._current_volts)

    def phase_from_volts(self, volts: np.ndarray) -> np.ndarray:
        """The ``(grid, grid)`` DM phase map a voltage vector produces.

        This is the mirror's forward model (linear, ``opd_um = stroke*v/v_max``),
        not the truth phase: it says what the *command* does, and every arm can
        compute it from the codec it is given, so exposing it leaks nothing.
        """
        v = np.asarray(volts, dtype=np.float64).ravel()
        if v.shape != (self.n_actuators,):
            raise ValueError(f"expected {self.n_actuators} volts, got {v.shape}")
        influence = self._influence_by_act()  # (n_act, n_pix)
        out = np.zeros((self.grid, self.grid), dtype=np.float64)
        out[self.support] = v @ influence
        return out

    @property
    def max_steps(self) -> int:
        return int(self.cfg.max_steps)

    def render(self) -> np.ndarray:
        """The current observation frame (no forward call is charged)."""
        return self._observe(self._frame()).frame

    # ------------------------------------------------------------------ physics
    def _set_volts(self, volts: np.ndarray) -> None:
        self.dm.set_voltages(np.asarray(volts, dtype=np.float64))
        self._dm_phase = self.dm.phase().astype(np.float64)

    def _truth_phase(self) -> np.ndarray:
        """The injected disturbance (Zernike aberration + turbulence screen).

        Evaluation/truth path: the DM must *subtract* this, so the total phase is
        ``dm_phase - truth_phase``.
        """
        return self._zernike_map(self.scenario) + self._disturbance_for(self.scenario).phase()

    def _frame(self, *, noise: bool | None = None) -> np.ndarray:
        """Bench far field (noisy by default) for the current DM volts and screen.

        Fixed-exposure detector, not auto-gain: the frame is *not* rescaled to its
        own peak, because on this bench the camera's total power is conserved by
        the DM (measured: 32 251 counts at 0 V vs 32 218 at the exact correction,
        0.1% drift) while the peak moves with the Strehl (919 -> 1 165 counts).
        Renormalising each frame to its peak would divide that variation straight
        out and leave an arm only the shape -- i.e. it would whiten the very
        quantity the objective is made of.  One constant
        ``peak_counts_per_ms * exposure_ms`` puts a 0 V frame's peak at
        roughly 900-1000 counts and the correction's at ~1100 counts, well inside
        16-bit range (measured: 0 V peak 919 counts, exact-correction 1 165).
        """
        # One screen read per frame: ``phase()`` is a new realization each call, so
        # reading it again (to key the noise) would put a different screen into
        # the same frame.
        truth_phase = self._truth_phase()
        phase = self._dm_phase - truth_phase
        pupil = self.illumination * np.exp(1j * phase)
        lo = self._pad_lo
        padded = np.zeros((self.fft_n, self.fft_n), dtype=np.complex128)
        padded[lo : lo + self.grid, lo : lo + self.grid] = pupil
        raw = np.fft.fftshift(np.abs(np.fft.fft2(padded, norm="ortho")) ** 2)[self._window]
        counts = raw * (float(self.cfg.peak_counts_per_ms) * float(self.cfg.exposure_ms))
        use_noise = self.cfg.noise if noise is None else bool(noise)
        if use_noise:
            # The noise realization is a function of the optical state, not of the
            # call history: the same command standing on the same screen reads the
            # same frame, so a reward is a function of what the optic is doing.
            # Deriving it from ``step_index`` made the same command read a different
            # frame on a later look, which is why a noiseless re-score of the arm's
            # best address disagreed with the look that chose it.
            screen = np.asarray(truth_phase).tobytes()
            cmd = np.asarray(self._current_volts).tobytes()
            rng = np.random.default_rng(
                [
                    int(self.scenario.detector_seed),
                    int(zlib.crc32(screen)),
                    int(zlib.crc32(cmd)),
                ]
            )
            counts = counts + rng.normal(0.0, self.cfg.read_sigma_counts, counts.shape)
        counts = counts.astype(np.float64)
        self.last_frame = counts
        return counts

    def played_frame(self) -> np.ndarray:
        """The frame the camera last played at the current volts and screen."""
        frame = self.last_frame
        if frame is None:
            return self._frame()
        return np.asarray(frame, dtype=np.float64)

    def observe(self, frame: np.ndarray) -> Observation:
        """The single observation contract: per-frame normalisation, no truth."""
        return self._observe(frame)

    def _observe(self, frame: np.ndarray) -> Observation:
        f = np.maximum(np.asarray(frame, dtype=np.float64), 0.0)
        total = float(f.sum())
        norm = (f / total if total > 0 else f).astype(np.float32)
        k = int(4 * self.cfg.observation_blur_sigma_px + 1) | 1
        blurred = F.avg_pool2d(
            torch.as_tensor(norm)[None, None], k, stride=1, padding=k // 2, count_include_pad=False
        )[0, 0].numpy().astype(np.float32)
        return Observation(
            frame=np.stack([norm, blurred]),
            mean_counts=float(np.mean(frame)),
            step=self.step_index,
            done=self.step_index >= int(self.cfg.max_steps),
            bucket=bucket_power_fraction(f, self.bucket_grid()),
            objective=peak_concentration(f),
            volts=np.asarray(self.volts, dtype=np.float64).copy(),
        )

    def objective_grid(self) -> np.ndarray:
        """The scenario's own target region on the camera grid.

        The objective scalar is :func:`peak_concentration`, not PIB; this region
        is kept for the evaluation-only ``score`` row's ``objective_fraction``
        (target-region PIB, a diagnostic alongside the truth-scored columns), not
        for the arm's reward.
        """
        return tile_to((int(self.cfg.ccd_px), int(self.cfg.ccd_px)), self.scenario.target_bucket)

    def frames(self, vols: np.ndarray | None = None, *, noise: bool | None = None) -> np.ndarray:
        """One paid forward for the given volts (or the current ones, if omitted)."""
        if vols is not None:
            self.apply_action(vols)
        return self._frame(noise=noise)

    def bucket_grid(self) -> np.ndarray:
        """The scenario's PIB bucket on the camera grid."""
        ccd = int(self.cfg.ccd_px)
        return tile_to((ccd, ccd), self.scenario.bucket)

    @property
    def target(self) -> np.ndarray:
        return self.scenario.target

    # ------------------------------------------------------------------ evaluation only
    def pupil_phase(self) -> tuple[np.ndarray, np.ndarray]:
        """Evaluation-only: ``(dm_phase, total_phase)`` in raw radians.

        ``total = dm_phase - truth_phase`` -- the DM *subtracts* the disturbance.
        """
        dm = self._dm_phase.copy()
        return dm, dm - self._truth_phase()

    def truth(self) -> np.ndarray:
        """Evaluation-only: the injected disturbance phase (Zernike + screen), radians."""
        return self._truth_phase()

    def score(self) -> dict[str, float]:
        """Evaluation-only scoring row.  Never call from controller code."""
        dm_phase, total = self.pupil_phase()
        support = self.support

        ff = np.fft.fftshift(np.abs(np.fft.fft2(self._pad(self.illumination * np.exp(1j * total)), norm="ortho")) ** 2)
        ff0 = np.fft.fftshift(np.abs(np.fft.fft2(self._pad(self.illumination), norm="ortho")) ** 2)
        strehl = float(ff[self._window].max() / max(ff0[self._window].max(), 1e-30))
        resid = total[support] - float(total[support].mean())

        frame = self.frames(noise=False)
        target_img = tile_to(frame.shape, self.target)
        return {
            "strehl": strehl,
            "pib_fraction": bucket_power_fraction(frame, self.bucket_grid()),
            "objective_fraction": bucket_power_fraction(frame, self.objective_grid()),
            "residual_rms_rad": float(np.sqrt(np.mean(resid**2))),
            "dm_phase_rms_rad": float(np.sqrt(np.mean((dm_phase[support] - dm_phase[support].mean()) ** 2))),
            "target_pearson": _pearson(frame / max(frame.sum(), 1e-30), target_img),
            "initial_screen_rms_rad": float(self.initial_screen_rms),
            "n_episode_calls": int(self.episode_calls),
            "codec_n_active": int(self.codec().n_active),
        }

    def strehl_flat(self) -> float:
        """Evaluation-only: Strehl of the *unaberrated* pupil (the normaliser)."""
        ff0 = np.fft.fftshift(
            np.abs(np.fft.fft2(self._pad(self.illumination), norm="ortho")) ** 2
        )
        return float(ff0[self._window].max())

    def strehl_for(self, scenario: Scenario, *, start: bool) -> float:
        """Evaluation-only: Strehl for ``scenario`` with flat / current DM volts.

        ``start=True`` scores the 0 V frame of ``scenario``; ``start=False``
        scores whatever DM state the environment is in *now*, after selecting
        ``scenario``.  Both go through the frozen truth path
        (:meth:`score`), so a row's ``start_strehl`` and ``strehl`` differ only
        by the DM.
        """
        saved = self.scenario
        saved_disturbances = self._disturbances
        self.scenario = scenario
        try:
            if start:
                # Re-bind the current episode at flat volts: a *new* draw here
                # would score the start on a screen the arm never saw.
                self.reset(scenario, episode=self._resets)
            # ``start=False`` keeps both the volts *and* the disturbance draws the
            # arm measured against: a dynamic tier redraws its screen on every
            # ``phase()`` read, so clearing the cache would score a screen the arm
            # never saw (measured: B1 delta_strehl +0.0146 before the cache was
            # kept, -0.0015 once it was).
            return float(self.score()["strehl"])
        finally:
            self.scenario = saved
            self._disturbances = saved_disturbances

    def _pad(self, field2d: np.ndarray) -> np.ndarray:
        lo = self._pad_lo
        out = np.zeros((self.fft_n, self.fft_n), dtype=np.complex128)
        out[lo : lo + self.grid, lo : lo + self.grid] = field2d
        return out
