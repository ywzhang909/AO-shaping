"""Task A (2f SLM far-field shaping) environment on top of the frozen twin.

The physics is :class:`ml.sim2f.Sim2f` and the labels are produced by
:class:`ml.sim2f.Teacher`; nothing physical is re-implemented here.  What this
module adds is:

* a frozen scenario set (target family x size tier x aberration seed) with its
  train/val/test split,
* the single observation any arm is allowed to see (``(2, ccd_px, ccd_px)``:
  unit-sum intensity plus a Gaussian-blurred copy that stands in for "the frame
  is all you get"), and
* one-shot capital, i.e. the teacher's command-phase RMS, which the budget
  section of the protocol needs to make "same budget" meaningful.

Rules carried from ``report/beam-shaping/logs/daily/jepa_offline_protocol_20261217.md``:

* phase is raw unwrapped radians on the ``grid x grid`` pupil grid;
* no arm may read a frame it has not paid for through :class:`~ml.jepa.bench.eval.Evaluator`;
* the detector noise seed is part of the pairing key, so two arms scoring the
  same scenario see the same frame.
"""

from __future__ import annotations

import hashlib
import pathlib
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from ml.sim2f.config import Sim2fConfig, TeacherConfig
from ml.sim2f.optics import Sim2f
from ml.sim2f.targets import TargetSample, draw_target, mask_target
from ml.sim2f.teacher import Teacher, TeacherResult

#: Target families drawn by shape (``draw_target``) and families that need an
#: explicit bitmap through ``mask_target``.  ``triangle``/``ellipse`` are what
#: the protocol names; they are not corpus families, which is why they go
#: through the bitmap path.
DRAWN_KINDS: tuple[str, ...] = ("square", "rect", "disc", "cross", "two_spot", "ring")
MASK_FAMILIES: tuple[str, ...] = ("triangle", "ellipse")

#: Three size tiers.  The *floor* is 28 px (0.11 of the 256 px window) because
#: ``ml.sim2f.targets.mask_target`` rejects bitmaps whose thinnest feature is
#: under 24 px -- the bench PSF is 24 px FWHM, so a thinner triangle arm is not
#: a target the bench can resolve at all.  The mid tier is what makes
#: :func:`split_of` put a *different* tier of every family on the two sides of
#: the split, so no family is absent from the test segment.
SIZE_TIERS: dict[str, tuple[float, float]] = {
    "small": (0.12, 0.19),
    "medium": (0.22, 0.31),
    "large": (0.32, 0.44),
}

#: Aberration strength tiers, in waves of RMS over the pupil.  ``none`` is the
#: protocol's aberration-free cell used by the sample-efficiency rung.
ABERRATION_TIERS: dict[str, float] = {"none": 0.0, "mild": 0.12, "strong": 0.25}

FAMILIES: tuple[str, ...] = DRAWN_KINDS + MASK_FAMILIES

#: Noll indices 4..10 (defocus, astigmatism x2, coma x2, trefoil x2).
ABERRATION_MODES: tuple[int, ...] = tuple(range(4, 11))


def split_of(family_index: int, size_index: int) -> str:
    """Frozen split rule; identical for both tasks so one table documents both.

    ``((family + 3 * size) mod 10) // 5`` -> train for residues 0..4, test for
    5..9.  The rule is arithmetic, so it is deterministic without any RNG and
    every family/size cell lands in exactly one split.
    """
    residue = (family_index + 3 * size_index) % 10
    return "train" if residue < 5 else "test"


@dataclass(frozen=True)
class TaskAConfig:
    """Everything that decides *what* the scenarios are, frozen per run."""

    seed: int = 0
    n_train: int = 150
    n_val: int = 24
    n_test: int = 3
    size_tiers: tuple[str, ...] = ("small", "medium", "large")
    families: tuple[str, ...] = FAMILIES
    aberration: str = "none"
    grid: int = 128
    ccd_px: int = 256
    exposure_ms: float = 0.0
    teacher_iters: int = 300
    teacher_ee_weight: float = 0.25


@dataclass(frozen=True)
class Scenario:
    """One frozen (target, aberration) pair plus its teacher label path."""

    index: int
    family: str
    size_tier: str
    split: str
    kind: str
    geometry: dict[str, float]
    target: np.ndarray  # (ccd_px, ccd_px) unit sum
    support: np.ndarray  # (ccd_px, ccd_px) bool
    roi: dict[str, Any]  # centre/size/aspect/shape for roi_shape_terms
    aberration: np.ndarray  # (grid, grid) raw radians
    noll_coeffs: dict[str, float]
    phase_seed: int


@dataclass
class LabelSet:
    """Teacher labels for a scenario list (cached to ``labels.npz``)."""

    phases: np.ndarray  # (N, grid, grid) float32 raw radians
    intensities: np.ndarray  # (N, ccd_px, ccd_px) float32
    rms_rad: np.ndarray  # (N,) command-phase RMS
    wall_s: float
    iters: int
    extra: dict[str, Any] = field(default_factory=dict)


def _aberration(rng: np.random.Generator, sim: Sim2f, rms_waves: float) -> tuple[np.ndarray, dict[str, float]]:
    """Random Noll 4..10 mix, scaled to ``rms_waves`` over the pupil."""
    if rms_waves <= 0.0:
        return np.zeros((sim.grid, sim.grid), dtype=np.float32), {}
    dn = sim.zernike_basis(len(ABERRATION_MODES)).detach().cpu().numpy()
    coeffs = rng.normal(0.0, 1.0, size=len(ABERRATION_MODES))
    coeffs /= max(np.linalg.norm(coeffs), 1e-12)
    phase = np.tensordot(coeffs * rms_waves * 2.0 * np.pi, dn, axes=(0, 0))
    return phase.astype(np.float32), {
        f"noll{n}": float(c) for n, c in zip(ABERRATION_MODES, coeffs)
    }


def _roi_from_support(support: np.ndarray) -> dict[str, Any]:
    """Axis-aligned ROI description accepted by ``roi_shape_terms``."""
    ys, xs = np.nonzero(support)
    if xs.size == 0:
        raise ValueError("empty support")
    x0, x1 = float(xs.min()) + 0.5, float(xs.max()) + 0.5
    y0, y1 = float(ys.min()) + 0.5, float(ys.max()) + 0.5
    width, height = max(x1 - x0, 2.0), max(y1 - y0, 2.0)
    return {
        "center": ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
        "size": min(width, height),
        "aspect_ratio": width / height,
        "shape": "rectangle",
    }


def _draw(family: str, cfg: TaskAConfig, rng: np.random.Generator, tier: str) -> TargetSample:
    if family in MASK_FAMILIES:
        # Bitmaps are rendered at the target scale by drawing the polygon on a
        # supersampled grid and reusing the same anti-aliasing contract.
        return _mask_sample(family, cfg.ccd_px, rng, SIZE_TIERS[tier])
    return draw_target(family, cfg.ccd_px, rng, size_frac=SIZE_TIERS[tier])


def _raster_mask(
    family: str, ccd_px: int, size: float, ang: float, aspect: float
) -> tuple[np.ndarray, dict[str, float]]:
    """Draw triangle/ellipse at ``size`` px on a supersampled grid and box-filter it."""
    ss = 4
    n = ccd_px * ss
    yy, xx = np.mgrid[0:n, 0:n]
    cx, cy = n / 2.0, n / 2.0
    if family == "ellipse":
        ax = size / 2.0 * ss
        ay = ax * aspect
        xr = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
        yr = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
        mask = (xr / ax) ** 2 + (yr / ay) ** 2 <= 1.0
        geometry = {"size_px": size, "aspect": aspect, "angle_rad": ang}
    else:
        r = size / np.sqrt(3.0) * ss
        verts = np.array(
            [
                [np.cos(ang + k * 2 * np.pi / 3), np.sin(ang + k * 2 * np.pi / 3)]
                for k in range(3)
            ]
        ) * r
        pts = np.stack([xx - cx, yy - cy], axis=-1)
        signs = np.stack(
            [
                np.cross(verts[(k + 1) % 3] - verts[k], pts - verts[k])
                for k in range(3)
            ],
            axis=-1,
        )
        mask = np.all(signs >= 0, axis=-1) | np.all(signs <= 0, axis=-1)
        geometry = {"size_px": size, "angle_rad": ang}
    mask = mask.reshape(ccd_px, ss, ccd_px, ss).mean(axis=(1, 3))
    return mask, geometry


def _mask_sample(
    family: str, ccd_px: int, rng: np.random.Generator, size_frac: tuple[float, float]
) -> TargetSample:
    """Triangle / ellipse bitmaps through :func:`ml.sim2f.targets.mask_target`.

    ``mask_target`` rejects bitmaps whose thinnest feature is under 24 px
    (the bench PSF FWHM).  A small triangle's arm can fall below that, so the
    shape is grown in 5 % steps until the floor admits it and the *admitted*
    size is what the scenario's geometry records.
    """
    size = float(rng.uniform(*size_frac)) * ccd_px
    ang = float(rng.uniform(0.0, np.pi))
    aspect = float(rng.uniform(0.5, 1.0))
    limit = 0.5 * ccd_px
    scale = 1.0
    made = None
    while size * scale <= limit:
        mask, geometry = _raster_mask(family, ccd_px, size * scale, ang, aspect)
        try:
            made = mask_target(mask, ccd_px)
            break
        except ValueError:
            scale *= 1.05
    if made is None:
        raise ValueError(f"cannot fit {family} mask from {size:.1f}px under the 24px floor")
    sample = made
    sample.geometry.update(geometry)
    sample.geometry["size_px"] = float(size * scale)
    sample.geometry["size_growth"] = float(scale)
    return sample


class TaskAEnv:
    """Frozen scenario table plus the one physical forward model both tasks use."""

    OBS_CHANNELS = 2

    def __init__(self, cfg: TaskAConfig, *, device: str = "auto", blur_sigma_px: float = 1.0) -> None:
        self.cfg = cfg
        self.device = device
        self.blur_sigma_px = float(blur_sigma_px)
        self.sim = Sim2f(
            Sim2fConfig(grid=cfg.grid, ccd_px=cfg.ccd_px, exposure_ms=cfg.exposure_ms),
            device=device,
            dtype=torch.float32,
        )
        self.scenarios = self._build_scenarios()
        self._labels: LabelSet | None = None

    # ------------------------------------------------------------------ build
    def _build_scenarios(self) -> list[Scenario]:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed * 7919 + 13)
        out: list[Scenario] = []
        for family_index, family in enumerate(cfg.families):
            for size_index, tier in enumerate(cfg.size_tiers):
                split = split_of(family_index, size_index)
                for _ in range(cfg.n_train if split == "train" else cfg.n_test):
                    sample = _draw(family, cfg, rng, tier)
                    phase_seed = int(rng.integers(1, 2**31 - 1))
                    aber_rng = np.random.default_rng(phase_seed)
                    aberration, noll = _aberration(
                        aber_rng, self.sim, ABERRATION_TIERS[cfg.aberration]
                    )
                    support = np.asarray(sample.support, dtype=bool)
                    out.append(
                        Scenario(
                            index=len(out),
                            family=family,
                            size_tier=tier,
                            split=split,
                            kind=sample.kind,
                            geometry=dict(sample.geometry),
                            target=np.asarray(sample.intensity, dtype=np.float32),
                            support=support,
                            roi=_roi_from_support(support),
                            aberration=aberration,
                            noll_coeffs=noll,
                            phase_seed=phase_seed,
                        )
                    )
        # A fixed fraction of *training* scenarios goes to validation; the test
        # split is never touched by validation or arm selection.
        if cfg.n_val:
            val_rng = np.random.default_rng(cfg.seed * 104729 + 7)
            train_idx = [s.index for s in out if s.split == "train"]
            chosen = set(val_rng.choice(train_idx, size=cfg.n_val, replace=False).tolist())
            out = [
                Scenario(
                    index=s.index,
                    family=s.family,
                    size_tier=s.size_tier,
                    split=("val" if s.index in chosen else s.split),
                    kind=s.kind,
                    geometry=s.geometry,
                    target=s.target,
                    support=s.support,
                    roi=s.roi,
                    aberration=s.aberration,
                    noll_coeffs=s.noll_coeffs,
                    phase_seed=s.phase_seed,
                )
                for s in out
            ]
        return out

    def select(self, split: str, *, limit: int | None = None) -> list[Scenario]:
        rows = [s for s in self.scenarios if s.split == split]
        return rows if limit is None else rows[:limit]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.scenarios:
            out[s.split] = out.get(s.split, 0) + 1
        return out

    def split_sha256(self) -> str:
        """Digest of the frozen split table; any change means a new experiment."""
        h = hashlib.sha256()
        for s in self.scenarios:
            h.update(
                f"{s.index}|{s.family}|{s.size_tier}|{s.split}|{s.phase_seed}\n".encode()
            )
        return h.hexdigest()

    # ---------------------------------------------------------------- physics
    def frames(self, phases: np.ndarray | Tensor, *, detector: bool = False) -> Tensor:
        """Forward once for a batch of raw-radian phases; ``(B, 1, ccd, ccd)``."""
        p = torch.as_tensor(phases, dtype=torch.float32, device=self.sim.device)
        if p.ndim == 2:
            p = p.unsqueeze(0)
        if p.ndim == 4:
            p = p[:, 0]
        return self.sim.forward(p, detector=detector)

    def observe(self, frames: Tensor) -> Tensor:
        """The single observation contract shared by every arm."""
        f = frames.float()
        total = f.flatten(1).sum(dim=1).clamp_min(1e-12)
        norm = f / total.view(-1, 1, 1, 1)
        k = int(4 * self.blur_sigma_px + 1) | 1
        blurred = F.avg_pool2d(
            F.pad(norm, (k // 2,) * 4, mode="replicate"),
            k,
            stride=1,
        )
        return torch.cat([norm, blurred], dim=1)

    def reliability_sigma(self, frames: Tensor) -> Tensor:
        """Per-frame reference scale for the reliability index.

        The definition (``sqrt(mean(I**2) / n_px)``) lives in
        :mod:`ml.jepa.losses`, so every arm divides by the same quantity.  It is
        computed from the *physical* frame, before the arm normalises it.
        """
        from ml.jepa.losses import reliability_sigma

        return reliability_sigma(frames)

    def aberration_tensor(self, scenarios: list[Scenario]) -> Tensor:
        return torch.as_tensor(
            np.stack([s.aberration for s in scenarios]), dtype=torch.float32
        )

    def target_tensor(self, scenarios: list[Scenario]) -> Tensor:
        return torch.as_tensor(
            np.stack([s.target for s in scenarios]), dtype=torch.float32
        ).unsqueeze(1)

    # ---------------------------------------------------------------- teacher
    def labels(self, *, cache_path=None, force: bool = False) -> LabelSet:
        """Teacher phase labels for every training/validation scenario."""
        if self._labels is not None and not force:
            return self._labels
        if cache_path is not None:
            cache_path = pathlib.Path(cache_path)
        if cache_path is not None and not force and cache_path.exists():
            with np.load(cache_path) as data:
                self._labels = LabelSet(
                    phases=data["phases"],
                    intensities=data["intensities"],
                    rms_rad=data["rms_rad"],
                    wall_s=float(data["wall_s"]),
                    iters=int(data["iters"]),
                    extra={"sha256": str(data["sha256"])},
                )
            return self._labels
        import time

        teacher = Teacher(
            self.sim,
            TeacherConfig(iters=self.cfg.teacher_iters, w_ee=self.cfg.teacher_ee_weight),
        )
        rows = [s for s in self.scenarios if s.split in ("train", "val")]
        phases, intensities, rms = [], [], []
        started = time.perf_counter()
        mask = self.sim.pupil_mask.detach().cpu().numpy()[0, 0] > 0
        for s in rows:
            result: TeacherResult = teacher.optimise(s.target, support=s.support)
            phase = np.asarray(result.phase, dtype=np.float32)
            phases.append(phase)
            intensities.append(np.asarray(result.intensity, dtype=np.float32))
            rms.append(float(np.sqrt(np.mean(phase[mask] ** 2))))
        label_set = LabelSet(
            phases=np.stack(phases),
            intensities=np.stack(intensities),
            rms_rad=np.asarray(rms, dtype=np.float32),
            wall_s=time.perf_counter() - started,
            iters=self.cfg.teacher_iters,
        )
        if cache_path is not None:
            from ml.jepa.bench.common import sha256_of

            tmp = cache_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                phases=label_set.phases,
                intensities=label_set.intensities,
                rms_rad=label_set.rms_rad,
                wall_s=label_set.wall_s,
                iters=label_set.iters,
                sha256=np.array(self.split_sha256()),
            )
            tmp.replace(cache_path)
            label_set.extra["sha256"] = sha256_of(cache_path)
        self._labels = label_set
        return label_set

    def label_for(self, scenario: Scenario) -> np.ndarray:
        labels = self._labels
        if labels is None:
            labels = self.labels()
        rows = [s for s in self.scenarios if s.split in ("train", "val")]
        pos = next(i for i, s in enumerate(rows) if s.index == scenario.index)
        return labels.phases[pos]

    def iter_batches(self, split: str, batch_size: int) -> Iterator[list[Scenario]]:
        rows = self.select(split)
        for start in range(0, len(rows), batch_size):
            yield rows[start : start + batch_size]
