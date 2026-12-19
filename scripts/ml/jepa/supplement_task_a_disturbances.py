"""Supplement: disturbance robustness of the frozen task-A arms (offline only).

This script evaluates the three frozen task-A arms (A4 supervised U-Net, A5
I-JEPA probe, A6 action-conditioned world model) under a set of deterministic
environment disturbances:

* ``clean`` -- the frozen baseline (identity bench, no aberration, no detector).
* ``aberration_mild`` / ``aberration_strong`` -- one static per-scenario random
  aberration drawn exactly like the frozen task-A tiers (Noll 4..10, Gaussian
  coefficients normalised to unit L2, RMS 0.12 / 0.25 waves over the pupil).
* ``exposure_noise`` -- detector chain on at ``exposure_ms=0.5`` using the
  fitted detector noise fields of :meth:`Sim2fConfig.calibrated` while keeping
  the optical errors identity; noise draws come from a deterministic generator
  keyed by (condition, seed, scenario, call_index).
* ``dynamic_screen`` -- an independent static-screen-style aberration (Noll
  4..10, RMS 0.15 waves) drawn anew on every ``env.frames`` call, a
  deterministic time-varying sequence.
* ``unseen_aberration`` -- out-of-distribution static aberration: Noll 11..20
  (higher orders, never present in the frozen scenario draw), coefficients
  uniform on [-1, 1] normalised to unit L2, RMS 0.18 waves.

The frozen task-A environment (``TaskAEnv``) is not modified.  Instead a
wrapper subclass overrides ``frames`` so every call into ``Sim2f.forward`` gets
the disturbance injected; ``TaskAEnv.frames`` is the only route the frozen arms
use to observe or score a frame.  The scenario table is still built with
``aberration='none'``, so the arms' own ``scenario.aberration`` is zero and the
disturbance is never double-counted.  A5/A6 form their initial observation via
``_observations(env, scenario.aberration)``, which calls the wrapper's
``frames(zeros)`` and therefore sees the same condition as every later call.

Scoring is the frozen ``ml.jepa.bench.eval.task_a_row``; summary statistics are
``ml.jepa.bench.runner_a.summarise``.  The zero-order leak number is a
diagnostic computed from the frame (central disc fraction) and is labelled as
such; it never changes the primary criterion.

In addition to the frozen row fields, every row carries a ``trace`` list with
one entry per ``env.frames`` call (objective, primary metric, diagnostic leak,
phase RMS, disturbance metadata, forward wall time) for closed-loop
convergence curves.  For the single-step A4 arm an extra ``initial_reference``
trace entry records the zero-phase start frame; it is a trace side-channel and
does not advance the disturbance call counter or the arm's eval_calls.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    REPO_ROOT / "src",
    REPO_ROOT / "libs",
    REPO_ROOT / "libs" / "OOPAO",
    REPO_ROOT,
    REPO_ROOT / "scripts" / "ml" / "jepa",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ml.jepa.bench.arms_a import ArmsAConfig
from ml.jepa.bench.common import resolve_device, sha256_of
from ml.jepa.bench.eval import TASK_A_METRICS, task_a_row
from ml.jepa.bench.runner_a import frame_objective, split_digest, summarise
from ml.jepa.bench.task_a import (
    ABERRATION_MODES,
    Scenario,
    TaskAConfig,
    TaskAEnv,
    _aberration,
)
from ml.sim2f.config import Sim2fConfig
from ml.sim2f.optics import Sim2f
from jepa_weight_store import load_arm

DEFAULT_CONFIG = REPO_ROOT / "data" / "debug" / "jepa" / "task_a_arms_seed0_full" / "config.json"
DEFAULT_WEIGHTS_MANIFEST = (
    REPO_ROOT
    / "report"
    / "shape_trials"
    / "jepa_offline_supplement_20261219"
    / "weights"
    / "manifest_seed0.json"
)
DEFAULT_OUT = REPO_ROOT / "data" / "debug" / "jepa" / "supplement_task_a_disturbances"
ARMS = ("A4_supervised_unet", "A5_jepa_probe", "A6_jepa_world_model")
#: Diagnostic only: central disc radius on the 256-px CCD window for the
#: zero-order leak fraction (area ~1.2% of the frame).
CENTRAL_DISC_RADIUS_PX = 16


# --------------------------------------------------------------------------- #
# Condition registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConditionSpec:
    name: str
    kind: str  # clean | static_aberration | exposure | dynamic | unseen
    description: str
    rms_waves: float = 0.0
    noll_modes: tuple[int, ...] = ()
    coeff_dist: str = "none"
    exposure_ms: float = 0.0
    detector_fields: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "aberration_rms_waves": float(self.rms_waves),
            "noll_modes": [int(n) for n in self.noll_modes],
            "coefficient_distribution": self.coeff_dist,
            "exposure_ms": float(self.exposure_ms),
            "detector_fields": dict(self.detector_fields),
        }


#: Detector fields copied from ``Sim2fConfig.calibrated()`` (fitted detector
#: chain) while keeping the optical error model identity.
_DETECTOR_NOISE_FIELDS: dict[str, Any] = {
    "peak_counts_per_ms": 133.5,
    "counts_reference": "flat",
    "read_sigma_counts": 0.5,
    "dark_level_counts": 26.75,
    "shot_k": 0.0,
    "prnu_sigma": 0.015,
    "dark_fpn_sigma": 2.0,
    "quantize_bits": 8,
    "detector_seed": 0,
}

CONDITIONS: dict[str, ConditionSpec] = {
    "clean": ConditionSpec(
        name="clean",
        kind="clean",
        description="Frozen baseline: identity optics, zero aberration, detector off (exposure_ms=0).",
    ),
    "aberration_mild": ConditionSpec(
        name="aberration_mild",
        kind="static_aberration",
        description=(
            "Static per-scenario aberration identical in distribution to the frozen "
            "'mild' tier: Noll 4..10, N(0,1) coefficients normalised to unit L2, "
            "RMS 0.12 waves over the pupil, fixed across all frames of a scenario."
        ),
        rms_waves=0.12,
        noll_modes=ABERRATION_MODES,
        coeff_dist="gaussian_unit_l2",
    ),
    "aberration_strong": ConditionSpec(
        name="aberration_strong",
        kind="static_aberration",
        description=(
            "Static per-scenario aberration identical in distribution to the frozen "
            "'strong' tier: Noll 4..10, N(0,1) coefficients normalised to unit L2, "
            "RMS 0.25 waves over the pupil, fixed across all frames of a scenario."
        ),
        rms_waves=0.25,
        noll_modes=ABERRATION_MODES,
        coeff_dist="gaussian_unit_l2",
    ),
    "exposure_noise": ConditionSpec(
        name="exposure_noise",
        kind="exposure",
        description=(
            "Detector on at exposure_ms=0.5 with the fitted detector noise fields "
            "(read_sigma_counts=0.5, prnu_sigma=0.015, dark_fpn_sigma=2.0, "
            "dark_level_counts=26.75, 8-bit quantisation; shot_k=0 as fitted); "
            "optical errors stay identity and no aberration is injected. Each "
            "frames call draws noise from a deterministic torch generator seeded "
            "by (condition, seed, scenario, call_index)."
        ),
        exposure_ms=0.5,
        detector_fields=dict(_DETECTOR_NOISE_FIELDS),
    ),
    "dynamic_screen": ConditionSpec(
        name="dynamic_screen",
        kind="dynamic",
        description=(
            "Time-varying aberration: a fresh independent Noll 4..10 screen "
            "(N(0,1) coefficients normalised to unit L2, RMS 0.15 waves) is drawn "
            "for every env.frames call from a deterministic sequence keyed by "
            "(condition, seed, scenario, call_index, row_index)."
        ),
        rms_waves=0.15,
        noll_modes=ABERRATION_MODES,
        coeff_dist="gaussian_unit_l2",
    ),
    "unseen_aberration": ConditionSpec(
        name="unseen_aberration",
        kind="unseen",
        description=(
            "Out-of-distribution static per-scenario aberration: Noll 11..20 "
            "(higher orders, none in the frozen 4..10 draw), coefficients uniform "
            "on [-1, 1] normalised to unit L2, RMS 0.18 waves over the pupil; "
            "distribution and mode set differ from mild/strong."
        ),
        rms_waves=0.18,
        noll_modes=tuple(range(11, 21)),
        coeff_dist="uniform_unit_l2",
    ),
}

DIAGNOSTIC_NOTE = (
    "diag_zero_order_leak_frac is a diagnostic only: fraction of the raw frame "
    f"sum inside a central disc of radius {CENTRAL_DISC_RADIUS_PX} px around "
    "the CCD centre ((H-1)/2, (W-1)/2). It is never used by the frozen "
    "task_a_row criteria or by arm decisions."
)


def _derive_seed(*parts: Any) -> int:
    """Stable 63-bit seed from arbitrary condition/scenario/call parts."""
    text = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


# --------------------------------------------------------------------------- #
# Disturbed environment wrapper
# --------------------------------------------------------------------------- #
class DisturbedTaskAEnv(TaskAEnv):
    """TaskAEnv whose ``frames`` injects one deterministic disturbance condition."""

    def __init__(
        self,
        cfg: TaskAConfig,
        *,
        device: str = "auto",
        blur_sigma_px: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__(cfg, device=device, blur_sigma_px=blur_sigma_px)
        self.seed = int(seed)
        self.condition: ConditionSpec = CONDITIONS["clean"]
        self._noisy_sim: Sim2f | None = None
        self._scenario: Scenario | None = None
        self._arm_name: str = ""
        self._call_index: int = 0
        self._frames_calls: int = 0
        self._trace: list[dict[str, Any]] = []
        self._objective: Any = None
        self._pupil_mask_np = self.sim.pupil_mask.detach().cpu().numpy()[0, 0] > 0
        self._static_cache: dict[tuple[str, int, int], tuple[np.ndarray, dict[str, Any]]] = {}
        self._unseen_basis: np.ndarray | None = None

    # ------------------------------------------------------------ bookkeeping
    def set_condition(self, name: str) -> None:
        if name not in CONDITIONS:
            raise KeyError(f"unknown condition {name!r}")
        self.condition = CONDITIONS[name]

    def reset_scenario(self, scenario: Scenario, *, arm_name: str) -> None:
        self._scenario = scenario
        self._arm_name = str(arm_name)
        self._call_index = 0
        self._frames_calls = 0
        self._trace = []
        device = self.sim.device
        target = torch.as_tensor(scenario.target, dtype=torch.float32, device=device).view(
            1, 1, *np.shape(scenario.target)
        )
        support = torch.as_tensor(scenario.support, dtype=torch.float32, device=device).view(
            1, 1, *np.shape(scenario.support)
        )
        self._objective = frame_objective(target, support)

    @property
    def frames_calls(self) -> int:
        return int(self._frames_calls)

    def trace_entries(self) -> list[dict[str, Any]]:
        return [dict(entry) for entry in self._trace]

    def _center_mask(self, shape: tuple[int, int]) -> np.ndarray:
        cache = getattr(self, "_center_mask_cache", None)
        if cache is None or cache.shape != shape:
            h, w = shape
            yy, xx = np.ogrid[0:h, 0:w]
            cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
            cache = (yy - cy) ** 2 + (xx - cx) ** 2 <= float(CENTRAL_DISC_RADIUS_PX) ** 2
            self._center_mask_cache = cache
        return cache

    def center_fraction(self, frame: np.ndarray) -> float:
        """Diagnostic only: raw frame fraction in the central disc."""
        arr = np.asarray(frame, dtype=np.float64)
        total = float(arr.sum())
        if total <= 0.0:
            return 0.0
        mask = self._center_mask(arr.shape)
        return float(arr[mask].sum() / total)

    # -------------------------------------------------------------- aberration
    def _static_field(self) -> tuple[np.ndarray, dict[str, Any]]:
        cond = self.condition
        assert self._scenario is not None
        key = (cond.name, self.seed, int(self._scenario.index))
        hit = self._static_cache.get(key)
        if hit is not None:
            return hit
        rng = np.random.default_rng(_derive_seed(cond.name, self.seed, self._scenario.index))
        if cond.kind == "unseen":
            if self._unseen_basis is None:
                kmax = max(cond.noll_modes)
                kmin = min(cond.noll_modes)
                basis_all = self.sim.zernike_basis(kmax).detach().cpu().numpy()
                # Row i is Noll index i + 1.
                self._unseen_basis = np.ascontiguousarray(basis_all[kmin - 1 : kmax])
            coeffs = rng.uniform(-1.0, 1.0, size=len(cond.noll_modes)).astype(np.float64)
            coeffs /= max(float(np.linalg.norm(coeffs)), 1e-12)
            phase = np.tensordot(
                coeffs * cond.rms_waves * 2.0 * np.pi,
                self._unseen_basis,
                axes=(0, 0),
            ).astype(np.float32)
        else:
            phase, _coeffs = _aberration(rng, self.sim, cond.rms_waves)
            phase = np.asarray(phase, dtype=np.float32)
        rms_waves = float(
            np.sqrt(np.mean(np.asarray(phase, np.float64)[self._pupil_mask_np] ** 2))
            / (2.0 * np.pi)
        )
        meta = {"injected_aberration_rms_waves": rms_waves}
        self._static_cache[key] = (phase, meta)
        return phase, meta

    def _dynamic_field(self, call_index: int, row_index: int) -> tuple[np.ndarray, dict[str, Any]]:
        cond = self.condition
        assert self._scenario is not None
        seed = _derive_seed(
            cond.name, self.seed, int(self._scenario.index), int(call_index), int(row_index)
        )
        phase, _coeffs = _aberration(np.random.default_rng(seed), self.sim, cond.rms_waves)
        phase = np.asarray(phase, dtype=np.float32)
        rms_waves = float(
            np.sqrt(np.mean(np.asarray(phase, np.float64)[self._pupil_mask_np] ** 2))
            / (2.0 * np.pi)
        )
        return phase, {"injected_aberration_rms_waves": rms_waves}

    def _noisy_bench(self) -> Sim2f:
        if self._noisy_sim is None:
            cond = self.condition
            cfg = replace(
                self.sim.cfg,
                exposure_ms=float(cond.exposure_ms),
                **dict(cond.detector_fields),
            )
            self._noisy_sim = Sim2f(cfg, device=self.sim.device, dtype=self.sim.dtype)
            logger.info(
                "built detector-noise bench: exposure_ms={} detector_fields={}",
                cond.exposure_ms,
                cond.detector_fields,
            )
        return self._noisy_sim

    # ------------------------------------------------------------------ render
    def _render(
        self, p: torch.Tensor, call_index: int, cond: ConditionSpec
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Render ``p`` under ``cond`` without touching trace/call counters."""
        assert self._scenario is not None
        if cond.kind == "clean":
            # Identical to the frozen TaskAEnv.frames path for the baseline.
            return self.sim.forward(p, detector=False), {
                "injected_aberration_rms_waves": 0.0,
                "exposure_ms": 0.0,
            }
        if cond.kind in ("static_aberration", "unseen"):
            phase, meta = self._static_field()
            batch = int(p.shape[0])
            aberration = np.repeat(phase[None, :, :], batch, axis=0)
            out = self.sim.forward(p, aberration=aberration, detector=False)
            return out, dict(meta)
        if cond.kind == "dynamic":
            batch = int(p.shape[0])
            fields = [self._dynamic_field(call_index, r) for r in range(batch)]
            aberration = np.stack([item[0] for item in fields], axis=0)
            out = self.sim.forward(p, aberration=aberration, detector=False)
            meta = {
                "injected_aberration_rms_waves": float(
                    np.mean([item[1]["injected_aberration_rms_waves"] for item in fields])
                )
            }
            return out, meta
        if cond.kind == "exposure":
            bench = self._noisy_bench()
            generator = torch.Generator(device=self.sim.device)
            generator.manual_seed(
                _derive_seed(
                    cond.name, self.seed, int(self._scenario.index), int(call_index)
                )
            )
            out = bench.forward(
                p, exposure_ms=float(cond.exposure_ms), generator=generator
            )
            return out, {
                "injected_aberration_rms_waves": 0.0,
                "exposure_ms": float(cond.exposure_ms),
            }
        raise ValueError(f"unsupported condition kind {cond.kind!r}")

    def _record(
        self,
        p: torch.Tensor,
        out: torch.Tensor,
        *,
        call_index: int,
        stage: str,
        meta: dict[str, Any],
        forward_wall_s: float,
    ) -> None:
        assert self._scenario is not None and self._objective is not None
        with torch.no_grad():
            frame_t = out.detach().float()
            frame_np = frame_t.cpu().numpy()[0, 0]
            objective = float(self._objective(frame_t)[0].item())
            row = task_a_row(frame_np, self._scenario)
            phase_np = p.detach().float().cpu().numpy()[0]
            phase_rms = float(
                np.sqrt(np.mean(np.asarray(phase_np, np.float64)[self._pupil_mask_np] ** 2))
            )
            leak = self.center_fraction(frame_np)
        self._trace.append(
            {
                "step": len(self._trace),
                "call_index": int(call_index),
                "stage": stage,
                "phase_rms_rad": phase_rms,
                "objective": objective,
                "shape_sum_delta": float(row["shape_sum_delta"]),
                "pib_term": float(row["pib_term"]),
                "uniformity": float(row["uniformity"]),
                "correlation": float(row["correlation"]),
                "efficiency": float(row["efficiency"]),
                "diag_zero_order_leak_frac": float(leak),
                "injected_aberration_rms_waves": float(
                    meta.get("injected_aberration_rms_waves", 0.0)
                ),
                "exposure_ms": float(meta.get("exposure_ms", 0.0)),
                "forward_wall_s": float(forward_wall_s),
            }
        )

    def frames(self, phases: np.ndarray | torch.Tensor, *, detector: bool = False) -> torch.Tensor:
        p = torch.as_tensor(phases, dtype=torch.float32, device=self.sim.device)
        if p.ndim == 2:
            p = p.unsqueeze(0)
        if p.ndim == 4:
            p = p[:, 0]
        cond = self.condition
        call_index = self._call_index
        started = time.perf_counter()
        if cond.kind == "clean":
            out = self.sim.forward(p, detector=detector)
            meta = {"injected_aberration_rms_waves": 0.0, "exposure_ms": 0.0}
        else:
            out, meta = self._render(p, call_index, cond)
        forward_wall_s = time.perf_counter() - started
        self._call_index += 1
        self._frames_calls += 1
        self._record(
            p,
            out,
            call_index=call_index,
            stage="arm_eval",
            meta=meta,
            forward_wall_s=forward_wall_s,
        )
        return out

    def record_initial_reference(self) -> None:
        """Trace-only zero-phase start frame for single-step arms (A4).

        Uses the same deterministic call-0 disturbance as an arm frame would but
        does not advance ``_call_index`` / ``_frames_calls`` and is not an arm
        evaluation, so it cannot alter the arm's budget or disturbance stream.
        """
        assert self._scenario is not None
        cond = self.condition
        grid = int(self.sim.grid)
        p = torch.zeros((1, grid, grid), dtype=torch.float32, device=self.sim.device)
        started = time.perf_counter()
        with torch.no_grad():
            out, meta = self._render(p, 0, cond)
        forward_wall_s = time.perf_counter() - started
        self._record(
            p,
            out,
            call_index=0,
            stage="initial_reference",
            meta=meta,
            forward_wall_s=forward_wall_s,
        )


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    tmp.replace(path)


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key == "trace":
                continue
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def _numeric_stats(rows: list[dict[str, Any]], key: str) -> dict[str, float] | None:
    vals = []
    for row in rows:
        if key not in row:
            continue
        try:
            v = float(row[key])
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _diagnostics_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "diag_zero_order_leak_frac",
        "solve_wall_s",
        "frames_wall_s",
        "frames_calls",
        "eval_calls",
        "selected_step",
        "iters_to_threshold",
        "phase_rms_rad",
    ):
        stats = _numeric_stats(rows, key)
        if stats is not None:
            out[key] = stats
    return out


# --------------------------------------------------------------------------- #
# Loading frozen manifest/weights
# --------------------------------------------------------------------------- #
def load_frozen_setup(
    config_path: Path, weights_manifest_path: Path, *, seed: int, device: str
) -> tuple[TaskAConfig, ArmsAConfig, dict[str, Any], dict[str, dict[str, Any]]]:
    with config_path.open(encoding="utf-8") as fh:
        frozen = json.load(fh)
    task_fields = {f.name for f in fields(TaskAConfig)}
    task_kwargs = {k: v for k, v in frozen["task_config"].items() if k in task_fields}
    task_kwargs["seed"] = int(seed)
    if isinstance(task_kwargs.get("families"), list):
        task_kwargs["families"] = tuple(task_kwargs["families"])
    if isinstance(task_kwargs.get("size_tiers"), list):
        task_kwargs["size_tiers"] = tuple(task_kwargs["size_tiers"])
    task_cfg = TaskAConfig(**task_kwargs)

    arm_fields = {f.name for f in fields(ArmsAConfig)}
    arm_kwargs = {k: v for k, v in frozen["arms_config"].items() if k in arm_fields}
    arm_kwargs["seed"] = int(seed)
    arm_kwargs["device"] = device
    arms_cfg = ArmsAConfig(**arm_kwargs)

    with weights_manifest_path.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    weights: dict[str, dict[str, Any]] = {}
    for entry in manifest["weights"]:
        arm = str(entry["arm"])
        if arm not in ARMS:
            continue
        path = (REPO_ROOT / str(entry["path"])).resolve()
        if not path.exists():
            raise FileNotFoundError(f"weight file missing for {arm}: {path}")
        actual_sha = sha256_of(path)
        expected_sha = str(entry["sha256"])
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"weight sha256 mismatch for {arm}: expected {expected_sha}, got {actual_sha}"
            )
        if str(entry.get("split_sha256", "")) != str(frozen["split_sha256"]):
            raise RuntimeError(
                f"weight split_sha256 mismatch for {arm}: {entry.get('split_sha256')} "
                f"vs frozen {frozen['split_sha256']}"
            )
        weights[arm] = {
            "arm": arm,
            "path": str(path),
            "sha256": actual_sha,
            "expected_sha256": expected_sha,
            "bytes": int(path.stat().st_size),
            "seed": int(entry.get("seed", seed)),
            "split_sha256": str(entry.get("split_sha256")),
        }
    missing = [a for a in ARMS if a not in weights]
    if missing:
        raise RuntimeError(f"weights manifest missing arms: {missing}")

    frozen_meta = {
        "frozen_config_path": str(config_path),
        "frozen_config_sha256": sha256_of(config_path),
        "frozen_weights_manifest_path": str(weights_manifest_path),
        "frozen_weights_manifest_sha256": sha256_of(weights_manifest_path),
        "frozen_split_sha256": str(frozen["split_sha256"]),
        "frozen_task_config": dict(frozen["task_config"]),
        "frozen_arms_config": dict(frozen["arms_config"]),
    }
    return task_cfg, arms_cfg, frozen_meta, weights


# --------------------------------------------------------------------------- #
# Run one (condition, arm) combo
# --------------------------------------------------------------------------- #
def run_combo(
    env: DisturbedTaskAEnv,
    arm: Any,
    *,
    arm_name: str,
    condition_name: str,
    split: str,
    seed: int,
    limit: int | None,
    out_dir: Path,
) -> dict[str, Any]:
    env.set_condition(condition_name)
    rows = env.select(split, limit=limit)
    started = time.perf_counter()
    records: list[dict[str, Any]] = []
    logger.info(
        "start condition={} arm={} n={} device={}",
        condition_name,
        arm_name,
        len(rows),
        env.sim.device,
    )
    mask = env.sim.pupil_mask.detach().cpu().numpy()[0, 0] > 0
    for i, scenario in enumerate(rows):
        env.reset_scenario(scenario, arm_name=arm_name)
        if arm_name == "A4_supervised_unet":
            env.record_initial_reference()
        arm_seed = int(seed) * 100003 + int(scenario.index)
        t0 = time.perf_counter()
        result = arm.solve(scenario, env, seed=arm_seed)
        solve_wall_s = time.perf_counter() - t0
        trace = env.trace_entries()
        frames_calls = env.frames_calls
        frames_wall_s = float(sum(t["forward_wall_s"] for t in trace))
        row = task_a_row(result.frame, scenario)
        phase = np.asarray(result.phase, dtype=np.float64)
        record: dict[str, Any] = {
            "scenario": int(scenario.index),
            "family": scenario.family,
            "size_tier": scenario.size_tier,
            "split": scenario.split,
            "phase_rms_rad": float(np.sqrt(np.mean(phase[mask] ** 2))),
            **row,
            **{
                k: v
                for k, v in result.info.items()
                if isinstance(v, (int, float, str))
            },
            "solve_wall_s": float(solve_wall_s),
            "frames_calls": int(frames_calls),
            "frames_wall_s": frames_wall_s,
            "diag_zero_order_leak_frac": float(env.center_fraction(result.frame)),
            "trace": trace,
        }
        # If there is a trace entry from the final arm evaluation, it should
        # reproduce the row's primary metric (same frame, same frozen scorer).
        arm_evals = [t for t in trace if t["stage"] == "arm_eval"]
        if arm_evals:
            record["trace_final_matches_row"] = bool(
                abs(float(arm_evals[-1]["shape_sum_delta"]) - float(row["shape_sum_delta"]))
                < 1e-9
            )
        records.append(record)
        logger.info(
            "  [{}/{}] cond={} arm={} scenario={} family={} tier={} "
            "shape_sum_delta={:.4f} obj={:.4f} calls={} solve_s={:.2f} leak={:.4f}",
            i + 1,
            len(rows),
            condition_name,
            arm_name,
            scenario.index,
            scenario.family,
            scenario.size_tier,
            float(row["shape_sum_delta"]),
            float(arm_evals[-1]["objective"]) if arm_evals else float("nan"),
            frames_calls,
            solve_wall_s,
            float(record["diag_zero_order_leak_frac"]),
        )
    wall_s = time.perf_counter() - started
    summary = summarise(records, TASK_A_METRICS)
    doc = {
        "arm": arm_name,
        "condition": condition_name,
        "condition_definition": CONDITIONS[condition_name].as_dict(),
        "split": split,
        "seed": int(seed),
        "split_sha256": split_digest(rows),
        "env_split_sha256": env.split_sha256(),
        "n": len(records),
        "wall_s": float(wall_s),
        "metrics": list(TASK_A_METRICS),
        "diagnostic_note": DIAGNOSTIC_NOTE,
        "diagnostics_summary": _diagnostics_summary(records),
        "summary": summary,
        "rows": records,
    }
    combo_dir = out_dir / condition_name / arm_name
    combo_dir.mkdir(parents=True, exist_ok=True)
    _write_json(combo_dir / "rows.json", doc)
    _write_rows_csv(combo_dir / "rows.csv", records)
    traces_doc = {
        "condition": condition_name,
        "arm": arm_name,
        "split": split,
        "seed": int(seed),
        "traces": [
            {
                "scenario": int(r["scenario"]),
                "family": r["family"],
                "size_tier": r["size_tier"],
                "trace": r["trace"],
            }
            for r in records
        ],
    }
    _write_json(combo_dir / "traces.json", traces_doc)
    logger.info(
        "done condition={} arm={} n={} wall_s={:.1f} median_shape_sum_delta={:.4f}",
        condition_name,
        arm_name,
        len(records),
        wall_s,
        float(summary["shape_sum_delta"]["median"]),
    )
    return doc


# --------------------------------------------------------------------------- #
# Config / summary writing
# --------------------------------------------------------------------------- #
def update_config(
    out_dir: Path,
    *,
    args: argparse.Namespace,
    task_cfg: TaskAConfig,
    arms_cfg: ArmsAConfig,
    frozen_meta: dict[str, Any],
    weights: dict[str, dict[str, Any]],
    env: DisturbedTaskAEnv,
    device: str,
    invocation: dict[str, Any],
) -> dict[str, Any]:
    config_path = out_dir / "config.json"
    previous: dict[str, Any] = {}
    if config_path.exists():
        try:
            with config_path.open(encoding="utf-8") as fh:
                previous = json.load(fh)
        except Exception:
            previous = {}
    invocations = list(previous.get("invocations", []))
    invocations.append(invocation)
    test_rows = env.select("test")
    payload = {
        "run_id": "supplement_task_a_disturbances",
        "purpose": (
            "Offline disturbance robustness supplement for frozen task-A arms "
            "(A4/A5/A6); no physical device access."
        ),
        "updated_at": _now(),
        "seed": int(args.seed),
        "split": args.split,
        "limit": args.limit,
        "device": device,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "task_config": asdict(task_cfg),
        "arms_config": asdict(arms_cfg),
        "env_split_sha256": env.split_sha256(),
        "test_split_digest": split_digest(test_rows),
        **frozen_meta,
        "weights": [weights[a] for a in ARMS if a in weights],
        "conditions": {name: spec.as_dict() for name, spec in CONDITIONS.items()},
        "diagnostic_note": DIAGNOSTIC_NOTE,
        "closed_loop_trace_note": (
            "Each row in rows.json carries a 'trace' list (and per-combo "
            "traces.json repeats it): one entry per env.frames call with the "
            "frozen shape_sum_delta, pib_term, uniformity, correlation, "
            "efficiency, the arm objective used by A6, diagnostic zero-order "
            "leak, phase RMS, injected disturbance metadata and forward wall "
            "time. A4 additionally records an initial_reference zero-phase "
            "start entry that does not advance the disturbance call counter."
        ),
        "frozen_files_modified": False,
        "invocations": invocations,
    }
    _write_json(config_path, payload)
    return payload


def build_top_summary(out_dir: Path, *, env: DisturbedTaskAEnv, seed: int, split: str) -> dict[str, Any]:
    combos: dict[str, dict[str, dict[str, Any]]] = {}
    for cond_dir in sorted(out_dir.iterdir()):
        if not cond_dir.is_dir() or cond_dir.name.startswith("_"):
            continue
        for arm_dir in sorted(cond_dir.iterdir()):
            rp = arm_dir / "rows.json"
            if not rp.is_file():
                continue
            with rp.open(encoding="utf-8") as fh:
                doc = json.load(fh)
            combos.setdefault(str(doc["condition"]), {})[str(doc["arm"])] = doc

    summary: dict[str, Any] = {
        "run_id": "supplement_task_a_disturbances",
        "generated_at": _now(),
        "seed": int(seed),
        "split": split,
        "env_split_sha256": env.split_sha256(),
        "test_split_digest": split_digest(env.select(split)),
        "metrics": list(TASK_A_METRICS),
        "metric_direction": "shape_sum_delta higher is better (0=target); ties broken by pib_term/uniformity/correlation/centroid_offset_px/spot_diameter_ratio/peak_ratio/efficiency per frozen rule",
        "diagnostic_note": DIAGNOSTIC_NOTE,
        "conditions": {name: spec.as_dict() for name, spec in CONDITIONS.items()},
        "combos": {},
        "delta_vs_clean_median": {},
    }

    clean_medians: dict[str, dict[str, float]] = {}
    for arm, doc in combos.get("clean", {}).items():
        summ = doc["summary"]
        clean_medians[arm] = {m: float(summ[m]["median"]) for m in TASK_A_METRICS}

    for cond in sorted(combos):
        arm_docs = combos[cond]
        summary["combos"][cond] = {}
        summary["delta_vs_clean_median"][cond] = {}
        for arm in sorted(arm_docs):
            doc = arm_docs[arm]
            rows = doc["rows"]
            summ = doc["summary"]
            medians = {m: float(summ[m]["median"]) for m in TASK_A_METRICS}
            delta = None
            if arm in clean_medians and doc["n"] == combos["clean"][arm]["n"]:
                delta = {m: float(medians[m] - clean_medians[arm][m]) for m in TASK_A_METRICS}
                summary["delta_vs_clean_median"][cond][arm] = delta
            summary["combos"][cond][arm] = {
                "n": int(doc["n"]),
                "split_sha256": doc.get("split_sha256"),
                "wall_s": float(doc.get("wall_s", float("nan"))),
                "metrics": {
                    m: {
                        "mean": float(summ[m]["mean"]),
                        "median": float(summ[m]["median"]),
                        "std": float(summ[m]["std"]),
                    }
                    for m in TASK_A_METRICS
                },
                "delta_vs_clean_median": delta,
                "diagnostics": doc.get("diagnostics_summary", {}),
                "by_family": summ.get("by_family", {}),
                "by_size_tier": summ.get("by_size_tier", {}),
                "trace_rows": int(sum(1 for r in rows if isinstance(r.get("trace"), list) and r["trace"])),
                "trace_steps_total": int(
                    sum(len(r.get("trace", [])) for r in rows if isinstance(r.get("trace"), list))
                ),
            }
    _write_json(out_dir / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--weights-manifest", type=Path, default=DEFAULT_WEIGHTS_MANIFEST)
    ap.add_argument("--device", default="cuda", choices=["auto", "cuda", "cpu"])
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=list(CONDITIONS),
        choices=list(CONDITIONS),
    )
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--split", default="test", choices=["test"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke: only the first N split scenarios")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_dir / "run.log", level="INFO", encoding="utf-8", mode="a")
    invocation_started = _now()
    logger.info("=== invocation {} argv={} ===", invocation_started, sys.argv)

    with args.config.open(encoding="utf-8") as fh:
        frozen_cfg = json.load(fh)
    seed = int(args.seed if args.seed is not None else frozen_cfg.get("seed", 0))
    args.seed = seed
    device = resolve_device(args.device)
    task_cfg, arms_cfg, frozen_meta, weights = load_frozen_setup(
        args.config, args.weights_manifest, seed=seed, device=device
    )

    env = DisturbedTaskAEnv(task_cfg, device=device, seed=seed)
    actual_split = env.split_sha256()
    if actual_split != frozen_meta["frozen_split_sha256"]:
        raise RuntimeError(
            f"split_sha256 drift: env={actual_split} frozen={frozen_meta['frozen_split_sha256']}"
        )
    logger.info(
        "env ready: split_sha256={} counts={} device={} seed={}",
        actual_split,
        env.counts(),
        env.sim.device,
        seed,
    )

    # Load the three arms once (no prepare(); frozen weights only).
    arms: dict[str, Any] = {}
    load_wall: dict[str, float] = {}
    for arm_name in args.arms:
        t0 = time.perf_counter()
        arms[arm_name] = load_arm(Path(weights[arm_name]["path"]), arms_cfg, env)
        load_wall[arm_name] = time.perf_counter() - t0
        logger.info(
            "loaded arm {} from {} in {:.2f}s (sha256={})",
            arm_name,
            weights[arm_name]["path"],
            load_wall[arm_name],
            weights[arm_name]["sha256"],
        )

    docs: list[dict[str, Any]] = []
    for condition_name in args.conditions:
        for arm_name in args.arms:
            doc = run_combo(
                env,
                arms[arm_name],
                arm_name=arm_name,
                condition_name=condition_name,
                split=args.split,
                seed=seed,
                limit=args.limit,
                out_dir=out_dir,
            )
            docs.append(doc)

    invocation = {
        "started": invocation_started,
        "finished": _now(),
        "argv": list(sys.argv),
        "conditions": list(args.conditions),
        "arms": list(args.arms),
        "seed": seed,
        "split": args.split,
        "limit": args.limit,
        "device": device,
        "arms_load_wall_s": load_wall,
    }
    update_config(
        out_dir,
        args=args,
        task_cfg=task_cfg,
        arms_cfg=arms_cfg,
        frozen_meta=frozen_meta,
        weights=weights,
        env=env,
        device=device,
        invocation=invocation,
    )
    summary = build_top_summary(out_dir, env=env, seed=seed, split=args.split)
    logger.info(
        "all done: combos={} docs_this_invocation={} output={}",
        sum(len(v) for v in summary["combos"].values()),
        len(docs),
        out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
