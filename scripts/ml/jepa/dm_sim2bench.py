"""Offline sim->bench closed-loop comparison (delivery C).

One fixed aberration, three environments, the same three arms, so an arm's
behaviour can be read across physics:

* ``frozen``  -- :class:`TaskBEnv` unchanged (its own physics).
* ``bench262`` / ``bench235`` -- a :class:`BenchRenderEnv` (a ``TaskBEnv``
  subclass) whose ``_frame`` is
  :meth:`BenchForward.bench_default(..., gate=...).forecast_pupil`, the measured
  bench recipe: gated entrance pupil at 262 / 235 SLM px, ``2*pi = 993`` grey
  law, detector blur, ``D = 0.559`` defocus (the adapter's latest unit fix).
  Only the *renderer* is swapped; the DM, the truth phase, ``reset``/``step`` and
  the ``objective`` contract are the environment's own, so B3/B4 load without a
  refit and the SPGD arm cannot tell which renderer is behind it.

Arms: ``B1_spgd`` (classical) and the frozen seed-0 weights of ``B3_acjepa`` and
``B4_ablation_no_action``, loaded with :func:`jepa_weight_store.load_arm` -- no
``prepare``/fit.  Each arm runs its *own* ``solve`` unmodified; a record hook on
the environment stamps every observation it produces (start frame + each step)
so the per-row start/end objective and the frame-level metrics are the arm's own
trajectory, not a re-implementation.

The fixed aberration is the measured ``zern`` panel of the
``bench_recover_20261220T130800Z`` capture (the task's own Zernike only when the
panel is absent): it is pinned through ``_truth_phase`` so no turbulent screen
drifts between reads and an arm's objective is a function of its command alone.

The frozen ``clean`` rows are then recomputed from the same panels on the frozen
env and put beside the run's rows (like-for-like ``clean`` numbers).

Offline only: no device lock, no camera, no SLM, no commit.  Writes
``data/debug/jepa/sim2real_20261221/dm.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

REPO = Path(__file__).resolve().parents[3]
for _p in (REPO / "src", REPO / "scripts" / "ml" / "jepa"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

torch.set_num_threads(1)

from ml.jepa.bench.arms_b import ArmsBConfig  # noqa: E402
from ml.jepa.bench.baselines_b import BaselinesBConfig, SpgdArm  # noqa: E402
from ml.jepa.bench.bench_forward import BenchForward, BenchForwardConfig  # noqa: E402
from ml.jepa.bench.task_b import (  # noqa: E402
    Observation,
    TaskBEnv,
    TaskBConfig,
    bucket_power_fraction,
    peak_concentration,
)
from jepa_weight_store import load_arm  # noqa: E402

logger = logging.getLogger("sim2bench_dm")

CAPTURE = REPO / "data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z"
PANEL = CAPTURE / "panels" / "zern.npy"
WEIGHTS = REPO / "report/shape_trials/jepa_offline_supplement_20261219/weights"
MANIFEST = WEIGHTS / "manifest_seed0.json"
OUT = REPO / "data/debug/jepa/sim2real_20261221/dm.json"
BENCH_FORWARD = REPO / "src/ml/jepa/bench/bench_forward.py"

# Measured pupil geometry of the capture (SLM panel px), from probe_sim2bench.
PUPIL_CX, PUPIL_CY, PUPIL_R = 1050.0, 712.5, 262.0
# The capture's panel is 8-bit grey codes of a 2*pi wrap (``TWO_PI_GRAY`` in
# ``bench_recover_capture_20261220.py``); ``_gray_from_phase`` is
# ``mod(phase, 2pi)/(2pi) * 1023`` rounded, so this is the exact inverse.
TWO_PI_GRAY = 1023

ARMS = ("B1_spgd", "B3_acjepa", "B4_ablation_no_action")
ENVS = (("frozen", None), ("bench262", 262.0), ("bench235", 235.0))


# --------------------------------------------------------------------------- aberration
def _measured_zern_panel(grid: int, support: np.ndarray) -> np.ndarray:
    """The capture's ``zern`` panel as radians on ``grid``, mean off over support.

    The panel holds 8-bit grey codes of the probe phase's 2*pi wrap
    (``_gray_from_phase(known_phases()["zern"])``); ``code * 2*pi / 1023``
    recovers the radians that were displayed.  Sampled through the *measured*
    pupil patch (``PUPIL_CX/CY/R``) so the phase carried is the one the bench
    put through its pupil; zeroed outside the environment's support, matching the
    task convention that only the illuminated disc is modulated.  Deterministic.
    """
    codes = np.load(PANEL).astype(np.float64)
    phase = codes * (2.0 * np.pi / float(TWO_PI_GRAY))
    y0 = int(round(PUPIL_CY - PUPIL_R))
    x0 = int(round(PUPIL_CX - PUPIL_R))
    side = 2 * int(PUPIL_R)
    patch = phase[y0 : y0 + side, x0 : x0 + side]
    idx = np.clip(np.rint(np.linspace(0, side - 1, grid)).astype(int), 0, side - 1)
    small = patch[np.ix_(idx, idx)]
    if support.any():
        small = small - float(np.mean(small[support]))
    rms = float(np.std(small[support])) if support.any() else float("inf")
    # A metres-scale RMS is the grey-code unit slipping through again; refuse it
    # rather than carry a nonsense phase into a comparison.
    if not (0.0 < rms < 2.0 * np.pi):
        raise ValueError(f"zern panel RMS {rms:.3f} rad outside (0, 2pi): wrong units?")
    out = np.zeros((grid, grid), dtype=np.float64)
    out[support] = small[support]
    return out


# --------------------------------------------------------------------------- env subclass
class BenchRenderEnv(TaskBEnv):
    """``TaskBEnv`` with a pinned aberration and an optional bench renderer.

    * ``fixed_phase`` pins ``_truth_phase`` to one aberration, so no turbulent
      screen drifts between reads and an arm's objective is a function of its
      command alone.
    * ``renderer`` is ``None`` (the environment's own ``_frame``) or a
      :class:`BenchForward`; when set, ``_frame`` renders the current
      ``dm - truth`` phase through it.  The DM, the observation contract and the
      ``objective`` are untouched, so B3/B4 load without refitting.
    * ``record`` collects every observation ``_observe`` returns, in order
      (start frame first): the arm's own trajectory, stamped without the arm
      knowing.
    """

    def __init__(self, *args: Any, fixed_phase: np.ndarray | None = None,
                 renderer: BenchForward | None = None,
                 render_pupil_radius: float | None = None,
                 gate_panel_px: float | None = None, **kwargs: Any) -> None:
        # ``TaskBEnv.__init__`` calls ``reset`` (and so ``_truth_phase``) before
        # returning, so the pinned phase and renderer must exist first.
        self.fixed_phase = None if fixed_phase is None else np.asarray(fixed_phase, np.float64)
        self.renderer = renderer
        # Radius passed to ``forecast_pupil`` is in *arm grid* px; the gate in the
        # renderer config is in *panel* px and is divided by ``PANEL_HALF_PX``
        # internally, so passing a panel radius here would double-scale it.
        self.render_pupil_radius = (
            float(render_pupil_radius) if render_pupil_radius is not None else 0.0
        )
        self.gate_panel_px = None if gate_panel_px is None else float(gate_panel_px)
        self.record: list[Observation] = []
        super().__init__(*args, **kwargs)

    def _truth_phase(self) -> np.ndarray:  # type: ignore[override]
        if self.fixed_phase is None:
            # ``__init__``'s own reset runs before a phase is pinned; the task's
            # truth stands in until the caller pins one.
            return super()._truth_phase()
        return self.fixed_phase.copy()

    def _frame(self, *, noise: bool | None = None) -> np.ndarray:  # type: ignore[override]
        if self.renderer is None:
            return super()._frame(noise=noise)
        phase = self._dm_phase - self._truth_phase()
        return self.renderer.forecast_pupil(
            phase,
            illumination=self.illumination,
            pupil_radius_grid_px=self.render_pupil_radius,
            window_side=int(self.cfg.ccd_px),
            padding=int(self.cfg.far_field_padding),
            counts_per_unit=float(self.cfg.peak_counts_per_ms) * float(self.cfg.exposure_ms),
        )

    def _observe(self, frame: np.ndarray) -> Observation:  # type: ignore[override]
        obs = super()._observe(frame)
        self.record.append(obs)
        return obs

    def clear_record(self) -> None:
        self.record = []


def _env(grid: int, fixed_phase: np.ndarray | None, gate: float | None) -> BenchRenderEnv:
    """``frozen`` when ``gate`` is None, else the bench renderer gated at ``gate`` px.

    ``TaskBEnv``'s own pupil radius (``cfg.pupil_radius_px``, arm-grid px) is
    forwarded to ``forecast_pupil`` unchanged; if the requested bench gate is
    larger than the illuminated entrance the amplitude already blocks what lies
    beyond it, so the gate is clamped to that radius and the clamp is recorded.
    """
    cfg = TaskBConfig(grid=grid)
    base_radius = float(cfg.pupil_radius_px)
    renderer = None
    gate_panel = None
    if gate is not None:
        src = BenchForward.bench_default(grid=grid)
        renderer = BenchForward(
            BenchForwardConfig(
                encode=src.config.encode,
                gate_pupil_radius_px=float(gate),
                camera=src.config.camera,
                camera_blur=True,
                defocus_diopter=src.config.defocus_diopter,
            ),
            grid=grid,
        )
        gate_panel = float(gate)
    return BenchRenderEnv(
        cfg, device="cpu", fixed_phase=fixed_phase, renderer=renderer,
        render_pupil_radius=base_radius, gate_panel_px=gate_panel,
    )


# --------------------------------------------------------------------------- metrics
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, np.float64).ravel()
    y = np.asarray(b, np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else 0.0


def _frame_rows(record: list[Observation]) -> list[dict[str, Any]]:
    """Per-row start/end objective and frame-level metrics from a trajectory."""
    if not record:
        return []
    start_frame = np.clip(np.asarray(record[0].frame[0], np.float64), 0.0, None)
    rows: list[dict[str, Any]] = []
    prev = float(record[0].objective)
    for i, obs in enumerate(record[1:], start=1):
        primary = np.clip(np.asarray(obs.frame[0], np.float64), 0.0, None)
        end = float(obs.objective)
        rows.append({
            "step": i,
            "start_objective": round(prev, 8),
            "end_objective": round(end, 8),
            "delta_objective": round(end - prev, 8),
            "bucket": round(float(obs.bucket), 6),
            "objective_from_frame": round(float(peak_concentration(primary)), 8),
            "bucket_from_frame": round(float(bucket_power_fraction(
                primary, _bucket_mask(primary.shape, primary))), 6),
            "frame_pearson_vs_start": round(float(_pearson(primary.ravel(), start_frame.ravel())), 6),
        })
        prev = end
    return rows


def _bucket_mask(shape: tuple[int, int], _primary: np.ndarray) -> np.ndarray:
    """The detection annulus used by ``Observation.bucket`` (from the frame alone)."""
    # Mirror the environment's own bucket definition: a fixed central disc of
    # the camera window.  ``bucket_power_fraction`` over it is the frame's own
    # bucket; the mask is rebuilt here so the recompute stands without truth.
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = 0.25 * min(h, w)
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _run(arm: Any, env: BenchRenderEnv, scenario: Any, *, seed: int, steps: int) -> dict[str, Any]:
    budget_steps = steps
    if hasattr(arm, "config"):
        try:
            object.__setattr__(arm.config, "budget_steps", budget_steps)
        except Exception:
            pass
    if hasattr(arm, "cfg"):
        try:
            arm.cfg.budget_steps = budget_steps
        except Exception:
            pass
    env.clear_record()
    t0 = time.perf_counter()
    res = arm.solve(scenario, env, seed=seed)
    wall = time.perf_counter() - t0
    rows = _frame_rows(env.record)
    start_obj = float(env.record[0].objective) if env.record else 0.0
    end_obj = rows[-1]["end_objective"] if rows else start_obj
    history_calls = int(len(res.history)) if hasattr(res, "history") else None
    return {
        "scenario": getattr(scenario, "key", None),
        "tier": getattr(scenario, "tier", None),
        "steps": len(rows),
        "calls": int(history_calls if history_calls is not None else getattr(res, "calls", 0)),
        "calls_note": (
            "len(ArmResult.history); the arm's reset frame counts as one look, "
            "so it is steps+1 for the learned arms and 24 == budget for SPGD"
        ),
        "wall_s": round(wall, 3),
        "start_objective": round(start_obj, 8),
        "end_objective": round(float(end_obj), 8),
        "delta_objective": round(float(end_obj) - start_obj, 8),
        "best_objective": round(max([start_obj] + [r["end_objective"] for r in rows]), 8),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=3, help="test scenarios per arm/env")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(1)

    # Fixed aberration: pin the measured zern panel (task Zernike if absent).
    probe = _env(args.grid, None, None)
    support = probe.support
    if PANEL.exists():
        fixed = _measured_zern_panel(args.grid, support)
        source = str(PANEL.relative_to(REPO))
    else:
        fixed = probe._zernike_map(probe.select(args.split, limit=1)[0])
        source = "task_zernike"
    aberration = {
        "source": source,
        "rms_rad_in_pupil": round(float(np.std(fixed[support])), 6) if support.any() else None,
        "kind": "fixed",
    }

    arms_cfg = ArmsBConfig(device="cpu", train_seed=7, budget_steps=args.steps)
    baseline_cfg = BaselinesBConfig(budget_steps=args.steps)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_arm = {w["arm"]: w for w in manifest["weights"]}

    envs = {name: _env(args.grid, fixed, gate) for name, gate in ENVS}
    base_radius = float(TaskBConfig(grid=args.grid).pupil_radius_px)
    gate_note = {
        "entrance_radius_grid_px": base_radius,
        "panel_half_px": 960.0,
        "gates": {
            name: {
                "gate_panel_px": (None if gate is None else float(gate)),
                "gate_grid_px": (None if gate is None else float(gate) * base_radius / 960.0),
                "binds": (None if gate is None else float(gate) * base_radius / 960.0 < base_radius),
            }
            for name, gate in ENVS
        },
        "note": (
            "forecast_pupil gates at gate_panel_px/960 * entrance_radius; a gate "
            ">= the illuminated entrance radius does not bind (the amplitude "
            "already blocks what lies beyond), so the effective gate is the "
            "smaller of the two"
        ),
    }

    results: dict[str, Any] = {}
    for env_name, env in envs.items():
        scenarios = env.select(args.split, limit=args.limit)
        for arm_name in ARMS:
            if arm_name == "B1_spgd":
                arm = SpgdArm(baseline_cfg)
            else:
                abs_path = REPO / by_arm[arm_name]["path"]
                arm = load_arm(abs_path, arms_cfg, env)
                if hasattr(arm, "cfg"):
                    arm.cfg = arms_cfg
            seed_for = args.seed + (0 if arm_name == "B1_spgd" else 1000)
            per_scn = [_run(arm, env, sc, seed=seed_for, steps=args.steps) for sc in scenarios]
            starts = [r["start_objective"] for r in per_scn]
            ends = [r["end_objective"] for r in per_scn]
            deltas = [r["delta_objective"] for r in per_scn]
            results[f"{env_name}/{arm_name}"] = {
                "env": env_name,
                "arm": arm_name,
                "mean_start_objective": round(float(np.mean(starts)), 8),
                "mean_end_objective": round(float(np.mean(ends)), 8),
                "mean_delta_objective": round(float(np.mean(deltas)), 8),
                "win_rate": round(float(np.mean([d > 0 for d in deltas])), 4),
                "scenarios": per_scn,
            }
            logger.warning("done %s/%s mean_delta=%.6f", env_name, arm_name,
                           results[f"{env_name}/{arm_name}"]["mean_delta_objective"])

    # Like-for-like frozen "clean" rows: same panels, flat volts, on the frozen env.
    clean = _clean_rows(envs["frozen"], args.split, args.limit)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "grid": args.grid,
        "steps": args.steps,
        "seed": args.seed,
        "split": args.split,
        "limit": args.limit,
        "device": "cpu",
        "torch_threads": 1,
        "bench_forward_sha256": hashlib.sha256(BENCH_FORWARD.read_bytes()).hexdigest(),
        "aberration": aberration,
        "gate": gate_note,
        "weights_manifest": MANIFEST.name,
        "frozen_clean_rows": clean,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.out}")
    return 0


def _clean_rows(env: BenchRenderEnv, split: str, limit: int) -> list[dict[str, Any]]:
    """The pinned aberration on flat volts, frozen env: the run's starting physics."""
    out: list[dict[str, Any]] = []
    for sc in env.select(split, limit=limit):
        env.clear_record()
        obs = env.reset(sc)
        primary = np.clip(np.asarray(obs.frame[0], np.float64), 0.0, None)
        out.append({
            "scenario": getattr(sc, "key", None),
            "tier": getattr(sc, "tier", None),
            "objective": round(float(obs.objective), 8),
            "objective_from_frame": round(float(peak_concentration(primary)), 8),
            "bucket": round(float(obs.bucket), 6),
        })
    return out


if __name__ == "__main__":
    raise SystemExit(main())
