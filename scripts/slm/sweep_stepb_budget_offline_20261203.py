"""Offline Step B budget/weight sweep on the route-(b) bench geometry (no hardware).

Reuses the exact model path of ``stage_shape`` (same geometry JSON, same
optimizer/amplitude/target/metric functions), but varies the iteration count and
the uniformity/efficiency weights, so the choice before any further bench run is
made on predicted metrics rather than guessed.

    python -X utf8 scripts/slm/sweep_stepb_budget_offline_20261203.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.differentiable_shaping import create_target_mask
from ao_shaping.algorithm.signal_processing.zernike_coefficient_optimizer import (
    ZernikeCoefficientOptimizer,
)
from ao_shaping.optimizer.wfless.model_in_loop_shaping import (
    BenchGeometry,
    StepBConfig,
    shape_phase_with_frozen_aberration,
    square_metrics_at_zero_order,
)
from ao_shaping.tools.kernels.bench_kernels import gaussian_grid

GEO = ROOT / "data/model_in_loop_hw/bench_geometry.json"
OUT = ROOT / "report/shape_trials/pupil_b_shortloop_20261203/budget_sweep_offline.json"

ITERS = (150, 300, 600)
WEIGHTS = ((0.4, 0.6), (0.3, 0.7), (0.2, 0.8))  # (w_uniformity, w_efficiency)


def run_one(opt, zeros, amp, target, side, iters, w_u, w_e, write_every=None):
    cfg = StepBConfig(
        iterations=iters, lr=0.05, target_side=side,
        w_uniformity=w_u, w_efficiency=w_e,
    )
    t0 = time.time()
    phase, history = shape_phase_with_frozen_aberration(
        opt, zeros, target, np.zeros((opt.region, opt.region)), cfg,
        dtype="float64", device="cpu", seed=0, source_amplitude=amp,
    )
    predicted = opt.forward_intensity(zeros, phase, amp)
    metrics, centre = square_metrics_at_zero_order(predicted, side)
    row = {
        "iterations": iters,
        "w_uniformity": w_u,
        "w_efficiency": w_e,
        "loss_first": float(history[0]),
        "loss_last": float(history[-1]),
        "cv": float(metrics["uniformity_cv"]),
        "flat": float(metrics["flatness_factor"]),
        "ee": float(metrics["encircled_energy"]),
        "centre": [int(centre[0]), int(centre[1])],
        "seconds": round(time.time() - t0, 1),
    }
    return row


def main() -> None:
    geo = BenchGeometry.from_json_text(GEO.read_text(encoding="utf-8"))
    side = geo.model_side_for_camera(40)
    region = geo.region
    opt = ZernikeCoefficientOptimizer(
        n_orders=6, region=region, dtype="float64", device="cpu", seed=0,
        far_field_size=geo.far_field_size,
    )
    zeros = np.zeros(opt.n_coefficients)
    amp = gaussian_grid(
        region, geo.beam_waist_panel_px * region / (2.0 * geo.panel_disc_radius)
    )
    target = create_target_mask("square", (region, region), side)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        old = json.loads(OUT.read_text(encoding="utf-8"))
        rows = old["rows"]
        done = {(r["iterations"], r["w_uniformity"], r["w_efficiency"]) for r in rows}
    else:
        rows = []
        done = set()

    for iters in ITERS:
        for w_u, w_e in WEIGHTS:
            if (iters, w_u, w_e) in done:
                print(f"SKIP {iters}/{w_u}/{w_e}", flush=True)
                continue
            row = run_one(opt, zeros, amp, target, side, iters, w_u, w_e)
            rows.append(row)
            print(json.dumps(row), flush=True)
            # 增量落盘：超时/中断不丢已完成的组。
            OUT.write_text(
                json.dumps({"side_model_px": side, "geometry": str(GEO), "rows": rows},
                           indent=2),
                encoding="utf-8",
            )

    print(f"WROTE {OUT} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()