# -*- coding: utf-8 -*-
"""A/B continuation: deployed path, self-consistency, direction check.

Loads the refit checkpoint each variant wrote, builds the DEPLOYED forward
(``load_frozen_parameters`` -> ``FrozenDefocusForward.predict``) and scores the
held-out validation rows with the *same* metric functions the Phase B evaluator
uses. Also measures each variant's own-relative eval path and where the
validation energy actually sits versus the lane's mask.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
sys.path.insert(0, r"D:\Projects\TIFO\AO-shaping\src")
sys.path.insert(0, r"D:\Projects\TIFO\AO-shaping\scripts\slm")

DATASET = Path(r"D:\Projects\TIFO\AO-shaping\data\debug\slm_transfer\b1_single_mode_train_20261203"
               r"\derived\refit_forward_20261207\dataset")

from phase_b_correction_eval_20261209 import (
    _predict,
    row_metrics,
    summary,
)
from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    _torch,
    load_frozen_parameters,
)
from ao_shaping.tools.slm.transfer import fit as fitmod

torch = _torch()


def deployed_scores(ckpt_path: Path):
    params = load_frozen_parameters(ckpt_path)
    rows, phases, images, xy, _m, _r, train = fitmod.load_dataset(DATASET, 128, 160)
    val_idx = [i for i, r in enumerate(rows) if r.get("split") == "validation"]
    phases_all = np.asarray(phases)
    images_all = np.asarray(images)
    model = FrozenDefocusForward(params, xy, device="cpu")
    val_phases = torch.tensor(phases_all[val_idx], dtype=torch.float32)
    pred = _predict(model, val_phases, torch, batched=True)
    metrics = [row_metrics(pred[i], images_all[val_idx][i]) for i in range(len(val_idx))]
    out = {k: summary(metrics, k) for k in ("correlation", "relative_l2", "cv_abs_error")}
    corrs = [m["correlation"] for m in metrics]
    out["positive_rows"] = int(sum(1 for c in corrs if c > 0))
    out["n_rows"] = len(corrs)
    out["row_correlation"] = corrs
    out["row_labels"] = [rows[i]["label"] for i in val_idx]
    out["forward_phase_sign"] = float(getattr(params, "phase_sign", 1.0))
    return out


def own_relative_scores(ckpt_path: Path):
    """The refit's own scoring path (its model object + its radiometry)."""
    comps = fitmod.build_fit_model(DATASET, ckpt_path, span=160, device="cpu",
                                   adaptation="full", radiometry="exposure")
    _, entry, _ = fitmod.fit_loss(comps.model, comps)
    rows = entry["metrics"]
    return {
        "n_rows": len(rows),
        "mean": {k: float(np.mean([r[k] for r in rows]))
                 for k in ("correlation", "relative_l2", "cv_abs_error")},
        "median": {k: float(np.median([r[k] for r in rows]))
                   for k in ("correlation", "relative_l2", "cv_abs_error")},
        "positive_rows": int(sum(1 for r in rows if r["correlation"] > 0)),
    }


def energy_geometry():
    """Where the measured validation energy sits, versus a centred inner box."""
    rows, phases, images, xy, _m, _r, train = fitmod.load_dataset(DATASET, 128, 160)
    val_idx = [i for i, r in enumerate(rows) if r.get("split") == "validation"]
    val = np.asarray(images)[val_idx].astype(np.float64)
    n = val.shape[1]
    c = n // 2
    grid = np.arange(n) - c

    def frac(half_sample):
        sel = (np.abs(grid) <= half_sample)
        box = val[:, sel][:, :, sel]
        return float(box.sum() / max(val.sum(), 1e-12))

    def radius_frac(radius_sample):
        yy, xx = np.meshgrid(grid, grid, indexing="ij")
        sel = (xx ** 2 + yy ** 2) <= radius_sample ** 2
        return float(val[:, sel].sum() / max(val.sum(), 1e-12))

    # per-sample mean-pixel intensity inside vs outside the lane's B15 box
    sel = (np.abs(grid) <= 15)
    inside = val[:, sel][:, :, sel].mean(axis=(1, 2))
    outside_mask = np.ones((n, n), dtype=bool)
    outside_mask[sel][:, sel] = False
    outside = val[:, outside_mask].mean(axis=1)
    ratio = (inside / np.maximum(outside, 1e-12))
    # where the peak pixel is, in samples from grid centre
    flats = val.reshape(val.shape[0], -1)
    peaks = flats.argmax(axis=1)
    py, px = np.unravel_index(peaks, (n, n))
    peak_r = np.sqrt((py - c) ** 2 + (px - c) ** 2)

    return {
        "grid": n,
        "sample_step_ccd_px": 2.0,
        "grid_half_span_ccd_px": 160,
        "energy_fraction_in_centred_box": {
            f"+/-{h}s ({2*h} ccd px)": round(frac(h), 6) for h in (4, 15, 30, 40, 76)
        },
        "area_fraction_of_box": {
            f"+/-{h}s": round((( (2*h+1) ** 2) / float(n * n)), 6) for h in (4, 15, 76)
        },
        "energy_fraction_in_centred_disc": {
            f"r={r}s ({2*r} ccd px)": round(radius_frac(r), 6) for r in (8, 30, 80, 112)
        },
        "inside_over_outside_mean_intensity": {
            "median": float(np.median(ratio)),
            "min": float(ratio.min()),
            "max": float(ratio.max()),
        },
        "peak_radius_samples": {
            "median": float(np.median(peak_r)),
            "min": float(peak_r.min()),
            "max": float(peak_r.max()),
        },
    }


def main() -> int:
    evidence = {
        "kind": "ab_236_deployed_and_self_consistency",
        "dataset": str(DATASET),
        "cases": {},
    }
    for name in ("A1", "A2", "A0", "B15_1", "B15_2", "B4", "B76"):
        ckpt = RUNS / name / "frozen_parameters.json"
        entry = {"checkpoint": str(ckpt), "checkpoint_sha256": None}
        import hashlib
        entry["checkpoint_sha256"] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        entry["deployed"] = deployed_scores(ckpt)
        entry["own_relative"] = own_relative_scores(ckpt)
        evidence["cases"][name] = entry
        print(name, "deployed corr median", round(entry["deployed"]["correlation"]["median"], 6),
              "l2", round(entry["deployed"]["relative_l2"]["median"], 6),
              "cv", round(entry["deployed"]["cv_abs_error"]["median"], 6),
              "pos", entry["deployed"]["positive_rows"], "/", entry["deployed"]["n_rows"],
              "| own", {k: round(v, 6) for k, v in entry["own_relative"]["mean"].items()},
              "pos", entry["own_relative"]["positive_rows"], flush=True)
    evidence["energy_geometry"] = energy_geometry()
    out = HERE / "ab_deployed.json"
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(evidence["energy_geometry"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())