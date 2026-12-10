"""Frozen forward-model evaluation on a new batch, aligned by THAT batch's reference frames.

No parameter is refit. The only per-batch quantity taken from data is the reference_start
spot centroid, which defines the sampling grid and the fixed ROI; it is read before any
probe is scored and is never tuned on probe results. This fixes the cross-batch crop-center
mismatch in evaluate_defocus_forward_dataset.py, which reused the source batch's centroids.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.slm.fit_defocus_forward_dataset import PhysicalForwardFit, load_observations


def main() -> int:
    import torch

    torch.set_num_threads(4)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path, help="new batch directory with manifest.json")
    ap.add_argument("--fits", nargs="+", required=True, type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    manifest = json.loads((args.directory / "manifest.json").read_text(encoding="utf-8"))
    refs = {r["branch"]: r for r in manifest if r["label"] == "reference_start"}
    center = np.array([[refs[b]["spot"][f"centroid_{k}"] for k in ("x", "y")] for b in ("U", "C")])
    # Use the U reference to define a single fixed sampling grid for the batch.
    batch_center = center[0]

    results = {}
    for fit_path in args.fits:
        saved = json.loads(fit_path.read_text(encoding="utf-8"))
        rows, phases, images, xy, _ = load_observations(args.directory, batch_center)
        for name, params in saved["models"].items():
            model = PhysicalForwardFit(
                phases, images, xy, np.asarray(saved["ramp_matrix"]), 0.0,
                np.ones(len(rows), dtype=bool), params["amplitude_center"],
                learn_residual=bool(params.get("residual_noll_radians")),
            )
            with torch.no_grad():
                model.d.fill_(params["defocus_diopter"])
                model.origin.copy_(torch.tensor(params["origin"]))
                model.log_width.copy_(torch.tensor(params["amplitude_width"]).log())
                for i, j in enumerate(model.residual_modes):
                    model.residual[i] = params["residual_noll_radians"][str(j)]
                predicted = model.prediction().numpy() * params["gain"] + params["background"]

            metrics = []
            for i, row in enumerate(rows):
                # ROI from this batch's reference frame for the matching branch.
                rc = center[0] if row["branch"] == "U" else center[1]
                mask = np.all(np.abs(xy - rc) <= 30, axis=-1)
                corr = float(np.corrcoef(images[i].ravel(), predicted[i].ravel())[0, 1])
                m = {k: row[k] for k in ("file", "label", "branch", "family")}
                m["corr"] = corr
                m["nrmse"] = float(
                    np.linalg.norm(images[i] - predicted[i]) / max(np.linalg.norm(images[i]), 1e-9)
                )
                for tag, arr in (("measured", images[i]), ("predicted", predicted[i])):
                    vals = arr[mask]
                    m[tag + "_cv"] = float(vals.std() / max(vals.mean(), 1e-9))
                    m[tag + "_ee_roi"] = float(vals.sum() / max(arr.sum(), 1e-9))
                metrics.append(m)
            results[name] = {"source_fit": str(fit_path.resolve()), "rows": metrics}
            probes = [r for r in metrics if r["family"] != "reference"]
            if probes:
                print(name, "probe corr", round(float(np.mean([r["corr"] for r in probes])), 4))
    (args.output / "evaluation.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
