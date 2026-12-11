from __future__ import annotations

"""只读核验生成盘清单并保存核验记录。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from loguru import logger

from scripts.slm.target_phase_predict_20261211 import load_plate

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plates-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.plates_dir / "manifest.json").read_text(encoding="utf-8"))
    failed = []
    for name, record in manifest["files"].items():
        path = args.plates_dir / name
        array = np.load(path, allow_pickle=False)
        if (hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]
                or list(array.shape) != record["shape"] or str(array.dtype) != record["dtype"]):
            failed.append(name)
    for shape in ("cross", "star"):
        for variant in ("transfer", "inverted"):
            load_plate(args.plates_dir / f"{shape}_{variant}_phase_rad.npy",
                       args.plates_dir / f"{shape}_{variant}_gray993.npy")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"files_passed": len(manifest["files"]) - len(failed), "files_failed": failed,
              "plate_roundtrips_passed": 4, "nuisance": manifest["nuisance"],
              "fit_quality": manifest["fit"]["quality"],
              "metrics_prediction_only": manifest["metrics_prediction_only"],
              "denominator_sources": manifest["denominator_sources"]}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True)
        xy = np.load(args.plates_dir / "camera_xy.npy")
        extent = [xy[..., 0].min(), xy[..., 0].max(), xy[..., 1].max(), xy[..., 1].min()]
        for row, shape in enumerate(("cross", "star")):
            axes[row, 0].imshow(np.load(args.plates_dir / f"target_{shape}.npy"), cmap="gray", extent=extent)
            axes[row, 0].set_title(f"{shape}: target in CCD coordinates")
            for col, variant in enumerate(("transfer", "inverted"), 1):
                phase = np.load(args.plates_dir / f"{shape}_{variant}_phase_rad.npy")
                axes[row, col].imshow(np.remainder(phase[::4, ::4], 2 * np.pi),
                                      cmap="twilight", vmin=0, vmax=2 * np.pi)
                axes[row, col].set_title(f"{variant}: wrapped phase [rad]")
            for axis in axes[row]:
                axis.set_xlabel("CCD x [px]" if axis is axes[row, 0] else "SLM x / 4 [px]")
                axis.set_ylabel("CCD y [px]" if axis is axes[row, 0] else "SLM y / 4 [px]")
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.figure, dpi=160)
        plt.close(figure)
    logger.info("files_passed={} files_failed={} plate_roundtrips_passed=4 fit_quality={}",
                result["files_passed"], failed, result["fit_quality"])
    logger.info("metrics_prediction_only={}", {k: v for k, v in manifest["metrics_prediction_only"].items()
                                              if not k.endswith("_trace")})
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
